import os
import glob
import json
import time
import zipfile
from pathlib import Path

import numpy as np

import torch
import torch._dynamo
import torch.nn as nn
import torch.nn.functional as F

from tqdm import tqdm


# ============================================================
# CONFIG — H100
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = str(PROJECT_ROOT / "dataset" / "fields")
OUTPUT_DIR = str(PROJECT_ROOT / "unet_h100")

EPOCHS = 50

# H100 can handle substantially larger batches.
# Start here and increase if GPU memory allows.
BATCH_SIZE = 256

LEARNING_RATE = 1e-3

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

# No longer used -- the dataset is loaded entirely onto the GPU
# up front, so there's no DataLoader/worker pipeline to configure.
# NUM_WORKERS = 12

SEED = 42

# "unet" or "unet++"
MODEL_TYPE = "unet++"

# Use torch.compile on H100.
USE_COMPILE = True

# H100: BF16 is preferred over FP16.
USE_BF16 = True


# ============================================================
# PERFORMANCE SETTINGS
# ============================================================

torch.manual_seed(SEED)
np.random.seed(SEED)

# Allow TF32 for matrix multiplications/convolutions.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Let cuDNN benchmark the best convolution algorithms.
torch.backends.cudnn.benchmark = True

# Newer PyTorch versions.
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


# ============================================================
# DEVICE
# ============================================================

if not torch.cuda.is_available():

    raise RuntimeError(
        "CUDA GPU not detected. "
        "This script is intended for the H100 cluster node."
    )


DEVICE_COUNT = torch.cuda.device_count()


print("=" * 70)
print("H100 TOPOLOGY OPTIMIZATION U-NET")
print("=" * 70)

print("PyTorch:", torch.__version__)

print(
    "GPU count:",
    DEVICE_COUNT
)

if torch.version.cuda is not None:

    print(
        "CUDA:",
        torch.version.cuda
    )

if torch.version.hip is not None:

    print(
        "ROCm/HIP:",
        torch.version.hip
    )

print("=" * 70)


# ============================================================
# GPU SELECTION
# ============================================================
#
# Don't assume index 0 is usable. On a shared multi-GPU node
# without exclusive scheduler isolation, index 0 is the one every
# process defaults to and is therefore the most likely to already
# be saturated by someone else's job -- scan every visible device
# and pick whichever actually has memory free.
# ============================================================

print("\nPer-GPU memory status:")

_best_index = None
_best_free_bytes = -1

for _i in range(DEVICE_COUNT):

    try:

        _free_bytes, _total_bytes = (
            torch.cuda.mem_get_info(_i)
        )

        print(
            f"  cuda:{_i}  "
            f"{torch.cuda.get_device_name(_i)}  "
            f"free {_free_bytes / 1024**3:6.1f} GB / "
            f"{_total_bytes / 1024**3:6.1f} GB total"
        )

        if _free_bytes > _best_free_bytes:

            _best_free_bytes = _free_bytes
            _best_index = _i

    except RuntimeError as e:

        print(
            f"  cuda:{_i}  UNAVAILABLE ({e})"
        )


if _best_index is None:

    raise RuntimeError(
        "Every visible GPU on this node failed even a "
        "memory-info query -- the node's GPUs appear fully "
        "saturated by other processes. Check `nvidia-smi`, or "
        "request a different node from the scheduler."
    )


DEVICE = torch.device(f"cuda:{_best_index}")

torch.cuda.set_device(_best_index)

gpu_properties = torch.cuda.get_device_properties(
    _best_index
)

print(
    f"\nSelected cuda:{_best_index} "
    f"({gpu_properties.name}, "
    f"{_best_free_bytes / 1024**3:.1f} GB free)"
)

if _best_free_bytes / gpu_properties.total_memory < 0.5:

    print(
        "WARNING: even the best available GPU has less than "
        "half its memory free. Training may still hit OOM "
        "during the forward/backward pass -- consider a "
        "smaller BATCH_SIZE."
    )


# ============================================================
# LOAD ENTIRE DATASET INTO MEMORY
# ============================================================
#
# At ~1.5 GB on disk, the full dataset comfortably fits in RAM
# even after decompression -- so read every shard exactly once,
# concatenate into a handful of big arrays, and let __getitem__
# just index into them. No per-sample file I/O during training,
# no LRU shard cache, no re-opening compressed .npz files on
# every access.
# ============================================================

print("\n[1/7] Loading dataset shards into memory...")


shard_files = sorted(
    glob.glob(
        os.path.join(
            DATASET_DIR,
            "fields_*.npz"
        )
    )
)


if not shard_files:

    raise RuntimeError(
        f"No fields_*.npz files found in "
        f"{DATASET_DIR}"
    )


print(
    "Found",
    len(shard_files),
    "shard files."
)


_support_chunks = []
_load_x_chunks = []
_load_y_chunks = []
_passive_chunks = []
_density_chunks = []
_volfrac_chunks = []
_penal_chunks = []
_rmin_chunks = []
_case_id_chunks = []

skipped_shards = []

for shard_id, filename in enumerate(
    shard_files
):

    try:

        with np.load(
            filename,
            allow_pickle=True
        ) as data:

            n_cases = (
                data["density_final"].shape[0]
            )

            _support_chunks.append(
                data["support"].astype(
                    np.float32,
                    copy=False
                )
            )

            _load_x_chunks.append(
                data["load_x"].astype(
                    np.float32,
                    copy=False
                )
            )

            _load_y_chunks.append(
                data["load_y"].astype(
                    np.float32,
                    copy=False
                )
            )

            _passive_chunks.append(
                data["passive"].astype(
                    np.float32,
                    copy=False
                )
            )

            _density_chunks.append(
                data["density_final"].astype(
                    np.float32,
                    copy=False
                )
            )

            _volfrac_chunks.append(
                data["volume_fraction"].astype(
                    np.float32,
                    copy=False
                )
            )

            _penal_chunks.append(
                data["penal"].astype(
                    np.float32,
                    copy=False
                )
            )

            _rmin_chunks.append(
                data["rmin"].astype(
                    np.float32,
                    copy=False
                )
            )

            _case_id_chunks.append(
                data["case_id"]
            )

        print(
            f"  shard {shard_id + 1:04d}: "
            f"{n_cases} cases loaded"
        )

    except (
        OSError,
        ValueError,
        zipfile.BadZipFile,
        KeyError
    ) as e:

        # Most commonly a shard that's still being written by a
        # concurrent generator run -- skip it rather than losing
        # the entire training run to one torn file.

        print(
            f"  shard {shard_id + 1:04d}: "
            f"SKIPPED ({filename}) -- {e}"
        )

        skipped_shards.append(filename)


if not _density_chunks:

    raise RuntimeError(
        "No valid cases found across any shard -- every "
        "fields_*.npz file was unreadable or empty."
    )


if skipped_shards:

    print(
        f"\nSkipped {len(skipped_shards)} unreadable/incomplete "
        f"shard(s) out of {len(shard_files)} found. If the dataset "
        f"generator is still running, this is expected -- those "
        f"shards will be picked up on a later run once complete."
    )


ALL_SUPPORT = np.concatenate(_support_chunks, axis=0)
ALL_LOAD_X = np.concatenate(_load_x_chunks, axis=0)
ALL_LOAD_Y = np.concatenate(_load_y_chunks, axis=0)
ALL_PASSIVE = np.concatenate(_passive_chunks, axis=0)
ALL_DENSITY = np.concatenate(_density_chunks, axis=0)
ALL_VOLFRAC = np.concatenate(_volfrac_chunks, axis=0)
ALL_PENAL = np.concatenate(_penal_chunks, axis=0)
ALL_RMIN = np.concatenate(_rmin_chunks, axis=0)
ALL_CASE_ID = np.concatenate(_case_id_chunks, axis=0)

del (
    _support_chunks, _load_x_chunks, _load_y_chunks,
    _passive_chunks, _density_chunks, _volfrac_chunks,
    _penal_chunks, _rmin_chunks, _case_id_chunks
)


TOTAL_CASES = ALL_DENSITY.shape[0]

topology_shape = ALL_DENSITY.shape[1:]

_ram_bytes = (
    ALL_SUPPORT.nbytes
    + ALL_LOAD_X.nbytes
    + ALL_LOAD_Y.nbytes
    + ALL_PASSIVE.nbytes
    + ALL_DENSITY.nbytes
)

print(
    "\nTotal cases:",
    TOTAL_CASES
)

print(
    "Topology:",
    topology_shape
)

print(
    f"In-memory dataset size: {_ram_bytes / 1024**3:.2f} GB"
)


# ============================================================
# SPLIT
# ============================================================

print("\n[2/7] Creating dataset split...")


rng = np.random.default_rng(
    SEED
)


indices = np.arange(
    TOTAL_CASES
)


rng.shuffle(
    indices
)


n_train = int(
    TOTAL_CASES * TRAIN_RATIO
)


n_val = int(
    TOTAL_CASES * VAL_RATIO
)


train_indices = indices[
    :n_train
]


val_indices = indices[
    n_train:n_train + n_val
]


test_indices = indices[
    n_train + n_val:
]


print(
    f"Train      : {len(train_indices)}"
)

print(
    f"Validation : {len(val_indices)}"
)

print(
    f"Test       : {len(test_indices)}"
)


# ============================================================
# ASSEMBLE + MOVE ENTIRE DATASET TO GPU
# ============================================================
#
# The dataset is small enough (~1.5 GB on disk, an estimated
# 15-20 GB once assembled into a 7-channel float32 tensor) to
# live entirely in GPU memory alongside the model. Doing this
# once at startup eliminates every per-batch host-to-device
# transfer, and removes the need for a Dataset/DataLoader/worker
# pipeline entirely -- a "batch" becomes a single GPU-side index
# operation on tensors that are already resident.
# ============================================================

print("\nMoving dataset to GPU...")

_h, _w = topology_shape

_support_t = torch.from_numpy(ALL_SUPPORT).to(DEVICE)
_load_x_t = torch.from_numpy(ALL_LOAD_X).to(DEVICE)
_load_y_t = torch.from_numpy(ALL_LOAD_Y).to(DEVICE)
_passive_t = torch.from_numpy(ALL_PASSIVE).to(DEVICE)

# Per-case scalars (volume fraction / penal / rmin) are broadcast
# to full (H, W) channels via .expand(), which is a zero-copy view
# -- no huge redundant array is ever materialized on the CPU side.
_volfrac_t = torch.from_numpy(ALL_VOLFRAC).to(DEVICE).view(-1, 1, 1).expand(-1, _h, _w)
_penal_t = torch.from_numpy(ALL_PENAL).to(DEVICE).view(-1, 1, 1).expand(-1, _h, _w)
_rmin_t = torch.from_numpy(ALL_RMIN).to(DEVICE).view(-1, 1, 1).expand(-1, _h, _w)

ALL_X_GPU = torch.stack(
    [
        _support_t,
        _load_x_t,
        _load_y_t,
        _passive_t,
        _volfrac_t,
        _penal_t,
        _rmin_t
    ],
    dim=1
).contiguous()

ALL_Y_GPU = (
    torch.from_numpy(ALL_DENSITY)
    .to(DEVICE)
    .unsqueeze(1)
    .contiguous()
)

del _support_t, _load_x_t, _load_y_t, _passive_t
del _volfrac_t, _penal_t, _rmin_t
del ALL_SUPPORT, ALL_LOAD_X, ALL_LOAD_Y, ALL_PASSIVE
del ALL_DENSITY, ALL_VOLFRAC, ALL_PENAL, ALL_RMIN

_gpu_dataset_gb = (
    ALL_X_GPU.element_size() * ALL_X_GPU.nelement()
    + ALL_Y_GPU.element_size() * ALL_Y_GPU.nelement()
) / 1024**3

print(
    f"Dataset resident on GPU: {_gpu_dataset_gb:.2f} GB "
    f"(X: {tuple(ALL_X_GPU.shape)}, Y: {tuple(ALL_Y_GPU.shape)})"
)

train_indices_gpu = torch.from_numpy(train_indices).to(DEVICE)
val_indices_gpu = torch.from_numpy(val_indices).to(DEVICE)


# ============================================================
# U-NET
# ============================================================

class DoubleConv(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels
    ):

        super().__init__()


        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.GroupNorm(
                8,
                out_channels
            ),

            nn.ReLU(
                inplace=True
            ),


            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.GroupNorm(
                8,
                out_channels
            ),

            nn.ReLU(
                inplace=True
            )
        )


    def forward(
        self,
        x
    ):

        return self.block(x)


class UNet(nn.Module):

    def __init__(self):

        super().__init__()


        self.enc1 = DoubleConv(
            7,
            32
        )


        self.enc2 = DoubleConv(
            32,
            64
        )


        self.enc3 = DoubleConv(
            64,
            128
        )


        self.bottleneck = DoubleConv(
            128,
            256
        )


        self.pool = nn.MaxPool2d(
            2
        )


        self.dec3 = DoubleConv(
            256 + 128,
            128
        )


        self.dec2 = DoubleConv(
            128 + 64,
            64
        )


        self.dec1 = DoubleConv(
            64 + 32,
            32
        )


        self.output = nn.Conv2d(
            32,
            1,
            kernel_size=1
        )


    def forward(
        self,
        x
    ):

        e1 = self.enc1(x)


        e2 = self.enc2(
            self.pool(e1)
        )


        e3 = self.enc3(
            self.pool(e2)
        )


        b = self.bottleneck(
            self.pool(e3)
        )


        d3 = F.interpolate(
            b,
            size=e3.shape[-2:],
            mode="bilinear",
            align_corners=False
        )


        d3 = torch.cat(
            [
                d3,
                e3
            ],
            dim=1
        )


        d3 = self.dec3(
            d3
        )


        d2 = F.interpolate(
            d3,
            size=e2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )


        d2 = torch.cat(
            [
                d2,
                e2
            ],
            dim=1
        )


        d2 = self.dec2(
            d2
        )


        d1 = F.interpolate(
            d2,
            size=e1.shape[-2:],
            mode="bilinear",
            align_corners=False
        )


        d1 = torch.cat(
            [
                d1,
                e1
            ],
            dim=1
        )


        d1 = self.dec1(
            d1
        )


        output = self.output(
            d1
        )


        return torch.sigmoid(
            output
        )


# ============================================================
# UNET++ (NESTED U-NET)
# ============================================================
#
# Zhou et al., "UNet++: A Nested U-Net Architecture for Medical
# Image Segmentation" (2018). Instead of one skip connection per
# level, each level keeps a growing row of nested conv blocks
# X[i][j]: X[i][0] is the plain encoder (same as UNet), and each
# X[i][j] for j>0 takes the upsampled output of X[i+1][j-1] PLUS
# every previous block in its own row [X[i][0], ..., X[i][j-1]].
# This gives the decoder a much richer set of intermediate feature
# maps to draw from, at the cost of more parameters/compute than
# a plain U-Net at the same channel widths.
#
# Same channel schedule as UNet above (32/64/128/256) so the two
# are a fair comparison at matched width.
# ============================================================

class UNetPlusPlus(nn.Module):

    def __init__(
        self,
        in_channels=7,
        base_channels=32,
        deep_supervision=False
    ):

        super().__init__()

        self.deep_supervision = deep_supervision

        c0 = base_channels
        c1 = base_channels * 2
        c2 = base_channels * 4
        c3 = base_channels * 8

        self.pool = nn.MaxPool2d(2)

        # ----------------------------------------------------
        # Backbone column (j = 0) -- same as a plain UNet encoder
        # ----------------------------------------------------

        self.conv0_0 = DoubleConv(in_channels, c0)
        self.conv1_0 = DoubleConv(c0, c1)
        self.conv2_0 = DoubleConv(c1, c2)
        self.conv3_0 = DoubleConv(c2, c3)

        # ----------------------------------------------------
        # Nested skip columns (j = 1, 2, 3)
        # ----------------------------------------------------

        self.conv0_1 = DoubleConv(c0 + c1, c0)
        self.conv1_1 = DoubleConv(c1 + c2, c1)
        self.conv2_1 = DoubleConv(c2 + c3, c2)

        self.conv0_2 = DoubleConv(c0 * 2 + c1, c0)
        self.conv1_2 = DoubleConv(c1 * 2 + c2, c1)

        self.conv0_3 = DoubleConv(c0 * 3 + c1, c0)

        # ----------------------------------------------------
        # Output head(s)
        # ----------------------------------------------------

        if self.deep_supervision:

            self.final_1 = nn.Conv2d(c0, 1, kernel_size=1)
            self.final_2 = nn.Conv2d(c0, 1, kernel_size=1)
            self.final_3 = nn.Conv2d(c0, 1, kernel_size=1)

        else:

            self.final = nn.Conv2d(c0, 1, kernel_size=1)

    @staticmethod
    def _up_to(x, target):

        # Same non-power-of-2-safe trick as UNet above: interpolate
        # directly to the exact spatial size of the node being
        # concatenated with, rather than assuming a clean 2x.

        return F.interpolate(
            x,
            size=target.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

    def forward(self, x):

        # Column j = 0 (encoder)

        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x3_0 = self.conv3_0(self.pool(x2_0))

        # Column j = 1

        x0_1 = self.conv0_1(
            torch.cat([x0_0, self._up_to(x1_0, x0_0)], dim=1)
        )

        x1_1 = self.conv1_1(
            torch.cat([x1_0, self._up_to(x2_0, x1_0)], dim=1)
        )

        x2_1 = self.conv2_1(
            torch.cat([x2_0, self._up_to(x3_0, x2_0)], dim=1)
        )

        # Column j = 2

        x0_2 = self.conv0_2(
            torch.cat(
                [x0_0, x0_1, self._up_to(x1_1, x0_0)],
                dim=1
            )
        )

        x1_2 = self.conv1_2(
            torch.cat(
                [x1_0, x1_1, self._up_to(x2_1, x1_0)],
                dim=1
            )
        )

        # Column j = 3 (final row)

        x0_3 = self.conv0_3(
            torch.cat(
                [x0_0, x0_1, x0_2, self._up_to(x1_2, x0_0)],
                dim=1
            )
        )

        if self.deep_supervision:

            out_1 = torch.sigmoid(self.final_1(x0_1))
            out_2 = torch.sigmoid(self.final_2(x0_2))
            out_3 = torch.sigmoid(self.final_3(x0_3))

            return (out_1 + out_2 + out_3) / 3.0

        return torch.sigmoid(self.final(x0_3))


# ============================================================
# LOSS
# ============================================================

def topology_loss(
    prediction,
    target
):

    mse = F.mse_loss(
        prediction,
        target
    )


    l1 = F.l1_loss(
        prediction,
        target
    )


    # Soft Dice

    smooth = 1e-6


    intersection = (
        prediction * target
    ).sum(
        dim=(1, 2, 3)
    )


    prediction_sum = (
        prediction.sum(
            dim=(1, 2, 3)
        )
    )


    target_sum = (
        target.sum(
            dim=(1, 2, 3)
        )
    )


    dice = (
        2.0 * intersection
        + smooth
    ) / (
        prediction_sum
        + target_sum
        + smooth
    )


    dice_loss = (
        1.0 - dice.mean()
    )


    return (
        0.50 * mse
        +
        0.20 * l1
        +
        0.30 * dice_loss
    )


# ============================================================
# BATCH COUNTS
# ============================================================
#
# No DataLoader needed -- the dataset already lives on the GPU
# (train_indices_gpu / val_indices_gpu, ALL_X_GPU / ALL_Y_GPU).
# A "batch" is just a slice of a per-epoch shuffled index tensor,
# computed directly in the training loop below.
# ============================================================

print("\n[3/7] Computing batch counts...")


n_train_batches = (
    (len(train_indices) + BATCH_SIZE - 1)
    // BATCH_SIZE
)

n_val_batches = (
    (len(val_indices) + BATCH_SIZE - 1)
    // BATCH_SIZE
)


print(
    "Train batches:",
    n_train_batches
)

print(
    "Validation batches:",
    n_val_batches
)


# ============================================================
# MODEL
# ============================================================

print("\n[4/7] Creating model...")

print("Model type:", MODEL_TYPE)

if MODEL_TYPE == "unet":

    model = UNet()

elif MODEL_TYPE == "unet++":

    model = UNetPlusPlus()

else:

    raise ValueError(
        f"Unknown MODEL_TYPE '{MODEL_TYPE}' -- "
        f"expected 'unet' or 'unet++'."
    )

# channels_last is useful for convolution-heavy NVIDIA workloads --
# but only if the MODEL is also in that memory format, not just the
# input tensors (the training loop below already converts x). Doing
# only one side pays the conversion cost every batch with none of
# the tensor-core benefit.
try:

    model = model.to(
        DEVICE,
        memory_format=torch.channels_last
    )

except RuntimeError as e:

    if "out of memory" in str(e).lower():

        free_bytes, total_bytes = (
            torch.cuda.mem_get_info()
        )

        print(
            "\n"
            "CUDA OOM while moving the model to GPU. "
            "This model is only a few MB, so this means "
            "the GPU had almost no free memory BEFORE this "
            "script even created it -- something else is "
            "using it (another job, a zombie process from a "
            "previous run, or an unrestricted CUDA_VISIBLE_"
            "DEVICES on a shared node)."
        )

        print(
            f"Free GPU memory at failure: "
            f"{free_bytes / 1024**3:.2f} GB / "
            f"{total_bytes / 1024**3:.2f} GB total"
        )

        print(
            "Run `nvidia-smi` on this node to see what's "
            "holding it, and check `echo $CUDA_VISIBLE_DEVICES`."
        )

    raise


parameter_count = sum(
    p.numel()
    for p in model.parameters()
)


print(
    "Parameters:",
    f"{parameter_count:,}"
)


# ============================================================
# TORCH COMPILE
# ============================================================

if USE_COMPILE:

    print(
        "Compiling model with torch.compile..."
    )

    _eager_model = model

    model = torch.compile(
        model,
        mode="max-autotune"
    )

    # torch.compile is lazy -- nothing is actually built until the
    # first forward call. Trigger that now with a throwaway batch,
    # so a broken compiler toolchain in this environment (e.g. the
    # conda/Triton "crypt.h" issue) is caught here and falls back
    # to eager mode, instead of crashing epoch 1 of a real run.

    try:

        with torch.no_grad():

            _dummy = torch.zeros(
                1,
                7,
                *topology_shape,
                device=DEVICE,
                dtype=torch.float32
            ).contiguous(
                memory_format=torch.channels_last
            )

            with torch.autocast(
                device_type="cuda",
                dtype=(
                    torch.bfloat16
                    if USE_BF16
                    else torch.float32
                )
            ):

                model(_dummy)

        print(
            "torch.compile warm-up succeeded -- "
            "torch.compile enabled."
        )

    except Exception as e:

        print(
            "\n"
            "torch.compile failed to build a kernel in this "
            "environment -- falling back to eager mode so "
            "training can proceed.\n"
            f"Underlying error: {type(e).__name__}: {e}\n"
        )

        if "crypt.h" in str(e):

            print(
                "This is the known conda/Triton issue: "
                "Python.h in this conda env pulls in crypt.h, "
                "which isn't installed. Fix with:\n"
                "  conda install -n topopt-fenics -c conda-forge "
                "libxcrypt\n"
                "then re-run with USE_COMPILE = True to actually "
                "get the compiled-kernel speedup.\n"
            )

        model = _eager_model

        torch._dynamo.reset()

else:

    print(
        "torch.compile disabled."
    )


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-5
)


scheduler = (
    torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5
    )
)


# ============================================================
# BF16
# ============================================================

if USE_BF16:

    AMP_DTYPE = torch.bfloat16

    print(
        "Mixed precision: BF16"
    )

else:

    AMP_DTYPE = torch.float32

    print(
        "Mixed precision: FP32"
    )


# ============================================================
# OUTPUT
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# TRAIN
# ============================================================

print("\n[5/7] TRAINING")
print("=" * 70)


best_val_loss = float(
    "inf"
)


history = {
    "train_loss": [],
    "val_loss": [],
    "learning_rate": []
}


training_start = time.time()


for epoch in range(
    1,
    EPOCHS + 1
):


    epoch_start = time.time()


    # ========================================================
    # TRAINING
    # ========================================================

    model.train()


    train_loss_total = 0.0


    # Fresh shuffle each epoch, entirely on-GPU (no host round trip).

    epoch_perm = train_indices_gpu[
        torch.randperm(
            train_indices_gpu.shape[0],
            device=DEVICE
        )
    ]


    train_bar = tqdm(
        range(n_train_batches),
        desc=(
            f"Epoch "
            f"{epoch:03d}/{EPOCHS:03d}"
        ),
        dynamic_ncols=True
    )


    for batch_num in train_bar:

        start = batch_num * BATCH_SIZE

        batch_idx = epoch_perm[
            start:start + BATCH_SIZE
        ]


        # Data is already on the GPU -- a batch is just an index
        # gather, not a host-to-device copy. channels_last still
        # needs to be applied to the gathered slice explicitly,
        # since indexing produces a fresh standard-layout tensor.

        x = ALL_X_GPU[batch_idx].contiguous(
            memory_format=torch.channels_last
        )

        y = ALL_Y_GPU[batch_idx]


        optimizer.zero_grad(
            set_to_none=True
        )


        # ----------------------------------------------------
        # BF16 forward
        # ----------------------------------------------------

        with torch.autocast(
            device_type="cuda",
            dtype=AMP_DTYPE
        ):

            prediction = model(
                x
            )


            loss = topology_loss(
                prediction,
                y
            )


        # ----------------------------------------------------
        # Backprop
        # ----------------------------------------------------

        loss.backward()


        optimizer.step()


        train_loss_total += (
            loss.detach().item()
        )


        train_bar.set_postfix(
            loss=(
                f"{loss.detach().item():.5f}"
            )
        )


    train_loss = (
        train_loss_total
        /
        n_train_batches
    )


    # ========================================================
    # VALIDATION
    # ========================================================

    model.eval()


    val_loss_total = 0.0


    with torch.inference_mode():


        for batch_num in range(n_val_batches):

            start = batch_num * BATCH_SIZE

            batch_idx = val_indices_gpu[
                start:start + BATCH_SIZE
            ]


            x = ALL_X_GPU[batch_idx].contiguous(
                memory_format=torch.channels_last
            )

            y = ALL_Y_GPU[batch_idx]


            with torch.autocast(
                device_type="cuda",
                dtype=AMP_DTYPE
            ):

                prediction = model(
                    x
                )


                loss = topology_loss(
                    prediction,
                    y
                )


            val_loss_total += (
                loss.item()
            )


    val_loss = (
        val_loss_total
        /
        n_val_batches
    )


    # ========================================================
    # SCHEDULER
    # ========================================================

    scheduler.step(
        val_loss
    )


    current_lr = (
        optimizer.param_groups[0]["lr"]
    )


    # ========================================================
    # HISTORY
    # ========================================================

    history[
        "train_loss"
    ].append(
        train_loss
    )


    history[
        "val_loss"
    ].append(
        val_loss
    )


    history[
        "learning_rate"
    ].append(
        current_lr
    )


    # ========================================================
    # TIMING
    # ========================================================

    epoch_time = (
        time.time()
        -
        epoch_start
    )


    total_elapsed = (
        time.time()
        -
        training_start
    )


    cases_per_second = (
        len(train_indices)
        /
        epoch_time
    )


    # ========================================================
    # PRINT
    # ========================================================

    print()

    print(
        f"Epoch {epoch:03d}/{EPOCHS:03d}"
    )

    print(
        f"Train loss : "
        f"{train_loss:.6f}"
    )

    print(
        f"Val loss   : "
        f"{val_loss:.6f}"
    )

    print(
        f"LR         : "
        f"{current_lr:.3e}"
    )

    print(
        f"Epoch time : "
        f"{epoch_time:.1f} sec"
    )

    print(
        f"Throughput : "
        f"{cases_per_second:.1f} cases/sec"
    )


    # ========================================================
    # SAVE BEST MODEL ONLY
    # ========================================================

    if val_loss < best_val_loss:

        best_val_loss = val_loss


        checkpoint = {

            "model_state_dict":
                model.state_dict(),

            "epoch":
                epoch,

            "train_loss":
                train_loss,

            "val_loss":
                val_loss,

            "topology_shape":
                topology_shape,

            "total_cases":
                TOTAL_CASES,

            "config": {

                "batch_size":
                    BATCH_SIZE,

                "learning_rate":
                    LEARNING_RATE,

                "epochs":
                    EPOCHS,

                "train_ratio":
                    TRAIN_RATIO,

                "val_ratio":
                    VAL_RATIO,

                "test_ratio":
                    TEST_RATIO
            }
        }


        torch.save(
            checkpoint,
            os.path.join(
                OUTPUT_DIR,
                "best_unet.pt"
            )
        )


        print(
            ">>> NEW BEST MODEL SAVED"
        )


    print(
        f"Elapsed total: "
        f"{total_elapsed / 3600:.2f} hours"
    )


# ============================================================
# SAVE HISTORY
# ============================================================

print("\n[6/7] Saving training history...")


with open(
    os.path.join(
        OUTPUT_DIR,
        "training_history.json"
    ),
    "w"
) as f:

    json.dump(
        history,
        f,
        indent=2
    )


# ============================================================
# FINAL
# ============================================================

total_time = (
    time.time()
    -
    training_start
)


print()
print("=" * 70)
print("TRAINING COMPLETE")
print("=" * 70)

print(
    f"Total time: "
    f"{total_time / 3600:.2f} hours"
)

print(
    f"Best validation loss: "
    f"{best_val_loss:.6f}"
)

print()
print(
    "Best model:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "best_unet.pt"
    )
)

print()
print(
    "History:"
)

print(
    os.path.join(
        OUTPUT_DIR,
        "training_history.json"
    )
)

print("=" * 70)
