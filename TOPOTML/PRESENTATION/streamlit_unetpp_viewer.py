import glob
import os
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="U-Net++ Topology Viewer",
    page_icon="🧩",
    layout="wide",
)


# ============================================================
# MODEL
# Exact architecture inferred from the supplied checkpoint:
# 7 input channels -> UNet++ nodes -> 1 density channel
# GroupNorm(8, C), ReLU, MaxPool2d(2), bilinear interpolation.
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNetPP(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder
        self.conv0_0 = DoubleConv(7, 32)
        self.conv1_0 = DoubleConv(32, 64)
        self.conv2_0 = DoubleConv(64, 128)
        self.conv3_0 = DoubleConv(128, 256)

        self.pool = nn.MaxPool2d(2)

        # Nested decoder
        self.conv0_1 = DoubleConv(32 + 64, 32)
        self.conv1_1 = DoubleConv(64 + 128, 64)
        self.conv2_1 = DoubleConv(128 + 256, 128)

        self.conv0_2 = DoubleConv(32 + 32 + 64, 32)
        self.conv1_2 = DoubleConv(64 + 64 + 128, 64)

        self.conv0_3 = DoubleConv(32 + 32 + 32 + 64, 32)

        self.final = nn.Conv2d(32, 1, kernel_size=1)

    @staticmethod
    def up_to(x, ref):
        return F.interpolate(
            x,
            size=ref.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, x):
        # Encoder path
        x00 = self.conv0_0(x)
        x10 = self.conv1_0(self.pool(x00))
        x20 = self.conv2_0(self.pool(x10))
        x30 = self.conv3_0(self.pool(x20))

        # Nested decoder
        x01 = self.conv0_1(
            torch.cat([x00, self.up_to(x10, x00)], dim=1)
        )

        x11 = self.conv1_1(
            torch.cat([x10, self.up_to(x20, x10)], dim=1)
        )

        x21 = self.conv2_1(
            torch.cat([x20, self.up_to(x30, x20)], dim=1)
        )

        x02 = self.conv0_2(
            torch.cat([x00, x01, self.up_to(x11, x00)], dim=1)
        )

        x12 = self.conv1_2(
            torch.cat([x10, x11, self.up_to(x21, x10)], dim=1)
        )

        x03 = self.conv0_3(
            torch.cat([x00, x01, x02, self.up_to(x12, x00)], dim=1)
        )

        return torch.sigmoid(self.final(x03))


# ============================================================
# CHECKPOINT LOADING
# ============================================================

@st.cache_resource(show_spinner=False)
def load_model(checkpoint_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        metadata = checkpoint
    else:
        state_dict = checkpoint
        metadata = {}

    # Handle common compiled-checkpoint prefix just in case.
    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod."):]
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value

    model = UNetPP()
    missing, unexpected = model.load_state_dict(cleaned, strict=False)

    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint does not match the expected U-Net++ architecture.\n\n"
            f"Missing keys: {missing}\n"
            f"Unexpected keys: {unexpected}"
        )

    model.eval().to(device)

    return model, device, metadata


# ============================================================
# DATASET INDEX / LOADING
# ============================================================

INPUT_CHANNELS = [
    "support",
    "load_x",
    "load_y",
    "passive",
    "volume_fraction",
    "penal",
    "rmin",
]


@st.cache_data(show_spinner=False)
def build_case_index(dataset_dir: str):
    files = sorted(glob.glob(os.path.join(dataset_dir, "fields_*.npz")))

    if not files:
        return [], []

    index = []
    for filename in files:
        try:
            with np.load(filename, allow_pickle=True) as data:
                if "density_final" not in data or "case_id" not in data:
                    continue
                n_cases = data["density_final"].shape[0]
                case_ids = np.asarray(data["case_id"])
                for local_idx in range(n_cases):
                    index.append((int(case_ids[local_idx]), filename, local_idx))
        except Exception:
            continue

    index.sort(key=lambda item: item[0])
    return files, index


@st.cache_data(show_spinner=False)
def load_case(filename: str, local_idx: int):
    with np.load(filename, allow_pickle=True) as data:
        case_id = int(data["case_id"][local_idx])

        final = np.asarray(data["density_final"][local_idx], dtype=np.float32)
        support = np.asarray(data["support"][local_idx], dtype=np.float32)
        load_x = np.asarray(data["load_x"][local_idx], dtype=np.float32)
        load_y = np.asarray(data["load_y"][local_idx], dtype=np.float32)
        passive = np.asarray(data["passive"][local_idx], dtype=np.float32)

        volfrac = float(data["volume_fraction"][local_idx])
        penal = float(data["penal"][local_idx])
        rmin = float(data["rmin"][local_idx])
        recorded_runtime = (
            float(data["runtime"][local_idx]) if "runtime" in data else None
        )
        iterations = (
            int(data["iterations"][local_idx]) if "iterations" in data else None
        )

    h, w = final.shape

    volume_channel = np.full((h, w), volfrac, dtype=np.float32)
    penal_channel = np.full((h, w), penal, dtype=np.float32)
    rmin_channel = np.full((h, w), rmin, dtype=np.float32)

    x = np.stack(
        [
            support,
            load_x,
            load_y,
            passive,
            volume_channel,
            penal_channel,
            rmin_channel,
        ],
        axis=0,
    )

    return {
        "case_id": case_id,
        "x": x,
        "actual": final,
        "support": support,
        "load_x": load_x,
        "load_y": load_y,
        "passive": passive,
        "volume_fraction": volfrac,
        "penal": penal,
        "rmin": rmin,
        "runtime": recorded_runtime,
        "iterations": iterations,
    }


# ============================================================
# PREDICTION
# ============================================================

@torch.inference_mode()
def predict(model, device, x_np):
    start = time.perf_counter()
    x = torch.from_numpy(x_np).unsqueeze(0).to(device)
    pred = model(x)[0, 0].detach().cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return pred.astype(np.float32), elapsed


# ============================================================
# VISUALIZATION HELPERS
# ============================================================

def show_field(array, title, cmap="gray_r", vmin=None, vmax=None):
    st.image(
        array,
        caption=title,
        use_container_width=True,
        clamp=True,
    )


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("U-Net++ Viewer")

checkpoint_path = st.sidebar.text_input(
    "Model checkpoint",
    value=str(PROJECT_ROOT / "unet_h100" / "best_unet.pt"),
)

dataset_dir = st.sidebar.text_input(
    "Dataset directory",
    value=str(PROJECT_ROOT / "dataset" / "fields"),
)

st.sidebar.caption(
    "Expected dataset files: fields_*.npz"
)

use_upload = st.sidebar.checkbox(
    "Use a single .npz shard upload",
    value=False,
)

uploaded_shard = None
if use_upload:
    uploaded_shard = st.sidebar.file_uploader(
        "Upload fields_*.npz",
        type=["npz"],
    )


# ============================================================
# LOAD MODEL
# ============================================================

st.title("Topology Optimization — U-Net++ Viewer")
st.write(
    "Run the supplied U-Net++ checkpoint and compare its predicted topology "
    "against the SIMP ground truth from a dataset case."
)

if not os.path.isfile(checkpoint_path):
    st.error(
        f"Checkpoint not found: `{checkpoint_path}`\n\n"
        "Put `best_unet.pt` in the same directory as this app, or enter its full path in the sidebar."
    )
    st.stop()

try:
    model, device, checkpoint_meta = load_model(checkpoint_path)
except Exception as exc:
    st.error(f"Could not load checkpoint: {exc}")
    st.stop()


# ============================================================
# MODEL INFO
# ============================================================

parameter_count = sum(p.numel() for p in model.parameters())

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("Architecture", "U-Net++")
with m2:
    st.metric("Parameters", f"{parameter_count:,}")
with m3:
    st.metric("Device", str(device).upper())
with m4:
    shape = checkpoint_meta.get("topology_shape", (50, 100)) if isinstance(checkpoint_meta, dict) else (50, 100)
    st.metric("Topology size", f"{shape[0]} × {shape[1]}")


# ============================================================
# BUILD CASE LIST
# ============================================================

if use_upload:
    if uploaded_shard is None:
        st.info("Upload a `fields_*.npz` shard from the sidebar.")
        st.stop()

    import tempfile

    cache_key = f"uploaded_{uploaded_shard.name}_{uploaded_shard.size}"
    if "uploaded_temp" not in st.session_state or st.session_state.get("uploaded_key") != cache_key:
        fd, tmp_path = tempfile.mkstemp(suffix=".npz")
        os.close(fd)
        with open(tmp_path, "wb") as f:
            f.write(uploaded_shard.getbuffer())
        st.session_state["uploaded_temp"] = tmp_path
        st.session_state["uploaded_key"] = cache_key

    active_files = [st.session_state["uploaded_temp"]]
    active_index = []

    try:
        with np.load(active_files[0], allow_pickle=True) as data:
            ids = np.asarray(data["case_id"])
            for i, cid in enumerate(ids):
                active_index.append((int(cid), active_files[0], i))
    except Exception as exc:
        st.error(f"Could not read uploaded shard: {exc}")
        st.stop()
else:
    active_files, active_index = build_case_index(dataset_dir)

if not active_index:
    st.warning(
        "No dataset cases were found. Check the dataset directory and make sure it contains `fields_*.npz`."
    )
    st.stop()


# ============================================================
# CASE SELECTION
# ============================================================

case_ids = [item[0] for item in active_index]


def step_case(case_ids, step):
    current_case = st.session_state.get("case_picker", case_ids[0])
    current_index = case_ids.index(current_case) if current_case in case_ids else 0
    next_index = max(0, min(current_index + step, len(case_ids) - 1))
    st.session_state["case_picker"] = case_ids[next_index]


if st.session_state.get("case_picker") not in case_ids:
    st.session_state["case_picker"] = case_ids[0]

case_index = case_ids.index(st.session_state["case_picker"])
previous_col, picker_col, next_col = st.columns([1, 4, 1])
with previous_col:
    if st.button(
        "← Previous",
        disabled=case_index == 0,
        use_container_width=True,
        on_click=step_case,
        args=(case_ids, -1),
    ):
        pass
with picker_col:
    selected_case = st.selectbox(
        "Select case",
        case_ids,
        format_func=lambda cid: f"Case {cid}",
        key="case_picker",
    )
with next_col:
    if st.button(
        "Next →",
        disabled=case_index == len(case_ids) - 1,
        use_container_width=True,
        on_click=step_case,
        args=(case_ids, 1),
    ):
        pass

_, threshold_col = st.columns([1, 5])
with threshold_col:
    threshold = st.slider(
        "Material threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.01,
        help="Used only for the binary predicted topology view.",
    )

selected_entry = next(item for item in active_index if item[0] == selected_case)
_, filename, local_idx = selected_entry

case = load_case(filename, local_idx)
predicted, inference_seconds = predict(model, device, case["x"])
actual = case["actual"]
error = np.abs(predicted - actual)
pred_binary = (predicted >= threshold).astype(np.float32)


# ============================================================
# MAIN COMPARISON
# ============================================================

st.subheader("Actual vs Predicted")

c1, c2 = st.columns(2)
with c1:
    st.image(
        actual,
        caption=f"Actual SIMP topology — Case {case['case_id']}",
        use_container_width=True,
        clamp=True,
    )
with c2:
    st.image(
        predicted,
        caption=f"U-Net++ prediction — Case {case['case_id']}",
        use_container_width=True,
        clamp=True,
    )


# ============================================================
# ERROR / BINARY VIEW
# ============================================================

st.subheader("Prediction diagnostics")

m1, m2, m3, m4 = st.columns(4)
with m1:
    st.metric("MSE", f"{mse(predicted, actual):.6f}")
with m2:
    st.metric("MAE", f"{mae(predicted, actual):.6f}")
with m3:
    st.metric("Pred. mean density", f"{predicted.mean():.4f}")
with m4:
    st.metric("Actual mean density", f"{actual.mean():.4f}")

c1, c2 = st.columns(2)
with c1:
    st.image(
        error,
        caption="Absolute error | prediction − actual",
        use_container_width=True,
        clamp=True,
    )
with c2:
    st.image(
        pred_binary,
        caption=f"Binary prediction (threshold = {threshold:.2f})",
        use_container_width=True,
        clamp=True,
    )


# ============================================================
# CASE PARAMETERS
# ============================================================

st.subheader(f"Case {case['case_id']} parameters")

p1, p2, p3 = st.columns(3)
with p1:
    st.metric("Volume fraction", f"{case['volume_fraction']:.4f}")
with p2:
    st.metric("Penalization p", f"{case['penal']:.4f}")
with p3:
    st.metric("Filter radius rmin", f"{case['rmin']:.4f}")

st.subheader("SIMP solve vs U-Net++ inference")
time1, time2, time3 = st.columns(3)
with time1:
    if case["runtime"] is None:
        st.metric("Recorded SIMP solve time", "Unavailable")
    else:
        st.metric("Recorded SIMP solve time", f"{case['runtime']:.2f} s")
with time2:
    st.metric("U-Net++ inference time", f"{inference_seconds:.4f} s")
with time3:
    if case["runtime"] is None:
        st.metric("Speed-up vs SIMP", "Unavailable")
    elif inference_seconds > 0:
        speedup = case["runtime"] / inference_seconds
        st.metric("Speed-up vs SIMP", f"{speedup:,.0f}×")
    else:
        st.metric("Speed-up vs SIMP", "—")

timing_note = (
    "Inference time includes input transfer and prediction, but not model loading."
)
if case["iterations"] is not None:
    timing_note += f" The SIMP solve took {case['iterations']:,} iterations."
st.caption(timing_note)



# ============================================================
# INPUT CHANNELS
# ============================================================

with st.expander("Show the 7 input channels"):
    cols = st.columns(4)
    for i, name in enumerate(INPUT_CHANNELS):
        with cols[i % 4]:
            st.image(
                case["x"][i],
                caption=f"Channel {i}: {name}",
                use_container_width=True,
                clamp=True,
            )


# ============================================================
# RAW ARRAY INFO
# ============================================================

with st.expander("Case / tensor information"):
    st.write(f"Input tensor shape: `{case['x'].shape}`")
    st.write(f"Target shape: `{case['actual'].shape}`")
    st.write(f"Checkpoint epoch: `{checkpoint_meta.get('epoch', 'N/A')}`")
    st.write(f"Checkpoint validation loss: `{checkpoint_meta.get('val_loss', 'N/A')}`")
    st.write(f"Checkpoint total cases: `{checkpoint_meta.get('total_cases', 'N/A')}`")
    st.write(f"Source shard: `{os.path.basename(filename)}`")

st.caption(
    "Input channel order exactly follows the training pipeline: support, load_x, load_y, passive, volume fraction, penal, rmin."
)
