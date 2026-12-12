"""Evaluate the H100 U-Net++ against NPZ cases, including FE compliance.

Full compliance mode requires the legacy FEniCS/DOLFIN runtime. Windows can
run --prediction-only to produce density-map metrics and the topology diagram.
Run from the repository root:
  python TOPOTML/PRESENTATION/evaluate_unetpp_compliance.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Keep BLAS, OpenMP, PETSc and Torch from multiplying threads inside each
# process. Worker count is selected from the current CPU and memory budget.
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "unet_h100" / "best_unet.pt"
DEFAULT_DATA = ROOT / "dataset" / "fields"
DEFAULT_OUTPUT = ROOT / "TOPOTML" / "PRESENTATION" / "unetpp_evaluation"
DATASET_SEED = 42
NELX, NELY = 100, 50
MIN_DENSITY = 0.001
MAX_AUTO_WORKERS = 6
RESERVED_CPUS = 2
RESERVED_MEMORY_GB = 1.25
MEMORY_PER_WORKER_GB = 0.75

MODEL = None
LOAD_METADATA = None
FE_SOLVER = None
WORKER_THREADS = 1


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
    """Checkpoint-matching 7-channel nested U-Net from the H100 run."""

    def __init__(self):
        super().__init__()
        self.conv0_0 = DoubleConv(7, 32)
        self.conv1_0 = DoubleConv(32, 64)
        self.conv2_0 = DoubleConv(64, 128)
        self.conv3_0 = DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.conv0_1 = DoubleConv(32 + 64, 32)
        self.conv1_1 = DoubleConv(64 + 128, 64)
        self.conv2_1 = DoubleConv(128 + 256, 128)
        self.conv0_2 = DoubleConv(32 + 32 + 64, 32)
        self.conv1_2 = DoubleConv(64 + 64 + 128, 64)
        self.conv0_3 = DoubleConv(32 + 32 + 32 + 64, 32)
        self.final = nn.Conv2d(32, 1, kernel_size=1)

    @staticmethod
    def up_to(x, reference):
        return F.interpolate(
            x, size=reference.shape[-2:], mode="bilinear", align_corners=False
        )

    def forward(self, x):
        x00 = self.conv0_0(x)
        x10 = self.conv1_0(self.pool(x00))
        x20 = self.conv2_0(self.pool(x10))
        x30 = self.conv3_0(self.pool(x20))
        x01 = self.conv0_1(torch.cat([x00, self.up_to(x10, x00)], dim=1))
        x11 = self.conv1_1(torch.cat([x10, self.up_to(x20, x10)], dim=1))
        x21 = self.conv2_1(torch.cat([x20, self.up_to(x30, x20)], dim=1))
        x02 = self.conv0_2(torch.cat([x00, x01, self.up_to(x11, x00)], dim=1))
        x12 = self.conv1_2(torch.cat([x10, x11, self.up_to(x21, x10)], dim=1))
        x03 = self.conv0_3(torch.cat([x00, x01, x02, self.up_to(x12, x00)], dim=1))
        return torch.sigmoid(self.final(x03))


def load_model(model_path: Path, threads: int) -> UNetPP:
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(model_path, map_location="cpu")
    state = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    cleaned = {}
    for key, value in state.items():
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod."):]
        if key.startswith("module."):
            key = key[len("module."):]
        cleaned[key] = value
    model = UNetPP().eval()
    model.load_state_dict(cleaned, strict=True)
    return model


def system_information() -> Dict[str, Optional[float]]:
    logical_cpus = os.cpu_count() or 1
    total_bytes = available_bytes = None
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        memory = MemoryStatus()
        memory.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            total_bytes = int(memory.ullTotalPhys)
            available_bytes = int(memory.ullAvailPhys)
    else:
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_bytes = int(page_size * os.sysconf("SC_PHYS_PAGES"))
            available_bytes = int(page_size * os.sysconf("SC_AVPHYS_PAGES"))
        except (AttributeError, OSError, ValueError):
            pass
    gib = 1024.0 ** 3
    return {
        "logical_cpus": logical_cpus,
        "physical_memory_gb": total_bytes / gib if total_bytes else None,
        "available_memory_gb": available_bytes / gib if available_bytes else None,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "inference_device": "cpu",
    }


def choose_workers(info: Dict[str, Optional[float]], shard_count: int, cap: int) -> int:
    logical = int(info["logical_cpus"] or 1)
    cpu_budget = max(1, logical - RESERVED_CPUS)
    available = info.get("available_memory_gb")
    if available is None:
        memory_budget = cap
    else:
        memory_budget = max(
            1,
            int(max(available - RESERVED_MEMORY_GB, MEMORY_PER_WORKER_GB) // MEMORY_PER_WORKER_GB),
        )
    return max(1, min(cap, cpu_budget, memory_budget, max(1, shard_count)))


def build_seed_metadata(max_case_id: int, seed: int) -> np.ndarray:
    """Recreate the generator's per-case load parameters and verify its seed."""
    rng = np.random.default_rng(seed)
    output = np.empty((max_case_id + 1, 5), dtype=np.float64)
    for case_id in range(max_case_id + 1):
        volume_fraction = rng.uniform(0.30, 0.60)
        penal = rng.uniform(2.5, 3.5)
        rmin = rng.uniform(1.5, 3.0)
        load_y = rng.uniform(0.0, NELY)
        angle = rng.uniform(np.deg2rad(225.0), np.deg2rad(315.0))
        output[case_id] = (volume_fraction, penal, rmin, load_y, angle)
    return output


def find_shards(data_dir: Path) -> List[Path]:
    if data_dir.is_file() and data_dir.suffix.lower() == ".npz":
        return [data_dir]
    if not data_dir.is_dir():
        raise FileNotFoundError("Dataset directory not found: {}".format(data_dir))
    files = sorted(data_dir.glob("fields_*.npz")) or sorted(data_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError("No NPZ shards found in {}".format(data_dir))
    return files


def read_ids_and_validate_seed(files: Sequence[Path], seed: int) -> Tuple[np.ndarray, np.ndarray]:
    max_id = -1
    shard_ids = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            ids = np.asarray(data["case_id"], dtype=np.int64)
        if ids.size:
            max_id = max(max_id, int(ids.max()))
        shard_ids.append(ids)
    if max_id < 0:
        raise ValueError("The selected shards contain no cases.")
    lookup = build_seed_metadata(max_id, seed)
    tolerances = {"volume_fraction": 2e-6, "penal": 2e-6, "rmin": 2e-6}
    checked = 0
    for path, ids in zip(files, shard_ids):
        with np.load(path, allow_pickle=False) as data:
            for column, key in enumerate(("volume_fraction", "penal", "rmin")):
                actual = np.asarray(data[key], dtype=np.float64)
                expected = lookup[ids, column]
                error = float(np.max(np.abs(actual - expected))) if len(ids) else 0.0
                if error > tolerances[key]:
                    raise ValueError(
                        "Seed {} did not reproduce {} in {} (max error {:.3g}); "
                        "refusing to guess physical loads.".format(seed, key, path.name, error)
                    )
            expected_angle = lookup[ids, 4]
            expected_fx = np.cos(expected_angle)
            expected_fy = np.sin(expected_angle)
            saved_fx = np.asarray(data["load_x"][:, :, -1], dtype=np.float64)
            saved_fy = np.asarray(data["load_y"][:, :, -1], dtype=np.float64)
            vector_error = max(
                float(np.max(np.abs(saved_fx[:, 0] - expected_fx))),
                float(np.max(np.abs(saved_fy[:, 0] - expected_fy))),
            ) if len(ids) else 0.0
            if vector_error > 2e-6:
                raise ValueError(
                    "Seed {} did not reproduce load direction in {} (max error {:.3g}); "
                    "refusing to guess physical loads.".format(seed, path.name, vector_error)
                )
            saved_span = np.count_nonzero(
                (np.abs(saved_fx) > 1e-10) | (np.abs(saved_fy) > 1e-10),
                axis=1,
            )
            expected_span = np.clip(np.ceil(lookup[ids, 3]).astype(np.int64) + 1, 1, NELY)
            if np.any(saved_span != expected_span):
                raise ValueError(
                    "Seed {} did not reproduce load boundary span in {}; "
                    "refusing to guess physical loads.".format(seed, path.name)
                )
            checked += len(ids)
    print(
        "Verified seed {} against {:,} saved cases, including load direction and boundary span.".format(
            seed, checked
        ),
        flush=True,
    )
    return lookup, np.asarray(shard_ids, dtype=object)


class ComplianceEvaluator:
    """Serial legacy-FEniCS compliance solver, reused within each worker."""

    def __init__(self):
        try:
            import dolfin as df
        except ImportError as exc:
            raise RuntimeError(
                "Full compliance mode requires legacy FEniCS/DOLFIN. Use the Linux/WSL "
                "environment in environment-fenics.yml, or --prediction-only on Windows."
            ) from exc
        self.df = df
        if df.MPI.size(df.MPI.comm_world) != 1:
            raise RuntimeError("Run one MPI rank per worker; process-level parallelism is managed by this script.")
        df.set_log_level(40)
        self.mesh = df.RectangleMesh(
            df.Point(0, 0), df.Point(NELX, NELY), NELX, NELY, "right/left"
        )
        self.U = df.VectorFunctionSpace(self.mesh, "P", 1)
        self.D = df.FunctionSpace(self.mesh, "DG", 0)
        self.density = df.Function(self.D, name="density")
        self.displacement = df.TrialFunction(self.U)
        self.test = df.TestFunction(self.U)
        self.solution = df.Function(self.U)
        self.penal = df.Constant(3.0)
        self.mu = df.Constant(0.3846)
        self.lam = df.Constant(0.5769)
        self.force = df.Constant((0.0, -1.0))

        def sigma(u):
            strain = df.sym(df.grad(u))
            return 2.0 * self.mu * strain + self.lam * df.tr(strain) * df.Identity(2)

        self.K = df.inner(
            self.density ** self.penal * sigma(self.displacement), df.grad(self.test)
        ) * df.dx
        self.load_markers = df.MeshFunction(
            "size_t", self.mesh, self.mesh.topology().dim() - 1
        )
        self.load_markers.set_all(0)
        self.ds = df.Measure("ds", domain=self.mesh, subdomain_data=self.load_markers)
        self.F = df.dot(self.test, self.force) * self.ds(1)
        support = df.CompiledSubDomain(
            "near(x[0], 0.0, tol) && on_boundary",
            tol=1e-14, nelx=NELX, nely=NELY,
        )
        self.bcs = [df.DirichletBC(self.U, df.Constant((0.0, 0.0)), support)]
        problem = df.LinearVariationalProblem(self.K, self.F, self.solution, self.bcs)
        self.solver = df.LinearVariationalSolver(problem)
        self.density_dof_for_cell = np.empty(self.mesh.num_cells(), dtype=np.int64)
        self.grid_y_for_cell = np.empty(self.mesh.num_cells(), dtype=np.int64)
        self.grid_x_for_cell = np.empty(self.mesh.num_cells(), dtype=np.int64)
        dofmap = self.D.dofmap()
        for cell in df.cells(self.mesh):
            index = int(cell.index())
            midpoint = cell.midpoint()
            self.density_dof_for_cell[index] = int(dofmap.cell_dofs(index)[0])
            self.grid_x_for_cell[index] = max(0, min(NELX - 1, int(math.floor(midpoint.x()))))
            self.grid_y_for_cell[index] = max(0, min(NELY - 1, int(math.floor(midpoint.y()))))

    def configure_case(
        self, penal: float, load_y: float, angle: float, mu: float, lam: float
    ) -> None:
        df = self.df
        self.penal.assign(float(penal))
        self.mu.assign(float(mu))
        self.lam.assign(float(lam))
        fx, fy = math.cos(float(angle)), math.sin(float(angle))
        self.force.assign(df.Constant((fx, fy)))
        self.load_markers.set_all(0)
        load_domain = df.CompiledSubDomain(
            "x[0] == nelx && x[1] <= load_y",
            tol=1e-14, nelx=NELX, nely=NELY, load_y=float(load_y),
        )
        load_domain.mark(self.load_markers, 1)
        self.load_vector = df.assemble(self.F)
        for bc in self.bcs:
            bc.apply(self.load_vector)

    def solve(self, density_grid: np.ndarray) -> float:
        if density_grid.shape != (NELY, NELX):
            raise ValueError("Expected density shape (50, 100), got {}".format(density_grid.shape))
        clipped = np.clip(np.asarray(density_grid, dtype=np.float64), MIN_DENSITY, 1.0)
        values = np.empty(self.density.vector().size(), dtype=np.float64)
        values[self.density_dof_for_cell] = clipped[
            self.grid_y_for_cell, self.grid_x_for_cell
        ]
        self.density.vector().set_local(values)
        self.density.vector().apply("insert")
        self.solver.solve()
        # Compliance C = F^T u; this matches the SIMP solver's stiffness form.
        return float(self.solution.vector().inner(self.load_vector))


def init_worker(model_path: str, threads: int, lookup: np.ndarray, compliance: bool) -> None:
    global MODEL, LOAD_METADATA, FE_SOLVER, WORKER_THREADS
    WORKER_THREADS = threads
    LOAD_METADATA = lookup
    MODEL = load_model(Path(model_path), threads)
    FE_SOLVER = ComplianceEvaluator() if compliance else None


def make_batch(data: Dict[str, np.ndarray], start: int, end: int) -> np.ndarray:
    actual = np.asarray(data["density_final"][start:end], dtype=np.float32)
    n, h, w = actual.shape
    x = np.empty((n, 7, h, w), dtype=np.float32)
    for channel, key in enumerate(("support", "load_x", "load_y", "passive")):
        x[:, channel] = np.asarray(data[key][start:end], dtype=np.float32)
    for channel, key in ((4, "volume_fraction"), (5, "penal"), (6, "rmin")):
        x[:, channel] = np.asarray(data[key][start:end], dtype=np.float32)[:, None, None]
    return x


def pixel_metrics(actual: np.ndarray, predicted: np.ndarray, target_volume: float, threshold: float):
    error = predicted - actual
    mse = float(np.mean(error ** 2))
    mae = float(np.mean(np.abs(error)))
    ref_binary = actual >= threshold
    pred_binary = predicted >= threshold
    intersection = int(np.logical_and(ref_binary, pred_binary).sum())
    union = int(np.logical_or(ref_binary, pred_binary).sum())
    ref_count = int(ref_binary.sum())
    pred_count = int(pred_binary.sum())
    dice_denom = ref_count + pred_count
    true_negative = int(np.logical_and(~ref_binary, ~pred_binary).sum())
    false_positive = int(np.logical_and(~ref_binary, pred_binary).sum())
    false_negative = int(np.logical_and(ref_binary, ~pred_binary).sum())
    actual_volume = float(np.mean(actual))
    predicted_volume = float(np.mean(predicted))
    return {
        "mse": mse,
        "mae": mae,
        "rmse": math.sqrt(mse),
        "psnr_db": 10.0 * math.log10(1.0 / mse) if mse > 0 else math.inf,
        "volume_fraction_reference": actual_volume,
        "volume_fraction_predicted": predicted_volume,
        "target_volume_fraction": float(target_volume),
        "volume_fraction_error_vs_reference": predicted_volume - actual_volume,
        "volume_fraction_abs_error_vs_reference": abs(predicted_volume - actual_volume),
        "volume_fraction_error_vs_target": predicted_volume - target_volume,
        "volume_fraction_abs_error_vs_target": abs(predicted_volume - target_volume),
        "binary_iou": intersection / union if union else 1.0,
        "binary_dice": (2.0 * intersection / dice_denom) if dice_denom else 1.0,
        "binary_accuracy": (intersection + true_negative) / actual.size,
        "binary_precision": intersection / pred_count if pred_count else 1.0,
        "binary_recall": intersection / ref_count if ref_count else 1.0,
        "binary_false_positive_pixels": false_positive,
        "binary_false_negative_pixels": false_negative,
        "topology_threshold": float(threshold),
    }


def evaluate_shard(job):
    shard, batch_size, limit, threshold, compliance_mode = job
    required = (
        "case_id", "density_final", "support", "load_x", "load_y", "passive",
        "volume_fraction", "E", "nu", "penal", "rmin", "runtime", "iterations", "final_compliance",
    )
    rows = []
    with np.load(shard, allow_pickle=False) as archive:
        missing = set(required) - set(archive.files)
        if missing:
            raise ValueError("{} is missing {}".format(Path(shard).name, sorted(missing)))
        data = {key: np.asarray(archive[key]) for key in required}
    count = len(data["case_id"]) if limit is None else min(len(data["case_id"]), limit)
    for start in range(0, count, batch_size):
        end = min(start + batch_size, count)
        inputs = make_batch(data, start, end)
        actual_batch = np.asarray(data["density_final"][start:end], dtype=np.float32)
        tensor = torch.from_numpy(inputs)
        then = time.perf_counter()
        with torch.inference_mode():
            predictions = MODEL(tensor).squeeze(1).numpy().astype(np.float32, copy=False)
        inference_each = (time.perf_counter() - then) / len(predictions)
        for offset, predicted in enumerate(predictions):
            i = start + offset
            actual = actual_batch[offset]
            case_id = int(data["case_id"][i])
            row = {
                "case_id": case_id,
                "shard": Path(shard).name,
                **pixel_metrics(actual, predicted, float(data["volume_fraction"][i]), threshold),
                "simp_runtime_seconds": float(data["runtime"][i]),
                "simp_iterations": int(data["iterations"][i]),
                "inference_seconds": inference_each,
                "speedup_simp_over_inference": (
                    float(data["runtime"][i]) / inference_each if inference_each > 0 else math.nan
                ),
                "archive_final_objective": float(data["final_compliance"][i]),
            }
            if compliance_mode:
                load_y = float(LOAD_METADATA[case_id, 3])
                angle = float(LOAD_METADATA[case_id, 4])
                try:
                    FE_SOLVER.configure_case(
                        float(data["penal"][i]), load_y, angle,
                        float(data["E"][i]), float(data["nu"][i]),
                    )
                    fe_start = time.perf_counter()
                    reference_compliance = FE_SOLVER.solve(actual)
                    predicted_compliance = FE_SOLVER.solve(predicted)
                    fe_seconds = time.perf_counter() - fe_start
                    signed_error = predicted_compliance - reference_compliance
                    row.update({
                        "reference_compliance": reference_compliance,
                        "predicted_compliance": predicted_compliance,
                        "compliance_absolute_error": abs(signed_error),
                        "compliance_signed_error": signed_error,
                        "compliance_relative_error_percent": (
                            100.0 * abs(signed_error) / abs(reference_compliance)
                            if reference_compliance else math.nan
                        ),
                        "compliance_relative_error_status": (
                            "ok" if reference_compliance else "zero_reference_compliance"
                        ),
                        "archive_objective_gap_percent": (
                            100.0 * (reference_compliance - row["archive_final_objective"])
                            / abs(reference_compliance)
                            if reference_compliance else math.nan
                        ),
                        "compliance_seconds": fe_seconds,
                        "load_position_y": load_y,
                        "load_angle_degrees": float(np.rad2deg(angle)),
                    })
                    row["fem_error"] = ""
                except Exception as exc:
                    row.update({
                        "reference_compliance": math.nan,
                        "predicted_compliance": math.nan,
                        "compliance_absolute_error": math.nan,
                        "compliance_signed_error": math.nan,
                        "compliance_relative_error_percent": math.nan,
                        "compliance_relative_error_status": "solver_error",
                        "archive_objective_gap_percent": math.nan,
                        "compliance_seconds": math.nan,
                        "load_position_y": load_y,
                        "load_angle_degrees": float(np.rad2deg(angle)),
                        "fem_error": "{}: {}".format(type(exc).__name__, exc),
                    })
            else:
                row.update({
                    "reference_compliance": None,
                    "predicted_compliance": None,
                    "compliance_absolute_error": None,
                    "compliance_signed_error": None,
                    "compliance_relative_error_percent": None,
                    "compliance_relative_error_status": "not_evaluated",
                    "archive_objective_gap_percent": None,
                    "compliance_seconds": None,
                    "load_position_y": None,
                    "load_angle_degrees": None,
                    "fem_error": "prediction-only mode",
                })
            rows.append(row)
    return rows


def numeric(values: Sequence[object]) -> List[float]:
    result = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            result.append(number)
    return result


def describe(values: Sequence[object]) -> Dict[str, Optional[float]]:
    nums = numeric(values)
    if not nums:
        return {key: None for key in ("count", "mean", "median", "p90", "p95", "p99", "min", "max")}
    arr = np.asarray(nums, dtype=np.float64)
    return {
        "count": len(nums),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def save_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        raise RuntimeError("No cases completed.")
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_summary_plot(rows: List[dict], output: Path, compliance_mode: bool) -> None:
    import matplotlib.pyplot as plt

    groups = [
        ("mse", "Density MSE", "#7F56D9"),
        ("mae", "Density MAE", "#039855"),
    ]
    if compliance_mode:
        groups.append(("compliance_relative_error_percent", "Compliance error (%)", "#D92D20"))
    groups.append(("speedup_simp_over_inference", "SIMP / inference speedup", "#F79009"))
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    for ax, (key, label, color) in zip(axes.flat, groups):
        vals = numeric([row.get(key) for row in rows])
        if not vals:
            ax.text(0.5, 0.5, "Not computed in prediction-only mode", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(label)
            ax.set_axis_off()
            continue
        if "speedup" in key:
            vals = [v for v in vals if v > 0]
            bins = np.geomspace(min(vals), max(vals), 45) if max(vals) > min(vals) else 8
            ax.hist(vals, bins=bins, color=color, alpha=0.9)
            ax.set_xscale("log")
        else:
            ax.hist(vals, bins=45, color=color, alpha=0.9)
        ax.axvline(float(np.mean(vals)), color="#101828", linestyle="--", label="Mean {:.4g}".format(np.mean(vals)))
        ax.axvline(float(np.median(vals)), color="#175CD3", linestyle=":", label="Median {:.4g}".format(np.median(vals)))
        ax.set_title(label)
        ax.set_ylabel("Cases")
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    for ax in list(axes.flat)[len(groups):]:
        ax.set_axis_off()
    fig.suptitle("H100 U-Net++: case metrics for {:,} designs".format(len(rows)), fontsize=15, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)


def predict_and_draw_case(
    row: dict,
    files: Sequence[Path],
    model_path: Path,
    load_metadata: np.ndarray,
    threads: int,
    threshold: float,
    output: Path,
) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    shard_name = row["shard"]
    shard_path = next(path for path in files if path.name == shard_name)
    case_id = int(row["case_id"])
    load_position_y = float(load_metadata[case_id, 3])
    load_angle = float(load_metadata[case_id, 4])
    with np.load(shard_path, allow_pickle=False) as archive:
        ids = np.asarray(archive["case_id"], dtype=np.int64)
        positions = np.flatnonzero(ids == case_id)
        if len(positions) != 1:
            raise ValueError("Could not uniquely locate diagram case {}".format(case_id))
        i = int(positions[0])
        actual = np.asarray(archive["density_final"][i], dtype=np.float32)
        vf, penal, rmin = [float(archive[key][i]) for key in ("volume_fraction", "penal", "rmin")]
        support = np.asarray(archive["support"][i], dtype=np.float32)
        load_x = np.asarray(archive["load_x"][i], dtype=np.float32)
        load_y_grid = np.asarray(archive["load_y"][i], dtype=np.float32)
        passive = np.asarray(archive["passive"][i], dtype=np.float32)
    h, w = actual.shape
    inputs = np.stack([
        support,
        load_x,
        load_y_grid,
        passive,
        np.full((h, w), vf, dtype=np.float32),
        np.full((h, w), penal, dtype=np.float32),
        np.full((h, w), rmin, dtype=np.float32),
    ])[None]
    model = load_model(model_path, threads)
    with torch.inference_mode():
        predicted = model(torch.from_numpy(inputs)).squeeze(0).squeeze(0).numpy()
    predicted = predicted.astype(np.float32, copy=False)

    actual_mask = actual >= threshold
    predicted_mask = predicted >= threshold
    code = np.zeros(actual.shape, dtype=np.uint8)
    code[actual_mask & ~predicted_mask] = 1
    code[~actual_mask & predicted_mask] = 2
    code[actual_mask & predicted_mask] = 3
    abs_error = np.abs(predicted - actual)

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.5), constrained_layout=True)
    extent = (0, NELX, 0, NELY)
    for ax, field, title in (
        (axes[0], actual, "SIMP actual density"),
        (axes[1], predicted, "H100 U-Net++ density"),
    ):
        im = ax.imshow(field, origin="lower", extent=extent, cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.axvline(0.5, color="#06AED4", linewidth=2, label="Fixed support")
        ax.annotate(
            "",
            xy=(NELX + 5.0 * math.cos(load_angle), load_position_y + 5.0 * math.sin(load_angle)),
            xytext=(NELX, load_position_y),
            arrowprops={"arrowstyle": "-|>", "color": "#D92D20", "linewidth": 2.0},
            annotation_clip=False,
        )
        ax.text(NELX - 11, load_position_y + 2.5 * math.sin(load_angle), "load", color="#D92D20", fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("x (elements)")
        ax.set_ylabel("y (elements)")
        ax.set_aspect("equal")
    cbar = fig.colorbar(im, ax=axes[:2], shrink=0.82, pad=0.02)
    cbar.set_label("Material density")

    cmap = ListedColormap(["#F2F4F7", "#D92D20", "#175CD3", "#101828"])
    axes[2].imshow(code, origin="lower", extent=extent, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    axes[2].axvline(0.5, color="#06AED4", linewidth=2)
    axes[2].annotate(
        "",
        xy=(NELX + 5.0 * math.cos(load_angle), load_position_y + 5.0 * math.sin(load_angle)),
        xytext=(NELX, load_position_y),
        arrowprops={"arrowstyle": "-|>", "color": "#D92D20", "linewidth": 2.0},
        annotation_clip=False,
    )
    axes[2].set_title("Solid topology at threshold {:.2f}".format(threshold))
    axes[2].set_xlabel("x (elements)")
    axes[2].set_ylabel("y (elements)")
    axes[2].set_aspect("equal")
    axes[2].legend(handles=[
        Patch(color="#F2F4F7", label="Void in both"),
        Patch(color="#101828", label="Solid in both"),
        Patch(color="#D92D20", label="Actual only"),
        Patch(color="#175CD3", label="Predicted only"),
    ], loc="lower left", fontsize=7, framealpha=0.9)

    error_plot = axes[3].imshow(abs_error, origin="lower", extent=extent, cmap="magma", vmin=0, vmax=max(0.05, float(np.percentile(abs_error, 99))), interpolation="nearest")
    axes[3].axvline(0.5, color="#06AED4", linewidth=2)
    axes[3].set_title("Absolute density error")
    axes[3].set_xlabel("x (elements)")
    axes[3].set_ylabel("y (elements)")
    axes[3].set_aspect("equal")
    ebar = fig.colorbar(error_plot, ax=axes[3], shrink=0.82, pad=0.02)
    ebar.set_label("|predicted - actual|")
    fig.suptitle(
        "Case {} | MSE {:.5f} | MAE {:.5f} | binary IoU {:.3f}".format(
            case_id, row["mse"], row["mae"], row["binary_iou"]
        ),
        fontsize=14,
        fontweight="bold",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", metadata={"Title": "Actual and predicted topology comparison"})
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", default="auto", help="auto or an explicit process count")
    parser.add_argument("--max-workers", type=int, default=MAX_AUTO_WORKERS)
    parser.add_argument("--threads-per-worker", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--dataset-seed", type=int, default=DATASET_SEED)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--prediction-only", action="store_true", help="Skip FEniCS compliance; supports Windows CPU inference")
    args = parser.parse_args()
    if not args.model.is_file():
        raise FileNotFoundError("U-Net++ checkpoint not found: {}".format(args.model))
    if args.max_workers < 1 or args.threads_per_worker < 1 or args.batch_size < 1:
        parser.error("max-workers, threads-per-worker and batch-size must be positive")
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("max-cases must be positive")
    if not 0 < args.threshold < 1:
        parser.error("threshold must be between 0 and 1")
    if not args.prediction_only:
        try:
            import dolfin  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Full compliance mode needs legacy FEniCS/DOLFIN. On Windows, run in WSL/Linux "
                "with environment-fenics.yml; use --prediction-only for a Windows diagram."
            ) from exc

    files = find_shards(args.data_dir)
    info = system_information()
    auto_workers = choose_workers(info, len(files), args.max_workers)
    workers = auto_workers if args.workers.lower() == "auto" else int(args.workers)
    workers = max(1, min(workers, max(1, len(files))))
    if args.threads_per_worker * workers > int(info["logical_cpus"] or 1):
        print("Warning: worker_count x threads_per_worker exceeds logical CPUs.", flush=True)
    # Verify the archived case parameters in either mode. This also rebuilds
    # the load position and direction needed by the optional FE compliance run.
    lookup, _ = read_ids_and_validate_seed(files, args.dataset_seed)
    # The lookup is compact: (volume fraction, penal, filter radius, load y, angle).

    jobs = []
    remaining = args.max_cases
    for path in files:
        if remaining is not None and remaining <= 0:
            break
        limit = None
        if remaining is not None:
            with np.load(path, allow_pickle=False) as archive:
                limit = min(len(archive["case_id"]), remaining)
            remaining -= limit
        jobs.append((str(path), args.batch_size, limit, args.threshold, not args.prediction_only))
    workers = min(workers, len(jobs))
    info.update({
        "selected_workers": workers,
        "threads_per_worker": args.threads_per_worker,
        "max_auto_workers": args.max_workers,
        "reserved_cpus": RESERVED_CPUS,
        "reserved_memory_gb": RESERVED_MEMORY_GB,
    })
    print("System: {} logical CPUs, {:.2f} GiB available RAM; using {} processes x {} Torch thread(s).".format(
        info["logical_cpus"], info.get("available_memory_gb") or 0.0, workers, args.threads_per_worker
    ), flush=True)
    print("Model: H100 U-Net++ | Cases requested: {}".format(args.max_cases or "all"), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = []
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=init_worker,
        initargs=(str(args.model.resolve()), args.threads_per_worker, lookup, not args.prediction_only),
    ) as pool:
        futures = [pool.submit(evaluate_shard, job) for job in jobs]
        for finished, future in enumerate(as_completed(futures), 1):
            shard_rows = future.result()
            rows.extend(shard_rows)
            if finished == 1 or finished % 5 == 0 or finished == len(futures):
                print("Finished {}/{} shards; {:,} cases.".format(finished, len(futures), len(rows)), flush=True)
    wall_seconds = time.perf_counter() - start
    rows.sort(key=lambda row: (row["shard"], row["case_id"]))
    per_case = args.output_dir / "per_case_metrics.csv"
    save_csv(per_case, rows)
    make_summary_plot(rows, args.output_dir / "metrics_summary.png", not args.prediction_only)

    metric_keys = (
        "mse", "mae", "rmse", "psnr_db", "binary_iou", "binary_dice",
        "binary_accuracy", "binary_precision", "binary_recall",
        "volume_fraction_error_vs_reference", "volume_fraction_abs_error_vs_reference",
        "volume_fraction_error_vs_target", "volume_fraction_abs_error_vs_target",
        "reference_compliance", "predicted_compliance",
        "compliance_absolute_error", "compliance_signed_error",
        "compliance_relative_error_percent",
        "archive_objective_gap_percent", "inference_seconds", "compliance_seconds",
        "speedup_simp_over_inference",
    )
    cases_with_relative_compliance_error = sum(
        math.isfinite(float(row["compliance_relative_error_percent"]))
        for row in rows
        if row.get("compliance_relative_error_percent") is not None
    )
    cases_with_compliance = sum(
        row.get("reference_compliance") is not None
        and row.get("predicted_compliance") is not None
        and math.isfinite(float(row["reference_compliance"]))
        and math.isfinite(float(row["predicted_compliance"]))
        for row in rows
    )
    cases_with_zero_reference_compliance = sum(
        row.get("compliance_relative_error_status") == "zero_reference_compliance"
        for row in rows
    )
    summary = {
        "model_architecture": "U-Net++",
        "model_checkpoint": args.model.name,
        "case_count": len(rows),
        "shards_processed": len(jobs),
        "physical_compliance_requested": not args.prediction_only,
        "physical_compliance_evaluated": cases_with_compliance > 0,
        "compliance_definition": "C = F^T u; solve K(rho)u = F with the dataset FEniCS mesh, support, load and SIMP exponent",
        "reference_compliance_source": "re-solved from saved actual density in compliance mode",
        "archive_final_objective_note": "The stored objective is on the same full-compliance scale as F^T u, but was logged before the final density update; retained as a diagnostic only.",
        "density_threshold_for_binary_metrics": args.threshold,
        "dataset_seed_verified": True,
        "dataset_seed": args.dataset_seed,
        "wall_time_seconds": wall_seconds,
        "aggregate_cases_per_second": len(rows) / wall_seconds if wall_seconds else None,
        "system": info,
        "metrics": {key: describe([row.get(key) for row in rows]) for key in metric_keys},
        "cases_with_compliance": cases_with_compliance,
        "cases_with_relative_compliance_error": cases_with_relative_compliance_error,
        "cases_with_zero_reference_compliance": cases_with_zero_reference_compliance,
        "cases_with_fem_errors": sum(bool(row.get("fem_error")) and row.get("fem_error") != "prediction-only mode" for row in rows),
        "files": {
            "per_case_metrics": per_case.name,
            "metrics_plot": "metrics_summary.png",
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    compliance_vals = numeric([row.get("compliance_relative_error_percent") for row in rows])
    metric_name = "compliance_relative_error_percent" if compliance_vals else "mse"
    target_median = float(np.median(numeric([row.get(metric_name) for row in rows])))
    diagram_case = min(
        rows,
        key=lambda row: abs(float(row[metric_name]) - target_median)
        if row.get(metric_name) is not None and math.isfinite(float(row[metric_name])) else math.inf,
    )
    diagram = predict_and_draw_case(
        diagram_case, files, args.model, lookup, args.threads_per_worker, args.threshold,
        args.output_dir / "topology_case_comparison.png",
    )
    summary["representative_diagram_case_id"] = int(diagram_case["case_id"])
    summary["files"]["topology_diagram"] = diagram.name
    finite_compliance_rows = [
        row for row in rows
        if row.get("compliance_relative_error_percent") is not None
        and math.isfinite(float(row["compliance_relative_error_percent"]))
    ]
    if finite_compliance_rows:
        worst_compliance_case = max(
            finite_compliance_rows,
            key=lambda row: abs(float(row["compliance_relative_error_percent"])),
        )
        outlier_diagram = predict_and_draw_case(
            worst_compliance_case, files, args.model, lookup, args.threads_per_worker,
            args.threshold, args.output_dir / "topology_case_worst_compliance.png",
        )
        summary["worst_relative_compliance_case_id"] = int(worst_compliance_case["case_id"])
        summary["files"]["worst_compliance_topology_diagram"] = outlier_diagram.name
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "cases": len(rows),
        "mse_mean": summary["metrics"]["mse"]["mean"],
        "mae_mean": summary["metrics"]["mae"]["mean"],
        "compliance_error_mean_percent": summary["metrics"]["compliance_relative_error_percent"]["mean"],
        "speedup_mean_casewise": summary["metrics"]["speedup_simp_over_inference"]["mean"],
        "topology_diagram_case_id": summary["representative_diagram_case_id"],
        "output_dir": args.output_dir.name,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
