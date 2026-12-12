"""Generate 30 seeded SIMP cases in six processes, then predict with H100 U-Net++.

Run from the project root in the ``topopt-fenics`` environment:
  python TOPOTML/PRESENTATION/run_random_30_experiments.py

Each experiment is saved as an NPZ with inputs, reference topology, prediction,
SIMP history/metadata, inference time, and errors. A CSV and averages JSON are
written beside the per-case NPZ files.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
TOPOTML = ROOT / "TOPOTML"
DEFAULT_MODEL = ROOT / "unet_h100" / "best_unet.pt"
DEFAULT_DATA = ROOT / "dataset" / "fields"
DEFAULT_SEED = 20261130
CASE_COUNT = 30
WORKERS = 6
NELX, NELY = 100, 50
MAX_ITER = 500
TOLERANCE = 0.01
E, NU = 0.3846, 0.5769


def signature(volfrac, penal, rmin):
    """Match rounded float32 parameter values saved in dataset shards."""
    return tuple(round(float(np.float32(v)), 6) for v in (volfrac, penal, rmin))


def existing_parameter_signatures(data_dir):
    signatures = set()
    if not data_dir.exists():
        return signatures
    files = sorted(data_dir.glob("fields_*.npz")) or sorted(data_dir.glob("*.npz"))
    for path in files:
        try:
            with np.load(path, allow_pickle=True) as z:
                vol = np.asarray(z["volume_fraction"], dtype=np.float32)
                penal = np.asarray(z["penal"], dtype=np.float32)
                rmin = np.asarray(z["rmin"], dtype=np.float32)
                signatures.update(signature(a, b, c) for a, b, c in zip(vol, penal, rmin))
        except (OSError, KeyError, ValueError) as exc:
            print(f"Note: could not inspect {path.name}: {exc}", flush=True)
    return signatures


def make_cases(seed, existing):
    rng = np.random.default_rng(seed)
    used = set(existing)
    cases = []
    for case_id in range(CASE_COUNT):
        while True:
            volfrac = float(rng.uniform(0.30, 0.60))
            penal = float(rng.uniform(2.5, 3.5))
            rmin = float(rng.uniform(1.5, 3.0))
            load_y = float(rng.uniform(0.0, NELY))
            angle = float(rng.uniform(np.deg2rad(225), np.deg2rad(315)))
            params = {
                "experiment_case_id": case_id,
                "seed": seed,
                "volfrac": volfrac,
                "penal": penal,
                "rmin": rmin,
                "load_y": load_y,
                "angle_degrees": float(np.rad2deg(angle)),
                "fx": float(np.cos(angle)),
                "fy": float(np.sin(angle)),
                "E": E,
                "nu": NU,
                "nelx": NELX,
                "nely": NELY,
                "max_iter": MAX_ITER,
                "tolerance": TOLERANCE,
            }
            sig = signature(volfrac, penal, rmin)
            if sig not in used:
                used.add(sig)
                cases.append(params)
                break
    return cases


def solve_one(params):
    """Run one SIMP optimization. Import FEniCS inside the worker process."""
    # Avoid nested BLAS/OpenMP threads inside each of the six worker processes.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    sys.path.insert(0, str(TOPOTML))
    from dolfin import set_log_level
    set_log_level(40)
    from simp_base import SIMPSolver

    started = time.perf_counter()
    solver = SIMPSolver(
        E=params["E"],
        nu=params["nu"],
        nelx=params["nelx"],
        nely=params["nely"],
        volfrac=params["volfrac"],
        penal=params["penal"],
        rmin=params["rmin"],
        force=(params["fx"], params["fy"]),
        load_region="boundary",
        load_domain=(
            "x[0] == nelx && "
            f"x[1] <= {params['load_y']:.17g}"
        ),
        save_xdmf=False,
    )
    solver._dataset_load_y = np.float64(params["load_y"])
    history = solver.optimize(max_iter=params["max_iter"], tolerance=params["tolerance"])
    runtime = time.perf_counter() - started

    final_change = float(history["change"][-1]) if history["change"] else math.nan
    return {
        **params,
        "support": solver.get_support_grid(),
        "load_x": solver.get_load_x_grid(),
        "load_y": solver.get_load_y_grid(),
        "passive": solver.get_passive_grid(),
        "density_initial": solver.get_initial_density_grid(),
        "density_final": solver.get_density_grid(),
        "iterations": len(history["iteration"]),
        "runtime_seconds": runtime,
        "final_compliance": float(history["objective"][-1]) if history["objective"] else math.nan,
        "final_volume_fraction": float(history["volume"][-1]) if history["volume"] else math.nan,
        "final_change": final_change,
        "converged": bool(final_change <= params["tolerance"]),
        "objective_history": np.asarray(history["objective"], dtype=np.float64),
        "volume_history": np.asarray(history["volume"], dtype=np.float64),
        "change_history": np.asarray(history["change"], dtype=np.float64),
    }


def predict_cases(cases, model_path, batch_size, inference_threads):
    """Load the selected checkpoint once and run inference after all SIMP solves."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import evaluate_unetpp_compliance as evaluator

    evaluator.init_worker(str(model_path), inference_threads, np.empty((1, 5)), False)
    model = evaluator.MODEL
    rows = []
    for start in range(0, len(cases), batch_size):
        group = cases[start:start + batch_size]
        xs = []
        for case in group:
            h, w = case["density_final"].shape
            x = np.stack([
                np.asarray(case["support"], dtype=np.float32),
                np.asarray(case["load_x"], dtype=np.float32),
                np.asarray(case["load_y"], dtype=np.float32),
                np.asarray(case["passive"], dtype=np.float32),
                np.full((h, w), case["volfrac"], dtype=np.float32),
                np.full((h, w), case["penal"], dtype=np.float32),
                np.full((h, w), case["rmin"], dtype=np.float32),
            ])
            xs.append(x)
        tensor = evaluator.torch.from_numpy(np.stack(xs))
        then = time.perf_counter()
        with evaluator.torch.inference_mode():
            predictions = model(tensor).squeeze(1).numpy()
        batch_time_each = (time.perf_counter() - then) / len(group)
        for case, prediction in zip(group, predictions):
            target = np.asarray(case["density_final"], dtype=np.float32)
            prediction = np.asarray(prediction, dtype=np.float32)
            diff = prediction - target
            mse = float(np.mean(diff * diff))
            mae = float(np.mean(np.abs(diff)))
            speedup = case["runtime_seconds"] / batch_time_each if batch_time_each > 0 else math.nan
            rows.append({
                "prediction": prediction,
                "inference_seconds": batch_time_each,
                "mse": mse,
                "mae": mae,
                "speedup": speedup,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=WORKERS,
                        help="SIMP worker processes; default is six")
    parser.add_argument("--batch-size", type=int, default=10,
                        help="Inference batch size after all 30 SIMP solves finish")
    parser.add_argument("--inference-threads", type=int, default=1,
                        help="CPU threads used by the model after SIMP finishes")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA,
                        help="Existing dataset checked to avoid repeated parameter triples")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="Saved model used for final CPU inference")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.workers < 1 or args.batch_size < 1 or args.inference_threads < 1:
        parser.error("workers, batch-size and inference-threads must be positive")
    if not args.model.is_file():
        raise FileNotFoundError(f"Saved model not found: {args.model}")

    output_dir = args.output_dir or TOPOTML / "EXPERIMENTS" / f"random_30_seed_{args.seed}"
    case_dir = output_dir / "cases"
    comparison_dir = output_dir / "comparisons"
    case_dir.mkdir(parents=True, exist_ok=True)
    comparison_dir.mkdir(parents=True, exist_ok=True)

    existing = existing_parameter_signatures(args.data_dir)
    cases = make_cases(args.seed, existing)
    config = {
        "seed": args.seed,
        "case_count": CASE_COUNT,
        "simp_workers": args.workers,
        "inference_device": "cpu",
        "inference_threads": args.inference_threads,
        "inference_batch_size": args.batch_size,
        "model_checkpoint": args.model.name,
        "dataset_parameters_checked": len(existing),
        "parameter_signature_checked": ["volume_fraction", "penal", "rmin"],
        "parameter_ranges": {
            "volume_fraction": [0.30, 0.60], "penal": [2.5, 3.5],
            "rmin": [1.5, 3.0], "load_y": [0.0, float(NELY)],
            "load_angle_degrees": [225.0, 315.0],
        },
    }
    (output_dir / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"Creating 30 seeded SIMP cases (seed={args.seed}) with {args.workers} worker processes.", flush=True)
    solved = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(solve_one, case): case["experiment_case_id"] for case in cases}
        for finished, future in enumerate(as_completed(futures), 1):
            result = future.result()
            solved.append(result)
            print(f"SIMP completed {finished}/30: case {result['experiment_case_id']:02d} "
                  f"({result['runtime_seconds']:.2f} s, {result['iterations']} iterations)", flush=True)
    solved.sort(key=lambda c: c["experiment_case_id"])

    print("All SIMP cases finished; running the saved model on CPU...", flush=True)
    predictions = predict_cases(
        solved, args.model.resolve(), args.batch_size, args.inference_threads
    )
    records = []
    for case, pred in zip(solved, predictions):
        case.update({
            "prediction": pred["prediction"],
            "inference_seconds": pred["inference_seconds"],
            "prediction_mse": pred["mse"],
            "prediction_mae": pred["mae"],
            "speedup": pred["speedup"],
        })
        record = {
            "case_id": case["experiment_case_id"],
            "seed": args.seed,
            "volume_fraction": case["volfrac"],
            "penal": case["penal"],
            "rmin": case["rmin"],
            "load_y": case["load_y"],
            "load_angle_degrees": case["angle_degrees"],
            "simp_iterations": case["iterations"],
            "simp_runtime_seconds": case["runtime_seconds"],
            "inference_seconds": case["inference_seconds"],
            "prediction_mse": case["prediction_mse"],
            "prediction_mae": case["prediction_mae"],
            "speedup_simp_over_inference": case["speedup"],
            "converged": case["converged"],
        }
        records.append(record)
        case_file = case_dir / f"case_{case['experiment_case_id']:02d}.npz"
        np.savez_compressed(case_file, **{
            key: np.asarray(value) if isinstance(value, (list, tuple)) else value
            for key, value in case.items()
        })
        try:
            from PIL import Image, ImageDraw
            actual_img = Image.fromarray(
                (np.clip(case["density_final"], 0, 1) * 255).astype(np.uint8), mode="L"
            ).resize((400, 200), resample=Image.Resampling.NEAREST)
            pred_img = Image.fromarray(
                (np.clip(case["prediction"], 0, 1) * 255).astype(np.uint8), mode="L"
            ).resize((400, 200), resample=Image.Resampling.NEAREST)
            canvas = Image.new("RGB", (820, 235), "white")
            canvas.paste(actual_img.convert("RGB"), (5, 28))
            canvas.paste(pred_img.convert("RGB"), (415, 28))
            draw = ImageDraw.Draw(canvas)
            draw.text((5, 8), f"Case {case['experiment_case_id']:02d} SIMP reference", fill="black")
            draw.text((415, 8), f"U-Net prediction | MSE {case['prediction_mse']:.5f}", fill="black")
            canvas.save(comparison_dir / f"case_{case['experiment_case_id']:02d}.png")
        except ImportError:
            pass

    csv_path = output_dir / "per_case_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    def mean(key):
        values = [float(r[key]) for r in records if math.isfinite(float(r[key]))]
        return statistics.fmean(values) if values else None

    mean_simp = mean("simp_runtime_seconds")
    mean_infer = mean("inference_seconds")
    summary = {
        **config,
        "cases_completed": len(records),
        "converged_cases": sum(bool(r["converged"]) for r in records),
        "mean_simp_runtime_seconds": mean_simp,
        "mean_inference_seconds": mean_infer,
        "mean_prediction_mse": mean("prediction_mse"),
        "mean_prediction_mae": mean("prediction_mae"),
        "mean_case_speedup": mean("speedup_simp_over_inference"),
        "speedup_from_mean_times": mean_simp / mean_infer if mean_simp and mean_infer else None,
        "mean_simp_throughput_cases_per_second": 1.0 / mean_simp if mean_simp else None,
        "mean_model_throughput_cases_per_second": 1.0 / mean_infer if mean_infer else None,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved experiment outputs:", output_dir.resolve(), flush=True)
    print(json.dumps({k: summary[k] for k in (
        "cases_completed", "converged_cases", "mean_simp_runtime_seconds",
        "mean_inference_seconds", "mean_prediction_mse", "mean_prediction_mae",
        "mean_case_speedup", "speedup_from_mean_times",
        "mean_simp_throughput_cases_per_second", "mean_model_throughput_cases_per_second",
    )}, indent=2), flush=True)


if __name__ == "__main__":
    main()
