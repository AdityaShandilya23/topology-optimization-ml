"""Write a cited LaTeX and PDF report from an evaluator summary.json."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "TOPOTML" / "PRESENTATION" / "unetpp_evaluation"


def latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in text)


def metric_text(metrics: dict, key: str, stat: str, suffix: str = "") -> str:
    item = metrics.get(key, {})
    value = item.get(stat) if isinstance(item, dict) else None
    if value is None or not math.isfinite(float(value)):
        return "Not computed"
    return "{:.5g}{}".format(float(value), suffix)


def open_case_metrics(results_dir: Path):
    plain = results_dir / "per_case_metrics.csv"
    if plain.is_file():
        return plain.open(newline="", encoding="utf-8")
    compressed = results_dir / "per_case_metrics.csv.gz"
    if compressed.is_file():
        return gzip.open(compressed, "rt", newline="", encoding="utf-8")
    raise FileNotFoundError("No per-case CSV or gzip file found in {}".format(results_dir))


def make_metrics_summary_plot(summary: dict, results_dir: Path) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    keys = [
        ("mse", "Density MSE", "#7F56D9"),
        ("mae", "Density MAE", "#039855"),
        ("compliance_relative_error_percent", "Absolute compliance error (%)", "#D92D20"),
        ("speedup_simp_over_inference", "SIMP / inference speedup", "#F79009"),
    ]
    values = {key: [] for key, _, _ in keys}
    with open_case_metrics(results_dir) as stream:
        for row in csv.DictReader(stream):
            for key, _, _ in keys:
                try:
                    value = float(row[key])
                except (KeyError, TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    values[key].append(value)

    figure, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    for axis, (key, title, color) in zip(axes.flat, keys):
        numbers = np.asarray(values[key], dtype=np.float64)
        if not numbers.size:
            axis.text(0.5, 0.5, "Not computed", ha="center", va="center", transform=axis.transAxes)
            axis.set_title(title)
            axis.set_axis_off()
            continue
        hist_kwargs = {}
        if key == "compliance_relative_error_percent":
            p99 = float(np.percentile(numbers, 99))
            above = int(np.count_nonzero(numbers > p99))
            hist_kwargs["range"] = (0, p99)
        axis.hist(numbers, bins=50, color=color, alpha=0.86, **hist_kwargs)
        axis.axvline(float(np.mean(numbers)), color="#101828", linestyle="--", linewidth=1.5, label="Mean {:.4g}".format(float(np.mean(numbers))))
        axis.axvline(float(np.median(numbers)), color="#175CD3", linestyle=":", linewidth=1.8, label="Median {:.4g}".format(float(np.median(numbers))))
        axis.set_title(title)
        axis.set_ylabel("Cases")
        axis.grid(True, axis="y", alpha=0.2)
        axis.legend(frameon=False, fontsize=8)
        if key == "speedup_simp_over_inference":
            axis.set_xscale("log")
        elif key == "compliance_relative_error_percent":
            axis.set_title(title + " (P99 display)")
            axis.set_xlabel(
                "{:,} cases shown; {} above P99; statistics use all".format(int(numbers.size), above),
                fontsize=8,
            )
    figure.suptitle(
        "H100 U-Net++: case metrics for {:,} designs".format(int(summary.get("case_count", 0))),
        fontsize=15, fontweight="bold",
    )
    figure.savefig(
        results_dir / "metrics_summary.png", dpi=180, bbox_inches="tight",
        metadata={"Title": "U-Net++ all-case metric distributions"},
    )
    plt.close(figure)


def make_compliance_plot(summary: dict, results_dir: Path) -> str:
    if not summary.get("physical_compliance_evaluated", False):
        return (
            "Physical compliance was not evaluated in this run. "
            "Run the evaluator in Linux or WSL to create the predicted-versus-reference plot."
        )

    import matplotlib.pyplot as plt
    import numpy as np

    actual, predicted, signed_error, signed_percent = [], [], [], []
    with open_case_metrics(results_dir) as stream:
        for row in csv.DictReader(stream):
            try:
                reference = float(row["reference_compliance"])
                prediction = float(row["predicted_compliance"])
                signed = float(row["compliance_signed_error"])
            except (KeyError, TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in (reference, prediction, signed)):
                continue
            signed_error.append(signed)
            if reference > 0:
                signed_percent.append(100.0 * signed / reference)
            if reference > 0 and prediction > 0:
                actual.append(reference)
                predicted.append(prediction)

    if not actual:
        return "No positive, finite compliance pairs were available to plot."

    metrics = summary.setdefault("metrics", {})
    values = np.asarray(signed_error, dtype=np.float64)
    if "compliance_signed_error" not in metrics:
        metrics["compliance_signed_error"] = {
            "count": int(values.size),
            "mean": float(np.mean(values)) if values.size else None,
            "median": float(np.median(values)) if values.size else None,
            "p90": float(np.percentile(values, 90)) if values.size else None,
            "p95": float(np.percentile(values, 95)) if values.size else None,
            "p99": float(np.percentile(values, 99)) if values.size else None,
            "min": float(np.min(values)) if values.size else None,
            "max": float(np.max(values)) if values.size else None,
        }

    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    actual_values = np.asarray(actual, dtype=np.float64)
    predicted_values = np.asarray(predicted, dtype=np.float64)
    lower = min(float(actual_values.min()), float(predicted_values.min()))
    upper = max(float(actual_values.max()), float(predicted_values.max()))
    axes[0].scatter(actual_values, predicted_values, s=3, alpha=0.14, color="#175CD3", rasterized=True)
    axes[0].plot(
        [lower, upper], [lower, upper], linestyle="--", linewidth=1.5, color="#D92D20",
        label="Ideal: prediction = reference",
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlim(lower, upper)
    axes[0].set_ylim(lower, upper)
    axes[0].set_xlabel("Recomputed SIMP reference compliance")
    axes[0].set_ylabel("U-Net++ predicted-density compliance")
    axes[0].set_title("Reference vs predicted compliance (log scale)")
    axes[0].grid(True, which="both", alpha=0.2)
    axes[0].legend(fontsize=8)

    percentages = np.asarray(signed_percent, dtype=np.float64)
    if percentages.size:
        low, high = np.percentile(percentages, [1, 99])
        if not low < high:
            low, high = float(percentages.min()) - 0.5, float(percentages.max()) + 0.5
        axes[1].hist(percentages, bins=70, range=(low, high), color="#7F56D9", alpha=0.85)
        axes[1].axvline(0, color="#101828", linestyle="--", linewidth=1.2, label="Zero signed error")
        axes[1].axvline(float(np.mean(percentages)), color="#D92D20", linewidth=1.4, label="Mean")
        axes[1].set_xlabel("Signed error, (predicted - reference) / reference (%)")
        axes[1].set_ylabel("Cases")
        axes[1].set_title("Signed relative compliance error")
        axes[1].grid(True, axis="y", alpha=0.2)
        axes[1].legend(fontsize=8)
        axes[1].text(
            0.02, 0.97,
            "n = {:,}\nmean = {:+.3f}%\nmedian = {:+.3f}%".format(
                int(percentages.size), float(np.mean(percentages)), float(np.median(percentages))
            ),
            ha="left", va="top", transform=axes[1].transAxes, fontsize=9,
        )
        axes[1].text(
            0.98, 0.02, "Histogram range: P1-P99", ha="right", va="bottom",
            transform=axes[1].transAxes, fontsize=8, color="#475467",
        )
    else:
        axes[1].text(0.5, 0.5, "No nonzero-reference compliance cases", ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_axis_off()

    output = results_dir / "compliance_comparison.png"
    figure.savefig(output, dpi=220, bbox_inches="tight", metadata={"Title": "Reference and predicted compliance comparison"})
    plt.close(figure)
    summary.setdefault("files", {})["compliance_plot"] = output.name
    return (
        "The scatter includes {:,} positive finite reference/predicted pairs. "
        "The relative-error histogram displays P1-P99; full statistics remain in the CSV and summary."
    ).format(len(actual))


def find_worst_compliance_case(summary: dict, results_dir: Path) -> Optional[dict]:
    if not summary.get("physical_compliance_evaluated", False):
        return None
    worst = None
    with open_case_metrics(results_dir) as stream:
        for row in csv.DictReader(stream):
            try:
                value = float(row["compliance_relative_error_percent"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(value) and (worst is None or abs(value) > abs(worst["relative_error_percent"])):
                try:
                    worst = {
                        "case_id": int(row["case_id"]),
                        "relative_error_percent": value,
                        "reference_compliance": float(row["reference_compliance"]),
                        "predicted_compliance": float(row["predicted_compliance"]),
                        "mse": float(row["mse"]),
                        "binary_iou": float(row["binary_iou"]),
                    }
                except (KeyError, TypeError, ValueError):
                    continue
    if worst is not None:
        summary["worst_relative_compliance_case_id"] = worst["case_id"]
        summary.setdefault("worst_relative_compliance_case", {}).update(worst)
        image = results_dir / "topology_case_worst_compliance.png"
        if image.is_file():
            summary.setdefault("files", {})["worst_compliance_topology_diagram"] = image.name
    return worst


def make_tex(summary: dict, results_dir: Path) -> str:
    m = summary.get("metrics", {})
    compliance = summary.get("physical_compliance_evaluated", False)
    system = summary.get("system", {})
    available = system.get("available_memory_gb")
    machine = "{} logical CPUs".format(system.get("logical_cpus", "unknown"))
    if available is not None:
        machine += ", {:.1f} GiB RAM available at launch".format(float(available))
    machine += ", {} worker processes x {} Torch thread(s)".format(
        system.get("selected_workers", "unknown"), system.get("threads_per_worker", "unknown")
    )
    def metrics_row(label: str, key: str, suffix: str = ""):
        return (
            label,
            metric_text(m, key, "mean", suffix=suffix),
            metric_text(m, key, "median", suffix=suffix),
            metric_text(m, key, "p90", suffix=suffix),
            metric_text(m, key, "p99", suffix=suffix),
        )

    if compliance:
        compliance_row = metrics_row("Absolute relative compliance error", "compliance_relative_error_percent", r"\%")
    else:
        compliance_row = (
            "Absolute relative compliance error", "Not evaluated", "Not evaluated", "Not evaluated", "Not evaluated"
        )
    rows = [
        metrics_row("Density MSE", "mse"),
        metrics_row("Density MAE", "mae"),
        metrics_row("Density RMSE", "rmse"),
        metrics_row("Density PSNR", "psnr_db", " dB"),
        metrics_row("Binary IoU (threshold 0.5)", "binary_iou"),
        metrics_row("Binary Dice (threshold 0.5)", "binary_dice"),
        metrics_row("Absolute volume-fraction error vs reference", "volume_fraction_abs_error_vs_reference"),
        metrics_row("Absolute volume-fraction error vs target", "volume_fraction_abs_error_vs_target"),
        metrics_row("Case-wise SIMP / inference speedup", "speedup_simp_over_inference", r"$\times$"),
        metrics_row("Batch-amortized inference time", "inference_seconds", " s/case"),
        metrics_row("Reference compliance", "reference_compliance"),
        metrics_row("Predicted compliance", "predicted_compliance"),
        metrics_row("Signed compliance error (predicted - reference)", "compliance_signed_error"),
        metrics_row("Absolute compliance error", "compliance_absolute_error"),
        compliance_row,
        metrics_row("Archive objective gap", "archive_objective_gap_percent", r"\%"),
    ]
    body_rows = "\n".join(
        "{} & {} & {} & {} & {} \\\\".format(latex_escape(a), mean, median, p90, p99)
        for a, mean, median, p90, p99 in rows
    )
    comp_note = (
        "Compliance was recomputed for both the saved reference density and the predicted density "
        "by solving the linear-elastic problem."
        if compliance else
        "This run did not compute physical compliance. Run the evaluator in the supplied Linux/WSL "
        "legacy-FEniCS environment to produce reference and predicted finite-element compliance and its error."
    )
    if compliance:
        comp_note += (
            " Signed compliance error is predicted minus reference; a positive value means the predicted "
            "density has higher compliance, and therefore lower stiffness, under the same load."
        )
    zero_compliance_cases = int(summary.get("cases_with_zero_reference_compliance", 0))
    if compliance and zero_compliance_cases:
        comp_note += (
            " Relative compliance summaries use the {:,} cases with nonzero reference compliance; "
            "{} cases have zero reference compliance, so their relative percentage is undefined."
        ).format(
            int(summary.get("cases_with_relative_compliance_error", 0)),
            zero_compliance_cases,
        )
    dataset_note = (
        "The available archive contains {:,} cases from {} NPZ shards. The complete archive is evaluated "
        "descriptively and may overlap the training, validation, or test split; these values are not an "
        "independent held-out test score."
    ).format(int(summary.get("case_count", 0)), int(summary.get("shards_processed", 0)))
    speed_note = (
        "Speedup divides each case's stored SIMP runtime by measured CPU inference time amortized over its "
        "batch. The timings were recorded under different conditions, so this ratio is indicative and is "
        "not a controlled same-hardware performance benchmark."
    )
    elapsed = summary.get("wall_time_seconds")
    throughput = summary.get("aggregate_cases_per_second")
    run_note = (
        "Evaluation wall time: {} s; throughput: {} cases/s; finite-element solver errors: {}; "
        "cases with compliance: {}."
    ).format(
        "{:.1f}".format(float(elapsed)) if elapsed is not None else "not recorded",
        "{:.2f}".format(float(throughput)) if throughput is not None else "not recorded",
        int(summary.get("cases_with_fem_errors", 0)),
        int(summary.get("cases_with_compliance", 0)),
    )
    run_mode = "finite-element compliance" if compliance else "density prediction only"
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    worst = summary.get("worst_relative_compliance_case")
    worst_image = results_dir / "topology_case_worst_compliance.png"
    worst_case_section = ""
    if compliance and worst and worst_image.is_file():
        worst_case_section = (
            "\\clearpage\n"
            "\\section{{Largest relative compliance-error case}}\n"
            "Case {case_id} has an absolute relative compliance error of {error:,.1f}\\%. "
            "Its recomputed reference compliance is {reference:,.2f}, versus {predicted:,.2f} "
            "for the predicted density. Its density MSE is {mse:.5f} and binary IoU is {iou:.3f}. "
            "The comparison shows missing or weakened material near the loaded right edge, consistent "
            "with the much higher compliance of the predicted design. This illustrates why pixelwise "
            "topology scores alone do not establish mechanical equivalence.\n\n"
            "\\includegraphics[width=0.82\\linewidth]{{topology_case_worst_compliance.png}}\n"
        ).format(
            case_id=int(worst["case_id"]),
            error=abs(float(worst["relative_error_percent"])),
            reference=float(worst["reference_compliance"]),
            predicted=float(worst["predicted_compliance"]),
            mse=float(worst["mse"]),
            iou=float(worst["binary_iou"]),
        )
    return r"""\documentclass[11pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\setlength{\emergencystretch}{3em}
\title{SIMP Topology Prediction with H100 U-Net++}
\author{Reproducible evaluation report}
\date{DATE}
\begin{document}
\maketitle
\section{Summary}
This report evaluates the saved seven-channel H100 U-Net++ checkpoint on the available two-dimensional SIMP topology cases. SIMP and material-distribution topology optimization follow established formulations [1,2]. The reference solver and its FEniCS/PETSc implementation follow the published topology-optimization and finite-element literature [3--6]. U-Net++ builds on encoder-decoder convolutional models [7,8]. Inference uses PyTorch [9]; numerical summaries and figures use NumPy and Matplotlib [10,11].

\textbf{Model:} \texttt{CHECKPOINT}. \textbf{Cases:} CASES. \textbf{Mode:} MODE. \textbf{System:} MACHINE.

\section{Metrics}
Each density error is calculated over the full 100 by 50 continuous density map. Binary topology scores classify an element as solid when its density is at least 0.5. Compliance error compares finite-element compliance $C=F^T u$ for the predicted and saved densities under the same load, material metadata, support, and stiffness model. COMPLIANCE_NOTE

\begin{center}
\resizebox{\linewidth}{!}{%
\begin{tabular}{>{\raggedright\arraybackslash}p{0.33\linewidth}rrrr}
\toprule
Metric & Mean & Median & P90 & P99 \\
\midrule
METRIC_ROWS
\bottomrule
\end{tabular}
}
\end{center}

RUN_NOTE

\section{Distributions}
\includegraphics[width=0.98\linewidth]{metrics_summary.png}

\section{Physical compliance comparison}
COMPLIANCE_PLOT

\section{Reference and predicted topology}
The figure shows the actual SIMP density, U-Net++ density prediction, thresholded solid/void agreement (red indicates actual-only solid; blue predicted-only solid), and absolute density error. It is the case nearest the median case error among the evaluated cases.

\includegraphics[width=0.82\linewidth]{topology_case_comparison.png}

WORST_CASE_SECTION

\section{Interpretation and limits}
DATASET_NOTE SPEED_NOTE The H100 training history is separate from the evaluation metrics in this report.

\section{Reproducibility}
Run \url{evaluate_unetpp_compliance.py} with \url{--prediction-only} on Windows for density and topology results. Full physical compliance requires legacy FEniCS/DOLFIN on Linux or WSL and a verified dataset seed. Per-case metrics are in \url{per_case_metrics.csv}; the repository also includes a compressed copy, \url{per_case_metrics.csv.gz}. Aggregate values and machine information are in \url{summary.json}. The complete citations are provided in \url{references.bib}.

\clearpage
{\small
\begin{thebibliography}{11}
\bibitem{bendsøe1989} M. P. Bendsøe, ``Optimal Shape Design as a Material Distribution Problem,'' \emph{Structural Optimization}, vol. 1, pp. 193--202, 1989.
\bibitem{sigmund2001} O. Sigmund, ``A 99 Line Topology Optimization Code Written in MATLAB,'' \emph{Structural and Multidisciplinary Optimization}, vol. 21, pp. 120--127, 2001.
\bibitem{gupta2020} A. Gupta, R. Chowdhury, A. Chakrabarti, and T. Rabczuk, ``A 55-Line Code for Large-Scale Parallel Topology Optimization in 2D and 3D,'' arXiv:2012.08208, 2020.
\bibitem{alnaes2015} M. S. Alnæs et al., ``The FEniCS Project Version 1.5,'' \emph{Archive of Numerical Software}, vol. 3, no. 100, pp. 9--23, 2015.
\bibitem{logg2012} A. Logg, K.-A. Mardal, and G. N. Wells, eds., \emph{Automated Solution of Differential Equations by the Finite Element Method}, Springer, 2012.
\bibitem{balay2024} S. Balay et al., \emph{PETSc/TAO Users Manual}, Argonne National Laboratory, 2024.
\bibitem{ronneberger2015} O. Ronneberger, P. Fischer, and T. Brox, ``U-Net: Convolutional Networks for Biomedical Image Segmentation,'' 2015.
\bibitem{zhou2018} Z. Zhou et al., ``UNet++: A Nested U-Net Architecture for Medical Image Segmentation,'' 2018.
\bibitem{paszke2019} A. Paszke et al., ``PyTorch: An Imperative Style, High-Performance Deep Learning Library,'' 2019.
\bibitem{harris2020} C. R. Harris et al., ``Array Programming with NumPy,'' \emph{Nature}, vol. 585, pp. 357--362, 2020.
\bibitem{hunter2007} J. D. Hunter, ``Matplotlib: A 2D Graphics Environment,'' 2007.
\end{thebibliography}
}
\end{document}
""".replace("DATE", timestamp).replace(
        "CHECKPOINT", latex_escape(summary.get("model_checkpoint", "best_unet.pt"))
    ).replace("CASES", "{:,}".format(int(summary.get("case_count", 0)))).replace(
        "MODE", latex_escape(run_mode)
    ).replace("MACHINE", latex_escape(machine)).replace(
        "COMPLIANCE_NOTE", latex_escape(comp_note)
    ).replace("METRIC_ROWS", body_rows).replace(
        "RUN_NOTE", latex_escape(run_note)
    ).replace("DATASET_NOTE", latex_escape(dataset_note)).replace(
        "SPEED_NOTE", latex_escape(speed_note)
    ).replace("WORST_CASE_SECTION", worst_case_section)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="Write the LaTeX source and plots without invoking a local TeX compiler.",
    )
    args = parser.parse_args()
    results_dir = args.results_dir.resolve()
    summary_path = results_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("Run the evaluator first; summary missing: {}".format(summary_path))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    make_metrics_summary_plot(summary, results_dir)
    plot_note = make_compliance_plot(summary, results_dir)
    find_worst_compliance_case(summary, results_dir)
    if summary.get("physical_compliance_evaluated", False) and (results_dir / "compliance_comparison.png").is_file():
        compliance_plot = (
            "\\includegraphics[width=\\linewidth]{compliance_comparison.png}\n\n"
            + latex_escape(plot_note)
        )
    else:
        compliance_plot = latex_escape(plot_note)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    tex_path = results_dir / "evaluation_report.tex"
    tex_path.write_text(
        make_tex(summary, results_dir).replace("COMPLIANCE_PLOT", compliance_plot),
        encoding="utf-8",
    )
    if args.no_pdf:
        print("Wrote {} and the report figures.".format(tex_path))
        return
    tectonic = shutil.which("tectonic")
    if not tectonic:
        raise RuntimeError("LaTeX source was written, but Tectonic was not found on PATH to build the PDF.")
    result = subprocess.run(
        [tectonic, "--keep-logs", "--outdir", str(results_dir), str(tex_path)],
        cwd=str(results_dir), check=False,
    )
    if result.returncode:
        raise RuntimeError("Tectonic could not compile {} (exit {}).".format(tex_path.name, result.returncode))
    pdf_path = results_dir / "evaluation_report.pdf"
    if not pdf_path.is_file():
        raise RuntimeError("LaTeX compiler did not produce {}".format(pdf_path))
    print("Wrote {} and {}".format(tex_path, pdf_path))


if __name__ == "__main__":
    main()
