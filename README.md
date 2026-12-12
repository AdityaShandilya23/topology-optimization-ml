# SIMP Topology Optimization with an H100-Trained U-Net++

This repository packages a two-dimensional structural topology-optimization workflow, a saved U-Net++ surrogate, and tools for comparing learned density maps with SIMP reference designs. It includes the finite-element data generator, H100 training source and history, CPU-capable inference, a Streamlit case viewer, and an evaluation workflow that can optionally recompute physical compliance with legacy FEniCS/DOLFIN.

![Predicted and reference topology for a representative dataset case](TOPOTML/PRESENTATION/unetpp_evaluation/topology_case_comparison.png)

![Reference and predicted topology for the largest compliance-error case](TOPOTML/PRESENTATION/unetpp_evaluation/topology_case_worst_compliance.png)

![All-case U-Net++ metric distributions](TOPOTML/PRESENTATION/unetpp_evaluation/metrics_summary.png)

![Recomputed reference and predicted compliance](TOPOTML/PRESENTATION/unetpp_evaluation/compliance_comparison.png)

## Project at a glance

- **Problem:** minimum-compliance material layout on a 100 × 50 rectangular design grid, with randomized volume fraction, SIMP penalization, filter radius, right-edge load position, and load direction.
- **Reference solver:** density-based SIMP with finite-element linear elasticity, sensitivity filtering, and optimality-criteria updates, implemented with legacy FEniCS/DOLFIN and PETSc.
- **Surrogate:** a seven-input-channel U-Net++ with nested skip connections, GroupNorm, and a one-channel continuous density output.
- **Selected checkpoint:** [`unet_h100/best_unet.pt`](unet_h100/best_unet.pt), the saved model from the H100 training run. The older plain U-Net checkpoint is not used in the release evaluation.
- **Data:** the local archive contains 453 NPZ shards and 90,600 cases out of the generator's configured 200,000. Raw data is excluded from this repository; the evaluation outputs are generated from the local archive.
- **Compute:** training was configured for an H100 with BF16 mixed precision and `torch.compile`. The all-case prediction script uses CPU process workers and one Torch thread per worker; its automatic limit is six workers.

## Training and HPC

The H100 training source is [`TOPOTML/CLUSTER_CODE/train_unet_v1.py`](TOPOTML/CLUSTER_CODE/train_unet_v1.py). It specifies a 50-epoch U-Net++ run, batch size 256, seed 42, an 80/10/10 train/validation/test split, BF16 mixed precision, and `torch.compile`. The archived history records its lowest validation loss as **0.039739 at epoch 49**. That is the H100 training validation loss; it is not a pixel error or a compliance result from the all-case evaluator.

The PBS submission script has been removed from this release. To repeat training, use the cluster's own scheduler configuration and the paths appropriate to that cluster. A saved inference checkpoint is included, so evaluation and the viewer do not require an H100 or any GPU.

## Inference and evaluation

The evaluator reconstructs the U-Net++ architecture and strictly loads the selected checkpoint. It checks the dataset's stored volume fraction, penalization, and filter radius against the generator's seed-42 sequence before evaluating cases. It computes per-case density MSE, MAE, RMSE, PSNR, thresholded IoU/Dice/accuracy/precision/recall, volume-fraction errors, inference time, and the ratio of recorded SIMP runtime to batch-amortized inference time.

When run in a Linux environment with legacy FEniCS/DOLFIN, it can also solve linear elasticity again for both the saved density and the predicted density, then report reference and predicted compliance, signed/absolute/relative compliance error, and the difference between recomputed compliance and the archived objective. Compliance is defined as `C = Fᵀu` for `K(ρ)u = F`, with stored material parameters and the load reconstructed from the verified dataset seed. Seed verification checks the saved parameter values, right-edge load direction, and active edge span. The archived objective is kept as a diagnostic because the generator records it before its final density update.

The original generator's facet predicate can mark no load facets for load positions below one element, even though its saved pixel load map shows a force. Those cases converge to the minimum-density field and have zero compliance; relative compliance error is undefined and excluded from relative-error summaries. The report counts them explicitly instead of treating them as solver failures.

Native Windows Anaconda targets `win-64`, where conda-forge does not publish the legacy FEniCS/PETSc stack used by this solver. That is why the screenshot's `petsc4py=3.21` package lookup failed: changing the version alone will not fix a native Windows solve. The same YAML has been resolved successfully inside WSL2 Linux x86-64. It selected Python 3.8.20, FEniCS 2019.1.0, PETSc 3.21.5, `petsc4py` 3.21.4, and `mpi4py` 4.0.0. The FEniCS install guide lists Conda support for Linux and macOS, and the conda-forge package publishes legacy FEniCS builds for Linux; see the [FEniCS installation guide](https://fenics.readthedocs.io/en/latest/installation.html) and [conda-forge FEniCS package](https://anaconda.org/conda-forge/fenics).

If you stay in native Windows Python, use `--prediction-only`. This produces density/topology comparisons and prediction metrics, while compliance fields remain explicitly uncomputed. No compliance error is claimed for a prediction-only run.

### Run on Windows (CPU prediction, up to six processes)

Install Python dependencies in a CPU-capable environment and run from the repository root:

```powershell
python -m pip install -r requirements-inference.txt
python TOPOTML/PRESENTATION/evaluate_unetpp_compliance.py `
  --model unet_h100/best_unet.pt `
  --data-dir dataset/fields `
  --output-dir TOPOTML/PRESENTATION/unetpp_evaluation `
  --prediction-only --workers auto --max-workers 6 --threads-per-worker 1
```

The script detects logical CPUs and available memory, reserves two CPUs and 1.25 GiB, estimates 0.75 GiB per process, and selects up to six workers at one Torch thread each. Override this with `--workers N` if desired. `--max-cases N` is useful for a quick smoke run.

### Run with physical compliance (Linux / WSL)

Use the root-level environment file for installation. The old nested Conda export under TOPOTML contains Linux-specific build hashes and a machine-specific environment prefix, so it is excluded from the release.

Open the existing WSL Linux distribution, change to the repository directory under `/mnt/c/...`, and create the environment there. The Windows Anaconda environment cannot supply the Linux DOLFIN binary. The versions below are the exact versions resolved by the checked YAML in WSL.

```bash
micromamba create -f environment-fenics.yml -y
micromamba run -n topopt-fenics python -m pip install torch==2.4.1+cpu --index-url https://download.pytorch.org/whl/cpu
micromamba run -n topopt-fenics python TOPOTML/PRESENTATION/evaluate_unetpp_compliance.py \
  --model unet_h100/best_unet.pt \
  --data-dir dataset/fields \
  --output-dir TOPOTML/PRESENTATION/unetpp_evaluation \
  --workers auto --max-workers 6 --threads-per-worker 1
```

This mode first checks that seed 42 reproduces the saved case parameters, load-vector direction, and active right-edge span. It exits rather than guessing load conditions if the check fails. Each process creates an independent serial DOLFIN solver; do not launch an MPI rank pool around this script. Automatic worker selection checks current CPU and free RAM. A six-worker, 1,200-case WSL benchmark completed with about 3 GiB total RAM in use and no FEniCS errors.

### Evaluation outputs

The output folder contains:

- [`compliance_comparison.png`](TOPOTML/PRESENTATION/unetpp_evaluation/compliance_comparison.png) — recomputed reference-versus-predicted physical compliance and signed relative error.
- `per_case_metrics.csv` — case-level density, topology, timing, speedup, and (in compliance mode) finite-element metrics. The release includes a compressed copy at [`per_case_metrics.csv.gz`](TOPOTML/PRESENTATION/unetpp_evaluation/per_case_metrics.csv.gz).
- [`summary.json`](TOPOTML/PRESENTATION/unetpp_evaluation/summary.json) — means, medians, upper percentiles, machine information, case count, and compliance coverage.
- [`metrics_summary.png`](TOPOTML/PRESENTATION/unetpp_evaluation/metrics_summary.png) — histograms of the main per-case metrics.
- [`topology_case_comparison.png`](TOPOTML/PRESENTATION/unetpp_evaluation/topology_case_comparison.png) — reference and predicted density maps, thresholded topology overlap, and absolute density error for a representative case.
- [`topology_case_worst_compliance.png`](TOPOTML/PRESENTATION/unetpp_evaluation/topology_case_worst_compliance.png) — reference and predicted topology for the largest relative physical-compliance error case.
- [`evaluation_report.pdf`](TOPOTML/PRESENTATION/unetpp_evaluation/evaluation_report.pdf) and [`evaluation_report.tex`](TOPOTML/PRESENTATION/unetpp_evaluation/evaluation_report.tex) — the report and its editable LaTeX source.

### Measured full-archive results

The complete run evaluated **90,600 cases across 453 shards** in **2,747.9 seconds (45.8 minutes)** after seed validation, using six CPU worker processes with one Torch thread each. Seed 42 reproduced the saved optimization parameters, load directions, and active load-edge spans. There were no finite-element solver errors. Relative compliance percentages are defined for 88,828 cases; the remaining 1,772 cases have zero reference compliance and are counted separately.

| Metric | Mean | Median | P90 | P99 |
| --- | ---: | ---: | ---: | ---: |
| Density MSE | 0.005037 | 0.002268 | 0.010888 | 0.045446 |
| Density MAE | 0.023365 | 0.019384 | 0.037431 | 0.086926 |
| Binary IoU at 0.5 | 0.959592 | 0.970236 | 0.986709 | 1.000000 |
| Binary Dice at 0.5 | 0.978972 | 0.984894 | 0.993310 | 1.000000 |
| Absolute relative compliance error (%) | 4.3777 | 2.0567 | 5.1123 | 21.1528 |
| Case-wise SIMP / inference speedup (×) | 1,626.5 | 1,203.8 | 3,628.9 | 4,179.4 |
| Batch-amortized CPU inference (s/case) | 0.07013 | 0.06982 | 0.07633 | 0.08858 |

The mean relative compliance error is higher than the median because a small number of cases form a long error tail; the P99 is shown above. The largest error is **7,688.2%** (case 77717: reference compliance 55,442.47, predicted compliance 4,317,984.93; density MSE 0.02562, binary IoU 0.839). Its physical topology comparison is in [`topology_case_worst_compliance.png`](TOPOTML/PRESENTATION/unetpp_evaluation/topology_case_worst_compliance.png). This case shows that a reasonably similar density map can still miss or weaken a load-bearing region and produce a mechanically poor prediction. Speedup compares archived SIMP runtime with batch-amortized CPU inference measured under different conditions, so it is indicative rather than a same-hardware benchmark. The complete dataset may overlap training or model-development splits, so these results are descriptive and are not a held-out test score.

Run the evaluator first, then install the report dependencies and build the report:

Install Tectonic separately and place it on PATH to compile the PDF; pass --no-pdf to create the LaTeX source and plots without compiling.

```powershell
python TOPOTML/PRESENTATION/build_unetpp_report.py `
  --results-dir TOPOTML/PRESENTATION/unetpp_evaluation
```

The topology diagram uses a density threshold of 0.5 to compare binary solid/void regions; continuous density maps and the absolute error map are also shown. Speedup is a comparison of stored SIMP runtime with measured batch-amortized CPU inference time. It is not a controlled same-hardware speed benchmark. The complete available archive may overlap training, validation, or test data, so all-case metrics are descriptive and must not be presented as a held-out test score.

## Inspect one case

The Streamlit viewer reads the same checkpoint and an NPZ dataset directory:

```powershell
python -m pip install -r requirements-inference.txt
streamlit run TOPOTML/PRESENTATION/streamlit_unetpp_viewer.py
```

Choose a shard and case in the sidebar to inspect the seven input channels, actual and predicted densities, binary prediction, error map, case parameters, and archived solve time.

## Repository layout

- `unet_h100/best_unet.pt` — selected H100 U-Net++ checkpoint.
- `TOPOTML/CLUSTER_CODE/` — H100 training source and archived training history.
- `TOPOTML/dataset_generation/` — seeded NPZ dataset generator and its matching SIMP solver.
- `TOPOTML/simp_base.py` — SIMP solver used by the seeded 30-case runner source.
- `TOPOTML/PRESENTATION/evaluate_unetpp_compliance.py` — multiprocessing evaluator for density metrics and optional physical compliance.
- `TOPOTML/PRESENTATION/streamlit_unetpp_viewer.py` — case viewer using the selected U-Net++ checkpoint.
- `TOPOTML/PRESENTATION/run_random_30_experiments.py` — source for a seeded 30-design SIMP experiment; requires legacy FEniCS/DOLFIN.
- `third_party/topology-optimization-fenics/` — cited upstream 55-line implementation and its MIT license.
- `references.bib` and `THIRD_PARTY_NOTICES.md` — literature and software attribution.

Local datasets, logs, virtual environments, temporary files, and old unrelated model checkpoints are not part of the release. Project-specific code and weights do not declare a license; the upstream MIT notice applies to the retained third-party code only.

## References

The full BibTeX entries are in [`references.bib`](references.bib).

1. Bendsøe, M. P. (1989). “Optimal Shape Design as a Material Distribution Problem.” *Structural Optimization*, 1, 193–202. [doi:10.1007/BF01650949](https://doi.org/10.1007/BF01650949).
2. Sigmund, O. (2001). “A 99 Line Topology Optimization Code Written in MATLAB.” *Structural and Multidisciplinary Optimization*, 21, 120–127. [doi:10.1007/s001580050176](https://doi.org/10.1007/s001580050176).
3. Gupta, A., Chowdhury, R., Chakrabarti, A., & Rabczuk, T. (2020). “A 55-Line Code for Large-Scale Parallel Topology Optimization in 2D and 3D.” [arXiv:2012.08208](https://arxiv.org/abs/2012.08208).
4. Ronneberger, O., Fischer, P., & Brox, T. (2015). “U-Net: Convolutional Networks for Biomedical Image Segmentation.” [arXiv:1505.04597](https://arxiv.org/abs/1505.04597).
5. Zhou, Z. et al. (2018). “UNet++: A Nested U-Net Architecture for Medical Image Segmentation.” [arXiv:1807.10165](https://arxiv.org/abs/1807.10165).
6. Shin, S., Shin, D., & Kang, N. (2023). “Topology Optimization via Machine Learning and Deep Learning: A Review.” *Journal of Computational Design and Engineering*, 10(4), 1736–1766. [doi:10.1093/jcde/qwad072](https://doi.org/10.1093/jcde/qwad072).
7. Alnæs, M. S. et al. (2015). “The FEniCS Project Version 1.5.” *Archive of Numerical Software*, 3(100), 9–23. [doi:10.11588/ans.2015.100.20553](https://doi.org/10.11588/ans.2015.100.20553).
8. Logg, A., Mardal, K.-A., & Wells, G. N. (eds.) (2012). *Automated Solution of Differential Equations by the Finite Element Method*. [doi:10.1007/978-3-642-23099-8](https://doi.org/10.1007/978-3-642-23099-8).
9. Balay, S. et al. *PETSc/TAO Users Manual*. Argonne National Laboratory, ANL-21/39. [PETSc manual](https://petsc.org/release/manual/).
10. Paszke, A. et al. (2019). “PyTorch: An Imperative Style, High-Performance Deep Learning Library.” *Advances in Neural Information Processing Systems*, 32. [arXiv:1912.01703](https://arxiv.org/abs/1912.01703).
11. Harris, C. R. et al. (2020). “Array Programming with NumPy.” *Nature*, 585, 357–362. [doi:10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2).
12. Hunter, J. D. (2007). “Matplotlib: A 2D Graphics Environment.” *Computing in Science & Engineering*, 9(3), 90–95. [doi:10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55).

