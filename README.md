# How many Hermite moments survive a dispersion scan?

Numerical companion to *Error-controlled Hermite moment models for downstream microbunching prediction*, by Wanli Shi and Menghao Zhao.

![Phase mixing hides the modulation at exit. Dispersion restores it. For the case shown, the minimum leading count is 54.](docs/phase-mixing.png)

A downstream magnetic section converts energy-dependent phase structure back to a density signal. For a prescribed error tolerance, this code separates the number of Hermite coefficients needed to **evolve** a linear beam from the number needed to **predict** density over a continuous dispersion interval.

## First calculation

Run from the directory containing `reproduce.py` in a Python 3.12 environment.

```sh
python -m pip install -r requirements.txt
python example.py
python reproduce.py
```

The example uses no archived data. Its leading output should be close to

```text
N = 64, M_P = 54, minimum in [54, 54]
U(54) = 7.79732561e-05, combined upper(54) = 7.03571407e-05
L(53) = 1.05866333e-04 at d = -8.00
```

The largest signal on the sampled grid occurs near `d = -6.55`. The upper error estimate there for 53 coefficients is just `9.30e-6`. At the left endpoint the lower estimate exceeds the tolerance `1e-4`. Every shorter leading sequence is excluded individually. The test does not assume that actual errors decrease with each added coefficient.

## Reproduction

Each run prints the path to a **new** working directory. Optionally append `--out path/to/new-directory`. The directory must not already exist. The input archive is left unchanged. Do not disable Python assertions. There are no downloads at runtime.

| Command | Work done in the new directory |
| --- | --- |
| `python reproduce.py` | Run 80 analytic maximization checks, four kinetic tests, a force-free test and regression tests. Export all four tables using archived results. |
| `python reproduce.py --figures` | Also draw 19 graphics for Figs. 1–10 in `figures/` from archived arrays. |
| `python reproduce.py --scan` | Recompute the two-sided test at 437 states and check against the higher-order reference. |
| `python reproduce.py --timing` | Repeat the eight timing comparisons and five evolution orders. |
| `python reproduce.py --full` | Generate numerical results from the model inputs, including the independent coupled solver, then run the tests, export tables and draw the figures. No archived numerical inputs are read. Allow several minutes or more. |

The default check reads the supplied arrays and timings. It is a quick verification, not a replacement for `--full`. An independent machine should reproduce the orders and physical conclusions. Last digits, wall times and fonts can vary. Measurements in the article use Windows, an Intel Core i9-14900HX, Python 3.12.16, NumPy 2.5.4 and SciPy 1.18.1. Plots used Matplotlib 3.11.2 and cycler 0.12.1. The requirements give intended version ranges. Only the stated configuration was tested. The driver requests one BLAS thread before launching calculations.

## Using another operating point

```python
import sys
sys.path.insert(0, "src")
from predict import predict, evaluate

r = predict(q=0.65, theta=3.0, interval=(-8.0, 4.0), tolerance=1e-4)
print(r["N"], r["M_minus"], r["M_plus"])
print(evaluate(r, [-8., 0., 4.]))
```

The energy spread `q`, interaction length `theta` and signed dispersion `d` are dimensionless as in Sec. 2. The output is normalized by the incident density modulation. Default geometry uses `chi = 1` and wall-to-beam radius ratio `1.2`. There are 128 positive radial modes and one zero-eigenvalue remainder. The tolerance is absolute. The solver stops if residual quadrature is insufficient or no listed evolution order passes. Increase `intervals` if the quadrature check fails. The public example uses the parameter range of the paper. Extreme values may require different scaling.

`M_P` uses the Poisson-sum test. `M_plus` combines both continuous upper bounds. All prefixes shorter than `M_minus` are excluded. If the two counts differ, use `M_plus` for a sufficient representation. Entry `lower[m-1]` is a lower bound for length `m`, and `witness[m-1]` is the associated probe. The 241 probes can disprove sufficiency. The proof of sufficiency uses analytic maxima. For new settings within the same interval, only `coefficients` and `q` enter `kinetic_model.hermite_readout`. Recheck the bounds before widening the interval.

## Map to the paper

| Content | Main implementation | Inspect |
| --- | --- | --- |
| Sections 2–4 and Algorithm 1 | `src/radial_spectrum.py`, `kinetic_model.py`, `controlled_hermite.py`, `continuous_dispersion.py`, `prefix_test.py`, `predict.py` | `example.py` and `checks/interval_method_verification.json` |
| Fig. 1 | `plots/plot_transport.py` | `transport_schematic.pdf` |
| Figs. 2–5 | `src/compute_physical_figures.py` | `data/physical_fields.npz`, `characteristics.npz` |
| Figs. 6–8 | `src/compute_revision.py`, `compute_controlled_study.py` | `data/revision_physical_maps.npz`, `data/csv/closed_model_accuracy.csv` |
| Fig. 9 | `src/compute_controlled_study.py`, `run_interval_study.py` | `data/controlled_scan.npz`, `continuous_scan.npz` |
| Fig. 10 | `src/prefix_test.py`, `plots/plot_bounds.py` | `results/prefix_example.csv`, `prefix_scan.csv`, `prefix_summary.json` |
| Tables 1 and 2 | `src/compute_study.py` and `src/export_tables.py` | `data/study_results.json` |
| Table 3 | `src/benchmark.py` | `results/benchmark.json`, including all nine measurements per path |
| Table 4 | `src/compute_revision.py` | `data/revision_results.json`, field `coupled_solver` |

`plots/plot_revision.py` draws Figs. 2–9. `tables/table1.csv` through `table4.csv` contain unrounded values. For the reported Table 3, use the archived `results/benchmark.json`. Older diagnostic timings in `data/` have different protocols. They do not enter Table 3. The file `results/prefix_scan.csv` uses `M` for the Poisson count, `Mlo` for the lower count and `refined_M` for the combined sufficient count. The frequencies of `refined_gap` equal to 0 and 1 are 430 and 7. The 256-coefficient comparison uses 2401 grid points after selection. It does not determine the bounds.

## Scope and credit

The minimum is conditional on one finite evolution, its leading averaged coefficients, a fixed radial approximation and the requested dispersion interval. The calculation assumes a linear perturbation, Gaussian energy spread, fixed transverse coordinates and a force-free shear after interaction. It does not enclose floating-point error, radial discretization error or model discrepancy. No experimental data are used. See [sources and dependencies](docs/SOURCES.md) and `CITATION.cff`.
