# Scientific provenance and dependencies

The Python implementation evaluates the linear kinetic and radial equations described in the paper. The Bessel spectrum in src/radial_spectrum.py and the plotting defaults in plots/paper_plot_style.py reuse the authors' earlier beam-model routines. The scan, residual tests, two-sided prefix test and timing scripts are included here. The numerical data are model outputs. The overview image uses the same phase-space arrays as Fig. 3 and the bounds for the example in Fig. 10.

## External numerical libraries

These are installed independently. Their sources and binary distributions are not included.

- [NumPy](https://numpy.org/) supplies arrays, quadrature and linear algebra. See [Harris et al.](https://doi.org/10.1038/s41586-020-2649-2).
- [SciPy](https://scipy.org/) supplies special functions, constants, root finding, tridiagonal diagonalization and banded solves. See [Virtanen et al.](https://doi.org/10.1038/s41592-019-0686-2).
- [Matplotlib](https://matplotlib.org/) and [cycler](https://matplotlib.org/cycler/) provide plotting and style settings. See [Hunter](https://doi.org/10.1109/MCSE.2007.55).

## Accelerator programs discussed in the article

[GENESIS 1.3 Version 4](https://github.com/svenreiche/Genesis-1.3-Version4) and [WarpX](https://github.com/BLAST-WarpX/warpx) are cited for field representations and computational context. The workflow neither runs these packages nor redistributes their sources or executables. No installation of either program is needed.

## Citation and permissions

The citation metadata identify the authors and this software version. The citation file is not a software license. Consult the license supplied by the rights holders before reuse. Third-party packages retain their respective licenses.
