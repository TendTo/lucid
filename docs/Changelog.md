# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [NEXT.VERSION]

### Added

- `//lucid:install` target to install the headers and the libraries, to use them outside of Bazel. On Windows, only the static library is available
- `lucid_status_string`, describing the version of the library and the mode it was built in
- `scripts/precommit.sh` and `scripts/precommit.ps1`, to run all the checks before a commit

### Changed

- `//lucid` is now the library (previously `//lucid:lucid_hdr`), while the executable is `//lucid:lucid_bin`
- When an estimator is fitted, a single `sigma_l` value in the `GaussianKernel` is expanded to a vector with one element per input dimension. From then on, each element is tuned independently
- A `GaussianKernel` created with a vector containing a single `sigma_l` value can be applied to inputs of any dimension until it is fitted
- When installing pylucid from source, the Bazel build is cached in `~/.cache/bazel-lucid-disk-cache-py`. Use the `LUCID_BAZEL_DISK_CACHE` environment variable to change the location
- When installing pylucid from source, the Bazel server is left running, unless the `LUCID_BAZEL_SHUTDOWN` environment variable is set
- Update dependencies version
- On Windows, the GUI frontend is built by Bazel. Node.js and pnpm are no longer required

### Removed

- Support for Python 3.9
- `LUCID_VERSION_REPOSTAT` macro
- `GaussianKernel::is_isotropic` (`is_isotropic` in pylucid), since `sigma_l` always has one value per input dimension after fitting
- Support for the ALGLIB solver (`AlglibOptimiser`, `ALGLIB_BUILD` and the `enable_alglib_build` flag). Use `HighsOptimiser` instead

## [0.0.3]

### Added

- Utility function on `Configuration` class to correctly initialize the configuration after load
- Ability to use user-defined variables in the system dynamics function when using the Python configuration, with a map between the user-defined variable names and their values at each time step
- More variables exposed by `Stats`
- More plot utility functions for visualizing the results
- Prepare support for Python 3.14 (need to upgrade gurobi to 13 first) 

### Changed

- Improved documentation
- Responsive design for the GUI
- Update dependencies version

### Removed

- Support for Python 3.8

## [0.0.2]

### Added

- Contour for gamma and eta planes when plotting the 2D barrier function
- MACRO documentation
- Windows support for HiGHS
- Support for `epsilon`, `b_kappa`, `b_norm`, `feature_sigma_l` and `set_scaling` parameters in the configuration
- PSO optimizer
- SoPlex optimizer
- Monte Carlo sampling to use as a baseline
- Online demo running in the Browser using WebAssembly
- Ability to record internal statistics during tool execution via the `Stats` class
- Ability to save results in `.yaml`, `.json`, `.mat`, `.npz` or `.csv` formats

### Changed

- The default examples in the GUI have been updated to match the ones in the paper
- Optimized the number of points required for plotting eta and gamma planes
- Pylucid loads Gurobi dynamically at runtime, to avoid forcing its installation if it is not needed
- Improved LP problem formulation
- Improved documentation
- Renamed `num_oversample` to `lattice_resolution` for clarity

### Fixed

- Race condition in logger creation
- Bug in the LP formulation

## [0.0.1]

### Added

- Initial release

[0.0.1]: https://github.com/TendTo/lucid/tree/0.0.1
[0.0.2]: https://github.com/TendTo/lucid/compare/0.0.1...0.0.2
[0.0.3]: https://github.com/TendTo/lucid/compare/0.0.2...0.0.3
[NEXT.VERSION]: https://github.com/TendTo/lucid/compare/0.0.3...main
[NEXT.VERSION]: https://github.com/TendTo/lucid
