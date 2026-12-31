#!/usr/bin/env python3
import time
from itertools import product

import numpy as np

from pylucid import *
from pylucid import __version__
from pylucid.pipeline import pipeline


def scenario_config(
    config: Configuration = Configuration(
        seed=42,
        gamma=1,
        time_horizon=5,
        num_samples=1000,
        lambda_=1e-3,
        sigma_f=15.0,
        sigma_l=np.array([1.75555556]),
        num_frequencies=4,
        plot=True,
        verify=True,
        problem_log_file="problem.lp",
        iis_log_file="iis.ilp",
    )
) -> "Configuration":
    # ################################## #
    # System dynamics                    #
    # ################################## #

    f_det = lambda x: 1 / 2 * x
    # Add process noise
    if config.seed >= 0:
        np.random.seed(config.seed)  # For reproducibility
    f = lambda x: f_det(x) + np.random.normal(scale=0.4)

    # ################################## #
    # Safety specification               #
    # ################################## #

    X_bounds = RectSet([(-1, 1)])  # State space
    X_init = RectSet([(-0.5, 0.5)])  # Initial set
    X_unsafe = MultiSet(  # Unsafe set
        RectSet([(-1, -0.9)]),
        RectSet([(0.9, 1)]),
    )

    # ################################## #
    # Sampling                           #
    # ################################## #

    x_samples = X_bounds.sample(config.num_samples)
    xp_samples = f(x_samples)

    # ################################## #
    # Lucid
    # ################################## #

    # De-comment the tuner you want to use or leave it empty to avoid tuning.
    sigma_ls = [np.full(1, v) for v in np.linspace(0.1, 15.0, num=10, endpoint=True, dtype=float)] + [
        np.array([config.sigma_l]) if isinstance(config.sigma_l, float) else config.sigma_l
    ]
    sigma_fs = np.linspace(0.1, 15.0, num=10, endpoint=True, dtype=float).tolist() + [config.sigma_f]
    estimator = KernelRidgeRegressor(
        kernel=GaussianKernel(sigma_f=config.sigma_f, sigma_l=config.feature_sigma_l),
        regularization_constant=config.lambda_,
        tuner=GridSearchTuner(
            ParameterValues(Parameter.SIGMA_L, sigma_ls),
            ParameterValues(Parameter.SIGMA_F, sigma_fs),
            ParameterValues(Parameter.REGULARIZATION_CONSTANT, np.logspace(-6, -1, num=10)),
        ),
    )

    feature_maps = {
        (sigma_f, sigma_l.data.tobytes()): LinearTruncatedFourierFeatureMap(
            num_frequencies=config.num_frequencies,
            sigma_l=sigma_l,
            sigma_f=sigma_f,
            X_bounds=X_bounds,
        )
        for sigma_f, sigma_l in product(sigma_fs, sigma_ls)
    }

    def get_feature_map(estimator: Estimator) -> FeatureMap:
        sigma_l_bytes = estimator.get(Parameter.SIGMA_L).data.tobytes()
        assert (estimator.get(Parameter.SIGMA_F), sigma_l_bytes) in feature_maps
        return feature_maps.get((estimator.get(Parameter.SIGMA_F), sigma_l_bytes))

    def dynamic_f_xp_samples(estimator: Estimator, x_samples: "np.ndarray") -> "np.ndarray":
        feature_map = get_feature_map(estimator)
        return feature_map(xp_samples)

    return Configuration(
        x_samples=x_samples,
        xp_samples=xp_samples,
        X_bounds=X_bounds,
        X_init=X_init,
        X_unsafe=X_unsafe,
        time_horizon=config.time_horizon,
        gamma=config.gamma,
        feature_map=get_feature_map,
        f_xp_samples=dynamic_f_xp_samples(estimator, x_samples),  # Precomputed samples of the system dynamics
        system_dynamics=f_det,  # The deterministic part of the system dynamics
        num_frequencies=config.num_frequencies,  # Number of frequencies per dimension for the Fourier feature map
        estimator=estimator,  # The estimator used to model the system dynamics
        sigma_f=estimator.get(Parameter.SIGMA_F),
        problem_log_file=config.problem_log_file,  # The lp file containing the optimization problem
        iis_log_file=config.iis_log_file,  # The ilp file containing the irreducible infeasible set (IIS) if the problem is infeasible
        plot=config.plot,  # Whether to plot the results
        verify=config.verify,
    )


if __name__ == "__main__":
    log.info(f"Running benchmark (LUCID version: {__version__})")
    start = time.time()
    pipeline(scenario_config())
    end = time.time()
    log.info(f"Elapsed time: {end - start}")
