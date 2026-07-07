"""Lightweight diagnostics helpers for MCMC experiment runners."""

from __future__ import annotations

import copy
import datetime as _datetime
import time
from typing import Any, Optional

import numpy as np


def _as_float(value: Any) -> Optional[float]:
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return None
    return float(np.nanmean(arr))


def _duration_beta_norm(neg_bin_params: Optional[dict[str, Any]]) -> Optional[float]:
    if not neg_bin_params or "beta" not in neg_bin_params:
        return None
    try:
        beta = np.asarray(neg_bin_params["beta"], dtype=float)
    except (TypeError, ValueError):
        return None
    if beta.size == 0:
        return None
    return float(np.linalg.norm(beta))


def _active_state_count(zt: Any) -> Optional[int]:
    if zt is None:
        return None
    try:
        if isinstance(zt, (list, tuple)):
            z = np.concatenate([np.asarray(seq).ravel() for seq in zt])
        else:
            z = np.asarray(zt).ravel()
    except ValueError:
        return None
    if z.size == 0:
        return 0
    return int(np.unique(z).size)


def _maybe_append(trace: dict[str, list[Any]], key: str, value: Any) -> None:
    if value is not None:
        trace.setdefault(key, []).append(value)


def init_mcmc_diagnostics(config: dict[str, Any], wall_start: Optional[_datetime.datetime] = None) -> dict[str, Any]:
    """Create a diagnostics container safe to pickle with experiment outputs."""
    wall_start = wall_start or _datetime.datetime.now()
    return {
        "version": 1,
        "start_time": wall_start.isoformat(),
        "config": copy.deepcopy(config),
        "iterations": [],
        "elapsed_seconds": [],
        "iteration_seconds": [],
        "K": [],
        "active_states": [],
        "alpha0": [],
        "gamma0": [],
        "rho0": [],
        "rho1": [],
        "alpha0_init": [],
        "loglik_iterations": [],
        "loglik": [],
        "duration_beta_norm": [],
    }


def append_mcmc_diagnostics(
    diagnostics: dict[str, Any],
    iteration: int,
    iteration_start_time: float,
    run_start_time: float,
    *,
    zt: Any = None,
    K: Optional[int] = None,
    hyper: Any = None,
    latest_loglik: Any = None,
    neg_bin_params: Optional[dict[str, Any]] = None,
) -> None:
    """Append scalar diagnostics after an MCMC iteration."""
    diagnostics.setdefault("iterations", []).append(int(iteration))
    diagnostics.setdefault("elapsed_seconds", []).append(float(time.perf_counter() - run_start_time))
    diagnostics.setdefault("iteration_seconds", []).append(float(time.perf_counter() - iteration_start_time))
    _maybe_append(diagnostics, "K", int(K) if K is not None else None)
    _maybe_append(diagnostics, "active_states", _active_state_count(zt))

    if hyper is not None:
        hyper_arr = np.asarray(hyper, dtype=float).ravel()
        names = ["alpha0", "gamma0", "rho0", "rho1", "alpha0_init"]
        for name, value in zip(names, hyper_arr):
            _maybe_append(diagnostics, name, float(value))

    if latest_loglik is not None:
        diagnostics.setdefault("loglik_iterations", []).append(int(iteration))
        _maybe_append(diagnostics, "loglik", _as_float(latest_loglik))

    _maybe_append(diagnostics, "duration_beta_norm", _duration_beta_norm(neg_bin_params))


def timing_snapshot(
    run_start_time: float,
    *,
    completed_iteration: int,
    total_iterations: int,
    n_cores: int,
    wall_start: Optional[_datetime.datetime] = None,
) -> dict[str, Any]:
    """Return a compact wallclock timing summary for saved result files."""
    elapsed = float(time.perf_counter() - run_start_time)
    completed = int(completed_iteration) + 1
    return {
        "start_time": wall_start.isoformat() if wall_start is not None else None,
        "saved_time": _datetime.datetime.now().isoformat(),
        "elapsed_seconds": elapsed,
        "completed_iterations": completed,
        "total_iterations": int(total_iterations),
        "seconds_per_iteration": elapsed / completed if completed > 0 else None,
        "n_cores": int(n_cores),
        "excludes_queue_time": True,
    }


def diagnostics_snapshot(
    diagnostics: dict[str, Any],
    run_start_time: float,
    *,
    completed_iteration: int,
    total_iterations: int,
    n_cores: int,
    wall_start: Optional[_datetime.datetime] = None,
) -> dict[str, Any]:
    """Copy diagnostics and attach a current timing summary."""
    snapshot = copy.deepcopy(diagnostics)
    snapshot["timing"] = timing_snapshot(
        run_start_time,
        completed_iteration=completed_iteration,
        total_iterations=total_iterations,
        n_cores=n_cores,
        wall_start=wall_start,
    )
    return snapshot
