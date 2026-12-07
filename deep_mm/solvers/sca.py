from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import cvxpy as cp
import numpy as np

from deep_mm.common.metrics import hermitian_np, secrecy_rate_np


@dataclass
class SCAResult:
    Q: np.ndarray
    trace: Dict


def _project_psd_trace(matrix: np.ndarray, Pt: float) -> np.ndarray:
    matrix = hermitian_np(matrix)
    eigenvalues, vectors = np.linalg.eigh(matrix)
    eigenvalues = np.maximum(eigenvalues.real, 0.0)
    projected = hermitian_np((vectors * eigenvalues) @ vectors.conj().T)
    trace = float(np.real(np.trace(projected)))
    if trace > float(Pt) and trace > 0.0:
        projected = projected * (float(Pt) / trace)
    return hermitian_np(projected)


def _eve_linearization_matrix(G: np.ndarray, Q_prev: np.ndarray) -> np.ndarray:
    eye = np.eye(G.shape[0], dtype=np.complex128)
    covariance = eye + G @ Q_prev @ G.conj().T
    return hermitian_np(G.conj().T @ np.linalg.solve(covariance, G))


def _solver_kwargs(cvx_solver: str, cvx_eps: float, cvx_max_iters: int) -> Dict:
    solver = str(cvx_solver).upper()
    kwargs = {"solver": solver, "warm_start": True, "verbose": False}
    if solver == "SCS":
        kwargs.update({"eps": float(cvx_eps), "max_iters": int(cvx_max_iters)})
    elif solver == "ECOS":
        kwargs.update({"abstol": float(cvx_eps), "reltol": float(cvx_eps), "feastol": float(cvx_eps), "max_iters": int(cvx_max_iters)})
    elif solver == "CLARABEL":
        kwargs.update({"tol_gap_abs": float(cvx_eps), "tol_gap_rel": float(cvx_eps), "tol_feas": float(cvx_eps), "max_iter": int(cvx_max_iters)})
    return kwargs


def run_sca(
    H: np.ndarray,
    G: np.ndarray,
    Pt: float,
    max_iter: int = 100,
    tol: float = 1e-4,
    stop_on_tol: bool = True,
    cvx_solver: str = "SCS",
    cvx_eps: float = 1e-3,
    cvx_max_iters: int = 500,
) -> Tuple[np.ndarray, Dict]:
    """Run SCA on direct H/G and expose initialization plus update rates."""
    H = np.asarray(H, dtype=np.complex128)
    G = np.asarray(G, dtype=np.complex128)
    if H.ndim != 2 or G.ndim != 2 or H.shape[1] != G.shape[1]:
        raise ValueError("H and G must be compatible two-dimensional matrices")
    if float(Pt) <= 0:
        raise ValueError("Pt must be positive")

    nt = H.shape[1]
    nr = H.shape[0]
    Q = (float(Pt) / nt) * np.eye(nt, dtype=np.complex128)
    rates = [float(secrecy_rate_np(H, G, Q))]
    status = "initialized"
    stopped_on_guard = False

    Q_var = cp.Variable((nt, nt), hermitian=True)
    C_param = cp.Parameter((nt, nt), complex=True)
    bob_cov = np.eye(nr, dtype=np.complex128) + H @ Q_var @ H.conj().T
    objective = cp.Maximize((cp.log_det(bob_cov) - cp.real(cp.trace(C_param @ Q_var))) / math.log(2.0))
    constraints = [Q_var >> 0, cp.real(cp.trace(Q_var)) <= float(Pt)]
    problem = cp.Problem(objective, constraints)
    kwargs = _solver_kwargs(cvx_solver, cvx_eps, cvx_max_iters)

    for _ in range(int(max_iter)):
        C_param.value = _eve_linearization_matrix(G, Q)
        Q_var.value = Q
        problem.solve(**kwargs)
        if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
            raise RuntimeError("SCA subproblem failed with status {}".format(problem.status))
        if Q_var.value is None:
            raise RuntimeError("SCA subproblem returned no covariance")
        candidate = _project_psd_trace(Q_var.value, float(Pt))
        candidate_rate = float(secrecy_rate_np(H, G, candidate))
        if candidate_rate + 1e-7 < rates[-1]:
            stopped_on_guard = True
            status = "stopped_on_nondecrease_guard"
            break
        Q = candidate
        rates.append(candidate_rate)
        status = "max_iter"
        if stop_on_tol and abs(rates[-1] - rates[-2]) <= float(tol):
            status = "converged"
            break

    trace = {
        "rates": rates,
        "iterations": len(rates) - 1,
        "trace_valid_length": len(rates),
        "status": status,
        "converged": status == "converged",
        "stopped_on_nondecrease_guard": stopped_on_guard,
        "cvx_solver": str(cvx_solver),
    }
    return hermitian_np(Q), trace
