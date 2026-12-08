"""Degraded MIMO wiretap secrecy capacity: exact SDP reformulation solved by cvxpy.

Sibling of ``mm.py``, ``mmcf.py``, ``pgd.py`` and ``sca.py``. Run the demos with
``python -m fixed_mimo.solvers.SDP_degraded`` from ``ICASSP2027/code``.

CVX reformulation
-----------------
Secrecy capacity for a Gaussian input with covariance ``X``:

    C_s = max_X  logdet(I + Hb X Hb^H) - logdet(I + He X He^H)             (P0)
          s.t.   X >= 0,  tr(X) <= P

Degraded condition (contraction form ``He = C Hb`` with ``||C||_2 <= 1``):

    Delta = Hb^H Hb - He^H He >= 0                                          (D)

``(P0)`` is concave under (D) but is a log-det difference, so it is not DCP and
cvxpy cannot parse it directly. Lemma 1 of Mukherjee, Ottersten and Tran
(arXiv:2012.05667) replaces it by the equivalent SDP

    max_{X, Y}  logdet Y                                                    (P1)
    s.t.  [ I + D X D - Y ,  D X He^H ;
            He X D        ,  I + He X He^H ] >> 0,
          X >> 0,  Y >> 0,  tr(X) <= P,   D = Delta^{1/2}

Derivation. The Schur complement of the lower-right block gives
``Y <= I + D X D - D X He^H (I + He X He^H)^{-1} He X D``, the Woodbury identity
turns that into ``Y*(X) = I + D X (I + He^H He X)^{-1} D``, and the determinant
identity yields

    det Y*(X) = det(I + (He^H He + Delta) X) / det(I + He^H He X)
              = det(I + Hb X Hb^H) / det(I + He X He^H).

``logdet`` is monotone, so the optimal ``Y`` equals ``Y*(X)`` and ``(P1)`` is
exactly ``(P0)``. Any convex covariance set can be used in place of ``tr(X) <= P``,
for example per-antenna power constraints. ``(P1)`` is a single LMI plus a
concave objective, so one solver call returns the global optimum.

Interface (same layering as fixed_mimo/solvers/{mm,mmcf,sca,pgd}.py)
--------------------------------------------------------------------
    run_sdp(H, G, Pt, max_iter, tol, ..., return_trace, device)
        mirrors run_mm / run_pgd, returns (Q_torch complex64, trace)
    numpy_sdp(H, G, Pt, max_iter, tol, ..., return_trace)
        mirrors numpy_mm / numpy_pgd, returns (Q_numpy complex128, trace)
    solve_original_sdp(H, G, Pt, sigma_d, sigma_e, tol, max_iter, device)
        mirrors solve_original_mmcf, returns (Q_torch, rate)
    SDPSolverEvaluator(Pt, ...)(H, G)
        mirrors ProjectedGradientEvaluator, returns (Q_numpy, trace)
    solve_degraded_secrecy_sdp(H, G, Pt, cvx_solver, cvx_eps, cvx_max_iters)
        mirrors sca.run_sca, returns (Q_numpy, trace)

Trace keys shared with the package: ``rates``, ``iterations``, ``converged``,
``status``, ``trace_valid_length``, ``rate``, plus ``cvx_solver`` and
``stopped_on_nondecrease_guard`` from ``run_sca``. Each trace is a superset, so
``numpy_sdp`` substitutes for ``numpy_mm`` / ``numpy_pgd`` at experiment call
sites without edits. ``sigma_d`` / ``sigma_e`` divide the channels exactly as
``mm._run_original_mm`` does. ``max_iter`` and ``tol`` exist for signature
parity and are stored in the trace, the exact SDP needs one solve.

Units. ``trace["rate"]`` is bit/s/Hz from ``secrecy_rate_np``. The SDP objective
is nat/s/Hz in ``trace["objective_nats"]`` and ``trace["rate_nats"]``, with
``rate = rate_nats / ln 2``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import cvxpy as cp
import numpy as np

try:  # torch is optional, only the run_* / solve_original_* wrappers need it
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

try:
    from fixed_mimo.common.metrics import hermitian_np, secrecy_rate_np
except ImportError:  # pragma: no cover - direct script execution
    import os as _os
    import sys as _sys

    _sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
    from fixed_mimo.common.metrics import hermitian_np, secrecy_rate_np

LN2 = math.log(2.0)

SUPPORTED_SOLVERS = ("SCS", "MOSEK", "CLARABEL")


def _torch_no_grad():
    """``torch.no_grad()`` when torch is installed, otherwise a no-op decorator."""
    return torch.no_grad() if torch is not None else (lambda function: function)


def _to_complex_tensor(matrix: np.ndarray, device: Union[str, Any] = "cpu"):
    """Torch ``complex64`` tensor on ``device``, as ``pgd._to_complex_tensor`` does."""
    if torch is None:
        raise ImportError("run_sdp and solve_original_sdp need torch, use numpy_sdp")
    return torch.as_tensor(np.asarray(matrix), dtype=torch.complex64, device=device)


# --------------------------------------------------------------------------- helpers


def psd_sqrt(matrix: np.ndarray) -> np.ndarray:
    """Hermitian PSD square root with eigenvalues clipped at zero."""
    matrix = hermitian_np(matrix)
    values, vectors = np.linalg.eigh(matrix)
    values = np.clip(values.real, 0.0, None)
    return hermitian_np((vectors * np.sqrt(values)) @ vectors.conj().T)


def logdet_np(matrix: np.ndarray) -> float:
    """Natural-log determinant, the ``log2det_np`` counterpart in nats."""
    matrix = hermitian_np(matrix)
    sign, value = np.linalg.slogdet(matrix)
    if np.real(sign) <= 0 or not np.isfinite(value):
        matrix = matrix + 1e-10 * np.eye(matrix.shape[0], dtype=np.complex128)
        sign, value = np.linalg.slogdet(matrix)
    if np.real(sign) <= 0 or not np.isfinite(value):
        raise FloatingPointError("log-det evaluation returned a non-finite value")
    return float(np.real(value))


def secrecy_rate_nats(H: np.ndarray, G: np.ndarray, Q: np.ndarray) -> float:
    """Secrecy rate in nat/s/Hz, i.e. ``secrecy_rate_np`` times ``ln 2``."""
    return float(secrecy_rate_np(H, G, Q) * LN2)


def gram(channel: np.ndarray) -> np.ndarray:
    """Transmit-side Gram ``H^H H``. Note ``logdet(I + H X H^H) = logdet(I + H^H H X)``."""
    channel = np.asarray(channel, dtype=np.complex128)
    return hermitian_np(channel.conj().T @ channel)


def whiten_channels(
    H: np.ndarray, G: np.ndarray, Sigma_b: np.ndarray, Sigma_e: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Whiten colored noise: ``Hb <- Sigma_b^{-1/2} Hb``, ``He <- Sigma_e^{-1/2} He``.

    The SDP assumes unit noise. Whitening is a left multiplication, so it changes
    both Gram matrices and therefore ``Delta``. Re-check ``degradation_gap`` on
    the whitened pair before calling the solver.
    """
    bob = np.linalg.solve(psd_sqrt(Sigma_b), np.asarray(H, dtype=np.complex128))
    eve = np.linalg.solve(psd_sqrt(Sigma_e), np.asarray(G, dtype=np.complex128))
    return bob, eve


# --------------------------------------------------------------------------- degradation


def degradation_matrix(H: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Return ``Delta = Hb^H Hb - He^H He``, the matrix used by the reformulation."""
    return hermitian_np(gram(H) - gram(G))


def degradation_gap(H: np.ndarray, G: np.ndarray) -> float:
    """``lambda_min(Hb^H Hb - He^H He)``. Nonnegative means degraded.

    This is the transmit-side Gram ordering, which is exactly the existence of a
    contraction ``C`` with ``He = C Hb``. It is weaker than the receive-side test
    ``Ge Ge^H <= Hb Hb^H``, and only the Gram form is what ``(P1)`` needs.
    """
    return float(np.min(np.linalg.eigvalsh(degradation_matrix(H, G))))


def is_degraded(H: np.ndarray, G: np.ndarray, tol: float = 1e-9) -> bool:
    """Degradation test with an absolute tolerance on ``lambda_min(Delta)``."""
    scale = max(1.0, float(np.linalg.norm(gram(H))))
    return degradation_gap(H, G) >= -abs(float(tol)) * scale


@dataclass
class ParallelModel:
    """Per-mode gains of the equivalent parallel model."""

    parallel: bool
    bob_gains: np.ndarray
    eve_gains: np.ndarray
    leakage_ratio: np.ndarray
    basis: np.ndarray
    residual: float
    rank: int


def reconstruct_parallel_model(H: np.ndarray, G: np.ndarray, tol: float = 1e-7) -> ParallelModel:
    """Reconstruct the per-mode gains ``(a_i, b_i)`` of the parallel model.

    Valid when ``Hb^H Hb`` and ``He^H He`` share an eigenbasis. ``b_i <= a_i`` on
    every mode is the parallel form of (D).
    """
    H = np.asarray(H, dtype=np.complex128)
    G = np.asarray(G, dtype=np.complex128)
    if H.shape[1] != G.shape[1]:
        raise ValueError("H and G must share the transmit dimension")

    bob_gram = gram(H)
    eve_gram = gram(G)
    values, vectors = np.linalg.eigh(bob_gram)
    order = np.argsort(values)[::-1]
    values = np.clip(values[order], 0.0, None)
    vectors = vectors[:, order]

    rotated = hermitian_np(vectors.conj().T @ eve_gram @ vectors)
    off_diagonal = rotated - np.diag(np.diag(rotated))
    residual = float(np.linalg.norm(off_diagonal) / max(np.linalg.norm(rotated), 1e-12))

    eve_gains = np.clip(np.real(np.diag(rotated)), 0.0, None)
    scale = max(float(values[0]) if values.size else 0.0, 1e-12)
    leakage = np.where(
        values > 0.0,
        eve_gains / np.maximum(values, 1e-300),
        np.where(eve_gains > 0.0, np.inf, 0.0),
    )
    return ParallelModel(
        parallel=bool(residual <= float(tol)),
        bob_gains=values,
        eve_gains=eve_gains,
        leakage_ratio=leakage,
        basis=vectors,
        residual=residual,
        rank=int(np.sum(values > 1e-9 * scale)),
    )


def parallel_waterfilling(
    bob_gains: np.ndarray, eve_gains: np.ndarray, Pt: float, bisections: int = 200
) -> Tuple[np.ndarray, float]:
    """Closed-form KKT optimum of ``(P0)`` for a parallel degraded pair.

    Per mode ``g_i(p) = log(1 + a_i p) - log(1 + b_i p)`` has a decreasing
    derivative, so bisecting on the common multiplier ``lambda`` gives

        p_i = 1 / lambda - 1 / a_i                              if b_i = 0
        p_i = 2 (d_i / lambda - 1) / (s_i + sqrt(s_i^2 + 4 a_i b_i (d_i / lambda - 1)))

    with ``s_i = a_i + b_i`` and ``d_i = a_i - b_i``. Returns the power allocation
    and the rate in bits/s/Hz.
    """
    a = np.clip(np.asarray(bob_gains, dtype=np.float64), 0.0, None)
    b = np.clip(np.asarray(eve_gains, dtype=np.float64), 0.0, None)
    if a.shape != b.shape:
        raise ValueError("bob_gains and eve_gains must have the same shape")
    ab, total, diff = a * b, a + b, a - b
    null_eve = b <= 1e-12 * np.maximum(a, 1e-300)

    def allocate(lam: float) -> np.ndarray:
        power = np.zeros_like(a)
        for i in range(a.size):
            if diff[i] <= lam or a[i] <= 0.0:
                continue
            if null_eve[i]:
                power[i] = 1.0 / lam - 1.0 / a[i]
            else:
                disc = total[i] ** 2 + 4.0 * ab[i] * (diff[i] / lam - 1.0)
                power[i] = 2.0 * (diff[i] / lam - 1.0) / (total[i] + math.sqrt(max(disc, 0.0)))
        return np.clip(power, 0.0, None)

    if a.size == 0 or float(Pt) <= 0.0 or float(np.max(diff)) <= 0.0:
        return np.zeros_like(a), 0.0
    lo, hi = 1e-12, float(np.max(diff))
    for _ in range(int(bisections)):
        mid = 0.5 * (lo + hi)
        if allocate(mid).sum() > float(Pt):
            lo = mid
        else:
            hi = mid
    power = allocate(hi)
    return power, float(np.sum(np.log1p(a * power) - np.log1p(b * power)) / LN2)


# --------------------------------------------------------------------------- SDP


def _solver_kwargs(cvx_solver: str, cvx_eps: float, cvx_max_iters: int) -> Dict[str, Any]:
    """Map the project's ``cvx_eps`` / ``cvx_max_iters`` onto each solver."""
    solver = str(cvx_solver).upper()
    if solver not in SUPPORTED_SOLVERS:
        raise ValueError("cvx_solver must be one of {}, got {!r}".format(SUPPORTED_SOLVERS, cvx_solver))
    kwargs: Dict[str, Any] = {"solver": solver}
    if solver == "SCS":
        kwargs.update({"eps": float(cvx_eps), "max_iters": int(cvx_max_iters)})
    elif solver == "CLARABEL":
        kwargs.update(
            {
                "tol_gap_abs": float(cvx_eps),
                "tol_gap_rel": float(cvx_eps),
                "tol_feas": float(cvx_eps),
                "max_iter": int(cvx_max_iters),
            }
        )
    return kwargs


def optimal_auxiliary_Y(X: np.ndarray, H: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Closed-form maximizer ``Y*(X) = I + D X (I + He^H He X)^{-1} D`` for fixed ``X``."""
    n_t = X.shape[0]
    D = psd_sqrt(degradation_matrix(H, G))
    eve = gram(G)
    return hermitian_np(np.eye(n_t) + D @ X @ np.linalg.solve(np.eye(n_t) + eve @ X, D))


def solve_degraded_secrecy_sdp(
    H: np.ndarray,
    G: np.ndarray,
    Pt: float,
    cvx_solver: str = "SCS",
    cvx_eps: float = 1e-6,
    cvx_max_iters: int = 20000,
    per_antenna_power: Optional[np.ndarray] = None,
    on_non_degraded: str = "error",
    verbose: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Solve ``(P1)`` in one cvxpy call and return ``(X*, trace)``.

    Args:
        H, G                 channels, ``Nr x Nt`` and ``Ne x Nt``.
        Pt                   total power, ``tr(X) <= Pt``.
        cvx_solver           "SCS" (default), "MOSEK" or "CLARABEL".
        cvx_eps              tolerance, mapped to ``eps`` for SCS and ``tol_*``
                             for CLARABEL.
        cvx_max_iters        iteration cap for SCS / CLARABEL.
        per_antenna_power    optional ``diag(X) <= per_antenna_power`` vector.
        on_non_degraded      "error" raises if ``lambda_min(Delta) < -tol``,
                             "sca" falls back to :func:`solve_general_sca`.

    The trace also reports ``objective_nats`` from the SDP, ``rate_nats`` from
    direct substitution, ``y_gap`` (SDP ``Y`` versus ``Y*(X)``) and the KKT
    residuals, so the equivalence in Lemma 1 is checked at every call.
    """
    H = np.asarray(H, dtype=np.complex128)
    G = np.asarray(G, dtype=np.complex128)
    if H.ndim != 2 or G.ndim != 2 or H.shape[1] != G.shape[1]:
        raise ValueError("H and G must be compatible two-dimensional matrices")
    if float(Pt) <= 0.0:
        raise ValueError("Pt must be positive")

    n_t, n_r = H.shape[1], H.shape[0]
    n_e = G.shape[0]
    delta = degradation_matrix(H, G)
    min_eig = float(np.min(np.linalg.eigvalsh(delta)))
    degraded = min_eig >= -1e-9 * max(1.0, float(np.linalg.norm(gram(H))))
    if not degraded:
        if str(on_non_degraded).lower() == "sca":
            return solve_general_sca(H, G, Pt, verbose=verbose)
        raise ValueError(
            "channel is not degraded: lambda_min(Delta) = {:.3e}; the SDP (P1) is "
            "not equivalent to the secrecy problem, use a DC/minimax algorithm".format(min_eig)
        )

    D = psd_sqrt(delta)
    X = cp.Variable((n_t, n_t), hermitian=True)
    Y = cp.Variable((n_t, n_t), hermitian=True)
    lmi = cp.bmat(
        [
            [np.eye(n_t) + D @ X @ D - Y, D @ X @ G.conj().T],
            [G @ X @ D, np.eye(n_e) + G @ X @ G.conj().T],
        ]
    )
    # Y*(X) = I + D X (I + He^H He X)^{-1} D >= I, so Y >> I removes no optimum
    # and keeps log_det away from a singular argument.
    constraints = [lmi >> 0, X >> 0, Y >> np.eye(n_t), cp.real(cp.trace(X)) <= float(Pt)]
    if per_antenna_power is not None:
        limits = np.asarray(per_antenna_power, dtype=np.float64).reshape(-1)
        if limits.size != n_t:
            raise ValueError("per_antenna_power must have Nt entries")
        constraints.append(cp.real(cp.diag(X)) <= limits)

    problem = cp.Problem(cp.Maximize(cp.log_det(Y)), constraints)
    problem.solve(**_solver_kwargs(cvx_solver, cvx_eps, cvx_max_iters), verbose=verbose)
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or X.value is None:
        raise RuntimeError("SDP (P1) failed with status {}".format(problem.status))

    Q = _project_psd_trace(X.value, float(Pt))
    rate_nats = secrecy_rate_nats(H, G, Q)
    objective = float(problem.value) if problem.value is not None else float("nan")
    y_gap = abs(logdet_np(optimal_auxiliary_Y(Q, H, G)) - logdet_np(Y.value))
    dual_slack, stationarity = _kkt_residual(Q, H, G, float(Pt))

    trace: Dict[str, Any] = {
        "rates": [rate_nats / LN2],
        "iterations": 0,
        "trace_valid_length": 1,
        "status": str(problem.status),
        "converged": True,
        "stopped_on_nondecrease_guard": False,
        "cvx_solver": str(cvx_solver).upper(),
        "eps": float(cvx_eps),
        "solve_time": float(problem.solver_stats.solve_time or 0.0),
        "rate": rate_nats / LN2,
        "rate_nats": rate_nats,
        "objective_nats": objective,
        "objective_gap": abs(objective - rate_nats),
        "y_gap": y_gap,
        "kkt_dual_slack": dual_slack,
        "kkt_stationarity": stationarity,
        "degraded": True,
        "degradation_gap": min_eig,
        "rank": int(np.linalg.matrix_rank(Q, tol=1e-7 * max(1.0, float(np.abs(Q).max())))),
        "trace_power": float(np.real(np.trace(Q))),
        "per_antenna_power": None if per_antenna_power is None else list(map(float, per_antenna_power)),
    }
    model = reconstruct_parallel_model(H, G)
    trace.update(
        {
            "parallel": bool(model.parallel),
            "bob_gains": model.bob_gains,
            "eve_gains": model.eve_gains,
            "leakage_ratio": model.leakage_ratio,
        }
    )
    if model.parallel:
        _, reference = parallel_waterfilling(model.bob_gains, model.eve_gains, float(Pt))
        if np.isfinite(reference) and per_antenna_power is None:
            trace["reference_rate"] = float(reference)
            trace["reference_gap"] = float(abs(trace["rate"] - reference))
    return Q, trace


def _project_psd_trace(matrix: np.ndarray, Pt: float) -> np.ndarray:
    """Symmetrize, clip negative eigenvalues, then rescale the trace."""
    matrix = hermitian_np(matrix)
    values, vectors = np.linalg.eigh(matrix)
    values = np.clip(values.real, 0.0, None)
    projected = hermitian_np((vectors * values) @ vectors.conj().T)
    total = float(np.real(np.trace(projected)))
    if total > float(Pt) and total > 0.0:
        projected = projected * (float(Pt) / total)
    return hermitian_np(projected)


def _kkt_residual(X: np.ndarray, H: np.ndarray, G: np.ndarray, Pt: float) -> Tuple[float, float]:
    """Return ``min eig(mu I - grad f)`` and ``||(grad f - mu I) X||_F + power gap``.

    ``mu`` is the largest eigenvalue of the gradient, which is the multiplier of
    ``tr(X) <= P`` for the concave objective on the PSD cone.
    """
    n_t = H.shape[1]
    grad = hermitian_np(
        H.conj().T @ np.linalg.solve(np.eye(H.shape[0]) + H @ X @ H.conj().T, H)
        - G.conj().T @ np.linalg.solve(np.eye(G.shape[0]) + G @ X @ G.conj().T, G)
    )
    mu = float(np.max(np.linalg.eigvalsh(grad)))
    dual_slack = float(np.min(np.linalg.eigvalsh(hermitian_np(mu * np.eye(n_t) - grad))))
    stationarity = float(np.linalg.norm(hermitian_np(grad @ X - mu * X), "fro"))
    power_gap = max(0.0, float(np.real(np.trace(X))) - float(Pt))
    return dual_slack, stationarity + power_gap


# --------------------------------------------------------------------------- general fallback


def solve_general_sca(
    H: np.ndarray,
    G: np.ndarray,
    Pt: float,
    max_iter: int = 100,
    tol: float = 1e-6,
    cvx_eps: float = 1e-7,
    cvx_max_iters: int = 20000,
    verbose: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """DC/SCA fallback for non-degraded pairs, same ``(Q, trace)`` contract.

    Linearizes the concave Eve term as ``logdet(I + G Q G^H) <= tr(C_k Q) + c_k``
    with ``C_k = G^H (I + G Q_k G^H)^{-1} G`` and solves the convex minorant.
    Convergence is to a stationary point, not to the global optimum.
    """
    H = np.asarray(H, dtype=np.complex128)
    G = np.asarray(G, dtype=np.complex128)
    n_t, n_r = H.shape[1], H.shape[0]
    kwargs = _solver_kwargs("SCS", cvx_eps, cvx_max_iters)

    Q = (float(Pt) / n_t) * np.eye(n_t, dtype=np.complex128)
    rates = [secrecy_rate_np(H, G, Q)]
    status = "max_iter"

    X_var = cp.Variable((n_t, n_t), hermitian=True)
    C_param = cp.Parameter((n_t, n_t), complex=True)
    bob = np.eye(n_r, dtype=np.complex128) + H @ X_var @ H.conj().T
    objective = cp.Maximize((cp.real(cp.log_det(bob)) - cp.real(cp.trace(C_param @ X_var))) / LN2)
    problem = cp.Problem(objective, [X_var >> 0, cp.real(cp.trace(X_var)) <= float(Pt)])

    for _ in range(int(max_iter)):
        covariance = np.eye(G.shape[0], dtype=np.complex128) + G @ Q @ G.conj().T
        C_param.value = hermitian_np(G.conj().T @ np.linalg.solve(hermitian_np(covariance), G))
        X_var.value = Q
        problem.solve(**kwargs, verbose=verbose)
        if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or X_var.value is None:
            status = "solver_failed:{}".format(problem.status)
            break
        candidate = _project_psd_trace(X_var.value, float(Pt))
        candidate_rate = secrecy_rate_np(H, G, candidate)
        if candidate_rate + 1e-7 < rates[-1]:
            status = "stopped_on_nondecrease_guard"
            break
        Q = candidate
        rates.append(candidate_rate)
        status = "max_iter"
        if abs(rates[-1] - rates[-2]) <= float(tol):
            status = "converged"
            break

    return hermitian_np(Q), {
        "rates": rates,
        "iterations": len(rates) - 1,
        "trace_valid_length": len(rates),
        "status": status,
        "converged": status == "converged",
        "stopped_on_nondecrease_guard": status == "stopped_on_nondecrease_guard",
        "cvx_solver": "SCS",
        "eps": float(cvx_eps),
        "solve_time": float(problem.solver_stats.solve_time or 0.0),
        "rate": rates[-1],
        "rate_nats": rates[-1] * LN2,
        "degraded": is_degraded(H, G),
        "degradation_gap": degradation_gap(H, G),
    }


# --------------------------------------------------------------------------- interface


def _to_complex_numpy(value: Any) -> np.ndarray:
    """Accept numpy arrays or torch tensors, as ``_to_complex_tensor`` does."""
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.complex128)


def _scaled_channels(H: Any, G: Any, sigma_d: float, sigma_e: float) -> Tuple[np.ndarray, np.ndarray]:
    """Divide by the noise levels exactly as ``mm.run_mm`` / ``pgd.run_pgd`` do."""
    if not np.isfinite(float(sigma_d)) or float(sigma_d) <= 0:
        raise ValueError("sigma_d must be positive and finite")
    if not np.isfinite(float(sigma_e)) or float(sigma_e) <= 0:
        raise ValueError("sigma_e must be positive and finite")
    return _to_complex_numpy(H) / float(sigma_d), _to_complex_numpy(G) / float(sigma_e)


def numpy_sdp(
    H: Any,
    G: Any,
    Pt: float,
    max_iter: int = 100,
    tol: float = 1e-6,
    cvx_solver: str = "SCS",
    cvx_eps: float = 1e-6,
    cvx_max_iters: int = 20000,
    sigma_d: float = 1.0,
    sigma_e: float = 1.0,
    per_antenna_power: Optional[np.ndarray] = None,
    on_non_degraded: str = "error",
    return_trace: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """SDP solver in the ``numpy_mm`` / ``numpy_pgd`` format.

    Returns ``(Q, trace)`` with ``Q`` ``complex128`` and ``trace["rate"]``
    recomputed by ``secrecy_rate_np`` in bits/s/Hz. ``max_iter`` and ``tol`` are
    accepted for signature parity with the iterative solvers and recorded in the
    trace, the exact SDP needs a single solve.
    """
    H_s, G_s = _scaled_channels(H, G, sigma_d, sigma_e)
    Q, trace = solve_degraded_secrecy_sdp(
        H_s,
        G_s,
        Pt,
        cvx_solver=cvx_solver,
        cvx_eps=cvx_eps,
        cvx_max_iters=cvx_max_iters,
        per_antenna_power=per_antenna_power,
        on_non_degraded=on_non_degraded,
    )
    trace["rate"] = float(secrecy_rate_np(H_s, G_s, Q))
    trace["rates"] = [trace["rate"]] if not return_trace else trace["rates"]
    trace["trace_valid_length"] = len(trace["rates"])
    trace["sigma_d"] = float(sigma_d)
    trace["sigma_e"] = float(sigma_e)
    trace["max_iter"] = int(max_iter)
    trace["tol"] = float(tol)
    return Q, trace


@_torch_no_grad()
def run_sdp(
    H: Any,
    G: Any,
    Pt: float,
    max_iter: int = 100,
    tol: float = 1e-6,
    cvx_solver: str = "SCS",
    cvx_eps: float = 1e-6,
    cvx_max_iters: int = 20000,
    sigma_d: float = 1.0,
    sigma_e: float = 1.0,
    per_antenna_power: Optional[np.ndarray] = None,
    on_non_degraded: str = "error",
    return_trace: bool = False,
    device: Union[str, Any] = "cpu",
):
    """SDP solver in the ``run_mm`` / ``run_pgd`` format.

    Accepts numpy or torch inputs and returns ``(Q_torch complex64, trace)`` on
    ``device``. ``return_trace`` keeps the full ``rates`` list, whose length is
    one for the exact SDP.
    """
    Q, trace = numpy_sdp(
        H,
        G,
        Pt,
        max_iter=max_iter,
        tol=tol,
        cvx_solver=cvx_solver,
        cvx_eps=cvx_eps,
        cvx_max_iters=cvx_max_iters,
        sigma_d=sigma_d,
        sigma_e=sigma_e,
        per_antenna_power=per_antenna_power,
        on_non_degraded=on_non_degraded,
        return_trace=return_trace,
    )
    return _to_complex_tensor(Q, device), trace


@_torch_no_grad()
def solve_original_sdp(
    H: Any,
    G: Any,
    Pt: float,
    sigma_d: float = 1.0,
    sigma_e: float = 1.0,
    tol: float = 1e-6,
    max_iter: int = 100,
    device: Union[str, Any] = "cpu",
):
    """``solve_original_mmcf`` counterpart, returning ``(Q_torch, rate)``."""
    Q, trace = run_sdp(
        H,
        G,
        Pt,
        max_iter=max_iter,
        tol=tol,
        sigma_d=sigma_d,
        sigma_e=sigma_e,
        device=device,
    )
    return Q, float(trace["rate"])


def run_degraded_secrecy(H: Any, G: Any, Pt: float, **kwargs: Any):
    """Alias of :func:`numpy_sdp` that keeps the full trace (previous contract)."""
    kwargs.setdefault("return_trace", True)
    return numpy_sdp(H, G, Pt, **kwargs)


run_scs_secrecy = run_degraded_secrecy


@dataclass
class SDPSolverEvaluator:
    """Evaluator in the ``ProjectedGradientEvaluator`` format.

    ``__call__(H, G) -> (Q_numpy, trace)`` with ``trace["rate"]`` in bits/s/Hz.
    """

    Pt: float
    max_iter: int = 100
    tol: float = 1e-6
    cvx_solver: str = "SCS"
    cvx_eps: float = 1e-6
    cvx_max_iters: int = 20000
    sigma_d: float = 1.0
    sigma_e: float = 1.0
    per_antenna_power: Optional[np.ndarray] = None
    on_non_degraded: str = "error"

    def __call__(self, H: Any, G: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        return numpy_sdp(
            H,
            G,
            self.Pt,
            max_iter=self.max_iter,
            tol=self.tol,
            cvx_solver=self.cvx_solver,
            cvx_eps=self.cvx_eps,
            cvx_max_iters=self.cvx_max_iters,
            sigma_d=self.sigma_d,
            sigma_e=self.sigma_e,
            per_antenna_power=self.per_antenna_power,
            on_non_degraded=self.on_non_degraded,
        )


SCSSecrecyEvaluator = SDPSolverEvaluator


# --------------------------------------------------------------------------- demo


def cnormal(rng: np.random.Generator, shape: Tuple[int, ...]) -> np.ndarray:
    """CN(0, 1) samples with ``E[|z|^2] = 1``."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / math.sqrt(2.0)


def contraction_degraded_channel(
    rng: np.random.Generator, nt: int, nr: int, ne: int, rho: float
) -> Tuple[np.ndarray, np.ndarray]:
    """``He = rho * C Hb / ||C||_2`` with ``rho < 1``, so Delta >= 0 by construction."""
    H = cnormal(rng, (nr, nt))
    raw = cnormal(rng, (ne, nr))
    scale = float(np.linalg.svd(raw, compute_uv=False)[0])
    return H, float(rho) * raw @ H / max(scale, 1e-12)


def parallel_degraded_channel(
    rng: np.random.Generator, nt: int, nr: int, ne: int, beta: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Parallel (jointly diagonalizable) degraded pair with ``b_i = beta a_i``."""
    u = np.linalg.qr(cnormal(rng, (nr, nr)))[0]
    v = np.linalg.qr(cnormal(rng, (nt, nt)))[0]
    sh = np.sort(rng.uniform(0.5, 2.0, nt))[::-1]
    sg = math.sqrt(beta) * sh
    sg[max(ne, 0):] = 0.0
    return u[:, :nt] @ np.diag(sh) @ v.conj().T, u[:, :nt] @ np.diag(sg) @ v.conj().T


def run_reference_case() -> None:
    """Reproduce the arXiv:2012.05667 example, including the PAPC variant."""
    rng = np.random.default_rng(20261208)
    nt = nr = ne = 4
    pt = 1.0
    H, G = contraction_degraded_channel(rng, nt, nr, ne, 0.72)
    delta = degradation_matrix(H, G)
    print("=" * 78)
    print("CASE 1: contraction degraded channel, Nt=Nr=Ne=%d, P=%.2f, ||C||_2=0.72" % (nt, pt))
    print("=" * 78)
    print(" eig(Delta): min=%+.6e  max=%+.6e   (min >= 0 confirms degraded)"
          % (np.min(np.linalg.eigvalsh(delta)), np.max(np.linalg.eigvalsh(delta))))
    print()
    print("  solver     C_s (nat)      C_s (bit)   |obj-direct|  |Ygap|   t(s)  status")
    for solver in ("SCS", "MOSEK", "CLARABEL"):
        if solver not in cp.installed_solvers():
            print("  %-9s not installed" % solver)
            continue
        Q, trace = solve_degraded_secrecy_sdp(H, G, pt, cvx_solver=solver)
        print("  %-9s %12.8f  %11.8f  %10.2e  %7.1e  %5.2f  %s"
              % (solver, trace["objective_nats"], trace["rate"],
                 trace["objective_gap"], trace["y_gap"], trace["solve_time"], trace["status"]))
    print("  direct substitution gap, KKT: dual slack %.1e, stationarity %.1e"
          % (trace["kkt_dual_slack"], trace["kkt_stationarity"]))
    print()

    p_ant = np.array([0.35, 0.30, 0.25, 0.20])
    print(" joint SPC + per-antenna power (limits %s)" % np.array2string(p_ant, precision=2))
    for solver in ("SCS", "MOSEK"):
        if solver not in cp.installed_solvers():
            continue
        Q, trace = solve_degraded_secrecy_sdp(H, G, pt, cvx_solver=solver, per_antenna_power=p_ant)
        print("  %-9s C_s=%12.8f nat  diag(X*)=%s"
              % (solver, trace["objective_nats"],
                 np.array2string(np.diag(Q).real, precision=6)))
    print()


def run_parallel_case(beta: float = 0.1) -> None:
    rng = np.random.default_rng(20261208)
    nt, nr, ne = 4, 4, 2
    H, G = parallel_degraded_channel(rng, nt, nr, ne, beta)
    print("=" * 78)
    print("CASE 2: parallel degraded channel, Nt=Nr=%d, Ne=%d, beta=%.2f" % (nt, ne, beta))
    print("=" * 78)
    model = reconstruct_parallel_model(H, G)
    print(" parallel = %s, rank = %d, residual = %.1e" % (model.parallel, model.rank, model.residual))
    print("   mode :  |h|^2      |g|^2   |g|^2/|h|^2")
    for i, (a, b) in enumerate(zip(model.bob_gains, model.eve_gains)):
        print("    %2d  : %8.4f  %7.4f   %8.4f" % (i, a, b, model.leakage_ratio[i]))
    print()
    print("  P(dB)  R(iso)   R(SDP)   R(KKT)   |gap|     tr(X*)  rank")
    for p_db in (0, 5, 10, 15, 20):
        pt = 10.0 ** (p_db / 10.0)
        Q, trace = solve_degraded_secrecy_sdp(H, G, pt)
        q_iso = (pt / nt) * np.eye(nt, dtype=np.complex128)
        print("  %4d  %8.4f %8.4f %8.4f  %8.1e  %7.4f  %4d"
              % (p_db, secrecy_rate_np(H, G, q_iso), trace["rate"],
                 trace["reference_rate"], trace["reference_gap"],
                 trace["trace_power"], trace["rank"]))
    print()


def run_non_degraded_case() -> None:
    rng = np.random.default_rng(7)
    H = cnormal(rng, (4, 4))
    G = cnormal(rng, (2, 4))
    print("=" * 78)
    print("CASE 3: non-degraded pair, guard and SCA fallback")
    print("=" * 78)
    print(" lambda_min(Delta) = %+.4e" % degradation_gap(H, G))
    try:
        solve_degraded_secrecy_sdp(H, G, 10.0)
    except ValueError as exc:
        print(" guard raised: %s" % str(exc)[:96])
    Q, trace = solve_degraded_secrecy_sdp(H, G, 10.0, on_non_degraded="sca")
    print(" SCA fallback: rate=%.6f bit/s/Hz, iterations=%d, status=%s"
          % (trace["rate"], trace["iterations"], trace["status"]))
    print()


def run_interface_check() -> None:
    """Cross-check the four-layer API against mm / mmcf / sca / pgd."""
    from fixed_mimo.common.metrics import covariance_diagnostics
    from fixed_mimo.solvers.mm import numpy_mm
    from fixed_mimo.solvers.pgd import numpy_pgd
    from fixed_mimo.solvers.mmcf import run_mmcf
    from fixed_mimo.solvers.sca import run_sca

    rng = np.random.default_rng(11)
    H, G = contraction_degraded_channel(rng, 4, 4, 2, 0.55)
    pt = 10.0
    print("=" * 78)
    print("INTERFACE CHECK against fixed_mimo.solvers")
    print("=" * 78)

    Q, trace = numpy_sdp(H, G, pt, max_iter=100, tol=1e-4, return_trace=True)
    Q_mm, trace_mm = numpy_mm(H, G, pt, max_iter=100, tol=1e-6)
    Q_pgd, trace_pgd = numpy_pgd(H, G, pt, max_iter=100, tol=1e-5)
    Q_sca, trace_sca = run_sca(H, G, pt, max_iter=100, tol=1e-4)
    if torch is not None:
        Q_mmcf, trace_mmcf = run_mmcf(
            torch.as_tensor(H, dtype=torch.complex64),
            torch.as_tensor(G, dtype=torch.complex64),
            pt,
            max_iter=100,
            tol=1e-6,
        )
    else:  # pragma: no cover
        Q_mmcf, trace_mmcf = Q_mm, trace_mm

    shared = {"rates", "iterations", "converged", "status", "trace_valid_length", "rate"}
    print(" trace keys vs numpy_mm : %s" % sorted(shared & set(trace) & set(trace_mm)))
    print(" trace keys vs numpy_pgd: %s" % sorted(shared & set(trace) & set(trace_pgd)))
    print(" trace keys vs run_mmcf : %s" % sorted(shared & set(trace) & set(trace_mmcf)))
    print(" trace keys vs run_sca  : %s"
          % sorted(shared | {"cvx_solver", "stopped_on_nondecrease_guard"} & set(trace) & set(trace_sca)))
    print()
    print(" solver        rate (bit/s/Hz)   Q dtype      feasible")
    for name, rate_value, covariance in (
        ("numpy_sdp", trace["rate"], Q),
        ("numpy_mm", trace_mm["rate"], Q_mm),
        ("numpy_pgd", trace_pgd["rate"], Q_pgd),
        ("run_mmcf", None if torch is None else secrecy_rate_np(H, G, Q_mmcf.numpy()), Q_mmcf),
        ("run_sca", trace_sca["rates"][-1], Q_sca),
    ):
        diagnostics = covariance_diagnostics(np.asarray(covariance), pt)
        print(" %-12s %13s   %-12s %s"
              % (name, "n/a" if rate_value is None else "%.6f" % rate_value,
                 np.asarray(covariance).dtype, diagnostics["feasible"]))
    print(" project helper vs numpy_sdp rate: %.6f / %.6f" % (secrecy_rate_np(H, G, Q), trace["rate"]))
    print(" units: objective %.6f nat = %.6f bit" % (trace["objective_nats"], trace["rate_nats"] / LN2))
    print()

    Q_t, trace_t = run_sdp(H, G, pt, return_trace=False)
    print(" run_sdp          : Q=%s device=%s rates=%s" % (tuple(Q_t.shape), Q_t.device, trace_t["rates"]))
    Q_o, rate_o = solve_original_sdp(H, G, pt)
    print(" solve_original_sdp: Q=%s rate=%.6f (torch, matches solve_original_mmcf)"
          % (tuple(Q_o.shape), rate_o))
    evaluator = SDPSolverEvaluator(Pt=pt)
    Q_e, trace_e = evaluator(H, G)
    print(" SDPSolverEvaluator: rate=%.6f, keys=%d" % (trace_e["rate"], len(trace_e)))
    Q_s, trace_s = numpy_sdp(H, G / 2.0, pt)
    print(" sigma_e=2.0       : rate=%.6f (channels scaled like mm._run_original_mm)" % trace_s["rate"])
    print()


if __name__ == "__main__":
    run_reference_case()
    run_parallel_case()
    run_non_degraded_case()
    run_interface_check()
