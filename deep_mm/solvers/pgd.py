"""Accelerated projected-gradient baseline for MIMO wiretap covariance design.

This module ports ``Algorithm1.m`` and ``projectSPC.m`` from the Code Ocean
capsule for Mukherjee et al., "On the Optimality of the Stationary Solution of
Secrecy Rate Maximization for MIMO Wiretap Channel".  The implementation keeps
the MATLAB algorithm's backtracking and adaptive-momentum defaults while
adapting its initial point and numerical linear algebra to the fixed-MIMO
project.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Union

import numpy as np
import torch

from deep_mm.common.metrics import (
    hermitian_torch as make_hermitian,
    secrecy_rate_np,
    secrecy_rate_torch as secrecy_rate,
)


TensorLike = Union[np.ndarray, torch.Tensor]


def _to_complex_tensor(
    value: TensorLike, device: Union[torch.device, str] = "cpu"
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=torch.complex64)
    return torch.as_tensor(value, dtype=torch.complex64, device=device)


def _validate_inputs(H: torch.Tensor, G: torch.Tensor, Pt: float, max_iter: int) -> None:
    if H.ndim != 2 or G.ndim != 2:
        raise ValueError("H and G must be rank-two channel matrices")
    if H.shape[0] <= 0 or G.shape[0] <= 0 or H.shape[1] <= 0:
        raise ValueError("H and G must have positive dimensions")
    if H.shape[1] != G.shape[1]:
        raise ValueError("H and G must have compatible transmit dimensions")
    if not np.isfinite(float(Pt)) or float(Pt) <= 0:
        raise ValueError("Pt must be positive and finite")
    if int(max_iter) <= 0:
        raise ValueError("max_iter must be positive")


def _natural_logdet(matrix: torch.Tensor) -> torch.Tensor:
    sign, value = torch.linalg.slogdet(matrix)
    if torch.any(sign.real <= 0) or torch.any(~torch.isfinite(value.real)):
        raise FloatingPointError("log-det evaluation returned a non-positive value")
    return value.real


def _matlab_objective(
    H: torch.Tensor,
    G: torch.Tensor,
    Q: torch.Tensor,
    positive_part: bool = False,
) -> torch.Tensor:
    """Return the smooth natural-log difference used during optimization."""

    id_matrix = torch.eye(H.shape[0], dtype=H.dtype, device=H.device)
    ie_matrix = torch.eye(G.shape[0], dtype=G.dtype, device=G.device)
    bob = _natural_logdet(id_matrix + H @ Q @ H.mH)
    eve = _natural_logdet(ie_matrix + G @ Q @ G.mH)
    value = bob - eve
    return torch.relu(value) if positive_part else value


def pgd_gradient(H: torch.Tensor, G: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """Compute the closed-form secrecy-rate gradient in equation (4)."""

    if H.ndim != 2 or G.ndim != 2 or Q.ndim != 2:
        raise ValueError("H, G, and Q must be rank-two matrices")
    if H.shape[1] != G.shape[1] or Q.shape != (H.shape[1], H.shape[1]):
        raise ValueError("inconsistent H, G, and Q dimensions")
    id_matrix = torch.eye(H.shape[0], dtype=H.dtype, device=H.device)
    ie_matrix = torch.eye(G.shape[0], dtype=G.dtype, device=G.device)
    xd = id_matrix + H @ Q @ H.mH
    xe = ie_matrix + G @ Q @ G.mH
    legitimate = H.mH @ torch.linalg.solve(xd, H)
    eavesdropper = G.mH @ torch.linalg.solve(xe, G)
    return make_hermitian(legitimate - eavesdropper)


def _project_eigenvalues(eigenvalues: torch.Tensor, Pt: float) -> torch.Tensor:
    """Project a real eigenvalue vector onto the nonnegative trace ball."""

    values = torch.clamp(eigenvalues.real, min=0.0)
    total = float(values.sum().item())
    if total <= float(Pt):
        return values

    sorted_values = torch.sort(values, descending=True).values
    cumulative = torch.cumsum(sorted_values, dim=0)
    indices = torch.arange(1, values.numel() + 1, dtype=values.dtype, device=values.device)
    thresholds = (cumulative - float(Pt)) / indices
    active = sorted_values > thresholds
    if torch.any(active):
        last_active = int(torch.nonzero(active, as_tuple=False)[-1].item())
        threshold = thresholds[last_active]
    else:
        threshold = sorted_values[0] - float(Pt)
    return torch.relu(values - threshold)


def project_psd_trace(X: torch.Tensor, pt: float) -> torch.Tensor:
    """Project a Hermitian matrix onto ``{Q >= 0, trace(Q) <= pt}``."""

    if X.ndim != 2 or X.shape[0] != X.shape[1]:
        raise ValueError("X must be a square matrix")
    if not np.isfinite(float(pt)) or float(pt) <= 0:
        raise ValueError("pt must be positive and finite")
    X = make_hermitian(X)
    eigenvalues, vectors = torch.linalg.eigh(X)
    projected = _project_eigenvalues(eigenvalues, float(pt))
    result = (vectors * projected.to(dtype=vectors.dtype)) @ vectors.mH
    return make_hermitian(result)


def _is_feasible(Q: torch.Tensor, Pt: float, tol: float = 1e-5) -> bool:
    Q = make_hermitian(Q)
    eigenvalues = torch.linalg.eigvalsh(Q).real
    trace = torch.trace(Q).real
    return (
        bool(torch.isfinite(eigenvalues).all())
        and bool(torch.isfinite(trace))
        and float(eigenvalues.min().item()) >= -float(tol)
        and float(trace.item()) <= float(Pt) + float(tol)
    )


@torch.no_grad()
def run_pgd(
    H: TensorLike,
    G: TensorLike,
    Pt: float,
    max_iter: int = 100,
    tol: float = 1e-5,
    gamma_u: float = 2.0,
    beta0: float = 0.01,
    alpha0: float = 0.2,
    momentum_decay: float = 0.5,
    stop_window: int = 5,
    positive_part: bool = False,
    max_line_search: int = 100,
    return_trace: bool = False,
    device: Union[torch.device, str] = "cpu",
):
    """Run the Code Ocean accelerated projected-gradient method.

    The algorithm corresponds to the MATLAB variables ``P0``, ``mybeta``,
    ``myalpha``, ``t``, and ``gammau``; ``Pt`` follows the existing numerical
    solver interfaces in this project.
    """

    pt = Pt
    if not np.isfinite(float(tol)) or float(tol) < 0:
        raise ValueError("tol must be finite and non-negative")
    if not np.isfinite(float(gamma_u)) or float(gamma_u) <= 1:
        raise ValueError("gamma_u must be finite and greater than one")
    if not np.isfinite(float(beta0)) or float(beta0) <= 0:
        raise ValueError("beta0 must be positive and finite")
    if not np.isfinite(float(alpha0)) or float(alpha0) < 0:
        raise ValueError("alpha0 must be finite and non-negative")
    if not np.isfinite(float(momentum_decay)) or not 0 < float(momentum_decay) < 1:
        raise ValueError("momentum_decay must be in (0, 1)")
    if int(stop_window) <= 0:
        raise ValueError("stop_window must be positive")
    if int(max_line_search) <= 0:
        raise ValueError("max_line_search must be positive")

    H_t = _to_complex_tensor(H, device=device)
    G_t = _to_complex_tensor(G, device=device)
    _validate_inputs(H_t, G_t, pt, max_iter)
    nt = H_t.shape[1]
    Q_prev = (float(pt) / nt) * torch.eye(nt, dtype=H_t.dtype, device=H_t.device)
    Y = Q_prev.clone()
    beta = float(beta0)
    alpha = float(alpha0)
    rate_history = []
    objective_history = []
    line_search_history = []
    converged = False

    for _ in range(int(max_iter)):
        gradient = pgd_gradient(H_t, G_t, Y)
        line_search_steps = 0
        while True:
            X = project_psd_trace(Y + gradient / beta, float(pt))
            step = X - Y
            model = (
                _matlab_objective(H_t, G_t, Y, positive_part=positive_part)
                + torch.real(torch.trace(step @ gradient))
                - 0.5 * beta * torch.linalg.matrix_norm(step) ** 2
            )
            objective_x = _matlab_objective(H_t, G_t, X, positive_part=positive_part)
            if float(objective_x.item()) + 1e-12 >= float(model.item()):
                break
            beta *= float(gamma_u)
            line_search_steps += 1
            if line_search_steps >= int(max_line_search):
                raise RuntimeError("PGD backtracking line search did not terminate")
        beta = max(float(beta0), beta / float(gamma_u))

        V = make_hermitian(X + alpha * (X - Q_prev))
        v_feasible = _is_feasible(V, float(pt), tol=1e-6)
        objective_v = (
            _matlab_objective(H_t, G_t, V, positive_part=positive_part)
            if v_feasible
            else torch.tensor(float("-inf"), dtype=objective_x.dtype, device=objective_x.device)
        )
        if v_feasible and float(objective_v.item()) + 1e-12 >= float(objective_x.item()):
            Y_next = V
            alpha = min(alpha / float(momentum_decay), 1.0)
        else:
            Y_next = X
            alpha *= float(momentum_decay)

        Q_prev = X
        Y = Y_next
        objective_value = _matlab_objective(H_t, G_t, X, positive_part=positive_part)
        objective_history.append(float(objective_value.item()))
        rate_history.append(float(secrecy_rate(H_t, G_t, X).item()))
        line_search_history.append(int(line_search_steps))

        if len(objective_history) > int(stop_window):
            change = abs(objective_history[-1] - objective_history[-1 - int(stop_window)])
            if change <= float(tol):
                converged = True
                break

    Q = project_psd_trace(Q_prev, float(pt))
    rate = float(secrecy_rate(H_t, G_t, Q).item())
    if rate_history:
        rate_history[-1] = rate
    rates = rate_history if return_trace else [rate]
    trace: Dict[str, object] = {
        "rates": rates,
        "objective_values": objective_history if return_trace else [objective_history[-1]] if objective_history else [],
        "iterations": len(objective_history),
        "converged": converged,
        "status": "converged" if converged else "max_iter",
        "trace_valid_length": len(rates),
        "rate": rate,
        "beta": float(beta),
        "alpha": float(alpha),
        "line_search_steps": line_search_history if return_trace else (line_search_history[-1] if line_search_history else 0),
    }
    return Q, trace


def numpy_pgd(
    H: np.ndarray,
    G: np.ndarray,
    Pt: float,
    max_iter: int = 100,
    tol: float = 1e-5,
    gamma_u: float = 2.0,
    beta0: float = 0.01,
    alpha0: float = 0.2,
    momentum_decay: float = 0.5,
    stop_window: int = 5,
    positive_part: bool = False,
    return_trace: bool = False,
):
    """Return the PGD covariance in the evaluator's NumPy format."""

    Q_t, trace = run_pgd(
        H,
        G,
        Pt,
        max_iter=max_iter,
        tol=tol,
        gamma_u=gamma_u,
        beta0=beta0,
        alpha0=alpha0,
        momentum_decay=momentum_decay,
        stop_window=stop_window,
        positive_part=positive_part,
        return_trace=return_trace,
    )
    Q = Q_t.detach().cpu().numpy().astype(np.complex128, copy=False)
    trace["rate"] = float(secrecy_rate_np(H, G, Q))
    if not return_trace:
        trace["rates"] = [trace["rate"]]
        trace["trace_valid_length"] = 1
    return Q, trace


@dataclass
class ProjectedGradientEvaluator:
    Pt: float
    max_iter: int = 100
    tol: float = 1e-5
    gamma_u: float = 2.0
    beta0: float = 0.01
    alpha0: float = 0.2
    momentum_decay: float = 0.5
    stop_window: int = 5

    def __call__(self, H: np.ndarray, G: np.ndarray):
        return numpy_pgd(
            H,
            G,
            self.Pt,
            max_iter=self.max_iter,
            tol=self.tol,
            gamma_u=self.gamma_u,
            beta0=self.beta0,
            alpha0=self.alpha0,
            momentum_decay=self.momentum_decay,
        stop_window=self.stop_window,
        )
