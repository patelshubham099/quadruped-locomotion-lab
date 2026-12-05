"""Small helpers shared by the two force-distribution QPs (OSQP backend)."""

from __future__ import annotations

from typing import Any

import numpy as np
import osqp
from scipy import sparse

_SETTINGS = dict(verbose=False, polishing=False, eps_abs=1e-5, eps_rel=1e-5, max_iter=4000)


def friction_block(mu: float) -> np.ndarray:
    """Friction pyramid rows for one 3D force.

    fx - mu fz <= 0, fx + mu fz >= 0, fy - mu fz <= 0, fy + mu fz >= 0, fz in [lo, hi].
    """
    return np.array([[1.0, 0.0, -mu], [1.0, 0.0, mu], [0.0, 1.0, -mu], [0.0, 1.0, mu], [0.0, 0.0, 1.0]])


def friction_constraints(n_feet: int, mu: float) -> sparse.csc_matrix:
    """Block-diagonal friction pyramid for ``n_feet`` forces."""
    return sparse.csc_matrix(sparse.block_diag([sparse.csc_matrix(friction_block(mu))] * n_feet, format="csc"))


def friction_bounds(contact: np.ndarray, fz_min: float, fz_max: float) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = [], []
    for c in np.asarray(contact).ravel():
        cmax = fz_max if c else 0.0
        cmin = fz_min if c else 0.0
        lo += [-np.inf, 0.0, -np.inf, 0.0, cmin]
        hi += [0.0, np.inf, 0.0, np.inf, cmax]
    return np.array(lo), np.array(hi)


def _solve(solver: osqp.OSQP) -> Any:
    try:
        return solver.solve(raise_error=False)
    except TypeError:  # osqp < 1.0
        return solver.solve()


def _scaled(hess: np.ndarray, grad: np.ndarray) -> tuple[sparse.csc_matrix, np.ndarray]:
    scale = 1.0 / max(float(np.max(np.abs(np.diag(hess)))), 1e-12)
    return sparse.csc_matrix(sparse.triu(sparse.csc_matrix(hess * scale))), grad * scale


def solve_qp(
    hess: np.ndarray, grad: np.ndarray, a_con: sparse.csc_matrix, lo: np.ndarray, hi: np.ndarray
) -> np.ndarray | None:
    """Solve min 1/2 x'Hx + g'x s.t. lo <= A x <= hi with a fresh OSQP instance."""
    p_mat, q = _scaled(hess, grad)
    solver = osqp.OSQP()
    solver.setup(P=p_mat, q=q, A=a_con, l=lo, u=hi, **_SETTINGS)
    res = _solve(solver)
    if res.x is None or res.info.status_val not in (1, 2):
        return None
    return np.asarray(res.x)


class DenseQP:
    """OSQP problem of fixed size whose dense Hessian changes every solve (warm-started)."""

    def __init__(self, n: int, a_con: sparse.csc_matrix) -> None:
        self.n = n
        self._rows, self._cols = np.tril_indices(n)
        pattern = sparse.csc_matrix(sparse.triu(sparse.csc_matrix(np.ones((n, n)))))
        self.solver = osqp.OSQP()
        self.solver.setup(
            P=pattern,
            q=np.zeros(n),
            A=a_con,
            l=-np.inf * np.ones(a_con.shape[0]),
            u=np.inf * np.ones(a_con.shape[0]),
            warm_starting=True,
            **_SETTINGS,
        )

    def solve(self, hess: np.ndarray, grad: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray | None:
        scale = 1.0 / max(float(np.max(np.abs(np.diag(hess)))), 1e-12)
        px = hess[self._cols, self._rows] * scale
        self.solver.update(Px=px, q=grad * scale, l=lo, u=hi)
        res = _solve(self.solver)
        if res.x is None or res.info.status_val not in (1, 2):
            return None
        return np.asarray(res.x)
