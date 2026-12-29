"""CVXPY/CLARABEL LMI gain synthesis for all controllers in the paper.

Implements Equations (8)-(13) of the paper:
- FF-4 (4 rules, 2 states)
- Aug-1 (8 rules, 4 states)
- Aug-2R / Aug-2IR (4 rules, 6/8 states, S-procedure robust for |theta_dot| <= 1.9)
- Aug-2C / Aug-2IC (8 rules, 6/8 states, yaw-rate-coupled for |theta_dot| <= 1.9)
- Guechi / Guechi-I (16 rules, 3/5 states, body-frame error model)
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .controllers import GUECHI_PREMISE_BOUNDS
from .embedded_gains import TB4_TPMAX

FOUR_RULE_PAIRS = ((0, 1), (0, 2), (1, 3), (2, 3))
EIGHT_RULE_PAIRS = (
    (0, 1), (0, 2), (0, 4), (0, 5), (0, 6),
    (1, 3), (1, 4), (1, 5), (1, 7),
    (2, 3), (2, 4), (2, 6), (2, 7),
    (3, 5), (3, 6), (3, 7),
    (4, 5), (4, 6),
    (5, 7),
    (6, 7),
)
GUECHI_I_STATE_SCALE = (0.1, 0.1, 0.2, 0.1, 0.1)


def _b2_matrices(d: float = 0.1) -> tuple[np.ndarray, ...]:
    return (
        np.array([[-1.0, d], [-1.0, -d]]),
        np.array([[-1.0, -d], [1.0, -d]]),
        np.array([[1.0, d], [-1.0, d]]),
        np.array([[1.0, -d], [1.0, d]]),
    )


def _solve_pairwise_lmi(
    A: tuple[np.ndarray, ...],
    B: tuple[np.ndarray, ...],
    pairs: tuple[tuple[int, int], ...],
    alpha: float,
    x0: np.ndarray,
    *,
    mu: float = 10.0,
    mu_squared: bool = True,
    s_proc_tpmax: float | None = None,
    reg: float = 1e-7,
) -> tuple[np.ndarray, ...] | None:
    """Shared solver for pairwise-slack PDC LMIs (Eqs. 9-11 & Eq. 13)."""
    import cvxpy as cp

    nr = len(A)
    n = A[0].shape[0]
    x0_arr = np.asarray(x0, dtype=float).reshape(n)
    mu_blk = (float(mu) ** 2 if mu_squared else float(mu)) * np.eye(2)

    X = cp.Variable((n, n), symmetric=True)
    M = [cp.Variable((2, n)) for _ in range(nr)]
    Y = {(i, j): cp.Variable((n, n), symmetric=True) for i in range(nr) for j in range(i, nr)}

    constraints: list = [
        X >> reg * np.eye(n),
        cp.bmat([[np.array([[1.0]]), x0_arr.reshape(1, n)], [x0_arr.reshape(n, 1), X]]) >> 0,
    ]
    for i in range(nr):
        constraints.append(cp.bmat([[X, M[i].T], [M[i], mu_blk]]) >> 0)

    if s_proc_tpmax is None:
        for i in range(nr):
            lhs = X @ A[i].T + A[i] @ X - M[i].T @ B[i].T - B[i] @ M[i] + 2.0 * alpha * X
            constraints.append(Y[(i, i)] - lhs >> reg * np.eye(n))
        for i, j in pairs:
            lhs = (
                X @ A[i].T + A[i] @ X + X @ A[j].T + A[j] @ X
                - M[j].T @ B[i].T - B[i] @ M[j] - M[i].T @ B[j].T - B[j] @ M[i]
                + 4.0 * alpha * X
            )
            constraints.append(2.0 * Y[(i, j)] - lhs >> reg * np.eye(n))
    else:
        D = np.zeros((n, 2))
        D[0:2, 0:2] = np.eye(2)
        E = np.zeros((2, n))
        E[0:2, 0:2] = float(s_proc_tpmax) * np.eye(2)
        eps = cp.Variable(pos=True)
        constraints.append(eps >= 1e-6)
        for i in range(nr):
            base = (
                X @ A[i].T + A[i] @ X - M[i].T @ B[i].T - B[i] @ M[i]
                + 2.0 * alpha * X - Y[(i, i)]
            )
            lmi = cp.bmat([[base + eps * (D @ D.T), (E @ X).T], [E @ X, -eps * np.eye(2)]])
            constraints.append(lmi << -reg * np.eye(n + 2))
        for i, j in pairs:
            base = (
                X @ A[i].T + A[i] @ X + X @ A[j].T + A[j] @ X
                - M[j].T @ B[i].T - B[i] @ M[j] - M[i].T @ B[j].T - B[j] @ M[i]
                + 4.0 * alpha * X - 2.0 * Y[(i, j)]
            )
            lmi = cp.bmat([[base + 2.0 * eps * (D @ D.T), (E @ X).T], [E @ X, -0.5 * eps * np.eye(2)]])
            constraints.append(lmi << -reg * np.eye(n + 2))

    blocks = [[Y[(min(i, j), max(i, j))] for j in range(nr)] for i in range(nr)]
    constraints.append(cp.bmat(blocks) << -reg * np.eye(n * nr))

    prob = cp.Problem(cp.Minimize(0), constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate") or X.value is None:
        return None
    Xv = 0.5 * (np.asarray(X.value, dtype=float) + np.asarray(X.value, dtype=float).T)
    if np.linalg.eigvalsh(Xv)[0] <= 0.0:
        return None
    try:
        Xinv = np.linalg.inv(Xv)
    except np.linalg.LinAlgError:
        return None
    gains = tuple(np.asarray(m.value, dtype=float) @ Xinv for m in M)
    if not all(np.all(np.isfinite(g)) for g in gains):
        return None
    return gains


def _bisect(
    design_fn: Callable[[float], tuple[np.ndarray, ...] | None],
    *,
    alpha0: float = 10.0,
    alpha_cap: float = 5.0,
    tol: float = 1e-4,
    max_iter: int = 80,
) -> tuple[float, tuple[np.ndarray, ...] | None]:
    lo = 0.0
    hi: float | None = None
    alpha = min(float(alpha0), float(alpha_cap))
    best_alpha = 0.0
    best = None
    failures = 0
    for _ in range(max_iter):
        g = design_fn(alpha)
        if g is not None:
            best_alpha = alpha
            lo = alpha
            best = g
            failures = 0
            if lo >= alpha_cap:
                break
        else:
            hi = alpha
            failures += 1
            if failures >= 20:
                break
        if hi is not None and hi - lo < tol:
            break
        alpha = min(lo * 2.0, alpha_cap) if hi is None else 0.5 * (lo + hi)
        if hi is None and alpha == lo:
            break
    return best_alpha, best


# ---------------------------------------------------------------------------
# Individual controller LMI synthesizers
# ---------------------------------------------------------------------------
def design_ff4(alpha: float, d: float = 0.1, mu: float = 10.0) -> tuple[np.ndarray, ...] | None:
    """FF-4: 4-rule global-frame feed-forward PDC (Section III-D)."""
    import cvxpy as cp

    B = _b2_matrices(d)
    reg = 1e-9
    q0 = np.array([0.05, 0.05])
    X = cp.Variable((2, 2), symmetric=True)
    Y = cp.Variable((2, 2), symmetric=True)
    M = [cp.Variable((2, 2)) for _ in range(4)]
    constraints = [
        X >> reg * np.eye(2),
        Y >> 0,
        cp.bmat([[np.array([[1.0]]), q0.reshape(1, 2)], [q0.reshape(2, 1), X]]) >> 0,
    ]
    for i in range(4):
        constraints.append(cp.bmat([[X, M[i].T], [M[i], mu * np.eye(2)]]) >> 0)
        constraints.append(M[i].T @ B[i].T + B[i] @ M[i] - 3.0 * Y - 2.0 * alpha * X >> reg * np.eye(2))
    for i, j in FOUR_RULE_PAIRS:
        constraints.append(
            2.0 * Y + M[j].T @ B[i].T + B[i] @ M[j] + M[i].T @ B[j].T + B[j] @ M[i]
            - 4.0 * alpha * X >> reg * np.eye(2)
        )
    prob = cp.Problem(cp.Minimize(sum(cp.sum_squares(m) for m in M)), constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate") or X.value is None:
        return None
    Xv = 0.5 * (np.asarray(X.value, dtype=float) + np.asarray(X.value, dtype=float).T)
    Xinv = np.linalg.inv(Xv)
    return tuple(np.asarray(m.value, dtype=float) @ Xinv for m in M)


def design_aug1(
    alpha: float, d: float = 0.1, tpmax: float = TB4_TPMAX, mu: float = 10.0
) -> tuple[np.ndarray, ...] | None:
    """Aug-1: 8-rule first-order augmented PDC (Section III-E)."""
    B2 = _b2_matrices(d)
    A, B = [], []
    for i in range(8):
        s = 1.0 if i < 4 else -1.0
        a_m = np.zeros((4, 4))
        a_m[:2, :2] = [[0.0, s * tpmax], [-s * tpmax, 0.0]]
        a_m[2:, :2] = -np.eye(2)
        b_m = np.zeros((4, 2))
        b_m[:2, :] = B2[i % 4]
        A.append(a_m)
        B.append(b_m)
    x0 = np.array([0.0, 0.0, 0.05, -0.05])
    return _solve_pairwise_lmi(
        tuple(A), tuple(B), EIGHT_RULE_PAIRS, alpha, x0,
        mu=mu, mu_squared=True, reg=1e-7,
    )


def design_aug2_robust(
    alpha: float, d: float = 0.1, tpmax: float = TB4_TPMAX, mu: float = 10.0
) -> tuple[np.ndarray, ...] | None:
    """Aug-2R: 4-rule S-procedure robust 2nd-order augmented LMI (Eq. 13)."""
    B2 = _b2_matrices(d)
    a0 = np.zeros((6, 6))
    a0[2:4, 4:6] = np.eye(2)
    a0[4:6, 0:2] = -np.eye(2)
    A = tuple(a0.copy() for _ in range(4))
    B = tuple(np.vstack([B2[i], np.zeros((4, 2))]) for i in range(4))
    x0 = np.array([0.0, 0.0, 0.05, -0.05, 0.0, 0.0])
    return _solve_pairwise_lmi(A, B, FOUR_RULE_PAIRS, alpha, x0, mu=mu, s_proc_tpmax=tpmax)


def design_aug2_coupled(
    alpha: float, d: float = 0.1, tpmax: float = TB4_TPMAX, mu: float = 10.0
) -> tuple[np.ndarray, ...] | None:
    """Aug-2C: 8-rule yaw-rate-coupled 2nd-order augmented LMI."""
    B2 = _b2_matrices(d)
    A, B = [], []
    for i in range(8):
        s = 1.0 if i < 4 else -1.0
        a_m = np.zeros((6, 6))
        a_m[0:2, 0:2] = [[0.0, s * tpmax], [-s * tpmax, 0.0]]
        a_m[2:4, 4:6] = np.eye(2)
        a_m[4:6, 0:2] = -np.eye(2)
        b_m = np.zeros((6, 2))
        b_m[0:2, :] = B2[i % 4]
        A.append(a_m)
        B.append(b_m)
    x0 = np.array([0.0, 0.0, 0.05, -0.05, 0.0, 0.0])
    return _solve_pairwise_lmi(tuple(A), tuple(B), EIGHT_RULE_PAIRS, alpha, x0, mu=mu)


def design_aug2i_robust(
    alpha: float, d: float = 0.1, tpmax: float = TB4_TPMAX, mu: float = 10.0
) -> tuple[np.ndarray, ...] | None:
    """Aug-2IR: 4-rule S-procedure robust 2nd-order integral LMI (Eq. 13)."""
    B2 = _b2_matrices(d)
    a0 = np.zeros((8, 8))
    a0[2:4, 4:6] = np.eye(2)
    a0[4:6, 6:8] = np.eye(2)
    a0[6:8, 0:2] = -np.eye(2)
    A = tuple(a0.copy() for _ in range(4))
    B = tuple(np.vstack([B2[i], np.zeros((6, 2))]) for i in range(4))
    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.05, -0.05, 0.0, 0.0])
    return _solve_pairwise_lmi(A, B, FOUR_RULE_PAIRS, alpha, x0, mu=mu, s_proc_tpmax=tpmax)


def design_aug2i_coupled(
    alpha: float, d: float = 0.1, tpmax: float = TB4_TPMAX, mu: float = 10.0
) -> tuple[np.ndarray, ...] | None:
    """Aug-2IC: 8-rule yaw-rate-coupled 2nd-order integral LMI."""
    B2 = _b2_matrices(d)
    A, B = [], []
    for i in range(8):
        s = 1.0 if i < 4 else -1.0
        a_m = np.zeros((8, 8))
        a_m[0:2, 0:2] = [[0.0, s * tpmax], [-s * tpmax, 0.0]]
        a_m[2:4, 4:6] = np.eye(2)
        a_m[4:6, 6:8] = np.eye(2)
        a_m[6:8, 0:2] = -np.eye(2)
        b_m = np.zeros((8, 2))
        b_m[0:2, :] = B2[i % 4]
        A.append(a_m)
        B.append(b_m)
    x0 = np.array([0.0, 0.0, 0.0, 0.0, 0.05, -0.05, 0.0, 0.0])
    return _solve_pairwise_lmi(tuple(A), tuple(B), EIGHT_RULE_PAIRS, alpha, x0, mu=mu)


def _guechi_matrices(integral: bool) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    n = 5 if integral else 3
    a_list, b_list = [], []
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d_idx in range(2):
                    z1 = GUECHI_PREMISE_BOUNDS[0][a]
                    z2 = GUECHI_PREMISE_BOUNDS[1][b]
                    z3 = GUECHI_PREMISE_BOUNDS[2][c]
                    z4 = GUECHI_PREMISE_BOUNDS[3][d_idx]
                    am = np.zeros((n, n))
                    am[0:3, 0:3] = [[0.0, z1, 0.0], [-z1, 0.0, z2], [0.0, 0.0, 0.0]]
                    if integral:
                        am[3, 0] = 1.0
                        am[4, 1] = 1.0
                    bm = np.zeros((n, 2))
                    bm[0:3, 0:2] = [[-1.0, z3], [0.0, -z4], [0.0, -1.0]]
                    a_list.append(am)
                    b_list.append(bm)
    return tuple(a_list), tuple(b_list)


def design_guechi(alpha: float, mu: float = 10.0) -> tuple[np.ndarray, ...] | None:
    """Guechi: 16-rule 3-state body-frame error-model LMI (Section III-C)."""
    import cvxpy as cp

    A, B = _guechi_matrices(integral=False)
    nr, n, reg = 16, 3, 1e-7
    x0 = np.array([0.05, -0.05, 0.0])
    X = cp.Variable((n, n), symmetric=True)
    M = [cp.Variable((2, n)) for _ in range(nr)]
    constraints = [
        X >> reg * np.eye(n),
        cp.bmat([[np.array([[1.0]]), x0.reshape(1, n)], [x0.reshape(n, 1), X]]) >> 0,
    ]
    for i in range(nr):
        constraints.append(cp.bmat([[X, M[i].T], [M[i], (mu**2) * np.eye(2)]]) >> 0)
        constraints.append(X @ A[i].T + A[i] @ X - M[i].T @ B[i].T - B[i] @ M[i] + 2.0 * alpha * X << -reg * np.eye(n))
        for j in range(i + 1, nr):
            g_ij = (
                X @ A[i].T + A[i] @ X + X @ A[j].T + A[j] @ X
                - M[j].T @ B[i].T - B[i] @ M[j] - M[i].T @ B[j].T - B[j] @ M[i]
                + 4.0 * alpha * X
            )
            constraints.append(g_ij << -reg * np.eye(n))
    prob = cp.Problem(cp.Minimize(0), constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate") or X.value is None:
        return None
    Xv = 0.5 * (np.asarray(X.value, dtype=float) + np.asarray(X.value, dtype=float).T)
    if np.linalg.eigvalsh(Xv)[0] <= 0.0:
        return None
    Xinv = np.linalg.inv(Xv)
    return tuple(np.asarray(m.value, dtype=float) @ Xinv for m in M)


def design_guechi_i(alpha: float = 0.0, mu: float = 10.0) -> tuple[np.ndarray, ...] | None:
    """Guechi-I: 16-rule 5-state body-frame integral LMI with diagonal scaling."""
    import cvxpy as cp

    A, B = _guechi_matrices(integral=True)
    scale = np.asarray(GUECHI_I_STATE_SCALE, dtype=float)
    s_mat, s_inv = np.diag(scale), np.diag(1.0 / scale)
    As = [s_inv @ a @ s_mat for a in A]
    Bs = [s_inv @ b for b in B]
    nr, n, reg = 16, 5, 1e-7
    x0_s = np.array([0.05, -0.05, 0.0, 0.0, 0.0]) / scale
    X = cp.Variable((n, n), symmetric=True)
    M = [cp.Variable((2, n)) for _ in range(nr)]
    constraints = [
        X >> reg * np.eye(n),
        cp.bmat([[np.array([[1.0]]), x0_s.reshape(1, n)], [x0_s.reshape(n, 1), X]]) >> 0,
    ]
    for i in range(nr):
        constraints.append(cp.bmat([[X, M[i].T], [M[i], (mu**2) * np.eye(2)]]) >> 0)
        constraints.append(As[i] @ X + X @ As[i].T - Bs[i] @ M[i] - M[i].T @ Bs[i].T + 2.0 * alpha * X << -reg * np.eye(n))
        for j in range(i + 1, nr):
            cross = (
                As[i] @ X + X @ As[i].T + As[j] @ X + X @ As[j].T
                - Bs[i] @ M[j] - M[j].T @ Bs[i].T - Bs[j] @ M[i] - M[i].T @ Bs[j].T
            ) / 2.0 + 2.0 * alpha * X
            constraints.append(cross << -reg * np.eye(n))
    prob = cp.Problem(cp.Minimize(0), constraints)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate") or X.value is None:
        return None
    Xv = 0.5 * (np.asarray(X.value, dtype=float) + np.asarray(X.value, dtype=float).T)
    if np.linalg.eigvalsh(Xv)[0] <= 0.0:
        return None
    Xinv = np.linalg.inv(Xv)
    return tuple((np.asarray(m.value, dtype=float) @ Xinv) @ s_inv for m in M)


def synthesize_all_gains(
    d: float = 0.1, *, verbose: bool = True
) -> tuple[dict[str, tuple[np.ndarray, ...]], dict[str, float]]:
    """Re-synthesize all 8 controller gain sets via CVXPY/CLARABEL bisection."""
    gains_map: dict[str, tuple[np.ndarray, ...]] = {}
    alphas_map: dict[str, float] = {}

    specs = [
        ("Guechi", lambda: _bisect(lambda a: design_guechi(a), alpha0=10.0, alpha_cap=5.0)),
        ("Guechi-I", lambda: (0.0, design_guechi_i(0.0))),
        ("FF-4", lambda: _bisect(lambda a: design_ff4(a, d=d), alpha0=10.0, alpha_cap=10.0)),
        ("Aug-1", lambda: _bisect(lambda a: design_aug1(a, d=d), alpha0=5.0, alpha_cap=10.0)),
        ("Aug-2R", lambda: _bisect(lambda a: design_aug2_robust(a, d=d), alpha0=10.0, alpha_cap=5.0)),
        ("Aug-2C", lambda: _bisect(lambda a: design_aug2_coupled(a, d=d), alpha0=10.0, alpha_cap=5.0)),
        ("Aug-2IR", lambda: _bisect(lambda a: design_aug2i_robust(a, d=d), alpha0=10.0, alpha_cap=5.0)),
        ("Aug-2IC", lambda: _bisect(lambda a: design_aug2i_coupled(a, d=d), alpha0=10.0, alpha_cap=5.0)),
    ]
    for name, fn in specs:
        if verbose:
            print(f"  Synthesizing {name} ...", flush=True)
        alpha, gains = fn()
        if gains is None:
            raise RuntimeError(f"LMI synthesis failed for {name}")
        gains_map[name] = gains
        alphas_map[name] = float(alpha)
        if verbose:
            print(f"    -> feasible alpha_max = {alpha:.6f}")
    return gains_map, alphas_map


def synthesize_mu100_augmented_gains(
    d: float = 0.1,
    tpmax: float = TB4_TPMAX,
    mu: float = 100.0,
    *,
    verbose: bool = True,
) -> tuple[dict[str, tuple[np.ndarray, ...]], dict[str, float]]:
    """Synthesize high-gain augmented LMI sets (mu=100) unlocked by anti-windup."""
    gains_map: dict[str, tuple[np.ndarray, ...]] = {}
    alphas_map: dict[str, float] = {}

    specs = [
        ("Aug-1", lambda: _bisect(lambda a: design_aug1(a, d=d, tpmax=tpmax, mu=mu), alpha_cap=10.0, tol=1e-3, max_iter=30)),
        ("Aug-2R", lambda: _bisect(lambda a: design_aug2_robust(a, d=d, tpmax=tpmax, mu=mu), alpha_cap=10.0, tol=1e-3, max_iter=30)),
        ("Aug-2C", lambda: _bisect(lambda a: design_aug2_coupled(a, d=d, tpmax=tpmax, mu=mu), alpha_cap=10.0, tol=1e-3, max_iter=30)),
        ("Aug-2IR", lambda: _bisect(lambda a: design_aug2i_robust(a, d=d, tpmax=tpmax, mu=mu), alpha_cap=10.0, tol=1e-3, max_iter=30)),
        ("Aug-2IC", lambda: _bisect(lambda a: design_aug2i_coupled(a, d=d, tpmax=tpmax, mu=mu), alpha_cap=10.0, tol=1e-3, max_iter=30)),
    ]
    for name, fn in specs:
        if verbose:
            print(f"  Synthesizing {name} (mu={mu:g}) ...", flush=True)
        alpha, gains = fn()
        if gains is None:
            raise RuntimeError(f"LMI synthesis failed for {name} (mu={mu:g})")
        gains_map[name] = gains
        alphas_map[name] = float(alpha)
        if verbose:
            print(f"    -> feasible alpha_max = {alpha:.6f}")
    return gains_map, alphas_map
