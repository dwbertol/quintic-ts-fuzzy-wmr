"""Minimax repeated-handle quintic Bezier and cubic baseline trajectory planner.

Implements Section II of the paper:
- Cubic Bezier baseline (Jolly et al., 2009) with endpoint radius matching.
- Minimax repeated-handle quintic Bezier [P0, P1, P1, P2, P2, P3] + straight
  tail guaranteeing exact G2 zero-curvature continuity at P0 and P3.
- Fixed-point coupled linear-angular speed profile enforcing |v| <= v_max,
  |w| <= w_max, |a_t| <= a_t_max, and |dw/dt| <= a_r_max.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import differential_evolution, minimize

ArrayLike = np.ndarray | Sequence[float]


@dataclass
class BezierCurve:
    """Sampled planar Bezier curve and geometric properties."""

    x: np.ndarray
    y: np.ndarray
    k: np.ndarray
    ds: np.ndarray
    d: np.ndarray


@dataclass
class Trajectory:
    """Time-parameterized reference trajectory for the differential-drive WMR."""

    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    v: np.ndarray
    w: np.ndarray
    k: np.ndarray
    ds: np.ndarray
    time: np.ndarray
    dt: np.ndarray
    at: np.ndarray
    ar: np.ndarray
    handles: np.ndarray
    p0: np.ndarray
    p3: np.ndarray
    final_point: np.ndarray
    trajectory_mode: str = "quintic"
    junction_index: int = -1

    @property
    def duration(self) -> float:
        return float(self.time[-1])

    @property
    def main_length(self) -> float:
        """Arc length of the main Bezier segment from P0 to P3."""
        return float(np.sum(self.ds[: self.junction_index + 1]))

    @property
    def length(self) -> float:
        """Total arc length including the straight tail P3 -> Pf."""
        return float(np.sum(self.ds))

    def index_at(self, t: float) -> int:
        times = self.time
        n = times.size
        if t >= times[-1]:
            return n - 1
        i = int(np.searchsorted(times, t, side="left"))
        if i <= 0:
            return 0
        if i >= n:
            return n - 1
        if abs(times[i] - t) < abs(times[i - 1] - t):
            return i
        return i - 1

    def sample(self, t: float) -> tuple[float, float, float, float, float, int]:
        """Return (x, y, theta, v, w, stop) at time t (nearest sample)."""
        idx = self.index_at(t)
        stop = 1 if t >= self.time[-1] else 0
        return (
            float(self.x[idx]),
            float(self.y[idx]),
            float(self.theta[idx]),
            float(self.v[idx]),
            float(self.w[idx]),
            stop,
        )


def _u_grid(tic: float) -> np.ndarray:
    u = np.arange(0.0, 1.0 + 0.5 * tic, tic, dtype=float)
    if u.size == 0:
        u = np.array([0.0])
    if u[-1] > 1.0:
        u[-1] = 1.0
    return u


def _cubic_bezier(
    dist: ArrayLike, p0: ArrayLike, p3: ArrayLike, tic: float = 1e-4
) -> BezierCurve:
    p0 = np.asarray(p0, dtype=float).reshape(3)
    p3 = np.asarray(p3, dtype=float).reshape(3)
    dist = np.asarray(dist, dtype=float).reshape(2)

    u = _u_grid(tic)
    x1 = p0[0] + dist[0] * np.cos(p0[2])
    y1 = p0[1] + dist[0] * np.sin(p0[2])
    x2 = p3[0] - dist[1] * np.cos(p3[2])
    y2 = p3[1] - dist[1] * np.sin(p3[2])

    x = (
        u**3 * p3[0]
        + 3.0 * (1.0 - u) * u**2 * x2
        + 3.0 * (1.0 - u) ** 2 * u * x1
        + (1.0 - u) ** 3 * p0[0]
    )
    y = (
        u**3 * p3[1]
        + 3.0 * (1.0 - u) * u**2 * y2
        + 3.0 * (1.0 - u) ** 2 * u * y1
        + (1.0 - u) ** 3 * p0[1]
    )
    xd = (
        3.0 * u**2 * p3[0]
        + (6.0 * u - 9.0 * u**2) * x2
        + (9.0 * u**2 - 12.0 * u + 3.0) * x1
        + (-3.0 * u**2 + 6.0 * u - 3.0) * p0[0]
    )
    xdd = (
        6.0 * u * p3[0]
        + (6.0 - 18.0 * u) * x2
        + (18.0 * u - 12.0) * x1
        + (6.0 - 6.0 * u) * p0[0]
    )
    yd = (
        3.0 * u**2 * p3[1]
        + (6.0 * u - 9.0 * u**2) * y2
        + (9.0 * u**2 - 12.0 * u + 3.0) * y1
        + (-3.0 * u**2 + 6.0 * u - 3.0) * p0[1]
    )
    ydd = (
        6.0 * u * p3[1]
        + (6.0 - 18.0 * u) * y2
        + (18.0 * u - 12.0) * y1
        + (6.0 - 6.0 * u) * p0[1]
    )

    speed = np.hypot(xd, yd)
    k = np.divide(
        xd * ydd - yd * xdd, speed**3, out=np.zeros_like(u), where=speed > 0.0
    )
    ds = np.zeros_like(u)
    ds[1:] = np.hypot(np.diff(x), np.diff(y))
    return BezierCurve(x=x, y=y, k=k, ds=ds, d=np.cumsum(ds))


def _bezier_from_control(control: ArrayLike, tic: float = 1e-4) -> BezierCurve:
    points = np.asarray(control, dtype=float).reshape(-1, 2)
    degree = points.shape[0] - 1
    u = _u_grid(tic)
    if u[-1] < 1.0:
        u = np.append(u, 1.0)

    def evaluate(pts: np.ndarray, deg: int) -> np.ndarray:
        vals = np.zeros((u.size, 2), dtype=float)
        for i in range(deg + 1):
            basis = math.comb(deg, i) * (1.0 - u) ** (deg - i) * u**i
            vals += basis[:, None] * pts[i]
        return vals

    pos = evaluate(points, degree)
    vel = degree * evaluate(np.diff(points, axis=0), degree - 1)
    acc = (
        degree
        * (degree - 1)
        * evaluate(np.diff(points, n=2, axis=0), degree - 2)
        if degree >= 2
        else np.zeros_like(pos)
    )
    speed = np.hypot(vel[:, 0], vel[:, 1])
    k = np.divide(
        vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0],
        speed**3,
        out=np.zeros_like(speed),
        where=speed > 0.0,
    )
    ds = np.zeros_like(speed)
    ds[1:] = np.hypot(np.diff(pos[:, 0]), np.diff(pos[:, 1]))
    return BezierCurve(x=pos[:, 0], y=pos[:, 1], k=k, ds=ds, d=np.cumsum(ds))


def _quintic_control(
    p0: np.ndarray, p3: np.ndarray, d1: float, d2: float
) -> np.ndarray:
    t0 = np.array([math.cos(float(p0[2])), math.sin(float(p0[2]))])
    t3 = np.array([math.cos(float(p3[2])), math.sin(float(p3[2]))])
    p1 = p0[:2] + d1 * t0
    p2 = p3[:2] - d2 * t3
    return np.array([p0[:2], p1, p1, p2, p2, p3[:2]], dtype=float)


def _quintic_max_curvature(control: np.ndarray, samples: int = 2001) -> float:
    u = np.linspace(0.0, 1.0, samples)

    def evaluate(pts: np.ndarray, deg: int) -> np.ndarray:
        out = np.zeros((u.size, 2), dtype=float)
        for i in range(deg + 1):
            basis = math.comb(deg, i) * (1.0 - u) ** (deg - i) * u**i
            out += basis[:, None] * pts[i]
        return out

    vel = 5.0 * evaluate(np.diff(control, axis=0), 4)
    acc = 20.0 * evaluate(np.diff(control, n=2, axis=0), 3)
    speed = np.hypot(vel[:, 0], vel[:, 1])
    if np.any(speed <= 0.0):
        return float("inf")
    k = (vel[:, 0] * acc[:, 1] - vel[:, 1] * acc[:, 0]) / speed**3
    return float(np.max(np.abs(k)))


def _minimax_quintic_handles(p0: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Solve Eq. (3): argmin_{d1, d2 > 0} max_lambda |kappa(lambda; d1, d2)|."""
    scale = float(np.hypot(p3[0] - p0[0], p3[1] - p0[1]))

    def objective(handles: np.ndarray) -> float:
        d1, d2 = float(handles[0]), float(handles[1])
        if d1 <= 1e-6 * scale or d2 <= 1e-6 * scale:
            return 1e12
        return _quintic_max_curvature(_quintic_control(p0, p3, d1, d2))

    grid = scale * np.geomspace(0.05, 2.0, 40)
    vals = np.array([objective(np.array([d, d])) for d in grid])
    best_sym = float(grid[int(np.argmin(vals))])
    starts = (
        np.array([best_sym, best_sym]),
        np.array([0.7 * best_sym, 1.4 * best_sym]),
        np.array([1.4 * best_sym, 0.7 * best_sym]),
    )
    best: tuple[float, np.ndarray] | None = None
    for start in starts:
        res = minimize(
            objective,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-6 * scale, "fatol": 1e-10, "maxiter": 4000},
        )
        x = np.asarray(res.x, dtype=float)
        val = float(res.fun)
        if x[0] > 0.0 and x[1] > 0.0 and (best is None or val < best[0]):
            best = (val, x)
    assert best is not None
    return best[1]


def _cubic_endpoint_objective(
    dist: ArrayLike, p0: np.ndarray, p3: np.ndarray, radius: float
) -> float:
    d = np.asarray(dist, dtype=float).reshape(2)
    g0, h0 = p3[0] - p0[0], p3[1] - p0[1]
    g1 = g2 = 2.0 * np.sin(p0[2] - p3[2])
    h1 = 2.0 * (h0 * np.cos(p0[2]) - g0 * np.sin(p0[2]))
    h2 = 2.0 * (g0 * np.sin(p3[2]) - h0 * np.cos(p3[2]))
    den1, den2 = h1 + d[1] * g1, h2 + d[0] * g2
    if abs(den1) < 1e-12 or abs(den2) < 1e-12:
        return 1e12
    rop = 3.0 * d[0] ** 2 / den1
    ros = 3.0 * d[1] ** 2 / den2
    val = max(abs(radius - abs(rop)), abs(radius - abs(ros)))
    return float(val) if np.isfinite(val) else 1e12


def _solve_cubic_handles(
    p0: np.ndarray, p3: np.ndarray, radius: float, seed: int = 0
) -> np.ndarray:
    bounds = [(0.0, 1e4), (0.0, 1e4)]
    obj = lambda x: _cubic_endpoint_objective(x, p0, p3, radius)
    g_res = differential_evolution(
        obj, bounds, seed=seed, tol=1e-10, maxiter=1000, popsize=20,
        polish=False, updating="immediate", workers=1,
    )
    l_res = minimize(
        obj, g_res.x, method="Nelder-Mead",
        options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 10_000},
    )
    if l_res.success and l_res.fun <= g_res.fun:
        return np.asarray(l_res.x, dtype=float)
    return np.asarray(g_res.x, dtype=float)


def _speed_pass_original(
    limit: np.ndarray, ds: np.ndarray, vi: float, vf: float, atmax: float
) -> np.ndarray:
    n = limit.size
    vf_arr = np.empty(n)
    vr_arr = np.empty(n)
    vf_arr[0] = vi
    vr_arr[-1] = vf
    for i in range(n - 1):
        vf_arr[i + 1] = min(limit[i], math.sqrt(vf_arr[i] ** 2 + 2.0 * atmax * ds[i + 1]))
    for i in range(n - 1, 0, -1):
        vr_arr[i - 1] = min(limit[i], math.sqrt(vr_arr[i] ** 2 + 2.0 * atmax * ds[i]))
    return np.minimum(vf_arr, vr_arr)


def _speed_pass_consistent(
    limit: np.ndarray, ds: np.ndarray, vi: float, vf: float, atmax: float
) -> np.ndarray:
    n = limit.size
    lim = np.maximum(np.asarray(limit, dtype=float), 0.0)
    vf_arr = np.empty(n)
    vr_arr = np.empty(n)
    vf_arr[0] = min(float(vi), float(lim[0]))
    for i in range(1, n):
        vf_arr[i] = min(
            float(lim[i]), math.sqrt(vf_arr[i - 1] ** 2 + 2.0 * atmax * float(ds[i]))
        )
    vr_arr[-1] = min(float(vf), float(lim[-1]))
    for i in range(n - 2, -1, -1):
        vr_arr[i] = min(
            float(lim[i]), math.sqrt(vr_arr[i + 1] ** 2 + 2.0 * atmax * float(ds[i + 1]))
        )
    return np.minimum(vf_arr, vr_arr)


def _time_steps_midpoint(v: np.ndarray, ds: np.ndarray) -> np.ndarray:
    dt = np.zeros_like(ds)
    avg = 0.5 * (v[1:] + v[:-1])
    ok = avg > 1e-12
    dt[1:][ok] = ds[1:][ok] / avg[ok]
    return dt


def _angular_envelope(
    w: np.ndarray, dt: np.ndarray, armax: float, w0: float, wf: float
) -> np.ndarray:
    n = w.size
    a = np.abs(w)
    f = np.empty(n)
    r = np.empty(n)
    f[0] = min(float(a[0]), abs(float(w0)))
    for i in range(1, n):
        f[i] = min(float(a[i]), f[i - 1] + armax * float(dt[i]))
    r[-1] = min(float(a[-1]), abs(float(wf)))
    for i in range(n - 2, -1, -1):
        r[i] = min(float(a[i]), r[i + 1] + armax * float(dt[i + 1]))
    return np.minimum(f, r)


def _coupled_speed_profile(
    limit: np.ndarray,
    ds: np.ndarray,
    k: np.ndarray,
    vi: float,
    vf: float,
    atmax: float,
    armax: float,
    *,
    max_iter: int = 20,
    tol: float = 1e-10,
) -> np.ndarray:
    """Fixed-point coupled linear-angular speed profile (Section II-B)."""
    ak = np.abs(k)
    curved = ak > 1e-9
    v = _speed_pass_consistent(limit, ds, vi, vf, atmax)
    w0, wf = float(k[0] * vi), float(k[-1] * vf)
    for _ in range(max_iter):
        dt = _time_steps_midpoint(v, ds)
        cap = _angular_envelope(k * v, dt, armax, w0, wf)
        merged = limit.copy()
        merged[curved] = np.minimum(merged[curved], cap[curved] / ak[curved])
        v_new = _speed_pass_consistent(merged, ds, vi, vf, atmax)
        err = float(np.max(np.abs(v_new - v)))
        v = v_new
        if err <= tol:
            break
    return v


def build_trajectory(
    p0: ArrayLike = (0.0, 0.0, 0.0),
    p3: ArrayLike = (-2.0, -8.0, 0.0),
    final_point: ArrayLike = (2.0, -8.0, 0.0),
    *,
    vi: float = 0.0,
    vf: float = 0.0,
    l: float = 0.66,
    vmax: float = 0.46,
    wmax: float = 1.9,
    atmax: float = 0.9,
    tic: float = 1e-4,
    trajectory_mode: str = "quintic",
    seed: int = 0,
) -> Trajectory:
    """Build either the proposed 'quintic' or baseline 'original' trajectory."""
    p0_arr = np.asarray(p0, dtype=float).reshape(3)
    p3_arr = np.asarray(p3, dtype=float).reshape(3)
    pf_arr = np.asarray(final_point, dtype=float).reshape(3)
    if trajectory_mode not in ("quintic", "original"):
        raise ValueError(f"trajectory_mode must be 'quintic' or 'original', got {trajectory_mode!r}")

    armax = vmax * wmax
    tail = _cubic_bezier((1.0, 1.0), p3_arr, pf_arr, tic)

    if trajectory_mode == "original":
        handles = _solve_cubic_handles(p0_arr, p3_arr, 20.0 * l, seed=seed)
        main = _cubic_bezier(handles, p0_arr, p3_arr, tic)
        x = np.concatenate([main.x, tail.x])
        y = np.concatenate([main.y, tail.y])
        k = np.concatenate([main.k, tail.k])
        ds = np.concatenate([main.ds, tail.ds])
    else:
        handles = _minimax_quintic_handles(p0_arr, p3_arr)
        ctrl = _quintic_control(p0_arr, p3_arr, float(handles[0]), float(handles[1]))
        main = _bezier_from_control(ctrl, tic=tic)
        x = np.concatenate([main.x, tail.x[1:]])
        y = np.concatenate([main.y, tail.y[1:]])
        k = np.concatenate([main.k, np.zeros(tail.x.size - 1)])
        ds = np.concatenate([main.ds, tail.ds[1:]])

    junc = main.x.size - 1
    n = x.size
    ak = np.abs(k)
    limit = np.full(n, vmax)
    curved = ak > 0.0
    limit[curved] = np.minimum(
        limit[curved], np.minimum(wmax / ak[curved], np.sqrt(armax / ak[curved]))
    )

    if trajectory_mode == "original":
        v = _speed_pass_original(limit, ds, vi, vf, atmax)
        w = v * k
        time = np.empty(n)
        dt = np.zeros(n)
        time[0] = 0.0
        for i in range(1, n):
            dt[i] = ds[i] / v[i] if v[i] != 0.0 else 0.0
            time[i] = time[i - 1] + dt[i]
        theta = np.empty(n)
        at = np.zeros(n)
        ar = np.zeros(n)
        theta[0] = p0_arr[2]
        for i in range(1, n):
            theta[i] = theta[i - 1] + w[i] * dt[i]
            if dt[i] != 0.0:
                at[i - 1] = (v[i] - v[i - 1]) / dt[i]
                ar[i - 1] = (w[i] - w[i - 1]) / dt[i]
        dt[-1] = dt[-2]
        time[-1] = time[-2]
        theta[-1] = theta[-2] + w[-1] * dt[-1]
        at[-1] = at[-2]
        ar[-1] = ar[-2]
    else:
        v = _coupled_speed_profile(limit, ds, k, vi, vf, atmax, armax)
        w = v * k
        dt = _time_steps_midpoint(v, ds)
        time = np.zeros(n)
        time[1:] = np.cumsum(dt[1:])
        theta = np.empty(n)
        at = np.zeros(n)
        ar = np.zeros(n)
        theta[0] = p0_arr[2]
        for i in range(1, n):
            theta[i] = theta[i - 1] + 0.5 * (w[i] + w[i - 1]) * dt[i]
            if dt[i] != 0.0:
                at[i - 1] = (v[i] - v[i - 1]) / dt[i]
                ar[i - 1] = (w[i] - w[i - 1]) / dt[i]
        if n > 1:
            at[-1] = at[-2]
            ar[-1] = ar[-2]

    return Trajectory(
        x=x, y=y, theta=theta, v=v, w=w, k=k, ds=ds, time=time, dt=dt,
        at=at, ar=ar, handles=handles, p0=p0_arr, p3=p3_arr,
        final_point=pf_arr, trajectory_mode=trajectory_mode, junction_index=junc,
    )
