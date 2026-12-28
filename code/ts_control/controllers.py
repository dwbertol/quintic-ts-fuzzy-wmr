"""Takagi-Sugeno fuzzy PDC tracking controllers and kinematics helpers.

Implements the eight controllers benchmarked in Sections III-V of the paper:
- Guechi, Guechi-I: 16-rule body-frame error-model baselines (Guechi et al.)
- FF-4: 4-rule global-frame feed-forward PDC
- Aug-1: 8-rule first-order feed-forward-free augmented PDC
- Aug-2R, Aug-2C: 4-rule robust / 8-rule yaw-rate-coupled 2nd-order augmented
- Aug-2IR, Aug-2IC: integral extensions of Aug-2R and Aug-2C
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .embedded_gains import (
    DEFAULT_GAINS_MAP,
    DEFAULT_GUECHI_I_AW_GAIN,
    TB4_TPMAX,
)

ArrayLike = np.ndarray | Sequence[float]

CONTROLLER_NAMES: tuple[str, ...] = (
    "Guechi",
    "Guechi-I",
    "FF-4",
    "Aug-1",
    "Aug-2R",
    "Aug-2C",
    "Aug-2IR",
    "Aug-2IC",
)
SECOND_ORDER_CONTROLLERS: tuple[str, ...] = ("Aug-2R", "Aug-2C", "Aug-2IR", "Aug-2IC")

GUECHI_PREMISE_BOUNDS = (
    (-4.5749, 4.5749),  # z1 = omega_r
    (0.0197, 2.0),      # z2 = v_r sinc(e_theta)
    (-0.1, 0.1),        # z3 = e_y
    (-0.1, 0.1),        # z4 = e_x
)


# ---------------------------------------------------------------------------
# Differential-drive kinematics helpers (Eq. 6)
# ---------------------------------------------------------------------------
def body_matrix_xy(theta: float, d: float = 0.1) -> np.ndarray:
    """Return B_xy(theta, d) mapping [v, w] -> [x_dot, y_dot]."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -d * s], [s, d * c]], dtype=float)


def body_velocity_from_xy(
    theta: float, qpr_xy: ArrayLike, d: float = 0.1
) -> np.ndarray:
    """Analytical inverse B_xy(theta, d)^-1 qpr_xy."""
    xy = np.asarray(qpr_xy, dtype=float).reshape(2)
    c, s = np.cos(theta), np.sin(theta)
    return np.array(
        [c * float(xy[0]) + s * float(xy[1]), (-s * float(xy[0]) + c * float(xy[1])) / float(d)],
        dtype=float,
    )


def body_to_wheel(radius: float, half_track: float, u: ArrayLike) -> np.ndarray:
    """Convert body velocity [v, w] to wheel angular speeds [phi_r_dot, phi_l_dot].

    Implements phi_dot = [(v + a*w)/r, (v - a*w)/r] where ``half_track`` is a.
    """
    p = np.asarray(u, dtype=float).reshape(2)
    return np.array(
        [[1.0 / radius, half_track / radius], [1.0 / radius, -half_track / radius]],
        dtype=float,
    ) @ p


# ---------------------------------------------------------------------------
# T-S fuzzy membership weights
# ---------------------------------------------------------------------------
def spatial_weights(theta: float) -> np.ndarray:
    """4 normalized weights for z = [cos(theta), sin(theta)] in [-1, 1]^2."""
    z1, z2 = np.cos(theta), np.sin(theta)
    m1 = (1.0 - z1) / 2.0
    m2 = 1.0 - m1
    n1 = (1.0 - z2) / 2.0
    n2 = 1.0 - n1
    w = np.array([m1 * n1, m1 * n2, m2 * n1, m2 * n2], dtype=float)
    tot = w.sum()
    return np.full(4, 0.25) if tot == 0.0 else w / tot


def yaw_spatial_weights(theta: float, theta_dot: float, tpmax: float) -> np.ndarray:
    """8 normalized weights for (theta, theta_dot) with |theta_dot| <= tpmax."""
    z1, z2 = np.cos(theta), np.sin(theta)
    g1 = (tpmax - theta_dot) / (2.0 * tpmax)
    g2 = (theta_dot + tpmax) / (2.0 * tpmax)
    if g1 > 1.0:
        g1, g2 = 1.0, 0.0
    elif g1 < 0.0:
        g1, g2 = 0.0, 1.0
    m1 = (1.0 - z1) / 2.0
    m2 = 1.0 - m1
    n1 = (1.0 - z2) / 2.0
    n2 = 1.0 - n1
    w = np.array(
        [
            g1 * m1 * n1, g1 * m1 * n2, g1 * m2 * n1, g1 * m2 * n2,
            g2 * m1 * n1, g2 * m1 * n2, g2 * m2 * n1, g2 * m2 * n2,
        ],
        dtype=float,
    )
    tot = w.sum()
    return np.full(8, 0.125) if tot == 0.0 else w / tot


def guechi_weights(
    omega_r: float, v_r: float, e_theta: float, e_x: float, e_y: float
) -> np.ndarray:
    """16 tensor-product weights for z = [w_r, v_r sinc(e_theta), e_y, e_x]."""
    eth = float(e_theta)
    sinc = float(np.sin(eth) / eth) if abs(eth) > 1e-8 else 1.0
    vals = (float(omega_r), float(v_r) * sinc, float(e_y), float(e_x))
    pairs: list[tuple[float, float]] = []
    for (lo, hi), val in zip(GUECHI_PREMISE_BOUNDS, vals):
        w_lo = float(np.clip((hi - val) / (hi - lo), 0.0, 1.0))
        pairs.append((w_lo, 1.0 - w_lo))
    weights = np.empty(16, dtype=float)
    idx = 0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                for d_idx in range(2):
                    weights[idx] = pairs[0][a] * pairs[1][b] * pairs[2][c] * pairs[3][d_idx]
                    idx += 1
    tot = float(weights.sum())
    return np.full(16, 1.0 / 16.0) if not np.isfinite(tot) or abs(tot) < 1e-30 else weights / tot


# ---------------------------------------------------------------------------
# Double-integrator anti-windup (Eq. 14)
# ---------------------------------------------------------------------------
def apply_double_integrator_antiwindup(
    u_raw: np.ndarray,
    velocity_dot: np.ndarray,
    acc_dot: np.ndarray,
    v_max: float,
    w_max: float,
    k_aw: float = 10.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Back-calculation + directional conditional clamping for (u_acc -> u)."""
    limits = np.array([float(v_max), float(w_max)], dtype=float)
    u_sat = np.clip(u_raw, -limits, limits)
    sat_err = u_sat - u_raw
    v_dot = np.asarray(velocity_dot, dtype=float).copy()
    a_dot = np.asarray(acc_dot, dtype=float).copy()
    saturated = False
    for ch in range(2):
        if abs(sat_err[ch]) > 0.0:
            saturated = True
            v_dot[ch] += k_aw * sat_err[ch]
        if (u_raw[ch] >= limits[ch] and v_dot[ch] > 0.0) or (
            u_raw[ch] <= -limits[ch] and v_dot[ch] < 0.0
        ):
            v_dot[ch] = 0.0
            saturated = True
        if (u_raw[ch] >= limits[ch] and a_dot[ch] > 0.0) or (
            u_raw[ch] <= -limits[ch] and a_dot[ch] < 0.0
        ):
            a_dot[ch] = -k_aw * velocity_dot[ch] if abs(velocity_dot[ch]) > 0.0 else 0.0
            saturated = True
    return v_dot, a_dot, saturated


# ---------------------------------------------------------------------------
# Controller classes
# ---------------------------------------------------------------------------
@dataclass
class FF4Controller:
    """Minimalist 4-rule global-frame feed-forward PDC (Section III-D)."""

    gains: tuple[np.ndarray, ...]
    d: float = 0.1
    requires_qp: bool = False
    requires_qpp: bool = False
    extra_state_size: int = 0
    limit_output: bool = False
    v_max: float = 0.48
    w_max: float = 1.90

    def __post_init__(self) -> None:
        self._stack = np.stack([np.asarray(g, dtype=float) for g in self.gains], axis=0)

    def control(self, q: ArrayLike, qpr: ArrayLike, error: ArrayLike, **_) -> np.ndarray:
        th = float(q[2])
        ff = body_velocity_from_xy(th, np.asarray(qpr, dtype=float)[:2], self.d)
        x = np.asarray(error, dtype=float).ravel()[:2]
        h = spatial_weights(th)
        fz = np.zeros(2)
        for hi, fi in zip(h, self.gains):
            fz -= hi * (np.asarray(fi, dtype=float) @ x)
        return ff - fz


@dataclass
class Aug1Controller:
    """8-rule first-order feed-forward-free augmented PDC (Section III-E).

    The PDC output is the body-velocity derivative u_dot, integrated once to
    produce the applied body velocity u (extra_state_size = 2) with optional
    back-calculation and conditional-clamping anti-windup.
    """

    gains: tuple[np.ndarray, ...]
    d: float = 0.1
    tpmax: float = TB4_TPMAX
    requires_qp: bool = True
    requires_qpp: bool = True
    extra_state_size: int = 2
    limit_output: bool = False
    v_max: float = 0.48
    w_max: float = 1.90

    def __post_init__(self) -> None:
        self._stack = np.stack([np.asarray(g, dtype=float) for g in self.gains], axis=0)
        self._last_u_dot = np.zeros(2, dtype=float)

    def control(
        self,
        q: ArrayLike,
        qpr: ArrayLike,
        error: ArrayLike,
        qp: ArrayLike | None = None,
        qpp: ArrayLike | None = None,
        controller_extra: ArrayLike | None = None,
    ) -> np.ndarray:
        del qpr, qpp
        qp_arr = np.asarray(qp, dtype=float).ravel()
        err_arr = np.asarray(error, dtype=float).ravel()
        x = np.array([qp_arr[0], qp_arr[1], err_arr[0], err_arr[1]], dtype=float)
        h = yaw_spatial_weights(float(q[2]), float(qp_arr[2]), self.tpmax)
        H = np.zeros((2, 4))
        for hi, Fi in zip(h, self.gains):
            H += hi * Fi
        self._last_u_dot = -(H @ x)
        u = np.asarray(controller_extra, dtype=float).ravel()[:2].copy()
        return u

    def extra_derivative(
        self, qp: ArrayLike, extra: ArrayLike, dt: float, error: ArrayLike | None = None
    ) -> np.ndarray:
        del qp, dt, error
        u_raw = np.asarray(extra, dtype=float).ravel()[:2]
        u_dot = self._last_u_dot.copy()
        if self.limit_output:
            limits = np.array([float(self.v_max), float(self.w_max)], dtype=float)
            u_sat = np.clip(u_raw, -limits, limits)
            u_dot = u_dot + 10.0 * (u_sat - u_raw)
            for ch in range(2):
                if (u_raw[ch] >= limits[ch] and u_dot[ch] > 0.0) or (
                    u_raw[ch] <= -limits[ch] and u_dot[ch] < 0.0
                ):
                    u_dot[ch] = 0.0
        return u_dot


@dataclass
class Aug2Controller:
    """Second-order feed-forward-free augmented PDC (Aug-2R / Aug-2C)."""

    gains: tuple[np.ndarray, ...]
    d: float = 0.1
    yaw_coupled: bool = False
    tpmax: float = TB4_TPMAX
    requires_qp: bool = True
    requires_qpp: bool = True
    extra_state_size: int = 6
    limit_output: bool = False
    v_max: float = 0.48
    w_max: float = 1.90

    def __post_init__(self) -> None:
        self._stack = np.stack([np.asarray(g, dtype=float) for g in self.gains], axis=0)
        self._last_u_ddot = np.zeros(2, dtype=float)

    def control(
        self,
        q: ArrayLike,
        qpr: ArrayLike,
        error: ArrayLike,
        qp: ArrayLike,
        qpp: ArrayLike,
        controller_extra: ArrayLike,
    ) -> np.ndarray:
        th = float(q[2])
        qp_arr = np.asarray(qp, dtype=float).ravel()
        qpp_arr = np.asarray(qpp, dtype=float).ravel()
        err_arr = np.asarray(error, dtype=float).ravel()
        ep = np.asarray(qpr, dtype=float).ravel()[:2] - qp_arr[:2]
        x = np.array([qpp_arr[0], qpp_arr[1], err_arr[0], err_arr[1], ep[0], ep[1]], dtype=float)
        h = yaw_spatial_weights(th, float(qp_arr[2]), self.tpmax) if self.yaw_coupled else spatial_weights(th)
        H = np.zeros((2, 6))
        for hi, Fi in zip(h, self.gains):
            H += hi * Fi
        self._last_u_ddot = -(H @ x)
        return np.asarray(controller_extra, dtype=float)[4:6].copy()

    def extra_derivative(
        self, qp: ArrayLike, extra: ArrayLike, dt: float, error: ArrayLike | None = None
    ) -> np.ndarray:
        del error
        ex = np.asarray(extra, dtype=float).ravel()
        filter_dot = (np.asarray(qp, dtype=float).ravel()[:2] - ex[:2]) / float(dt)
        acc_dot = self._last_u_ddot.copy()
        vel_dot = ex[2:4].copy()
        if self.limit_output:
            vel_dot, acc_dot, _ = apply_double_integrator_antiwindup(
                ex[4:6], vel_dot, acc_dot, self.v_max, self.w_max
            )
        return np.concatenate([filter_dot, acc_dot, vel_dot])


@dataclass
class Aug2IController:
    """Second-order integral augmented PDC (Aug-2IR / Aug-2IC)."""

    gains: tuple[np.ndarray, ...]
    d: float = 0.1
    yaw_coupled: bool = False
    tpmax: float = TB4_TPMAX
    requires_qp: bool = True
    requires_qpp: bool = True
    extra_state_size: int = 8
    limit_output: bool = False
    v_max: float = 0.48
    w_max: float = 1.90

    def __post_init__(self) -> None:
        self._stack = np.stack([np.asarray(g, dtype=float) for g in self.gains], axis=0)
        self._last_u_ddot = np.zeros(2, dtype=float)

    def control(
        self,
        q: ArrayLike,
        qpr: ArrayLike,
        error: ArrayLike,
        qp: ArrayLike,
        qpp: ArrayLike,
        controller_extra: ArrayLike,
    ) -> np.ndarray:
        th = float(q[2])
        ex = np.asarray(controller_extra, dtype=float).ravel()
        qp_arr = np.asarray(qp, dtype=float).ravel()
        qpp_arr = np.asarray(qpp, dtype=float).ravel()
        err_arr = np.asarray(error, dtype=float).ravel()
        ep = np.asarray(qpr, dtype=float).ravel()[:2] - qp_arr[:2]
        ie = ex[6:8]
        x = np.array(
            [qpp_arr[0], qpp_arr[1], ie[0], ie[1], err_arr[0], err_arr[1], ep[0], ep[1]],
            dtype=float,
        )
        h = yaw_spatial_weights(th, float(qp_arr[2]), self.tpmax) if self.yaw_coupled else spatial_weights(th)
        H = np.zeros((2, 8))
        for hi, Fi in zip(h, self.gains):
            H += hi * Fi
        self._last_u_ddot = -(H @ x)
        return ex[4:6].copy()

    def extra_derivative(
        self, qp: ArrayLike, extra: ArrayLike, dt: float, error: ArrayLike | None = None
    ) -> np.ndarray:
        ex = np.asarray(extra, dtype=float).ravel()
        filter_dot = (np.asarray(qp, dtype=float).ravel()[:2] - ex[:2]) / float(dt)
        acc_dot = self._last_u_ddot.copy()
        vel_dot = ex[2:4].copy()
        saturated = False
        if self.limit_output:
            vel_dot, acc_dot, saturated = apply_double_integrator_antiwindup(
                ex[4:6], vel_dot, acc_dot, self.v_max, self.w_max
            )
        ie_dot = np.zeros(2) if (error is None or saturated) else np.asarray(error, dtype=float).ravel()[:2]
        return np.concatenate([filter_dot, acc_dot, vel_dot, ie_dot])


@dataclass
class GuechiController:
    """16-rule body-frame error-model baseline (Guechi et al., 2010)."""

    gains: tuple[np.ndarray, ...]
    d: float = 0.1
    v_limit: float = 0.48
    w_limit: float = 1.90
    requires_qp: bool = False
    requires_qpp: bool = False
    extra_state_size: int = 0

    def __post_init__(self) -> None:
        self._stack = np.stack([np.asarray(g, dtype=float) for g in self.gains], axis=0)

    def control(self, q: ArrayLike, qpr: ArrayLike, error: ArrayLike, **_) -> np.ndarray:
        th = float(q[2])
        err = np.asarray(error, dtype=float).reshape(3)
        c, s = float(np.cos(th)), float(np.sin(th))
        ex = c * float(err[0]) + s * float(err[1])
        ey = -s * float(err[0]) + c * float(err[1])
        eth = float(np.arctan2(np.sin(err[2]), np.cos(err[2])))
        u_ref = body_velocity_from_xy(th + eth, np.asarray(qpr, dtype=float)[:2], self.d)
        v_r, w_r = float(u_ref[0]), float(u_ref[1])
        h = guechi_weights(w_r, v_r, eth, ex, ey)
        H = np.tensordot(h, self._stack, axes=(0, 0))
        u_ff = np.array([v_r * float(np.cos(eth)), w_r], dtype=float)
        u_raw = u_ff - (H @ np.array([ex, ey, eth], dtype=float))
        return np.array(
            [float(np.clip(u_raw[0], -self.v_limit, self.v_limit)),
             float(np.clip(u_raw[1], -self.w_limit, self.w_limit))],
            dtype=float,
        )


@dataclass
class GuechiIController:
    """16-rule body-frame error-model + integral action and static anti-windup."""

    gains: tuple[np.ndarray, ...]
    d: float = 0.1
    v_limit: float = 0.48
    w_limit: float = 1.90
    e_aw: np.ndarray = field(default_factory=lambda: DEFAULT_GUECHI_I_AW_GAIN.copy())
    velocity_gain: float = 1.0
    angular_velocity_gain: float = 1.0
    requires_qp: bool = True
    requires_qpp: bool = True
    extra_state_size: int = 4

    def __post_init__(self) -> None:
        self._stack = np.stack([np.asarray(g, dtype=float) for g in self.gains], axis=0)
        self._last_e_body = np.zeros(3, dtype=float)
        self._last_phi = np.zeros(2, dtype=float)

    def control(
        self,
        q: ArrayLike,
        qpr: ArrayLike,
        error: ArrayLike,
        qp: ArrayLike | None = None,
        qpp: ArrayLike | None = None,
        controller_extra: ArrayLike | None = None,
    ) -> np.ndarray:
        del qpp
        th = float(q[2])
        err = np.asarray(error, dtype=float).ravel()
        qpr_arr = np.asarray(qpr, dtype=float).ravel()
        c, s = float(np.cos(th)), float(np.sin(th))
        e_body = np.array([err[0] * c + err[1] * s, -err[0] * s + err[1] * c, err[2]], dtype=float)
        th_ref = th + float(err[2])
        v_r = float(qpr_arr[0] * np.cos(th_ref) + qpr_arr[1] * np.sin(th_ref))
        w_r = float(qpr_arr[2])
        ie = np.asarray(controller_extra, dtype=float).ravel()[2:4] if controller_extra is not None else np.zeros(2)
        h = guechi_weights(w_r, v_r, float(e_body[2]), float(e_body[0]), float(e_body[1]))
        H = np.tensordot(h, self._stack, axes=(0, 0))
        ub = -(H @ np.concatenate([e_body, ie]))
        ff = np.array([v_r * float(np.cos(e_body[2])), w_r], dtype=float)
        raw = ff + ub
        if qp is not None:
            qp_arr = np.asarray(qp, dtype=float).ravel()
            v_act = float(qp_arr[0] * c + qp_arr[1] * s)
            w_act = float(qp_arr[2])
            raw = raw + np.array(
                [self.velocity_gain * (raw[0] - v_act), self.angular_velocity_gain * (raw[1] - w_act)],
                dtype=float,
            )
        sat = np.array(
            [float(np.clip(raw[0], -self.v_limit, self.v_limit)),
             float(np.clip(raw[1], -self.w_limit, self.w_limit))],
            dtype=float,
        )
        self._last_e_body = e_body
        self._last_phi = sat - raw
        return sat

    def extra_derivative(
        self, qp: ArrayLike, extra: ArrayLike, dt: float, error: ArrayLike | None = None
    ) -> np.ndarray:
        del error
        ex = np.asarray(extra, dtype=float).ravel()
        filter_dot = (np.asarray(qp, dtype=float).ravel()[:2] - ex[:2]) / float(dt)
        ie_dot = self._last_e_body[:2] + self.e_aw @ self._last_phi
        return np.concatenate([filter_dot, ie_dot])


def make_controller(
    name: str,
    gains: tuple[np.ndarray, ...] | None = None,
    *,
    d: float = 0.1,
    use_antiwindup: bool = True,
    v_max: float = 0.48,
    w_max: float = 1.90,
):
    """Instantiate any of the 8 controllers evaluated in the paper."""
    g = DEFAULT_GAINS_MAP[name] if gains is None else gains
    if name == "Guechi":
        return GuechiController(gains=g, d=d, v_limit=v_max, w_limit=w_max)
    if name == "Guechi-I":
        return GuechiIController(gains=g, d=d, v_limit=v_max, w_limit=w_max)
    if name == "FF-4":
        return FF4Controller(gains=g, d=d, limit_output=use_antiwindup, v_max=v_max, w_max=w_max)
    if name == "Aug-1":
        return Aug1Controller(gains=g, d=d, limit_output=use_antiwindup, v_max=v_max, w_max=w_max)
    if name == "Aug-2R":
        return Aug2Controller(gains=g, d=d, yaw_coupled=False, limit_output=use_antiwindup, v_max=v_max, w_max=w_max)
    if name == "Aug-2C":
        return Aug2Controller(gains=g, d=d, yaw_coupled=True, limit_output=use_antiwindup, v_max=v_max, w_max=w_max)
    if name == "Aug-2IR":
        return Aug2IController(gains=g, d=d, yaw_coupled=False, limit_output=use_antiwindup, v_max=v_max, w_max=w_max)
    if name == "Aug-2IC":
        return Aug2IController(gains=g, d=d, yaw_coupled=True, limit_output=use_antiwindup, v_max=v_max, w_max=w_max)
    raise ValueError(f"Unknown controller {name!r}; choose from {CONTROLLER_NAMES}")
