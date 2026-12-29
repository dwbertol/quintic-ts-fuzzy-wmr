"""Planar kinematic and 3D MuJoCo closed-loop simulators and performance metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .controllers import (
    body_matrix_xy,
    body_to_wheel,
    make_controller,
    spatial_weights,
    yaw_spatial_weights,
)
from .embedded_gains import DEFAULT_GAINS_MAP, TB4_TPMAX
from .trajectory import Trajectory

# TurtleBot 4 physical and benchmark parameters (Section V)
WHEEL_RADIUS = 0.03575
WHEEL_SEPARATION = 0.233
WHEEL_HALF_TRACK = 0.5 * WHEEL_SEPARATION
DEFAULT_D = 0.1
DEFAULT_DT = 0.01
DEFAULT_Q0 = (-0.05, 0.05, 0.0)
V_MAX = 0.48
W_MAX = 1.90

HEADLESS_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "turtlebot4_headless.xml"
)


@dataclass
class SimulationMetrics:
    """Closed-loop tracking and effort metrics reported in Tables II-III."""

    rms_e: float
    max_e: float
    itae: float
    rms_u: float
    max_u: float
    tv: float
    time: np.ndarray | None = None
    ref_xy: np.ndarray | None = None
    pos_xy: np.ndarray | None = None
    err_norm: np.ndarray | None = None
    u_hist: np.ndarray | None = None


def _compute_metrics(
    ts: list[float],
    errs: list[float],
    us: list[np.ndarray],
    *,
    store_traces: bool = False,
    qxy: list[list[float]] | None = None,
    pxy: list[list[float]] | None = None,
) -> SimulationMetrics:
    t_arr = np.asarray(ts, dtype=float)
    e_arr = np.asarray(errs, dtype=float)
    u_arr = np.asarray(us, dtype=float)
    un = np.linalg.norm(u_arr, axis=1)
    return SimulationMetrics(
        rms_e=float(np.sqrt(np.mean(e_arr**2))),
        max_e=float(np.max(e_arr)),
        itae=float(np.trapezoid(t_arr * e_arr, t_arr)),
        rms_u=float(np.sqrt(np.mean(un**2))),
        max_u=float(np.max(un)),
        tv=float(np.sum(np.linalg.norm(np.diff(u_arr, axis=0), axis=1))),
        time=t_arr if store_traces else None,
        ref_xy=np.asarray(qxy, dtype=float) if (store_traces and qxy is not None) else None,
        pos_xy=np.asarray(pxy, dtype=float) if (store_traces and pxy is not None) else None,
        err_norm=e_arr if store_traces else None,
        u_hist=u_arr if store_traces else None,
    )


def _clamp_u(u: np.ndarray, v_max: float = V_MAX, w_max: float = W_MAX) -> np.ndarray:
    return np.array(
        [float(np.clip(u[0], -v_max, v_max)), float(np.clip(u[1], -w_max, w_max))],
        dtype=float,
    )


def _init_mujoco_at_q0(model_path: Path, q0: tuple[float, float, float], d: float):
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    x0, y0, th0 = q0
    data.qpos[0] = x0 - d * np.cos(th0)
    data.qpos[1] = y0 - d * np.sin(th0)
    data.qpos[3] = np.cos(0.5 * th0)
    data.qpos[6] = np.sin(0.5 * th0)
    mujoco.mj_forward(model, data)
    return model, data


def _read_mujoco_point_p(data, d: float) -> tuple[np.ndarray, np.ndarray]:
    qw, qx, qy, qz = data.qpos[3:7]
    th = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
    px = float(data.qpos[0]) + d * np.cos(th)
    py = float(data.qpos[1]) + d * np.sin(th)
    wz = float(data.qvel[5])
    qp_xy = np.array(
        [float(data.qvel[0]) - d * np.sin(th) * wz, float(data.qvel[1]) + d * np.cos(th) * wz],
        dtype=float,
    )
    return np.array([px, py, th], dtype=float), np.array([qp_xy[0], qp_xy[1], wz], dtype=float)


def simulate_kinematic(
    controller_name: str,
    traj: Trajectory,
    *,
    gains: tuple[np.ndarray, ...] | None = None,
    saturate: bool = True,
    use_antiwindup: bool = True,
    dt: float = DEFAULT_DT,
    d: float = DEFAULT_D,
    q0: tuple[float, float, float] = DEFAULT_Q0,
    v_max: float = V_MAX,
    w_max: float = W_MAX,
    store_traces: bool = False,
) -> SimulationMetrics:
    """Closed-loop planar kinematic simulation (Eq. 6)."""
    ctrl = make_controller(
        controller_name, gains, d=d, use_antiwindup=use_antiwindup, v_max=v_max, w_max=w_max
    )
    q = np.array(q0, dtype=float)
    u = np.zeros(2, dtype=float)
    extra = np.zeros(ctrl.extra_state_size, dtype=float)
    prev_qp = np.zeros(2, dtype=float)
    ts, errs, us = [], [], []
    qxy: list[list[float]] = []
    pxy: list[list[float]] = []

    n_steps = int(round(traj.duration / dt))
    for k in range(n_steps):
        t = k * dt
        xr, yr, thr, vr, wr, _ = traj.sample(t)
        qr = np.array([xr, yr, thr], dtype=float)
        qpr_xy = body_matrix_xy(thr, d) @ np.array([vr, wr], dtype=float)
        qpr = np.array([qpr_xy[0], qpr_xy[1], wr], dtype=float)
        err = qr - q
        qp_xy = body_matrix_xy(float(q[2]), d) @ u
        qp = np.array([qp_xy[0], qp_xy[1], u[1]], dtype=float)
        qpp = np.array([(qp_xy[0] - prev_qp[0]) / dt, (qp_xy[1] - prev_qp[1]) / dt, 0.0], dtype=float)
        prev_qp = qp_xy

        if ctrl.requires_qpp:
            tau = float(dt) if filter_tau is None else float(filter_tau)
            u_raw = ctrl.control(q, qpr, err, qp=qp, qpp=qpp, controller_extra=extra)
            extra = extra + dt * ctrl.extra_derivative(qp, extra, tau, error=err)
        elif ctrl.requires_qp:
            u_raw = ctrl.control(q, qpr, err, qp=qp)
        else:
            u_raw = ctrl.control(q, qpr, err)
        u = _clamp_u(u_raw, v_max, w_max) if saturate else np.asarray(u_raw, dtype=float)
        q = q + dt * np.array([qp_xy[0], qp_xy[1], u[1]], dtype=float)

        errs.append(float(np.linalg.norm(err[:2])))
        us.append(u.copy())
        ts.append(t)
        if store_traces:
            qxy.append([xr, yr])
            pxy.append([float(q[0]), float(q[1])])
        if not np.all(np.isfinite(q)) or errs[-1] > 50.0:
            return SimulationMetrics(np.inf, np.inf, np.inf, np.inf, np.inf, np.inf)

    return _compute_metrics(ts, errs, us, store_traces=store_traces, qxy=qxy, pxy=pxy)


def simulate_mujoco(
    controller_name: str,
    traj: Trajectory,
    *,
    gains: tuple[np.ndarray, ...] | None = None,
    saturate: bool = True,
    use_antiwindup: bool = True,
    dt: float = DEFAULT_DT,
    d: float = DEFAULT_D,
    q0: tuple[float, float, float] = DEFAULT_Q0,
    v_max: float = V_MAX,
    w_max: float = W_MAX,
    model_path: Path = HEADLESS_MODEL_PATH,
    filter_tau: float | None = None,
    store_traces: bool = False,
) -> SimulationMetrics:
    """Closed-loop 3D MuJoCo physics benchmark (Table III & Figs. 3-4)."""
    ctrl = make_controller(
        controller_name, gains, d=d, use_antiwindup=use_antiwindup, v_max=v_max, w_max=w_max
    )
    model, data = _init_mujoco_at_q0(model_path, q0, d)
    sub_steps = max(1, int(round(dt / float(model.opt.timestep))))

    extra = np.zeros(ctrl.extra_state_size, dtype=float)
    prev_qp = np.zeros(2, dtype=float)
    ts, errs, us = [], [], []
    qxy: list[list[float]] = []
    pxy: list[list[float]] = []

    n_steps = int(round(traj.duration / dt))
    for k in range(n_steps):
        t = k * dt
        xr, yr, thr, vr, wr, _ = traj.sample(t)
        qr = np.array([xr, yr, thr], dtype=float)
        qpr_xy = body_matrix_xy(thr, d) @ np.array([vr, wr], dtype=float)
        qpr = np.array([qpr_xy[0], qpr_xy[1], wr], dtype=float)

        q, qp = _read_mujoco_point_p(data, d)
        qp_xy = qp[:2]
        qpp = np.array([(qp_xy[0] - prev_qp[0]) / dt, (qp_xy[1] - prev_qp[1]) / dt, 0.0], dtype=float)
        prev_qp = qp_xy
        err = qr - q

        if ctrl.requires_qpp:
            tau = float(dt) if filter_tau is None else float(filter_tau)
            u_raw = ctrl.control(q, qpr, err, qp=qp, qpp=qpp, controller_extra=extra)
            extra = extra + dt * ctrl.extra_derivative(qp, extra, tau, error=err)
        elif ctrl.requires_qp:
            u_raw = ctrl.control(q, qpr, err, qp=qp)
        else:
            u_raw = ctrl.control(q, qpr, err)

        u = _clamp_u(u_raw, v_max, w_max) if saturate else np.asarray(u_raw, dtype=float)
        phi = body_to_wheel(WHEEL_RADIUS, WHEEL_HALF_TRACK, u)
        data.ctrl[0] = phi[1]
        data.ctrl[1] = phi[0]
        for _ in range(sub_steps):
            mujoco.mj_step(model, data)

        errs.append(float(np.linalg.norm(err[:2])))
        us.append(u.copy())
        ts.append(t)
        if store_traces:
            qxy.append([xr, yr])
            pxy.append([float(q[0]), float(q[1])])
        if not np.all(np.isfinite(data.qpos)) or errs[-1] > 50.0:
            return SimulationMetrics(np.inf, np.inf, np.inf, np.inf, np.inf, np.inf)

    return _compute_metrics(ts, errs, us, store_traces=store_traces, qxy=qxy, pxy=pxy)


def simulate_unsaturated_second_order(
    controller_name: str,
    traj: Trajectory,
    *,
    gains: tuple[np.ndarray, ...] | None = None,
    plant: str = "mujoco",
    dt: float = DEFAULT_DT,
    d: float = DEFAULT_D,
    q0: tuple[float, float, float] = DEFAULT_Q0,
    tpmax: float = TB4_TPMAX,
    model_path: Path = HEADLESS_MODEL_PATH,
) -> SimulationMetrics:
    """Unsaturated second-order LMI evaluation (Table II).

    Uses the internal first-order velocity filter f_dot = (qp - f)/dt and
    unclamped double-integrator update u_acc += dt*u_ddot, u += dt*u_acc.
    """
    is_integral = controller_name in ("Aug-2IR", "Aug-2IC")
    is_coupled = controller_name in ("Aug-2C", "Aug-2IC")
    gain_list = DEFAULT_GAINS_MAP[controller_name] if gains is None else gains

    n_steps = int(round(traj.duration / dt))
    f = np.zeros(2, dtype=float)
    ie = np.zeros(2, dtype=float)
    u_acc = np.zeros(2, dtype=float)
    u = np.zeros(2, dtype=float)
    ts, errs, us = [], [], []

    if plant == "kinematic":
        q = np.array(q0, dtype=float)
        for k in range(n_steps):
            t = k * dt
            xr, yr, thr, vr, wr, _ = traj.sample(t)
            qpr = body_matrix_xy(thr, d) @ np.array([vr, wr], dtype=float)
            th = float(q[2])
            qp_xy = body_matrix_xy(th, d) @ u
            qpp_xy = (qp_xy - f) / dt
            err = np.array([xr - q[0], yr - q[1]], dtype=float)
            ep = qpr - qp_xy
            x = (
                np.array([qpp_xy[0], qpp_xy[1], ie[0], ie[1], err[0], err[1], ep[0], ep[1]])
                if is_integral
                else np.array([qpp_xy[0], qpp_xy[1], err[0], err[1], ep[0], ep[1]])
            )
            h = yaw_spatial_weights(th, float(u[1]), tpmax) if is_coupled else spatial_weights(th)
            u_ddot = -(sum(hi * Fi for hi, Fi in zip(h, gain_list)) @ x)
            f = f + dt * qpp_xy
            if is_integral:
                ie = ie + dt * err
            u_acc = u_acc + dt * u_ddot
            u = u + dt * u_acc
            q = q + dt * np.array([qp_xy[0], qp_xy[1], u[1]])
            errs.append(float(np.linalg.norm(err)))
            us.append(u.copy())
            ts.append(t)
    elif plant == "mujoco":
        model, data = _init_mujoco_at_q0(model_path, q0, d)
        sub_steps = max(1, int(round(dt / float(model.opt.timestep))))
        for k in range(n_steps):
            t = k * dt
            xr, yr, thr, vr, wr, _ = traj.sample(t)
            qpr = body_matrix_xy(thr, d) @ np.array([vr, wr], dtype=float)
            q, qp = _read_mujoco_point_p(data, d)
            qp_xy, wz = qp[:2], float(qp[2])
            qpp_xy = (qp_xy - f) / dt
            err = np.array([xr - q[0], yr - q[1]], dtype=float)
            ep = qpr - qp_xy
            x = (
                np.array([qpp_xy[0], qpp_xy[1], ie[0], ie[1], err[0], err[1], ep[0], ep[1]])
                if is_integral
                else np.array([qpp_xy[0], qpp_xy[1], err[0], err[1], ep[0], ep[1]])
            )
            h = yaw_spatial_weights(float(q[2]), wz, tpmax) if is_coupled else spatial_weights(float(q[2]))
            u_ddot = -(sum(hi * Fi for hi, Fi in zip(h, gain_list)) @ x)
            f = f + dt * qpp_xy
            if is_integral:
                ie = ie + dt * err
            u_acc = u_acc + dt * u_ddot
            u = u + dt * u_acc
            phi = body_to_wheel(WHEEL_RADIUS, WHEEL_HALF_TRACK, u)
            data.ctrl[0] = phi[1]
            data.ctrl[1] = phi[0]
            for _ in range(sub_steps):
                mujoco.mj_step(model, data)
            errs.append(float(np.linalg.norm(err)))
            us.append(u.copy())
            ts.append(t)
    else:
        raise ValueError(f"plant must be 'kinematic' or 'mujoco', got {plant!r}")

    return _compute_metrics(ts, errs, us)
