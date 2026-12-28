"""Minimal standalone package for CROS 2027 reproducibility.

Minimax Quintic Trajectory Generation and Global Takagi-Sugeno Fuzzy
Tracking Control with Anti-Windup for Differential-Drive Mobile Robots.
"""

from .controllers import (
    CONTROLLER_NAMES,
    SECOND_ORDER_CONTROLLERS,
    body_matrix_xy,
    body_to_wheel,
    body_velocity_from_xy,
    make_controller,
)
from .embedded_gains import DEFAULT_GAINS_MAP
from .lmi_design import synthesize_all_gains
from .simulation import (
    DEFAULT_DT,
    DEFAULT_D,
    DEFAULT_Q0,
    V_MAX,
    W_MAX,
    WHEEL_RADIUS,
    WHEEL_SEPARATION,
    SimulationMetrics,
    simulate_kinematic,
    simulate_mujoco,
    simulate_unsaturated_second_order,
)
from .trajectory import Trajectory, build_trajectory

__all__ = [
    "CONTROLLER_NAMES",
    "SECOND_ORDER_CONTROLLERS",
    "DEFAULT_GAINS_MAP",
    "DEFAULT_DT",
    "DEFAULT_D",
    "DEFAULT_Q0",
    "V_MAX",
    "W_MAX",
    "WHEEL_RADIUS",
    "WHEEL_SEPARATION",
    "SimulationMetrics",
    "Trajectory",
    "body_matrix_xy",
    "body_to_wheel",
    "body_velocity_from_xy",
    "build_trajectory",
    "make_controller",
    "simulate_kinematic",
    "simulate_mujoco",
    "simulate_unsaturated_second_order",
    "synthesize_all_gains",
]
