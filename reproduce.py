"""Reproduce all tables (Tables I-III) and figures (Figs. 1-4) of the paper.

Usage:
    python reproduce.py                  # Fast run using embedded LMI gains
    python reproduce.py --synthesize     # Re-synthesize all LMI gains via CVXPY
    python reproduce.py --tables-only    # Print Tables I-III without plots
    python reproduce.py --figures-only   # Generate Figs. 1-4 into outputs/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from ts_control.controllers import SECOND_ORDER_CONTROLLERS
from ts_control.embedded_gains import (
    DEFAULT_ALPHAS_MAP,
    DEFAULT_GAINS_MAP,
    MU100_AUG_ALPHAS_MAP,
    MU100_AUG_GAINS_MAP,
)
from ts_control.figures import (
    generate_fig1_trajectory,
    generate_fig2_robot_kinematics,
    generate_fig3_benchmark,
    generate_fig3_block_diagram,
)
from ts_control.lmi_design import (
    synthesize_all_gains,
    synthesize_mu100_augmented_gains,
)
from ts_control.simulation import (
    DEFAULT_D,
    SimulationMetrics,
    V_MAX,
    W_MAX,
    simulate_mujoco,
    simulate_unsaturated_second_order,
)
from ts_control.trajectory import Trajectory, build_trajectory


def print_table1(traj_cubic: Trajectory, traj_quintic: Trajectory) -> dict[str, dict[str, float]]:
    print("\n=== TABLE I: Cubic (Jolly et al.) vs. Proposed Quintic Trajectory ===")
    print(f"{'Property':<36} {'Cubic':>16} {'Proposed Quintic':>18}")
    print("-" * 72)
    rows = [
        ("Handles d1 = d2 (m)", f"{traj_cubic.handles[0]:.4f}", f"{traj_quintic.handles[0]:.4f}"),
        ("k(P0) (1/m)", f"{traj_cubic.k[0]:.4f}", f"{traj_quintic.k[0]:.4f}"),
        ("k(P3) (1/m)", f"{traj_cubic.k[traj_cubic.junction_index]:.4f}", f"{traj_quintic.k[traj_quintic.junction_index]:.4f}"),
        ("Peak curvature max|k| (1/m)", f"{np.max(np.abs(traj_cubic.k)):.4f}", f"{np.max(np.abs(traj_quintic.k)):.4f}"),
        ("Main curve length (m)", f"{traj_cubic.main_length:.2f}", f"{traj_quintic.main_length:.2f}"),
        ("Duration (s)", f"{traj_cubic.duration:.2f}", f"{traj_quintic.duration:.2f}"),
    ]
    for label, v_cub, v_qui in rows:
        print(f"{label:<36} {v_cub:>16} {v_qui:>18}")
    return {
        "cubic": {
            "d1": float(traj_cubic.handles[0]),
            "k_p0": float(traj_cubic.k[0]),
            "k_p3": float(traj_cubic.k[traj_cubic.junction_index]),
            "max_abs_k": float(np.max(np.abs(traj_cubic.k))),
            "main_length": traj_cubic.main_length,
            "duration": traj_cubic.duration,
        },
        "quintic": {
            "d1": float(traj_quintic.handles[0]),
            "k_p0": float(traj_quintic.k[0]),
            "k_p3": float(traj_quintic.k[traj_quintic.junction_index]),
            "max_abs_k": float(np.max(np.abs(traj_quintic.k))),
            "main_length": traj_quintic.main_length,
            "duration": traj_quintic.duration,
        },
    }


def run_table2(
    traj: Trajectory,
    gains_map: dict[str, tuple[np.ndarray, ...]],
    alphas_map: dict[str, float],
) -> dict[str, dict[str, float]]:
    print("\n=== TABLE II: Unsaturated Second-Order LMI Comparison (tpmax = 1.9 rad/s) ===")
    print(f"{'Variant':<16} {'alpha_max':>9} {'Kin RMS (mm)':>13} {'MJ RMS (mm)':>12} {'MJ Max (mm)':>12} {'MJ |u|_max':>11}")
    print("-" * 77)
    out: dict[str, dict[str, float]] = {}
    for name in SECOND_ORDER_CONTROLLERS:
        kin = simulate_unsaturated_second_order(name, traj, gains=gains_map[name], plant="kinematic")
        mj = simulate_unsaturated_second_order(name, traj, gains=gains_map[name], plant="mujoco")
        alpha = alphas_map[name]
        print(
            f"{name:<16} {alpha:>9.3f} {kin.rms_e * 1e3:>13.2f} "
            f"{mj.rms_e * 1e3:>12.2f} {mj.max_e * 1e3:>12.2f} {mj.max_u:>11.3f}"
        )
        out[name] = {
            "alpha_max": float(alpha),
            "kin_rms_mm": kin.rms_e * 1e3,
            "mj_rms_mm": mj.rms_e * 1e3,
            "mj_max_mm": mj.max_e * 1e3,
            "mj_max_u": mj.max_u,
        }
    return out


def run_table3(
    traj: Trajectory,
    gains_map: dict[str, tuple[np.ndarray, ...]],
    mu100_gains_map: dict[str, tuple[np.ndarray, ...]],
    *,
    store_traces: bool = True,
) -> dict[str, SimulationMetrics]:
    print(f"\n=== TABLE III: 3D MuJoCo Benchmark Under Global Saturation (|v|<={V_MAX}, |w|<={W_MAX}) ===")
    print(f"{'Controller':<24} {'RMS_e (mm)':>11} {'Max_e (mm)':>11} {'ITAE':>9} {'|u|_max':>9} {'TV':>10}")
    print("-" * 78)

    entries: list[tuple[str, str, bool]] = [
        ("Guechi", "Guechi", True),
        ("Guechi-I", "Guechi-I", True),
        ("FF-4", "FF-4", True),
        ("Aug-1 (mu=10)", "Aug-1", True),
        ("Aug-2R (no AW)", "Aug-2R", False),
        ("Aug-2R (AW)", "Aug-2R", True),
        ("Aug-2C (no AW)", "Aug-2C", False),
        ("Aug-2C (AW)", "Aug-2C", True),
        ("Aug-2IR (no AW)", "Aug-2IR", False),
        ("Aug-2IR (AW)", "Aug-2IR", True),
        ("Aug-2IC (no AW)", "Aug-2IC", False),
        ("Aug-2IC (AW)", "Aug-2IC", True),
    ]
    baseline_trace_keys = {"FF-4", "Guechi"}
    results: dict[str, SimulationMetrics] = {}
    for label, ctrl_name, use_aw in entries:
        m = simulate_mujoco(
            ctrl_name,
            traj,
            gains=gains_map[ctrl_name],
            saturate=True,
            use_antiwindup=use_aw,
            store_traces=store_traces and (label in baseline_trace_keys),
        )
        results[label] = m
        print(
            f"{label:<24} {m.rms_e * 1e3:>11.2f} {m.max_e * 1e3:>11.2f} "
            f"{m.itae:>9.2f} {m.max_u:>9.3f} {m.tv:>10.2f}"
        )

    print("-" * 78)
    print("High-gain augmented block unlocked by anti-windup (mu=100, tau=0.05 s):")
    mu100_entries: list[tuple[str, str, float | None, str | None]] = [
        ("Aug-1 (mu=100)", "Aug-1", None, None),
        ("Aug-2R (AW, mu=100)", "Aug-2R", 0.05, "Aug-2R (AW)"),
        ("Aug-2C (AW, mu=100)", "Aug-2C", 0.05, "Aug-2C (AW)"),
        ("Aug-2IR (AW, mu=100)", "Aug-2IR", 0.05, None),
        ("Aug-2IC (AW, mu=100)", "Aug-2IC", 0.05, "Aug-2IC (AW)"),
    ]
    mu100_fig_traces: dict[str, SimulationMetrics] = {}
    for label, ctrl_name, tau, fig_key in mu100_entries:
        m = simulate_mujoco(
            ctrl_name,
            traj,
            gains=mu100_gains_map[ctrl_name],
            saturate=True,
            use_antiwindup=True,
            filter_tau=tau,
            store_traces=store_traces and (fig_key is not None),
        )
        results[label] = m
        if fig_key is not None:
            # Map Fig. 4 legend keys to the mu=100, tau=0.05 s AW traces.
            mu100_fig_traces[fig_key] = m
        print(
            f"{label:<24} {m.rms_e * 1e3:>11.2f} {m.max_e * 1e3:>11.2f} "
            f"{m.itae:>9.2f} {m.max_u:>9.3f} {m.tv:>10.2f}"
        )

    print("\nAnti-windup RMS error reduction in 3D MuJoCo (mu=10, tau=0.01 s):")
    for name in SECOND_ORDER_CONTROLLERS:
        e_no = results[f"{name} (no AW)"].rms_e * 1e3
        e_aw = results[f"{name} (AW)"].rms_e * 1e3
        pct = 100.0 * (1.0 - e_aw / e_no)
        print(f"  {name:<8}: {e_no:6.2f} mm -> {e_aw:6.2f} mm ({pct:5.1f}% reduction)")
    if mu100_fig_traces:
        results["_fig_traces"] = {  # type: ignore[assignment]
            "FF-4": results["FF-4"],
            "Guechi": results["Guechi"],
            **mu100_fig_traces,
        }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce all tables and figures of the CROS 2027 paper."
    )
    parser.add_argument(
        "--synthesize",
        action="store_true",
        help="Re-synthesize all 8 controller LMI gain sets via CVXPY/CLARABEL.",
    )
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Print Tables I-III and skip PDF figure generation.",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Generate Figs. 1-4 (still runs Table III simulations for Figs. 3-4).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CODE_DIR / "outputs",
        help="Directory where PDF figures are saved (default: ./code/outputs).",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional path to dump all numerical table results as JSON.",
    )
    args = parser.parse_args(argv)

    if args.synthesize:
        print("Synthesizing all LMI gains with CVXPY/CLARABEL ...")
        gains_map, alphas_map = synthesize_all_gains(d=DEFAULT_D, verbose=True)
        print("Synthesizing high-gain augmented LMI sets (mu=100) ...")
        mu100_gains_map, _ = synthesize_mu100_augmented_gains(d=DEFAULT_D, verbose=True)
    else:
        gains_map = DEFAULT_GAINS_MAP
        alphas_map = DEFAULT_ALPHAS_MAP
        mu100_gains_map = MU100_AUG_GAINS_MAP

    traj_quintic = build_trajectory(trajectory_mode="quintic")
    traj_cubic = build_trajectory(trajectory_mode="original")

    t1 = print_table1(traj_cubic, traj_quintic) if not args.figures_only else {}
    t2 = run_table2(traj_quintic, gains_map, alphas_map) if not args.figures_only else {}
    t3 = run_table3(traj_quintic, gains_map, mu100_gains_map, store_traces=not args.tables_only)

    if not args.tables_only:
        out_dir: Path = args.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        generate_fig1_trajectory(traj_quintic, traj_cubic, out_dir / "fig_trajectory_quintic.pdf")
        generate_fig2_robot_kinematics(out_dir / "fig_robot_kinematics.pdf")
        generate_fig3_block_diagram(out_dir / "fig_block_diagram.pdf")
        fig_traces = t3.pop("_fig_traces", t3)  # type: ignore[assignment]
        generate_fig3_benchmark(fig_traces, traj_quintic, out_dir / "fig_benchmark_mujoco.pdf")
        print(f"\nSaved all 4 figures to {out_dir}")

    if args.save_json is not None:
        payload = {
            "table1": t1,
            "table2": t2,
            "table3": {
                k: {
                    "rms_e_mm": m.rms_e * 1e3,
                    "max_e_mm": m.max_e * 1e3,
                    "itae": m.itae,
                    "rms_u": m.rms_u,
                    "max_u": m.max_u,
                    "tv": m.tv,
                }
                for k, m in t3.items()
            },
        }
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
        print(f"Saved numerical summary to {args.save_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
