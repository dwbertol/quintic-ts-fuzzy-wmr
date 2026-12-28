"""Generate all four publication-quality PDF figures for the paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.transforms import Affine2D
import numpy as np

from .simulation import SimulationMetrics, V_MAX, W_MAX
from .trajectory import Trajectory


def generate_fig1_trajectory(
    traj_quintic: Trajectory, traj_cubic: Trajectory, output_path: Path
) -> None:
    """Figure 1: Path, coupled speed profile, signed curvature, and endpoint zooms."""
    plt.rcParams.update({
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.5,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
    })

    fig = plt.figure(figsize=(7.1, 3.05), layout="constrained")
    gs = fig.add_gridspec(
        2, 3, width_ratios=[2.12, 1.0, 1.0], height_ratios=[1.0, 1.0],
        hspace=0.06, wspace=0.04,
    )
    ax_p = fig.add_subplot(gs[:, 0])
    ax_vw = fig.add_subplot(gs[0, 1])
    ax_k = fig.add_subplot(gs[0, 2])
    ax_z0 = fig.add_subplot(gs[1, 1])
    ax_z3 = fig.add_subplot(gs[1, 2])

    s_q = np.cumsum(traj_quintic.ds)
    s_o = np.cumsum(traj_cubic.ds)
    s_q_junc = float(s_q[traj_quintic.junction_index])
    s_o_junc = float(s_o[traj_cubic.junction_index])

    d_cub = float(traj_cubic.handles[0])
    d_qui = float(traj_quintic.handles[0])
    p0 = traj_quintic.p0[:2]
    p3 = traj_quintic.p3[:2]
    pf = traj_quintic.final_point[:2]
    p1_c = np.array([p0[0] + d_cub, p0[1]])
    p2_c = np.array([p3[0] - d_cub, p3[1]])
    p1_q = np.array([p0[0] + d_qui, p0[1]])
    p2_q = np.array([p3[0] - d_qui, p3[1]])

    poly_c = np.vstack([p0, p1_c, p2_c, p3])
    ax_p.plot(poly_c[:, 0], poly_c[:, 1], color="#8c564b", linestyle=":", linewidth=1.05, alpha=0.85)
    l_cub, = ax_p.plot(traj_cubic.x, traj_cubic.y, color="#8c564b", linestyle="--", linewidth=1.35)
    l_qui, = ax_p.plot(traj_quintic.x, traj_quintic.y, color="#1f77b4", linestyle="-", linewidth=1.6)

    ax_p.scatter([p0[0], p3[0], pf[0]], [p0[1], p3[1], pf[1]], color="k", s=24, zorder=5)
    ax_p.scatter([p1_c[0], p2_c[0]], [p1_c[1], p2_c[1]], facecolors="white",
                 edgecolors="#8c564b", linewidths=1.2, s=30, zorder=5)
    ax_p.scatter([p1_q[0], p2_q[0]], [p1_q[1], p2_q[1]], color="#1f77b4", marker="s", s=24, zorder=5)

    ax_p.annotate("$P_0$", (p0[0] - 0.55, p0[1] - 0.95), fontsize=7.6, ha="right", va="top")
    ax_p.annotate("$P_1$", (p1_c[0], p1_c[1] - 0.85), fontsize=7.6, color="#8c564b", ha="center", va="top")
    ax_p.annotate("$P_2$", (p2_c[0], p2_c[1] + 0.75), fontsize=7.6, color="#8c564b", ha="center", va="bottom")
    ax_p.annotate("$P_3$", (p3[0] + 0.15, p3[1] + 0.75), fontsize=7.6, ha="center", va="bottom")
    ax_p.annotate("$P_f$", (pf[0] + 0.15, pf[1] + 0.75), fontsize=7.6, ha="center", va="bottom")
    ax_p.annotate(r"$P_1^{\mathrm{q}}$", (p1_q[0] + 0.1, p1_q[1] - 0.85), fontsize=7.4, color="#1f77b4", ha="center", va="top")
    ax_p.annotate(r"$P_2^{\mathrm{q}}$", (p2_q[0], p2_q[1] + 0.75), fontsize=7.4, color="#1f77b4", ha="center", va="bottom")

    ax_p.annotate("", xy=(p1_q[0], 0.85), xytext=(p0[0], 0.85),
                  arrowprops=dict(arrowstyle="<->", color="#1f77b4", lw=0.9))
    ax_p.text(0.5 * (p0[0] + p1_q[0]), 0.98, r"$d_1^{\mathrm{q}}$", fontsize=6.6,
              color="#1f77b4", ha="center", va="bottom")
    ax_p.annotate("", xy=(p1_c[0], 2.55), xytext=(p0[0], 2.55),
                  arrowprops=dict(arrowstyle="<->", color="#8c564b", lw=0.9))
    ax_p.text(0.5 * (p0[0] + p1_c[0]), 2.68, r"$d_1^{\mathrm{c}}$", fontsize=6.6,
              color="#8c564b", ha="center", va="bottom")

    ax_p.annotate("", xy=(p3[0], -8.85), xytext=(p2_q[0], -8.85),
                  arrowprops=dict(arrowstyle="<->", color="#1f77b4", lw=0.9))
    ax_p.text(0.5 * (p2_q[0] + p3[0]), -8.98, r"$d_2^{\mathrm{q}}$", fontsize=6.6,
              color="#1f77b4", ha="center", va="top")
    ax_p.annotate("", xy=(p3[0], -10.55), xytext=(p2_c[0], -10.55),
                  arrowprops=dict(arrowstyle="<->", color="#8c564b", lw=0.9))
    ax_p.text(0.5 * (p2_c[0] + p3[0]), -10.68, r"$d_2^{\mathrm{c}}$", fontsize=6.6,
              color="#8c564b", ha="center", va="top")

    ax_p.update_datalim([(-11.1, -11.9), (9.1, 3.9)])
    ax_p.margins(x=0.015, y=0.015)
    ax_p.set_aspect("equal", adjustable="datalim")
    ax_p.autoscale_view()
    ax_p.set_xlabel("x [m]")
    ax_p.set_ylabel("y [m]")
    ax_p.set_title("(a) Geometric path")
    ax_p.grid(True, alpha=0.3)

    ax_k.plot(s_o, traj_cubic.k, color="#8c564b", linestyle="--", linewidth=1.1)
    ax_k.plot(s_q, traj_quintic.k, color="#1f77b4", linestyle="-", linewidth=1.2)
    ax_k.axvline(s_q_junc, color="k", linestyle=":", linewidth=0.9, alpha=0.75)
    ax_k.axvline(s_o_junc, color="k", linestyle=":", linewidth=0.9, alpha=0.75)
    ax_k.set_xlabel("arc length s [m]")
    ax_k.set_ylabel("curvature $\\kappa$ [1/m]")
    ax_k.set_title("(c) Signed curvature")
    ax_k.grid(True, alpha=0.3)

    l_vr, = ax_vw.plot(traj_quintic.time, traj_quintic.v, color="#1f77b4", linestyle="-", linewidth=1.2)
    l_wr, = ax_vw.plot(traj_quintic.time, traj_quintic.w, color="#d62728", linestyle="-.", linewidth=1.1)
    l_junc = ax_vw.axvline(float(traj_quintic.time[traj_quintic.junction_index]),
                           color="k", linestyle=":", linewidth=0.9, alpha=0.75)
    ax_vw.set_xlabel("time [s]")
    ax_vw.set_ylabel("velocity [m/s, rad/s]")
    ax_vw.set_title("(b) Quintic speed profile")
    ax_vw.grid(True, alpha=0.3)

    ax_z0.plot(s_o, traj_cubic.k, color="#8c564b", linestyle="--", linewidth=1.3)
    ax_z0.plot(s_q, traj_quintic.k, color="#1f77b4", linestyle="-", linewidth=1.35)
    ax_z0.axhline(0.0, color="k", linewidth=0.6, alpha=0.5)
    ax_z0.set_xlim(0.0, 0.7)
    ax_z0.set_ylim(-0.175, 0.03)
    ax_z0.annotate("$\\kappa(P_0)=-0.076$", xy=(0.01, -0.076), xytext=(0.08, -0.152),
                   arrowprops=dict(arrowstyle="->", color="#8c564b", lw=0.8),
                   fontsize=6.8, color="#8c564b")
    ax_z0.annotate("$\\kappa(P_0)=0$", xy=(0.01, 0.0), xytext=(0.26, -0.026),
                   arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8),
                   fontsize=6.8, color="#1f77b4")
    ax_z0.set_xlabel("arc length s [m]")
    ax_z0.set_ylabel("$\\kappa$ [1/m]")
    ax_z0.set_title("(d) Zoom at start $P_0$")
    ax_z0.grid(True, alpha=0.3)

    ax_z3.plot(s_o - s_o_junc, traj_cubic.k, color="#8c564b", linestyle="--", linewidth=1.3)
    ax_z3.plot(s_q - s_q_junc, traj_quintic.k, color="#1f77b4", linestyle="-", linewidth=1.35)
    ax_z3.axvline(0.0, color="k", linestyle=":", linewidth=0.9, alpha=0.75)
    ax_z3.set_xlim(-0.7, 0.5)
    ax_z3.set_ylim(-0.04, 0.22)
    ax_z3.annotate("step jump\n$+0.076 \\to 0$", xy=(0.0, 0.076), xytext=(0.02, 0.128),
                   arrowprops=dict(arrowstyle="->", color="#8c564b", lw=0.8),
                   fontsize=6.0, color="#8c564b")
    ax_z3.set_xlabel("$s - s(P_3)$ [m]")
    ax_z3.set_ylabel("$\\kappa$ [1/m]")
    ax_z3.set_title("(e) Zoom at junction $P_3$")
    ax_z3.grid(True, alpha=0.3)

    fig.legend(
        handles=[l_cub, l_qui, l_vr, l_wr, l_junc],
        labels=[
            "Cubic (Jolly et al.)",
            "Quintic (proposed)",
            "$v_r$ (quintic)",
            "$\\omega_r$ (quintic)",
            "$P_3$ junction",
        ],
        loc="outside upper center",
        ncol=5,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.8,
    )
    fig.savefig(output_path)
    plt.close(fig)


def generate_fig2_robot_kinematics(output_path: Path) -> None:
    """Figure 2: Geometric layout and kinematic parameters of the WMR."""
    plt.rcParams.update({"font.size": 9.5, "mathtext.fontset": "cm"})

    fig, ax = plt.subplots(figsize=(3.25, 2.05))
    ax.set_aspect("equal")
    ax.axis("off")

    pw = np.array([1.22, 1.04])
    th_deg = 28.0
    th = np.deg2rad(th_deg)
    u_long = np.array([np.cos(th), np.sin(th)])
    u_lat = np.array([-np.sin(th), np.cos(th)])

    a, d, chassis_r = 0.56, 1.00, 0.72
    w_len, w_thk = 0.42, 0.14
    p = pw + d * u_long

    ax.annotate("", xy=(3.30, 0.20), xytext=(0.18, 0.20),
                arrowprops=dict(arrowstyle="-|>", color="0.15", lw=1.0, shrinkA=0, shrinkB=0))
    ax.annotate("", xy=(0.18, 2.25), xytext=(0.18, 0.20),
                arrowprops=dict(arrowstyle="-|>", color="0.15", lw=1.0, shrinkA=0, shrinkB=0))
    ax.text(3.34, 0.20, r"$X$", va="center", ha="left", fontsize=11)
    ax.text(0.18, 2.28, r"$Y$", va="bottom", ha="center", fontsize=11)
    ax.text(0.08, 0.10, r"$O$", va="top", ha="right", fontsize=10)

    ax.plot([pw[0], pw[0]], [0.20, pw[1]], linestyle=":", color="0.50", lw=0.85)
    ax.plot([0.18, pw[0]], [pw[1], pw[1]], linestyle=":", color="0.50", lw=0.85)
    ax.text(pw[0], 0.10, r"$x_w$", va="top", ha="center", fontsize=10, color="0.2")
    ax.text(0.11, pw[1], r"$y_w$", va="center", ha="right", fontsize=10, color="0.2")

    ax.add_patch(Circle(pw, chassis_r, facecolor="#edf2f7", edgecolor="#1e293b", linewidth=1.15, zorder=2))
    for sign in (+1.0, -1.0):
        wc = pw + sign * a * u_lat
        wheel = Rectangle((-w_len / 2.0, -w_thk / 2.0), w_len, w_thk,
                          facecolor="#334155", edgecolor="#0f172a", linewidth=0.95, zorder=3)
        wheel.set_transform(Affine2D().rotate_deg(th_deg).translate(wc[0], wc[1]) + ax.transData)
        ax.add_patch(wheel)

    wl, wr = pw + a * u_lat, pw - a * u_lat
    ax.plot([wl[0], wr[0]], [wl[1], wr[1]], color="#1e293b", linestyle="--", lw=0.9, zorder=4)
    p_ext = pw + (d + 0.50) * u_long
    ax.plot([pw[0], p_ext[0]], [pw[1], p_ext[1]], color="#1e293b", linestyle="-.", lw=0.85, zorder=4)

    ax.plot([pw[0], pw[0] + 0.92], [pw[1], pw[1]], color="0.45", linestyle=":", lw=0.85, zorder=3)
    ax.add_patch(Arc(pw, 0.96, 0.96, angle=0.0, theta1=0.0, theta2=th_deg, color="#0f172a", lw=0.95, zorder=4))
    mid_th = 0.5 * th
    ax.text(pw[0] + 0.60 * np.cos(mid_th), pw[1] + 0.60 * np.sin(mid_th), r"$\theta$",
            ha="center", va="center", fontsize=10.5)

    off_a = 0.25 * u_long
    ax.plot([pw[0], pw[0] + off_a[0] + 0.05 * u_long[0]],
            [pw[1], pw[1] + off_a[1] + 0.05 * u_long[1]], color="0.45", lw=0.65, zorder=4)
    ax.plot([wl[0], wl[0] + off_a[0] + 0.05 * u_long[0]],
            [wl[1], wl[1] + off_a[1] + 0.05 * u_long[1]], color="0.45", lw=0.65, zorder=4)
    ax.annotate("", xy=wl + off_a, xytext=pw + off_a, arrowprops=dict(arrowstyle="<->", color="#1e293b", lw=0.85))
    ax.text(*(0.5 * (pw + wl) + off_a + 0.14 * u_long), r"$a$", ha="center", va="center", fontsize=10.5, color="#0f172a")

    off_d = -0.32 * u_lat
    ax.plot([pw[0], pw[0] + off_d[0] - 0.05 * u_lat[0]],
            [pw[1], pw[1] + off_d[1] - 0.05 * u_lat[1]], color="0.45", lw=0.65, zorder=4)
    ax.plot([p[0], p[0] + off_d[0] - 0.05 * u_lat[0]],
            [p[1], p[1] + off_d[1] - 0.05 * u_lat[1]], color="0.45", lw=0.65, zorder=4)
    ax.annotate("", xy=p + off_d, xytext=pw + off_d, arrowprops=dict(arrowstyle="<->", color="#1f77b4", lw=0.95))
    ax.text(*(0.5 * (pw + p) + off_d - 0.15 * u_lat + 0.25 * u_long), r"$d$",
            ha="center", va="center", fontsize=10.5, color="#1f77b4")

    ax.scatter([pw[0]], [pw[1]], color="#0f172a", s=24, zorder=6)
    ax.scatter([p[0]], [p[1]], color="#1f77b4", s=30, zorder=6)
    ax.text(pw[0] - 0.08, pw[1] - 0.14, r"$P_w$", ha="right", va="top", fontsize=10.0, color="#0f172a")
    ax.text(p[0] - 0.03, p[1] + 0.15, r"$P(x, y)$", ha="right", va="bottom", fontsize=10.0, color="#1f77b4")

    ax.annotate("", xy=p + 0.54 * u_long, xytext=p + 0.02 * u_long,
                arrowprops=dict(arrowstyle="-|>", color="#1f77b4", lw=1.35))
    ax.text(*(p + 0.60 * u_long + 0.05 * u_lat), r"$v$", ha="left", va="center", fontsize=11.0, color="#1f77b4")

    ax.add_patch(FancyArrowPatch(
        pw + 0.28 * np.array([np.cos(th + 0.50), np.sin(th + 0.50)]),
        pw + 0.28 * np.array([np.cos(th + 2.15), np.sin(th + 2.15)]),
        connectionstyle="arc3,rad=0.45", arrowstyle="-|>", mutation_scale=8.5,
        color="#d62728", lw=1.1, zorder=5,
    ))
    ax.text(*(pw + 0.40 * np.array([np.cos(th + 2.08), np.sin(th + 2.08)])),
            r"$\omega$", ha="center", va="center", fontsize=10.5, color="#d62728")

    ax.text(*(wl + 0.30 * u_lat + 0.04 * u_long), r"$\dot{\phi}_l$", ha="center", va="center", fontsize=9.8, color="#1e293b")
    ax.text(*(wr - 0.25 * u_lat + 0.16 * u_long), r"$\dot{\phi}_r$", ha="center", va="center", fontsize=9.8, color="#1e293b")

    wc_in, r_in = np.array([2.92, 0.80]), 0.28
    ax.add_patch(Circle(wc_in, r_in, facecolor="#f1f5f9", edgecolor="#0f172a", linewidth=1.05, zorder=2))
    ax.scatter([wc_in[0]], [wc_in[1]], color="#0f172a", s=12, zorder=4)
    ax.plot([wc_in[0], wc_in[0] + r_in * np.cos(0.70)],
            [wc_in[1], wc_in[1] + r_in * np.sin(0.70)], color="#0f172a", lw=0.95, zorder=4)
    ax.text(wc_in[0] - 0.01, wc_in[1] + 0.15, r"$r$", ha="center", va="center", fontsize=9.8)
    ax.text(wc_in[0], wc_in[1] - r_in - 0.07, "wheel (side)", ha="center", va="top", fontsize=7.6, color="0.3")

    ax.set_xlim(-0.14, 3.58)
    ax.set_ylim(-0.08, 2.48)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig.savefig(output_path)
    plt.close(fig)


def generate_fig3_block_diagram(output_path: Path) -> None:
    """Figure 3: Clean 3-panel block diagrams for (a) FF-4, (b) Aug-1, (c) Aug-2*/2I*."""
    plt.rcParams.update({
        "font.size": 8.5,
        "mathtext.fontset": "cm",
    })

    fig, ax = plt.subplots(figsize=(7.1, 3.84))
    ax.set_xlim(0.0, 15.40)
    ax.set_ylim(0.0, 8.32)
    ax.set_aspect("equal")
    ax.axis("off")

    ink = "#0f172a"
    blue = "#1f77b4"
    aw_col = "#b91c1c"
    opt_col = "#475569"
    box_bg = "#f8fafc"
    pdc_bg = "#e8f1fa"
    ff_bg = "#eff6ff"
    aw_bg = "#fef2f2"
    plant_bg = "#ecfdf5"
    PAD = 0.04  # FancyBboxPatch visual outward padding

    def draw_box(x, y, w, h, text="", *, fc=box_bg, ec=ink, lw=1.05, ls="-",
                 fontsize=7.8, text_color=ink, zorder=3):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad={PAD},rounding_size=0.08",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(patch)
        if text:
            ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center",
                    fontsize=fontsize, color=text_color, zorder=zorder + 1, linespacing=1.16)

    def draw_sum(cx, cy, r=0.16, signs=("+", "-"), ec=ink, pos="lb"):
        ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=ec, lw=0.95, zorder=4))
        if pos == "lb":
            ax.text(cx - r * 0.48, cy + r * 0.04, signs[0], ha="center", va="center",
                    fontsize=7.2, color=ec, zorder=5)
            ax.text(cx + r * 0.04, cy - r * 0.50, signs[1], ha="center", va="center",
                    fontsize=7.6, color=ec, zorder=5)
        elif pos == "lt":
            ax.text(cx - r * 0.48, cy, signs[0], ha="center", va="center",
                    fontsize=7.6, color=ec, zorder=5)
            ax.text(cx, cy + r * 0.48, signs[1], ha="center", va="center",
                    fontsize=7.2, color=ec, zorder=5)
        elif pos == "tr":
            ax.text(cx, cy + r * 0.48, signs[0], ha="center", va="center",
                    fontsize=7.6, color=ec, zorder=5)
            ax.text(cx + r * 0.48, cy, signs[1], ha="center", va="center",
                    fontsize=7.2, color=ec, zorder=5)

    def arrow(p1, p2, *, color=ink, lw=0.95, ls="-", zorder=3):
        ax.annotate(
            "", xy=p2, xytext=p1,
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                shrinkA=0, shrinkB=0, mutation_scale=8.2,
            ),
            zorder=zorder,
        )

    def line(pts, *, color=ink, lw=0.95, ls="-", zorder=2):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, lw=lw, linestyle=ls, zorder=zorder)

    def dot(x, y, color=ink):
        ax.scatter([x], [y], s=10, color=color, zorder=6)

    # Shared horizontal columns across all 3 panels
    x_sum = 1.24
    x_sat, w_sat = 9.48, 1.46
    x_pl, w_pl = 12.02, 2.22
    x_out = 15.18

    # ==================================================================
    # PANEL (a): Global-Frame Feed-Forward PDC (FF-4, 4 rules)
    # ==================================================================
    ax.text(0.08, 8.18, "(a) Global-frame feed-forward PDC (FF-4, 4 rules, Sec. III-D)",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color=ink)

    y_ff_top = 7.62
    y_ff_mid = 6.76
    y_ff_fb = 5.98

    draw_sum(x_sum, y_ff_mid, r=0.16, signs=("+", "-"), pos="lb")
    arrow((0.08, y_ff_mid), (x_sum - 0.16, y_ff_mid))
    ax.text(0.10, y_ff_mid + 0.11, r"$q_{r,xy}$", ha="left", va="bottom", fontsize=8.3)

    x_p4, w_p4, h_p4 = 2.52, 3.04, 0.74
    draw_box(x_p4, y_ff_mid - h_p4 / 2.0, w_p4, h_p4, fc=pdc_bg, ec=blue, lw=1.1)
    ax.text(x_p4 + w_p4 / 2.0, y_ff_mid + 0.21, "4-Rule T-S PDC", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=ink, zorder=4)
    ax.text(x_p4 + w_p4 / 2.0, y_ff_mid - 0.12, r"$u_{\mathrm{fz}} = -\sum_i h_i(\theta)\, F_i\, e$",
            ha="center", va="center", fontsize=7.6, color=ink, zorder=4)
    arrow((x_sum + 0.16, y_ff_mid), (x_p4 - PAD, y_ff_mid))
    ax.text(1.92, y_ff_mid + 0.08, r"$e$", ha="center", va="bottom", fontsize=8.6)

    x_ff, w_ff, h_ff = 2.52, 3.04, 0.46
    draw_box(x_ff, y_ff_top - h_ff / 2.0, w_ff, h_ff,
             r"FF: $B_{xy}(\theta,d)^{-1}\dot{q}_{r,xy}$",
             fc=ff_bg, ec=blue, lw=0.95, fontsize=7.8)
    arrow((0.08, y_ff_top), (x_ff - PAD, y_ff_top))
    ax.text(0.10, y_ff_top + 0.09, r"$\dot{q}_{r,xy}$", ha="left", va="bottom", fontsize=8.3)

    x_s_u = 7.20
    draw_sum(x_s_u, y_ff_mid, r=0.16, signs=("-", "+"), pos="lt")
    arrow((x_p4 + w_p4 + PAD, y_ff_mid), (x_s_u - 0.16, y_ff_mid))
    ax.text(6.36, y_ff_mid + 0.09, r"$u_{\mathrm{fz}}$", ha="center", va="bottom", fontsize=8.4)
    line([(x_ff + w_ff + PAD, y_ff_top), (x_s_u, y_ff_top)])
    arrow((x_s_u, y_ff_top), (x_s_u, y_ff_mid + 0.16))
    ax.text(6.36, y_ff_top + 0.08, r"$u_{\mathrm{ff}}$", ha="center", va="bottom", fontsize=8.4)

    h_sat_a = 0.68
    draw_box(x_sat, y_ff_mid - h_sat_a / 2.0, w_sat, h_sat_a,
             r"$\mathrm{sat}(u)$" + "\n" + r"$\pm v_{\max},\pm\omega_{\max}$",
             fc="white", ec=aw_col, lw=1.05, fontsize=7.1)
    arrow((x_s_u + 0.16, y_ff_mid), (x_sat - PAD, y_ff_mid))
    ax.text(8.40, y_ff_mid + 0.09, r"$u$", ha="center", va="bottom", fontsize=8.6)

    h_pl_a = 0.90
    draw_box(x_pl, y_ff_mid - h_pl_a / 2.0 + 0.08, w_pl, h_pl_a,
             "WMR Plant (TB4)\n" r"$\dot{q}_{xy} = B_{xy}(\theta,d)\,u_{\mathrm{sat}}$",
             fc=plant_bg, ec="#047857", lw=1.15, fontsize=6.9)
    arrow((x_sat + w_sat + PAD, y_ff_mid), (x_pl - PAD, y_ff_mid))
    ax.text(11.48, y_ff_mid + 0.10, r"$u_{\mathrm{sat}}$", ha="center", va="bottom", fontsize=8.3)

    line([(x_pl + w_pl + PAD, y_ff_mid), (x_out, y_ff_mid)])
    ax.text(14.72, y_ff_mid + 0.10, r"$q_{xy},\theta$", ha="center", va="bottom", fontsize=7.9)
    line([(x_out, y_ff_mid), (x_out, y_ff_fb), (x_sum, y_ff_fb)])
    arrow((x_sum, y_ff_fb), (x_sum, y_ff_mid - 0.16))
    ax.text(1.90, y_ff_fb + 0.06, r"$q_{xy}$", ha="center", va="bottom", fontsize=8.2)

    x_th_a = 5.20
    dot(x_th_a, y_ff_fb, color=blue)
    arrow((x_th_a, y_ff_fb), (x_th_a, y_ff_mid - h_p4 / 2.0 - PAD), color=blue, lw=0.88, ls="--")
    ax.text(x_th_a + 0.14, 0.5 * (y_ff_fb + y_ff_mid - h_p4 / 2.0 - PAD),
            r"$\theta$", ha="left", va="center", fontsize=8.2, color=blue)
    arrow((x_th_a, y_ff_mid + h_p4 / 2.0 + PAD), (x_th_a, y_ff_top - h_ff / 2.0 - PAD),
          color=blue, lw=0.88, ls="--")

    # Separator a / b
    ax.plot([0.08, 15.26], [5.80, 5.80], color="0.75", lw=0.75, linestyle="-", zorder=1)

    # ==================================================================
    # PANEL (b): First-Order Augmented PDC (Aug-1, 8 rules, pose-only)
    # ==================================================================
    ax.text(0.08, 5.62, "(b) First-order feed-forward-free augmented PDC (Aug-1, 8 rules, pose-only, Sec. III-E)",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color=ink)

    y_a1_mid = 4.92
    y_a1_fb = 4.10

    draw_sum(x_sum, y_a1_mid, r=0.16, signs=("+", "-"), pos="lb")
    arrow((0.08, y_a1_mid), (x_sum - 0.16, y_a1_mid))
    ax.text(0.10, y_a1_mid + 0.11, r"$q_{r,xy}$", ha="left", va="bottom", fontsize=8.3)

    x_p1, w_p1, h_p1 = 2.52, 3.04, 0.78
    draw_box(x_p1, y_a1_mid - h_p1 / 2.0, w_p1, h_p1, fc=pdc_bg, ec=blue, lw=1.1)
    ax.text(x_p1 + w_p1 / 2.0, y_a1_mid + 0.22, "8-Rule T-S PDC", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=ink, zorder=4)
    ax.text(x_p1 + w_p1 / 2.0, y_a1_mid - 0.13, r"$-\sum_i h_i(\theta,\dot{\theta})\, F_i\, x_1$",
            ha="center", va="center", fontsize=7.5, color=ink, zorder=4)
    arrow((x_sum + 0.16, y_a1_mid), (x_p1 - PAD, y_a1_mid))
    ax.text(1.92, y_a1_mid + 0.08, r"$e$", ha="center", va="bottom", fontsize=8.6)

    # Single integrator (u_dot -> u)
    x_i_a1, w_i_a1, h_i_a1 = 6.72, 1.56, 0.78
    draw_box(x_i_a1, y_a1_mid - h_i_a1 / 2.0, w_i_a1, h_i_a1, fc="white", ec=ink, lw=1.05)
    ax.text(x_i_a1 + w_i_a1 / 2.0, y_a1_mid + 0.23, "Clamp + AW", ha="center", va="center",
            fontsize=7.2, color=ink, zorder=4)
    ax.text(x_i_a1 + w_i_a1 / 2.0, y_a1_mid - 0.15, r"$\int dt$", ha="center", va="center",
            fontsize=6.6, color=ink, zorder=4)
    arrow((x_p1 + w_p1 + PAD, y_a1_mid), (x_i_a1 - PAD, y_a1_mid))
    ax.text(6.14, y_a1_mid + 0.09, r"$\dot{u}$", ha="center", va="bottom", fontsize=8.6)

    # Saturation + Plant aligned with (a) and (c)
    draw_box(x_sat, y_a1_mid - h_sat_a / 2.0, w_sat, h_sat_a,
             r"$\mathrm{sat}(u)$" + "\n" + r"$\pm v_{\max},\pm\omega_{\max}$",
             fc="white", ec=aw_col, lw=1.05, fontsize=7.1)
    arrow((x_i_a1 + w_i_a1 + PAD, y_a1_mid), (x_sat - PAD, y_a1_mid))
    ax.text(8.88, y_a1_mid + 0.09, r"$u$", ha="center", va="bottom", fontsize=8.6)

    draw_box(x_pl, y_a1_mid - 0.42, w_pl, 0.84,
             "WMR Plant (TB4)\n" r"$\dot{q}_{xy} = B_{xy}(\theta,d)\,u_{\mathrm{sat}}$",
             fc=plant_bg, ec="#047857", lw=1.15, fontsize=6.9)
    arrow((x_sat + w_sat + PAD, y_a1_mid), (x_pl - PAD, y_a1_mid))
    ax.text(11.48, y_a1_mid + 0.10, r"$u_{\mathrm{sat}}$", ha="center", va="bottom", fontsize=8.3)

    line([(x_pl + w_pl + PAD, y_a1_mid), (x_out, y_a1_mid)])
    ax.text(14.72, y_a1_mid + 0.10, r"$q_{xy},\dot{q}_{xy}$", ha="center", va="bottom", fontsize=7.7)
    ax.text(14.72, y_a1_mid - 0.10, r"$\theta,\dot{\theta}$", ha="center", va="top", fontsize=7.7)
    line([(x_out, y_a1_mid), (x_out, y_a1_fb), (x_sum, y_a1_fb)])
    arrow((x_sum, y_a1_fb), (x_sum, y_a1_mid - 0.16))
    ax.text(1.90, y_a1_fb + 0.06, r"$q_{xy}$", ha="center", va="bottom", fontsize=8.2)

    # Direct q_dot_xy and z=(theta, theta_dot) taps into Aug-1 PDC
    y_a1_gap_mid = 0.5 * (y_a1_fb + y_a1_mid - h_p1 / 2.0 - PAD)
    x_qd_a1 = 3.28
    dot(x_qd_a1, y_a1_fb)
    arrow((x_qd_a1, y_a1_fb), (x_qd_a1, y_a1_mid - h_p1 / 2.0 - PAD))
    ax.text(x_qd_a1 + 0.14, y_a1_gap_mid, r"$\dot{q}_{xy}$", ha="left", va="center", fontsize=8.2)

    x_z_a1 = 4.92
    dot(x_z_a1, y_a1_fb, color=blue)
    arrow((x_z_a1, y_a1_fb), (x_z_a1, y_a1_mid - h_p1 / 2.0 - PAD), color=blue, lw=0.88, ls="--")
    ax.text(x_z_a1 + 0.12, y_a1_gap_mid, r"$z=(\theta,\dot{\theta})$", ha="left", va="center",
            fontsize=7.6, color=blue)

    # Separator b / c
    ax.plot([0.08, 15.26], [3.92, 3.92], color="0.75", lw=0.75, linestyle="-", zorder=1)

    # ==================================================================
    # PANEL (c): Second-Order Augmented PDC & Anti-Windup (Aug-2*, Aug-2I*)
    # ==================================================================
    ax.text(0.08, 3.74, "(c) Second-order feed-forward-free augmented PDC & anti-windup (Aug-2R/2C, Aug-2IR/2IC, Secs. III-E & IV)",
            ha="left", va="center", fontsize=8.0, fontweight="bold", color=ink)

    aw_frame = FancyBboxPatch(
        (5.58, 0.94), 5.60, 2.54,
        boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor=aw_bg, edgecolor=aw_col, linewidth=0.95, linestyle="--", zorder=1,
    )
    ax.add_patch(aw_frame)
    ax.text(8.38, 3.35, "Double Integrator & Anti-Windup (Eq. 14)",
            ha="center", va="center", fontsize=7.3, color=aw_col, fontweight="bold", zorder=2)

    y_e = 2.54
    y_ed = 1.94

    draw_sum(x_sum, y_e)
    draw_sum(x_sum, y_ed)

    arrow((0.08, y_e), (x_sum - 0.16, y_e))
    ax.text(0.08, y_e + 0.10, r"$q_{r,xy}$", ha="left", va="bottom", fontsize=8.2)
    arrow((0.08, y_ed), (x_sum - 0.16, y_ed))
    ax.text(0.08, y_ed + 0.10, r"$\dot{q}_{r,xy}$", ha="left", va="bottom", fontsize=8.2)

    # Optional integral block (Aug-2I only)
    x_int, y_int, w_int, h_int = 1.88, 2.79, 0.72, 0.46
    draw_box(x_int, y_int, w_int, h_int, r"$\int dt$", fc="white", ec=opt_col,
             lw=0.85, ls="--", fontsize=6.1, text_color=opt_col)
    ax.text(x_int + w_int / 2.0, y_int + h_int + PAD + 0.04, "Aug-2I",
            ha="center", va="bottom", fontsize=6.7, color=opt_col, style="italic")

    # T-S PDC Controller block
    x_pdc, y_pdc, w_pdc, h_pdc = 3.12, 1.72, 1.86, 1.56
    draw_box(x_pdc, y_pdc, w_pdc, h_pdc, fc=pdc_bg, ec=blue, lw=1.15)
    ax.text(x_pdc + w_pdc / 2.0, y_pdc + h_pdc * 0.73, "T-S Fuzzy PDC",
            ha="center", va="center", fontsize=8.0, color=ink, fontweight="bold", zorder=4)
    ax.text(x_pdc + w_pdc / 2.0, y_pdc + h_pdc * 0.34,
            r"$-\sum_i h_i(z)\, F_i\, x$",
            ha="center", va="center", fontsize=8.0, color=ink, zorder=4)

    arrow((x_sum + 0.16, y_e), (x_pdc - PAD, y_e))
    ax.text(2.24, y_e - 0.08, r"$e$", ha="center", va="top", fontsize=8.6)
    x_e_tap = 1.58
    dot(x_e_tap, y_e)
    y_int_mid = y_int + h_int / 2.0
    line([(x_e_tap, y_e), (x_e_tap, y_int_mid)], color=opt_col, lw=0.85, ls="--")
    arrow((x_e_tap, y_int_mid), (x_int - PAD, y_int_mid), color=opt_col, lw=0.85, ls="--")
    arrow((x_int + w_int + PAD, y_int_mid), (x_pdc - PAD, y_int_mid),
          color=opt_col, lw=0.85, ls="--")
    ax.text(2.86, y_int_mid + 0.08, r"$e_I$", ha="center", va="bottom",
            fontsize=7.6, color=opt_col)

    arrow((x_sum + 0.16, y_ed), (x_pdc - PAD, y_ed))
    ax.text(2.24, y_ed - 0.10, r"$\dot{e}$", ha="center", va="top", fontsize=8.6)

    # Solid double-integrator chain + anti-windup
    y_main = 2.52

    x_i1, w_i, h_i = 5.66, 0.88, 0.76
    draw_box(x_i1, y_main - h_i / 2.0, w_i, h_i, fc="white", ec=ink, lw=1.05)
    ax.text(x_i1 + w_i / 2.0, y_main + 0.22, "Clamp", ha="center", va="center",
            fontsize=7.2, color=ink, zorder=4)
    ax.text(x_i1 + w_i / 2.0, y_main - 0.15, r"$\int dt$", ha="center", va="center",
            fontsize=6.6, color=ink, zorder=4)
    arrow((x_pdc + w_pdc + PAD, y_main), (x_i1 - PAD, y_main))
    ax.text(5.30, y_main + 0.09, r"$\ddot{u}$", ha="center", va="bottom", fontsize=8.8)

    x_aw_sum = 7.26
    draw_sum(x_aw_sum, y_main, r=0.15, signs=("+", "+"), ec=aw_col)
    arrow((x_i1 + w_i + PAD, y_main), (x_aw_sum - 0.15, y_main))
    ax.text(6.85, y_main + 0.09, r"$u_{\mathrm{acc}}$", ha="center", va="bottom", fontsize=8.0)

    x_i2 = 7.72
    draw_box(x_i2, y_main - h_i / 2.0, w_i, h_i, fc="white", ec=ink, lw=1.05)
    ax.text(x_i2 + w_i / 2.0, y_main + 0.22, "Clamp", ha="center", va="center",
            fontsize=7.2, color=ink, zorder=4)
    ax.text(x_i2 + w_i / 2.0, y_main - 0.15, r"$\int dt$", ha="center", va="center",
            fontsize=6.6, color=ink, zorder=4)
    arrow((x_aw_sum + 0.15, y_main), (x_i2 - PAD, y_main))

    h_sat = 0.68
    draw_box(x_sat, y_main - h_sat / 2.0, w_sat, h_sat,
             r"$\mathrm{sat}(u)$" + "\n" + r"$\pm v_{\max},\pm\omega_{\max}$",
             fc="white", ec=aw_col, lw=1.05, fontsize=7.1)
    arrow((x_i2 + w_i + PAD, y_main), (x_sat - PAD, y_main))
    x_diff = 9.10
    ax.text(x_diff, y_main + 0.10, r"$u$", ha="center", va="bottom", fontsize=8.8)

    y_diff = 1.42
    draw_sum(x_diff, y_diff, r=0.15, signs=("-", "+"), ec=aw_col, pos="tr")
    dot(x_diff, y_main)
    arrow((x_diff, y_main), (x_diff, y_diff + 0.15), color=aw_col, lw=0.90)

    x_tap_sat = 11.10
    dot(x_tap_sat, y_main)
    line([(x_tap_sat, y_main), (x_tap_sat, y_diff)], color=aw_col, lw=0.90)
    arrow((x_tap_sat, y_diff), (x_diff + 0.15, y_diff), color=aw_col, lw=0.90)

    x_kaw, y_kaw, w_kaw, h_kaw = 7.42, 1.22, 0.58, 0.40
    draw_box(x_kaw, y_kaw, w_kaw, h_kaw, r"$k_{\mathrm{aw}}$",
             fc="white", ec=aw_col, lw=0.95, fontsize=8.0, text_color=aw_col)
    arrow((x_diff - 0.15, y_diff), (x_kaw + w_kaw + PAD, y_diff), color=aw_col, lw=0.90)
    ax.text(8.54, y_diff + 0.11, r"$u_{\mathrm{sat}}\!-\!u$", ha="center", va="bottom",
            fontsize=6.8, color=aw_col)

    line([(x_kaw - PAD, y_diff), (x_aw_sum, y_diff)], color=aw_col, lw=0.90)
    arrow((x_aw_sum, y_diff), (x_aw_sum, y_main - 0.15), color=aw_col, lw=0.90)
    dot(x_aw_sum, y_diff, color=aw_col)
    line([(x_aw_sum, y_diff), (x_i1 + w_i / 2.0, y_diff)], color=aw_col, lw=0.85, ls=":")
    arrow((x_i1 + w_i / 2.0, y_diff), (x_i1 + w_i / 2.0, y_main - h_i / 2.0 - PAD),
          color=aw_col, lw=0.85, ls=":")
    ax.text(6.68, y_diff - 0.12, "reset/freeze", ha="center", va="top",
            fontsize=6.9, color=aw_col, style="italic")

    # Plant block (panel c)
    draw_box(
        x_pl, y_main - 0.46, w_pl, 0.92,
        "WMR Plant (TB4)\n" r"$\dot{q}_{xy} = B_{xy}(\theta,d)\,u_{\mathrm{sat}}$",
        fc=plant_bg, ec="#047857", lw=1.15, fontsize=6.9,
    )
    arrow((x_sat + w_sat + PAD, y_main), (x_pl - PAD, y_main))
    ax.text(11.60, y_main + 0.10, r"$u_{\mathrm{sat}}$", ha="center", va="bottom", fontsize=8.3)

    # Feedback rails & solid velocity filter
    line([(x_pl + w_pl + PAD, y_main), (x_out, y_main)])
    ax.text(14.72, y_main + 0.10, r"$q_{xy},\dot{q}_{xy}$", ha="center", va="bottom", fontsize=7.7)
    ax.text(14.72, y_main - 0.10, r"$\theta,\dot{\theta}$", ha="center", va="top", fontsize=7.7)

    y_fb1 = 0.16
    y_fb2 = 0.50
    x_fb_left = 0.84
    line([(x_out, y_main), (x_out, y_fb1)])
    dot(x_out, y_fb2)

    line([(x_out, y_fb1), (x_fb_left, y_fb1)])
    line([(x_fb_left, y_fb1), (x_fb_left, y_e - 0.28)])
    line([(x_fb_left, y_e - 0.28), (x_sum, y_e - 0.28)])
    arrow((x_sum, y_e - 0.28), (x_sum, y_e - 0.16))
    ax.text(1.26, y_fb1 + 0.05, r"$q_{xy}$", ha="center", va="bottom", fontsize=8.2)

    line([(x_out, y_fb2), (x_sum, y_fb2)])
    arrow((x_sum, y_fb2), (x_sum, y_ed - 0.16))
    ax.text(1.76, y_fb2 + 0.05, r"$\dot{q}_{xy}$", ha="center", va="bottom", fontsize=8.2)

    x_flt, y_flt, w_flt, h_flt = 2.54, 0.78, 2.12, 0.50
    draw_box(
        x_flt, y_flt, w_flt, h_flt,
        "Velocity Filter\n" r"$\ddot{q}_{xy}=(\dot{q}_{xy}-f)/\tau$",
        fc="white", ec=ink, lw=0.95, fontsize=7.0,
    )
    dot(3.64, y_fb2)
    arrow((3.64, y_fb2), (3.64, y_flt - PAD))
    arrow((3.64, y_flt + h_flt + PAD), (3.64, y_pdc - PAD))
    ax.text(3.78, 0.5 * (y_flt + h_flt + PAD + y_pdc - PAD),
            r"$\ddot{q}_{xy}$", ha="left", va="center", fontsize=8.2)

    x_sched = 4.78
    dot(x_sched, y_fb2, color=blue)
    arrow((x_sched, y_fb2), (x_sched, y_pdc - PAD), color=blue, lw=0.88, ls="--")
    ax.text(5.16, 1.08, r"$z$" + "\n" + r"$(\theta,\dot{\theta})$", ha="center", va="center",
            fontsize=6.8, color=blue, linespacing=1.05)

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig.savefig(output_path)
    plt.close(fig)


def generate_fig3_benchmark(
    traces: dict[str, SimulationMetrics],
    traj_quintic: Trajectory,
    output_path: Path,
) -> None:
    """Figure 3: Tracking error norm and linear/angular control commands in MuJoCo."""
    plt.rcParams.update({
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.5,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "mathtext.fontset": "dejavusans",
    })
    fig, (ax_err, ax_v, ax_w) = plt.subplots(1, 3, figsize=(7.1, 2.55), layout="constrained")
    selected = [
        ("FF-4", "FF-4", "#1f77b4", "-"),
        ("Guechi", "Guechi", "#ff7f0e", "--"),
        ("Aug-2R (AW)", "Aug-2R (AW)", "#2ca02c", "-"),
        ("Aug-2C (AW)", "Aug-2C (AW)", "#9467bd", "-."),
        ("Aug-2IC (AW)", "Aug-2IC (AW)", "#d62728", ":"),
    ]
    handles, labels_leg = [], []
    # Plot subtle reference speed profiles behind the control curves
    h_ref, = ax_v.plot(traj_quintic.time, traj_quintic.v, color="0.45", linestyle="--", linewidth=0.95, alpha=0.85, zorder=1)
    ax_w.plot(traj_quintic.time, traj_quintic.w, color="0.45", linestyle="--", linewidth=0.95, alpha=0.85, zorder=1)

    for key, label, color, ls in selected:
        m = traces[key]
        assert m.time is not None and m.err_norm is not None and m.u_hist is not None
        h_line, = ax_err.plot(m.time, m.err_norm * 1e3, color=color, linestyle=ls, linewidth=1.1)
        ax_v.plot(m.time, m.u_hist[:, 0], color=color, linestyle=ls, linewidth=1.1)
        ax_w.plot(m.time, m.u_hist[:, 1], color=color, linestyle=ls, linewidth=1.1)
        handles.append(h_line)
        labels_leg.append(label)

    h_lim = ax_v.axhline(V_MAX, color="k", linestyle=":", linewidth=0.8, alpha=0.7)
    ax_v.axhline(-V_MAX, color="k", linestyle=":", linewidth=0.8, alpha=0.7)
    ax_w.axhline(W_MAX, color="k", linestyle=":", linewidth=0.8, alpha=0.7)
    ax_w.axhline(-W_MAX, color="k", linestyle=":", linewidth=0.8, alpha=0.7)
    handles.extend([h_ref, h_lim])
    labels_leg.extend(["ref. ($v_r, \\omega_r$)", "sat. limit"])

    ax_err.set_xlabel("time [s]")
    ax_err.set_ylabel("position error norm [mm]")
    ax_err.set_title("(a) Position tracking error")
    ax_err.grid(True, alpha=0.3)

    ax_v.set_xlabel("time [s]")
    ax_v.set_ylabel("$v$ [m/s]")
    ax_v.set_title("(b) Linear velocity command")
    ax_v.set_ylim(-0.56, 0.56)
    ax_v.grid(True, alpha=0.3)

    ax_w.set_xlabel("time [s]")
    ax_w.set_ylabel("$\\omega$ [rad/s]")
    ax_w.set_title("(c) Angular velocity command")
    ax_w.set_ylim(-2.15, 2.15)
    ax_w.grid(True, alpha=0.3)

    fig.legend(
        handles=handles, labels=labels_leg, loc="outside upper center",
        ncol=7, frameon=False, columnspacing=0.8, handlelength=1.45,
    )
    fig.savefig(output_path)
    plt.close(fig)
