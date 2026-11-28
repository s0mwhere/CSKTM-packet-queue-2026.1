"""
plotting.py
===========
Draws every figure from the saved CSV points.  It never re-runs a model:
analytical.py and simulation.py save the numbers, this file only reads them,
so you can restyle the graphs without recomputing anything.

Figures written to cfg.FIGURE_DIR  (one PNG each, 2x2 panels of the 4 graphs
required by the topic: loss %, N, time in system, throughput):

  4 main groups  (theory/simulation x system scheme), 4 curves K = 1,5,15,50:
      analytical_MM1K.png    analytical_MD1K.png
      simulation_MM1K.png    simulation_MD1K.png
  compare_models.png         M/M/1/K vs M/D/1/K (theory)  -> which is better
  validate_MM1K.png          simulation dots on top of theory lines
  validate_MD1K.png

Run `python plotting.py` after analytical.py and simulation.py.
"""

import csv
import os

import matplotlib
matplotlib.use("Agg")                       # draw to files, no window needed
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import config as cfg

# ----------------------------------------------------------------------
# Style
# ----------------------------------------------------------------------
# One colour per K, always the same K -> same colour in every figure.
# Colours are a colour-blind-checked categorical set; because a few are pale
# on white, each K also gets its own marker shape and a label at the line end.
K_COLORS = {1: "#257de0", 5: "#f47230", 15: "#00b894", 50: "#f2a600"}
K_MARKERS = {1: "o", 5: "s", 15: "^", 50: "D"}
INK, INK_SOFT, GRID = "#191919", "#666666", "#e6e6e6"

# (csv column, y-axis label, panel title, scale factor for display)
PANELS = [
    ("loss_prob",       "Packet loss (%)",              "Packet loss",             100.0),
    ("avg_packets",     "Packets in system, N",         "Average packets in system", 1.0),
    ("avg_delay_ms",    "Time in system, T (ms)",       "Average time in system",    1.0),
    ("throughput_mbps", "Throughput (Mbit/s)",          "Throughput",                1.0),
]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_SOFT,
    "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


# ----------------------------------------------------------------------
# Reading the saved points
# ----------------------------------------------------------------------
def load_points(kind, model_key):
    """
    Read results/<kind>/<model>.csv  (kind = 'analytical' or 'simulation')
    and return {K: (rho_list, {metric: value_list})} sorted by rho.
    """
    folder = cfg.ANALYTIC_DIR if kind == "analytical" else cfg.SIM_DIR
    path = os.path.join(folder, f"{model_key}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing - run analytical.py / simulation.py first")

    data = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            K = int(row["K"])
            rho_list, cols = data.setdefault(K, ([], {m: [] for m in cfg.METRICS}))
            rho_list.append(float(row["rho"]))
            for m in cfg.METRICS:
                cols[m].append(float(row[m]))
    return data


# ----------------------------------------------------------------------
# Small drawing helpers
# ----------------------------------------------------------------------
def draw_curve(ax, rho, y, K, style="line", dashed=False):
    """Draw one K curve: a line (theory) or markers only (simulation)."""
    c, mk = K_COLORS[K], K_MARKERS[K]
    if style == "line":
        ax.plot(rho, y, color=c, lw=2, ls="--" if dashed else "-")
    elif style == "markers":
        ax.plot(rho, y, ls="none", marker=mk, ms=5.5, color=c,
                markeredgecolor="white", markeredgewidth=0.8)
    else:  # "both": line with markers every few points
        ax.plot(rho, y, color=c, lw=2, marker=mk, ms=5.5, markevery=3,
                markeredgecolor="white", markeredgewidth=0.8)


def label_line_ends(ax, ends):
    """
    Write 'K=..' just right of each curve's last point.
    ends = [(K, y_last), ...].  Curves that finish at nearly the same height
    (closer than 5% of the axis height) share ONE merged label such as
    'K=15, 50', placed at their average height, so a label is never shown
    beside the wrong line.
    """
    ymin, ymax = ax.get_ylim()
    gap = 0.05 * (ymax - ymin)
    groups = []                                   # each: [[K, ...], [y, ...]]
    for K, y in sorted(ends, key=lambda e: e[1]):
        if groups and y - groups[-1][1][-1] < gap:
            groups[-1][0].append(K)
            groups[-1][1].append(y)
        else:
            groups.append([[K], [y]])
    x = cfg.RHO_MAX + 0.02
    for ks, ys in groups:
        text = "K=" + ", ".join(str(k) for k in sorted(ks))
        ax.text(x, sum(ys) / len(ys), text, va="center", ha="left",
                fontsize=8.5, color=INK_SOFT)


def finish_axes(ax, ylabel, title):
    ax.set_xlabel("Load  ρ = λ/μ")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlim(cfg.RHO_MIN - 0.02, cfg.RHO_MAX + 0.12)  # room for end labels
    ax.axvline(1.0, color=INK_SOFT, lw=0.8, ls=":")       # ρ = 1 : saturation


def k_legend(fig, extra=None):
    """One shared legend for the K colours (+ optional extra entries)."""
    handles = [Line2D([], [], color=K_COLORS[K], marker=K_MARKERS[K], lw=2, ms=6,
                      label=f"K = {K}") for K in cfg.K_VALUES]
    if extra:
        handles += extra
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               frameon=False, bbox_to_anchor=(0.5, -0.005))


def new_panel_figure(title):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(title, x=0.06, ha="left", fontsize=13, fontweight="bold", color=INK)
    return fig, axes.ravel()


def save_fig(fig, name):
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    path = os.path.join(cfg.FIGURE_DIR, name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("saved", path)


# ----------------------------------------------------------------------
# Figure builders
# ----------------------------------------------------------------------
def plot_group(kind, model_key):
    """One of the 4 main groups: 4 graphs x 4 K curves for one (kind, model)."""
    data = load_points(kind, model_key)
    label = cfg.MODELS[model_key]["label"]
    title = f"{kind.capitalize()} results - {label}"
    fig, axes = new_panel_figure(title)
    style = "line" if kind == "analytical" else "both"

    for ax, (col, ylabel, ptitle, scale) in zip(axes, PANELS):
        ends = []
        for K in cfg.K_VALUES:
            rho, cols = data[K]
            y = [v * scale for v in cols[col]]
            draw_curve(ax, rho, y, K, style)
            ends.append((K, y[-1]))
        finish_axes(ax, ylabel, ptitle)
        label_line_ends(ax, ends)
    k_legend(fig)
    save_fig(fig, f"{kind}_{model_key}.png")


def plot_model_comparison():
    """Theory only: M/M/1/K (solid) and M/D/1/K (dashed) on the same axes."""
    mm = load_points("analytical", "MM1K")
    md = load_points("analytical", "MD1K")
    fig, axes = new_panel_figure("M/M/1/K vs M/D/1/K (analytical)")
    for ax, (col, ylabel, ptitle, scale) in zip(axes, PANELS):
        for K in cfg.K_VALUES:
            for data, dashed in ((mm, False), (md, True)):
                rho, cols = data[K]
                draw_curve(ax, rho, [v * scale for v in cols[col]], K, "line", dashed)
        finish_axes(ax, ylabel, ptitle)
    extra = [Line2D([], [], color=INK_SOFT, lw=2, ls="-", label="M/M/1/K"),
             Line2D([], [], color=INK_SOFT, lw=2, ls="--", label="M/D/1/K")]
    k_legend(fig, extra)
    save_fig(fig, "compare_models.png")


def plot_validation(model_key):
    """Theory (line) with simulation (markers) on top, to see how well they agree."""
    ana = load_points("analytical", model_key)
    sim = load_points("simulation", model_key)
    label = cfg.MODELS[model_key]["label"]
    fig, axes = new_panel_figure(f"{label}: simulation (markers) vs analytical (lines)")
    for ax, (col, ylabel, ptitle, scale) in zip(axes, PANELS):
        for K in cfg.K_VALUES:
            rho_a, ca = ana[K]
            rho_s, cs = sim[K]
            draw_curve(ax, rho_a, [v * scale for v in ca[col]], K, "line")
            draw_curve(ax, rho_s[::2], [v * scale for v in cs[col]][::2], K, "markers")
        finish_axes(ax, ylabel, ptitle)
    k_legend(fig)
    save_fig(fig, f"validate_{model_key}.png")


def make_all_figures():
    cfg.ensure_dirs()
    for kind in ("analytical", "simulation"):
        for model_key in cfg.MODELS:
            plot_group(kind, model_key)
    plot_model_comparison()
    for model_key in cfg.MODELS:
        plot_validation(model_key)


if __name__ == "__main__":
    make_all_figures()