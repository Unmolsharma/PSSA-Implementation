"""
pssa/plots.py
=============
Plotting utilities replicating all figures from Sugie et al. (2020).

Figures
-------
  Fig. 3 — Terminal search impact   (pemb vs |V(I)|)
  Fig. 4 — Degree-weighted shifts   (pemb vs |V(I)|)
  Fig. 5 — Schedule comparison      (pemb vs |V(I)|)
  Fig. 6 — Scaling V̄(L) vs L       (main result)
"""

from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------

_STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.grid":        True,
    "grid.alpha":       0.25,
    "grid.linestyle":   "--",
    "font.size":        11,
}


def _apply_style():
    for k, v in _STYLE.items():
        plt.rcParams[k] = v


def _finalize(ax, xlabel: str, ylabel: str, title: str, save_path: Optional[str]):
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Fig. 3: PSSA vs Improved PSSA  (terminal search impact)
# ---------------------------------------------------------------------------

def plot_fig3(
    n_values:    List[int],
    results:     Dict[str, List[float]],   # {"PSSA": [...], "Improved PSSA": [...]}
    L:           int,
    graph_class: str  = "cubic",
    save_path:   Optional[str] = None,
) -> plt.Figure:
    """Replicate Fig. 3: terminal search impact."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(6, 4))

    styles = {
        "PSSA":          ("gray",  "o-", 1.5),
        "Improved PSSA": ("black", "^-", 2.0),
    }
    for label, pembs in results.items():
        col, ls, lw = styles.get(label, ("blue", "s-", 1.5))
        ax.plot(n_values, pembs, ls, color=col, linewidth=lw, markersize=4, label=label)

    ax.axvline(x=L+1, color="black", linestyle="--", linewidth=1.2,
               label=f"Baseline K$_{{L+1}}$ = {L+1}")
    ax.set_xlim(min(n_values), max(n_values))
    ax.set_ylim(-0.05, 1.05)
    _finalize(ax, r"$|V(I)|$", r"$p_{\rm emb}$",
              f"Fig. 3 — Terminal search  |  {graph_class}  |  KG$_{{{L},{L}}}$",
              save_path)
    return fig


# ---------------------------------------------------------------------------
# Fig. 4: Degree-weighted shifts
# ---------------------------------------------------------------------------

def plot_fig4(
    n_values:    List[int],
    results:     Dict[str, List[float]],   # {"normal shift": [...], "weighted shift": [...]}
    L:           int,
    graph_class: str  = "cubic",
    save_path:   Optional[str] = None,
) -> plt.Figure:
    """Replicate Fig. 4: degree-weighted shift impact."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(6, 4))

    styles = {
        "normal shift":   ("gray",  "o-", 1.5),
        "weighted shift": ("black", "^-", 2.0),
    }
    for label, pembs in results.items():
        col, ls, lw = styles.get(label, ("blue", "s-", 1.5))
        ax.plot(n_values, pembs, ls, color=col, linewidth=lw, markersize=4, label=label)

    ax.axvline(x=L+1, color="black", linestyle="--", linewidth=1.2,
               label=f"Baseline = {L+1}")
    ax.set_xlim(min(n_values), max(n_values))
    ax.set_ylim(-0.05, 1.05)
    _finalize(ax, r"$|V(I)|$", r"$p_{\rm emb}$",
              f"Fig. 4 — Weighted shifts  |  {graph_class}  |  KG$_{{{L},{L}}}$",
              save_path)
    return fig


# ---------------------------------------------------------------------------
# Fig. 5: Schedule comparison
# ---------------------------------------------------------------------------

def plot_fig5(
    n_values:    List[int],
    results:     Dict[str, List[float]],
    L:           int,
    graph_class: str  = "cubic",
    save_path:   Optional[str] = None,
) -> plt.Figure:
    """Replicate Fig. 5: four schedule variants."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(6, 4))

    styles = {
        "single linear":      ("gray",  ":",  1.0, "s"),
        "double linear":      ("gray",  "-",  1.8, "o"),
        "single exponential": ("black", ":",  1.0, "s"),
        "double exponential": ("black", "-",  2.0, "^"),
    }
    for label, pembs in results.items():
        col, ls, lw, mk = styles.get(label, ("blue", "-", 1.5, "o"))
        ax.plot(n_values, pembs, color=col, linestyle=ls, linewidth=lw,
                marker=mk, markersize=4, label=label)

    ax.axvline(x=L+1, color="black", linestyle="--", linewidth=1.2,
               label=f"Baseline = {L+1}")
    ax.set_xlim(min(n_values), max(n_values))
    ax.set_ylim(-0.05, 1.05)
    _finalize(ax, r"$|V(I)|$", r"$p_{\rm emb}$",
              f"Fig. 5 — Schedules  |  {graph_class}  |  KG$_{{{L},{L}}}$",
              save_path)
    return fig


# ---------------------------------------------------------------------------
# Fig. 6: Scaling  V̄(L) vs L
# ---------------------------------------------------------------------------

def plot_fig6(
    L_values:       List[int],
    vbar_improved:  List[int],
    vbar_pssa:      Optional[List[int]] = None,
    graph_class:    str   = "cubic",
    paper_slope:    Optional[float] = None,
    save_path:      Optional[str]   = None,
) -> plt.Figure:
    """
    Replicate Fig. 6: embedding threshold V̄(L) vs hardware size L.

    Blue dashed = baseline K_{L+1}.
    Gray        = plain PSSA  (optional).
    Black       = Improved PSSA.
    Red dotted  = paper's expected linear fit c×L (optional).
    """
    _apply_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    baseline = [L + 1 for L in L_values]
    ax.plot(L_values, baseline, "b--", linewidth=1.5, label="Baseline $K_{L+1}$")

    if vbar_pssa:
        ax.plot(L_values, vbar_pssa, "o-", color="gray",
                linewidth=1.5, markersize=5, label="PSSA")

    ax.plot(L_values, vbar_improved, "^-", color="black",
            linewidth=2.0, markersize=6, label="Improved PSSA")

    if paper_slope and L_values:
        fit = [paper_slope * L for L in L_values]
        ax.plot(L_values, fit, "r:", linewidth=1.5,
                label=f"Paper: {paper_slope:.1f}×L")

    ax.set_xlabel("$L$  (hardware side length)", fontsize=11)
    ax.set_ylabel(r"$\bar{V}(L)$  (embedding threshold)", fontsize=11)
    ax.set_title(f"Fig. 6 — Scaling  |  {graph_class}", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25, linestyle="--")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Single pemb curve
# ---------------------------------------------------------------------------

def plot_pemb_curve(
    n_values:    List[int],
    pemb_values: List[float],
    L:           int,
    label:       str  = "Improved PSSA",
    graph_class: str  = "cubic",
    save_path:   Optional[str] = None,
) -> plt.Figure:
    """Plot a single embedding probability curve."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(n_values, pemb_values, "k-^", linewidth=1.8, markersize=5, label=label)
    ax.axvline(x=L+1, color="black", linestyle="--", linewidth=1.2,
               label=f"Baseline = {L+1}")
    ax.set_xlim(min(n_values), max(n_values))
    ax.set_ylim(-0.05, 1.05)
    _finalize(ax, r"$|V(I)|$", r"$p_{\rm emb}$",
              f"Embedding probability  |  {graph_class}  |  KG$_{{{L},{L}}}$",
              save_path)
    return fig
