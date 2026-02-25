#!/usr/bin/env python3
"""
experiments/run_experiments.py
================================
Replication of paper experiments (Sections 4-5, Figs. 3-6).

Usage
-----
    # Quick smoke run (small L, fewer samples, short tmax)
    python experiments/run_experiments.py --mode quick

    # Full paper replication (requires hours)
    python experiments/run_experiments.py --mode full

    # Single experiment
    python experiments/run_experiments.py --mode quick --exp fig6_cubic

Available experiments: fig3, fig4, fig5, fig6_cubic, fig6_ba, fig6_er
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")

from pssa.benchmark import embedding_probability, embedding_threshold, scaling_experiment
from pssa.improved_pssa import ImprovedPSSA
from pssa.graphs import make_graph
from pssa.plots import plot_fig3, plot_fig4, plot_fig5, plot_fig6

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Experiment configurations
# ---------------------------------------------------------------------------

QUICK = dict(tmax=50_000,  n_samples=5,  L_range=list(range(4, 17, 4)))
FULL  = dict(tmax=70_000_000, n_samples=20, L_range=list(range(20, 321, 20)))


# ---------------------------------------------------------------------------
# Fig. 3: Terminal search impact
# ---------------------------------------------------------------------------

def run_fig3(cfg: dict, graph_class: str = "cubic"):
    L = cfg["L_range"][-1]
    n_vals = list(range(L, 4 * L + 1, max(1, L // 5)))
    print(f"\n[Fig 3]  Terminal search impact  |  {graph_class}  |  L={L}")

    from pssa.core import pssa as pssa_alg, kings_graph, guiding_pattern
    from pssa.core import DoubleExponentialSchedule, eemb, invert
    from pssa.terminal_search import terminal_search

    results = {"PSSA": [], "Improved PSSA": []}

    for n in n_vals:
        # plain PSSA
        ok_pssa = 0
        ok_imp  = 0
        H  = kings_graph(L)
        gp = guiding_pattern(L)
        for s in range(cfg["n_samples"]):
            seed = 42 + s * 997
            I    = make_graph(graph_class, n, seed=seed)
            sched = DoubleExponentialSchedule(tmax=cfg["tmax"])
            phi, e = pssa_alg(I, H, gp, sched, seed=seed)
            if e == I.number_of_edges():
                ok_pssa += 1
            # terminal search on same output
            phi_ts = terminal_search(phi, I, H)
            inv_ts = invert(phi_ts)
            e_ts   = eemb(phi_ts, I, H, inv_ts)
            if e_ts == I.number_of_edges():
                ok_imp += 1

        results["PSSA"].append(ok_pssa / cfg["n_samples"])
        results["Improved PSSA"].append(ok_imp / cfg["n_samples"])
        print(f"  n={n}  PSSA={results['PSSA'][-1]:.2f}  "
              f"Improved={results['Improved PSSA'][-1]:.2f}")

    fig = plot_fig3(
        n_vals, results, L, graph_class=graph_class,
        save_path=os.path.join(OUTPUT_DIR, f"fig3_{graph_class}.png"),
    )
    print(f"  → Saved fig3_{graph_class}.png")
    return results


# ---------------------------------------------------------------------------
# Fig. 4: Degree-weighted shifts
# ---------------------------------------------------------------------------

def run_fig4(cfg: dict, graph_class: str = "cubic"):
    L = cfg["L_range"][-1]
    n_vals = list(range(L, 4 * L + 1, max(1, L // 5)))
    print(f"\n[Fig 4]  Degree-weighted shifts  |  {graph_class}  |  L={L}")

    results = {"normal shift": [], "weighted shift": []}

    for n in n_vals:
        for ws, label in [(False, "normal shift"), (True, "weighted shift")]:
            p = embedding_probability(
                n=n, L=L, graph_class=graph_class,
                n_samples=cfg["n_samples"], tmax=cfg["tmax"],
                weighted=ws, base_seed=42,
            )
            results[label].append(p)
        print(f"  n={n}  normal={results['normal shift'][-1]:.2f}  "
              f"weighted={results['weighted shift'][-1]:.2f}")

    plot_fig4(
        n_vals, results, L, graph_class=graph_class,
        save_path=os.path.join(OUTPUT_DIR, f"fig4_{graph_class}.png"),
    )
    print(f"  → Saved fig4_{graph_class}.png")
    return results


# ---------------------------------------------------------------------------
# Fig. 5: Schedule comparison  (Improved PSSA only, varying schedule)
# ---------------------------------------------------------------------------

def run_fig5(cfg: dict, graph_class: str = "cubic"):
    from pssa.core import (
        kings_graph, guiding_pattern, eemb, invert, pssa as pssa_alg,
        DoubleExponentialSchedule,
    )
    from pssa.terminal_search import terminal_search

    L = cfg["L_range"][-1]
    n_vals = list(range(L, 4 * L + 1, max(1, L // 5)))
    print(f"\n[Fig 5]  Schedule comparison  |  {graph_class}  |  L={L}")

    # Define four schedules (Section 4.3)
    def make_sched(variant: str, tmax: int) -> DoubleExponentialSchedule:
        if variant == "double_exp":
            return DoubleExponentialSchedule(tmax=tmax, T0=60.315, Thalf=33.435,
                                             beta=0.9999, cool_every=1000)
        elif variant == "single_exp":
            # Use first half only, then terminal search — simulate with half tmax
            return DoubleExponentialSchedule(tmax=tmax // 2, T0=60.315, Thalf=33.435,
                                             beta=0.9999, cool_every=1000)
        elif variant == "double_lin":
            s = DoubleExponentialSchedule(tmax=tmax)
            s.temperature = lambda t: (   # monkey-patch linear
                60.315 * (1 - 2*t/tmax) if t < tmax//2
                else 33.435 * (2 - 2*t/tmax)
            )
            return s
        else:  # single_lin
            s = DoubleExponentialSchedule(tmax=tmax // 2)
            s.temperature = lambda t: 60.315 * (1 - 2*t/tmax)
            return s

    schedule_labels = {
        "double exponential": "double_exp",
        "single exponential": "single_exp",
        "double linear":      "double_lin",
        "single linear":      "single_lin",
    }

    H  = kings_graph(L)
    gp = guiding_pattern(L)
    results = {lbl: [] for lbl in schedule_labels}

    for n in n_vals:
        for label, variant in schedule_labels.items():
            ok = 0
            for s in range(cfg["n_samples"]):
                seed = 42 + s * 997
                I    = make_graph(graph_class, n, seed=seed)
                sched = make_sched(variant, cfg["tmax"])
                phi, e = pssa_alg(I, H, gp, sched, seed=seed)
                phi_ts = terminal_search(phi, I, H)
                inv_ts = invert(phi_ts)
                e_ts   = eemb(phi_ts, I, H, inv_ts)
                if e_ts == I.number_of_edges():
                    ok += 1
            results[label].append(ok / cfg["n_samples"])
        print(f"  n={n}  " + "  ".join(f"{k[:4]}={v[-1]:.2f}"
                                        for k, v in results.items()))

    plot_fig5(
        n_vals, results, L, graph_class=graph_class,
        save_path=os.path.join(OUTPUT_DIR, f"fig5_{graph_class}.png"),
    )
    print(f"  → Saved fig5_{graph_class}.png")
    return results


# ---------------------------------------------------------------------------
# Fig. 6: Scaling  V̄(L) vs L
# ---------------------------------------------------------------------------

def run_fig6(cfg: dict, graph_class: str = "cubic"):
    print(f"\n[Fig 6]  Scaling experiment  |  {graph_class}")
    print(f"         L_range={cfg['L_range']}  n_samples={cfg['n_samples']}  "
          f"tmax={cfg['tmax']:,}")

    weighted = (graph_class == "cubic")   # paper: Section 5
    result = scaling_experiment(
        L_range=cfg["L_range"],
        graph_class=graph_class,
        n_samples=cfg["n_samples"],
        tmax=cfg["tmax"],
        weighted=weighted,
        verbose=True,
    )

    paper_slope = {"cubic": 3.2, "ba": 2.8, "er": None}.get(graph_class)
    plot_fig6(
        result.L_values,
        vbar_improved=result.vbar_values,
        graph_class=graph_class,
        paper_slope=paper_slope,
        save_path=os.path.join(OUTPUT_DIR, f"fig6_{graph_class}.png"),
    )
    print(f"\n{result.summary()}")
    print(f"  → Saved fig6_{graph_class}.png")
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

EXPERIMENTS = {
    "fig3":       lambda cfg: run_fig3(cfg, "cubic"),
    "fig4":       lambda cfg: run_fig4(cfg, "cubic"),
    "fig5":       lambda cfg: run_fig5(cfg, "cubic"),
    "fig6_cubic": lambda cfg: run_fig6(cfg, "cubic"),
    "fig6_ba":    lambda cfg: run_fig6(cfg, "ba"),
    "fig6_er":    lambda cfg: run_fig6(cfg, "er"),
}


def main():
    parser = argparse.ArgumentParser(
        description="Replicate Sugie et al. 2020 experiments."
    )
    parser.add_argument("--mode", choices=["quick", "full"], default="quick",
                        help="quick=fast demo, full=paper-scale (hours)")
    parser.add_argument("--exp", choices=list(EXPERIMENTS.keys()) + ["all"],
                        default="all", help="Which experiment to run")
    args = parser.parse_args()

    cfg = QUICK if args.mode == "quick" else FULL

    print(f"\n{'='*60}")
    print(f"  PSSA Experiment Runner  —  mode={args.mode}")
    print(f"  tmax={cfg['tmax']:,}  n_samples={cfg['n_samples']}")
    print(f"  L_range={cfg['L_range']}")
    print(f"{'='*60}")

    t0 = time.time()
    if args.exp == "all":
        for name, fn in EXPERIMENTS.items():
            fn(cfg)
    else:
        EXPERIMENTS[args.exp](cfg)

    print(f"\nTotal wall time: {time.time()-t0:.1f}s")
    print(f"Outputs saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
