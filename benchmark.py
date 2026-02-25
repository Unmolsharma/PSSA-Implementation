"""
pssa/benchmark.py
=================
Benchmarking utilities — Definitions 4 & 5, Section 5, Sugie et al. (2020).

Implements:
  • embedding_probability()   — Definition 4  (pemb)
  • embedding_threshold()     — Definition 5  (V̄(L))
  • scaling_experiment()      — Section 5 protocol (Fig. 6)
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import networkx as nx

from pssa.graphs import make_graph
from pssa.improved_pssa import ImprovedPSSA


# ---------------------------------------------------------------------------
# Embedding probability  (Definition 4)
# ---------------------------------------------------------------------------

def embedding_probability(
    n:             int,
    L:             int,
    graph_class:   str  = "cubic",
    n_samples:     int  = 20,
    tmax:          int  = 7_000_000,
    weighted:      bool = False,
    base_seed:     int  = 42,
    verbose:       bool = False,
) -> float:
    """
    Estimate  pemb(|V(I)|=n, KG_{L,L}, graph_class)  (Definition 4).

    Creates n_samples random graphs of the given class and size,
    runs Improved PSSA on each, and returns the success fraction.

    Paper uses n_samples=20, success threshold p=0.95 (≥19/20).
    """
    algo     = ImprovedPSSA(L=L, tmax=tmax, weighted=weighted)
    successes = 0

    for s in range(n_samples):
        seed = base_seed + s * 997   # deterministic but varied seeds
        I    = make_graph(graph_class, n, seed=seed)
        algo.seed = seed
        result = algo.run(I)
        if result.success:
            successes += 1
        if verbose:
            mark = "✓" if result.success else "✗"
            print(f"    [{mark}] n={n}, L={L}, sample={s+1}/{n_samples}  "
                  f"Eemb={result.eemb}/{result.m_I}  "
                  f"({result.wall_time:.1f}s)")

    return successes / n_samples


# ---------------------------------------------------------------------------
# Embedding threshold  (Definition 5)
# ---------------------------------------------------------------------------

def embedding_threshold(
    L:             int,
    graph_class:   str   = "cubic",
    n_samples:     int   = 20,
    p:             float = 0.95,
    tmax:          int   = 7_000_000,
    weighted:      bool  = False,
    base_seed:     int   = 42,
    start_n:       Optional[int] = None,
    verbose:       bool  = False,
) -> int:
    """
    Find  V̄(L)  — the smallest |V(I)| where pemb < p  (Definition 5).

    Paper protocol (Section 5):
      Start at |V(I)| = L, increment by 1 until < ceil(p * n_samples) succeed.
      Uses p=0.95, so threshold = first n where < 19/20 succeed.
    """
    min_ok = int(p * n_samples)   # 19 out of 20
    n      = start_n if start_n is not None else L

    while True:
        pemb = embedding_probability(
            n=n, L=L,
            graph_class=graph_class,
            n_samples=n_samples,
            tmax=tmax,
            weighted=weighted,
            base_seed=base_seed,
            verbose=verbose,
        )
        ok = round(pemb * n_samples)
        if verbose:
            print(f"  L={L:4d}  n={n:6d}  pemb={pemb:.2f}  ({ok}/{n_samples})")
        if ok < min_ok:
            return n
        n += 1


# ---------------------------------------------------------------------------
# Scaling experiment: V̄(L) vs L  (Section 5, Fig. 6)
# ---------------------------------------------------------------------------

@dataclass
class ScalingResult:
    L_values:     List[int]   = field(default_factory=list)
    vbar_values:  List[int]   = field(default_factory=list)
    graph_class:  str         = ""
    weighted:     bool        = False
    tmax:         int         = 0

    def slope(self) -> float:
        """Empirical c in V̄(L) ≈ c × L.  Paper: 3.2 (cubic), 2.8 (BA)."""
        if not self.L_values:
            return float("nan")
        return sum(v / L for L, v in zip(self.L_values, self.vbar_values)) / len(self.L_values)

    def summary(self) -> str:
        lines = [
            f"Graph class : {self.graph_class}",
            f"Weighted    : {self.weighted}",
            f"tmax        : {self.tmax:,}",
            f"Slope c     : {self.slope():.2f}  (paper: cubic=3.2, BA=2.8)",
            "",
            f"{'L':>6}  {'V̄(L)':>8}  {'V̄/L':>6}  {'baseline':>9}",
            "-" * 38,
        ]
        for L, vbar in zip(self.L_values, self.vbar_values):
            lines.append(f"{L:>6}  {vbar:>8}  {vbar/L:>6.2f}  {L+1:>9}")
        return "\n".join(lines)


def scaling_experiment(
    L_range:     List[int],
    graph_class: str  = "cubic",
    n_samples:   int  = 20,
    tmax:        int  = 7_000_000,
    weighted:    bool = False,
    base_seed:   int  = 42,
    verbose:     bool = True,
) -> ScalingResult:
    """
    Replicate Section 5 / Fig. 6: measure V̄(L) for each L in L_range.

    Paper uses L ∈ {20, 40, 60, ..., 320} (step 20).
    Degree-weighted shifts used only for cubic graphs per paper Section 5.

    Example
    -------
        from pssa.benchmark import scaling_experiment
        result = scaling_experiment(
            L_range=[20, 40, 60, 80],
            graph_class="cubic",
            n_samples=20,
            tmax=7_000_000,
        )
        print(result.summary())
    """
    # Paper Section 5: degree-weighted only for cubic
    use_weighted = weighted or (graph_class == "cubic")

    result = ScalingResult(
        graph_class=graph_class,
        weighted=use_weighted,
        tmax=tmax,
    )

    for L in L_range:
        if verbose:
            print(f"\n{'='*50}")
            print(f"L={L}  graph={graph_class}  weighted={use_weighted}")
            print(f"{'='*50}")

        vbar = embedding_threshold(
            L=L,
            graph_class=graph_class,
            n_samples=n_samples,
            tmax=tmax,
            weighted=use_weighted,
            base_seed=base_seed,
            verbose=verbose,
        )
        result.L_values.append(L)
        result.vbar_values.append(vbar)

        if verbose:
            baseline = L + 1
            print(f"\n→ V̄({L}) = {vbar}  "
                  f"(baseline={baseline}, ratio={vbar/L:.2f}×, "
                  f"paper target {'3.2' if graph_class=='cubic' else '2.8'}×)")

    return result
