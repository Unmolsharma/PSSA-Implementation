"""
pssa/improved_pssa.py
=====================
Improved PSSA — the full algorithm as presented in Sugie et al. (2020).

This is the best-performing configuration:
  • Algorithm 1 (PSSA) with double-exponential schedule  (Section 4.3, s3)
  • Algorithm 2 (terminal search)                        (Section 4.1)
  • Degree-weighted shifts for cubic graphs              (Section 4.2)

Usage
-----
    from pssa.improved_pssa import ImprovedPSSA, embed

    # Quick embed
    success, phi = embed(I, L=40, seed=0)

    # Full control
    algo = ImprovedPSSA(L=40, tmax=7_000_000, weighted=False, seed=0)
    result = algo.run(I)
    print(result.success, result.eemb, result.wall_time)
"""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx

from pssa.core import (
    DoubleExponentialSchedule,
    NodeH, NodeI, Phi,
    eemb, guiding_pattern, invert, kings_graph, pssa,
)
from pssa.terminal_search import terminal_search


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class EmbeddingResult:
    """Holds the outcome of one embedding attempt."""
    success:    bool           # True iff Eemb(φ) = |E(I)| and M1-M3 satisfied
    phi:        Phi            # best super vertex placement found
    eemb:       int            # number of embedded edges
    m_I:        int            # total edges in I
    wall_time:  float          # seconds
    L:          int            # hardware side length

    @property
    def coverage(self) -> float:
        """Fraction of input edges embedded."""
        return self.eemb / self.m_I if self.m_I > 0 else 1.0


# ---------------------------------------------------------------------------
# Validity check
# ---------------------------------------------------------------------------

def is_valid_embedding(phi: Phi, I: nx.Graph, H: nx.Graph) -> bool:
    """
    Verify all three minor embedding conditions M1, M2, M3 (Definition 2).
    Used to confirm a result before returning success=True.
    """
    inv = invert(phi)

    # M1: non-empty and connected
    for i, sv in phi.items():
        if not sv:
            return False
        if len(sv) > 1 and not nx.is_connected(H.subgraph(sv)):
            return False

    # M2: disjoint (inv covers exactly one owner per hw node)
    all_hw = [u for sv in phi.values() for u in sv]
    if len(all_hw) != len(set(all_hw)):
        return False

    # M3: every input edge has a hardware edge representation
    for i, j in I.edges():
        found = any(H.has_edge(u, v) for u in phi[i] for v in phi[j])
        if not found:
            return False

    return True


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class ImprovedPSSA:
    """
    Improved PSSA with double-exponential schedule + terminal search.

    This is exactly the configuration used for all main results in
    Section 5 of Sugie et al. (2020) (Fig. 6).

    Parameters
    ----------
    L         : King's graph side length (hardware = KG_{L,L})
    tmax      : total annealing steps (paper: 7×10^7)
    weighted  : use degree-weighted shift proposals (Section 4.2)
                Paper recommendation: True for cubic, False for BA/ER
    T0        : initial temperature phase 1  (paper: 60.315)
    Thalf     : initial temperature phase 2  (paper: 33.435)
    beta      : exponential cooling factor   (paper: 0.9999)
    cool_every: steps between temperature updates (paper: 1000)
    seed      : random seed for reproducibility
    verbose   : print progress during annealing
    """

    def __init__(
        self,
        L:          int,
        tmax:       int   = 7_000_000,
        weighted:   bool  = False,
        T0:         float = 60.315,
        Thalf:      float = 33.435,
        beta:       float = 0.9999,
        cool_every: int   = 1000,
        seed:       Optional[int] = None,
        verbose:    bool  = False,
    ):
        self.L          = L
        self.tmax       = tmax
        self.weighted   = weighted
        self.seed       = seed
        self.verbose    = verbose

        self.H  = kings_graph(L)
        self.gp = guiding_pattern(L)
        self.schedule = DoubleExponentialSchedule(
            tmax       = tmax,
            T0         = T0,
            Thalf      = Thalf,
            beta       = beta,
            cool_every = cool_every,
        )

    def run(self, I: nx.Graph) -> EmbeddingResult:
        """
        Run Improved PSSA on input graph I.

        Returns EmbeddingResult with success flag, placement, and timing.
        """
        t0 = time.time()
        m_I = I.number_of_edges()

        # --- Algorithm 1: PSSA ---
        phi_pssa, e_pssa = pssa(
            I, self.H, self.gp, self.schedule,
            weighted=self.weighted,
            seed=self.seed,
            verbose=self.verbose,
        )

        # --- Algorithm 2: Terminal search (Section 4.1) ---
        phi_final = terminal_search(phi_pssa, I, self.H)
        inv_final = invert(phi_final)
        e_final   = eemb(phi_final, I, self.H, inv_final)

        success = (e_final == m_I) and is_valid_embedding(phi_final, I, self.H)
        elapsed = time.time() - t0

        return EmbeddingResult(
            success   = success,
            phi       = phi_final,
            eemb      = e_final,
            m_I       = m_I,
            wall_time = elapsed,
            L         = self.L,
        )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def embed(
    I:        nx.Graph,
    L:        int,
    tmax:     int           = 7_000_000,
    weighted: bool          = False,
    seed:     Optional[int] = None,
    verbose:  bool          = False,
) -> Tuple[bool, Phi]:
    """
    One-line interface: embed input graph I into KG_{L,L}.

    Returns (success, phi).

    Example
    -------
        import networkx as nx
        from pssa.improved_pssa import embed

        I = nx.random_regular_graph(3, 20, seed=0)
        success, phi = embed(I, L=10, tmax=500_000, seed=42)
    """
    algo   = ImprovedPSSA(L=L, tmax=tmax, weighted=weighted, seed=seed, verbose=verbose)
    result = algo.run(I)
    return result.success, result.phi
