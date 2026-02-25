"""
pssa/core.py
============
Core PSSA algorithm — Sugie et al. (2020), arXiv:2004.03819v1

Implements Algorithm 1 (PSSA) exactly as described in Section 3.
Super vertices are maintained as paths throughout annealing.

Key invariants (paper Section 3, p.4):
  - Every super vertex φ(i) is a path on H at all times during annealing
  - Shifts only move leaf nodes (path endpoints) to leaf nodes of neighbours
  - Swaps exchange entire super vertex path labels
"""

import math
import random
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

# ---------------------------------------------------------------------------
# Type aliases  (paper notation preserved)
# ---------------------------------------------------------------------------
NodeI  = int                            # vertex in input graph I
NodeH  = int                            # vertex in hardware graph H
Phi    = Dict[NodeI, List[NodeH]]       # super vertex placement φ: path per node
InvPhi = Dict[NodeH, NodeI]             # inverse: hardware node → input node


# ===========================================================================
# Hardware: King's graph  KG_{L,L}
# ===========================================================================

def kings_graph(L: int) -> nx.Graph:
    """
    Return King's graph KG_{L,L}  (Section 2.2).

    Node numbering: node (r, c) → r*L + c, with r,c ∈ {0,...,L-1}.
    Each node connects to all 8 chess-king neighbours within bounds.
    """
    G = nx.Graph()
    G.add_nodes_from(range(L * L))
    for r in range(L):
        for c in range(L):
            u = r * L + c
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < L and 0 <= nc < L:
                        G.add_edge(u, nr * L + nc)
    return G


# ===========================================================================
# Guiding pattern: Okuyama et al. (2016)  K_{L+1} into KG_{L,L}
# ===========================================================================

def guiding_pattern(L: int) -> Dict[int, List[NodeH]]:
    """
    Best known complete graph embedding K_{L+1} into KG_{L,L}.
    (Section 2.3, Okuyama et al. 2016)

    Construction: super vertex k (0 ≤ k ≤ L-1) = column k of the board,
    a vertical path of L nodes.  This embeds K_L as a guiding structure.

    The guiding pattern is used for two purposes (Section 3):
      1. Splitting into |V(I)| initial super vertices (Fig. 2a)
      2. Distinguishing "along" vs "away" shift moves (Fig. 2c,d)

    Returns dict: {sv_index: [hw_node, ...] as ordered path}
    """
    pattern: Dict[int, List[NodeH]] = {}
    for k in range(L):
        # Column k: nodes (0,k), (1,k), ..., (L-1,k) — a connected vertical path
        pattern[k] = [r * L + k for r in range(L)]
    return pattern


def _build_guiding_lookup(gp: Dict[int, List[NodeH]]) -> Dict[NodeH, int]:
    """Map each hardware node to its guiding super vertex index."""
    lookup: Dict[NodeH, int] = {}
    for gk, path in gp.items():
        for hw in path:
            lookup[hw] = gk
    return lookup


# ===========================================================================
# Initial super vertex placement  (Algorithm 1, line 1 / Fig. 2a)
# ===========================================================================

def initial_placement(I: nx.Graph, gp: Dict[int, List[NodeH]]) -> Phi:
    """
    Split guiding pattern super vertices into |V(I)| path super vertices
    of approximately equal size.  (Section 3, p.6 — Fig. 2a)

    Hardware nodes are assigned in contiguous blocks from each guiding path
    so that each initial super vertex is a connected sub-path.
    """
    nodes_I  = sorted(I.nodes())
    n        = len(nodes_I)

    # Collect all HW nodes in guiding order (column by column, top to bottom)
    all_hw: List[NodeH] = []
    for gk in sorted(gp.keys()):
        all_hw.extend(gp[gk])          # each gp[gk] is already an ordered path

    total_hw   = len(all_hw)
    block      = total_hw // n
    remainder  = total_hw % n

    phi: Phi = {}
    idx = 0
    for ni, v in enumerate(nodes_I):
        size      = block + (1 if ni < remainder else 0)
        phi[v]    = all_hw[idx: idx + size]   # contiguous slice = connected sub-path
        idx      += size

    return phi


# ===========================================================================
# Utility: inverse placement  and  Eemb
# ===========================================================================

def invert(phi: Phi) -> InvPhi:
    inv: InvPhi = {}
    for i, path in phi.items():
        for u in path:
            inv[u] = i
    return inv


def eemb(phi: Phi, I: nx.Graph, H: nx.Graph, inv: InvPhi) -> int:
    """
    Count embedded edges  Eemb(φ)  (Definition 3, Eq. 3).

    |{(i,j) ∈ E(I) | ∃ u∈φ(i), v∈φ(j) with (u,v)∈E(H)}|
    """
    covered: Set[Tuple[NodeI, NodeI]] = set()
    for u, v in H.edges():
        i = inv.get(u)
        j = inv.get(v)
        if i is None or j is None or i == j:
            continue
        edge = (min(i, j), max(i, j))
        if edge in covered:
            continue
        if I.has_edge(i, j):
            covered.add(edge)
    return len(covered)


# ===========================================================================
# Path leaf detection
# ===========================================================================

def _leaves(path: List[NodeH]) -> List[NodeH]:
    """
    Return the leaf nodes (endpoints) of a path super vertex.
    For a path of length 1 both leaves are the same node.
    Paper Section 3: "leaf nodes u ∈ Leaf[φ(i)]"
    """
    if len(path) == 1:
        return [path[0]]
    return [path[0], path[-1]]


# ===========================================================================
# Shift move helpers
# ===========================================================================

def _remove_leaf(path: List[NodeH], u: NodeH) -> List[NodeH]:
    """Remove leaf u from path, returning the shortened path."""
    if path[0] == u:
        return path[1:]
    return path[:-1]


def _attach_leaf(path: List[NodeH], u: NodeH, v: NodeH) -> List[NodeH]:
    """
    Attach new leaf u to path at the end where leaf v sits.
    u must be adjacent to v in H (caller's responsibility).
    """
    if path[0] == v:
        return [u] + path
    return path + [u]


# ===========================================================================
# Double-exponential schedule  (Section 4.3, schedule s3 — best overall)
# ===========================================================================

class DoubleExponentialSchedule:
    """
    Best-performing schedule from Sugie et al. 2020 (Section 4.3, Fig. 5).

    Two annealing phases of equal length, each with exponential cooling:
      Phase 1 (t < tmax/2):   T(t) = T0    * β^(t // cool_every)
      Phase 2 (t ≥ tmax/2):   T(t) = Thalf * β^((t - tmax/2) // cool_every)

    Paper parameters (Appendix 8.1):
      T0       = 60.315
      Thalf    = 33.435
      β        = 0.9999
      cool_every = 1000 steps

    Shift/swap scheduling (linear throughout, Section 3):
      ps(t): probability of shift vs swap  — 1.0 → 0.0
      pa(t): probability of any-direction shift — 0.095 → 0.487
    """

    def __init__(
        self,
        tmax:        int,
        T0:          float = 60.315,
        Thalf:       float = 33.435,
        beta:        float = 0.9999,
        cool_every:  int   = 1000,
        ps0:         float = 1.0,
        ps_end:      float = 0.0,
        pa0:         float = 0.095,
        pa_end:      float = 0.487,
    ):
        self.tmax       = tmax
        self.T0         = T0
        self.Thalf      = Thalf
        self.beta       = beta
        self.cool_every = cool_every
        self.ps0        = ps0
        self.ps_end     = ps_end
        self.pa0        = pa0
        self.pa_end     = pa_end
        self._half      = tmax // 2

    def temperature(self, t: int) -> float:
        if t < self._half:
            steps = t // self.cool_every
            return self.T0 * (self.beta ** steps)
        else:
            steps = (t - self._half) // self.cool_every
            return self.Thalf * (self.beta ** steps)

    def ps(self, t: int) -> float:
        """Probability of proposing a shift (vs swap)."""
        return self.ps0 + (self.ps_end - self.ps0) * t / self.tmax

    def pa(self, t: int) -> float:
        """Probability of allowing any-direction shift."""
        return self.pa0 + (self.pa_end - self.pa0) * t / self.tmax


# ===========================================================================
# Degree-weighted shift direction  (Section 4.2, Eq. 7-8)
# ===========================================================================

def _shift_direction_prob(
    i: NodeI, j: NodeI,
    phi: Phi,
    deg: Dict[NodeI, int],
    weighted: bool,
) -> float:
    """
    Probability of shifting u from φ(i) → φ(j)  (vs v from φ(j) → φ(i)).

    Weighted (Eq. 8):  μ = dr(i) / (dr(i) + dr(j))
    where dr(x) = |φ(x)| / deg(x)  (Eq. 7)

    Unweighted: returns 0.5
    """
    if not weighted:
        return 0.5
    dri = len(phi[i]) / max(deg[i], 1)
    drj = len(phi[j]) / max(deg[j], 1)
    denom = dri + drj
    return 0.5 if denom == 0 else dri / denom


# ===========================================================================
# Algorithm 1: PSSA
# ===========================================================================

def pssa(
    I:            nx.Graph,
    H:            nx.Graph,
    gp:           Dict[int, List[NodeH]],
    schedule:     DoubleExponentialSchedule,
    weighted:     bool          = False,
    seed:         Optional[int] = None,
    verbose:      bool          = False,
) -> Tuple[Phi, int]:
    """
    Algorithm 1 — PSSA (Sugie et al. 2018 / 2020, Section 3).

    Parameters
    ----------
    I        : input graph
    H        : hardware graph (King's graph)
    gp       : guiding pattern (from guiding_pattern())
    schedule : DoubleExponentialSchedule
    weighted : use degree-weighted shift direction (Section 4.2)
    seed     : random seed for reproducibility
    verbose  : print progress every 10% of tmax

    Returns
    -------
    phi_best : best super vertex placement found
    eemb_best: number of embedded edges
    """
    if seed is not None:
        random.seed(seed)

    nodes_I  = sorted(I.nodes())
    edges_I  = list(I.edges())
    m_I      = len(edges_I)
    deg      = dict(I.degree())

    # Precompute H adjacency sets for fast lookup
    H_adj: Dict[NodeH, Set[NodeH]] = {u: set(H.neighbors(u)) for u in H.nodes()}

    # Guiding pattern lookup: hw_node → guiding sv index
    gp_lookup = _build_guiding_lookup(gp)

    # --- Line 1: initial placement ---
    phi: Phi       = initial_placement(I, gp)
    inv: InvPhi    = invert(phi)
    cur_eemb       = eemb(phi, I, H, inv)

    phi_best       = {i: list(p) for i, p in phi.items()}
    eemb_best      = cur_eemb

    # --- Line 2: check immediate success ---
    if eemb_best == m_I:
        return phi_best, eemb_best

    tmax = schedule.tmax

    # ---- Main annealing loop (line 3) ----
    for t in range(tmax):
        T  = schedule.temperature(t)
        ps = schedule.ps(t)
        pa = schedule.pa(t)

        if verbose and t % (tmax // 10) == 0:
            print(f"  t={t:>9} ({100*t//tmax:3d}%)  T={T:6.3f}  "
                  f"Eemb={cur_eemb}/{m_I}")

        # ---- Choose move type ----
        if random.random() < ps:
            # ================================================================
            # SHIFT move  (Algorithm 1, lines 9-16, Fig. 2c,d)
            # ================================================================
            # Pick super vertex i with |φ(i)| > 1
            candidates = [i for i in nodes_I if len(phi[i]) > 1]
            if not candidates:
                continue
            i = random.choice(candidates)

            leaves_i = _leaves(phi[i])
            u = random.choice(leaves_i)

            # Find valid target leaves: leaf v of some φ(j) adjacent to u
            allow_any = random.random() < pa
            candidate_jv: List[Tuple[NodeI, NodeH]] = []

            for v in H_adj[u]:
                j = inv.get(v)
                if j is None or j == i:
                    continue
                if v not in _leaves(phi[j]):
                    continue

                if allow_any:
                    # Fig. 2(d): shift away from guiding pattern — any direction
                    candidate_jv.append((j, v))
                else:
                    # Fig. 2(c): shift along guiding pattern — u and v in same guiding SV
                    if gp_lookup.get(u) == gp_lookup.get(v):
                        candidate_jv.append((j, v))

            if not candidate_jv:
                continue

            j, v = random.choice(candidate_jv)

            # Degree-weighted direction decision (Section 4.2)
            p_ij = _shift_direction_prob(i, j, phi, deg, weighted)

            if random.random() < p_ij:
                # Shift u: φ(i) loses u, φ(j) gains u at end adjacent to v
                new_phi_i = _remove_leaf(phi[i], u)
                new_phi_j = _attach_leaf(phi[j], u, v)
                hw_changed = u
                new_owner  = j
            else:
                # Shift v: φ(j) loses v, φ(i) gains v at end adjacent to u
                # Check v's removal keeps φ(j) connected (≥2 nodes, v must be leaf)
                if len(phi[j]) < 2:
                    continue
                new_phi_j = _remove_leaf(phi[j], v)
                new_phi_i = _attach_leaf(phi[i], v, u)
                hw_changed = v
                new_owner  = i

            # Build proposed state
            phi_prop      = {k: phi[k] for k in phi}
            phi_prop[i]   = new_phi_i
            phi_prop[j]   = new_phi_j
            inv_prop      = dict(inv)
            inv_prop[hw_changed] = new_owner

        else:
            # ================================================================
            # SWAP move  (Algorithm 1, lines 5-8, Fig. 2b)
            # ================================================================
            if not edges_I:
                continue
            edge = random.choice(edges_I)
            i_e, k = edge

            # Find j: super vertex adjacent to φ(k) on H
            adjacent_j: Set[NodeI] = set()
            for hw_k in phi[k]:
                for hw_nbr in H_adj[hw_k]:
                    j_cand = inv.get(hw_nbr)
                    if j_cand is not None and j_cand != k and j_cand != i_e:
                        adjacent_j.add(j_cand)
            if not adjacent_j:
                continue
            j = random.choice(list(adjacent_j))

            # Swap φ(i_e) and φ(j) — paths stay connected, just relabelled
            phi_prop      = {k2: phi[k2] for k2 in phi}
            phi_prop[i_e] = list(phi[j])
            phi_prop[j]   = list(phi[i_e])
            inv_prop      = dict(inv)
            for hw in phi[i_e]:
                inv_prop[hw] = j
            for hw in phi[j]:
                inv_prop[hw] = i_e

        # ---- Evaluate proposed placement  (lines 17-19) ----
        prop_eemb = eemb(phi_prop, I, H, inv_prop)
        delta     = prop_eemb - cur_eemb

        # Metropolis acceptance
        if T > 0:
            accept = math.exp(min(delta / T, 0)) > random.random() if delta < 0 else True
        else:
            accept = delta >= 0

        if accept:
            phi      = phi_prop
            inv      = inv_prop
            cur_eemb = prop_eemb

            # Update best  (lines 20-22)
            if cur_eemb > eemb_best:
                phi_best  = {k: list(p) for k, p in phi.items()}
                eemb_best = cur_eemb

            if eemb_best == m_I:
                if verbose:
                    print(f"  ✓ Minor found at t={t}")
                return phi_best, eemb_best   # line 22

    # Line 23: return best even if incomplete
    return phi_best, eemb_best
