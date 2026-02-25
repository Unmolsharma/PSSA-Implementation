"""
pssa/terminal_search.py
=======================
Terminal search phase — Algorithm 2, Sugie et al. (2020), Section 4.1

The terminal search transforms a near-complete super vertex placement
from PSSA into a valid minor embedding by:

  Phase 1 — Creating free vertices:
    Repeatedly scan hardware nodes. Delete any node u from its super vertex
    φ(i) if doing so neither disconnects φ(i) (p1) nor loses any embedded
    edge (p2).  Freed nodes form the set U.

  Phase 2 — BFS linking:
    For each unlinked edge (i,j) ∈ E(I), run BFS from φ(i) through U to
    reach φ(j).  If a path is found, absorb it into φ(i).

Both subroutines are described in detail in Appendix 8.2 of the paper.
"""

from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

from pssa.core import NodeH, NodeI, Phi, InvPhi, eemb, invert


# ===========================================================================
# is_deletable  (Appendix 8.2, property p1 + p2)
# ===========================================================================

def _repr_counts(
    phi: Phi,
    I: nx.Graph,
    H: nx.Graph,
    inv: InvPhi,
) -> Dict[Tuple[NodeI, NodeI], int]:
    """
    For every (i,j) ∈ E(I) count how many hardware edges currently represent it.
    Needed for property (p2) check.
    """
    counts: Dict[Tuple[NodeI, NodeI], int] = defaultdict(int)
    for u, v in H.edges():
        i = inv.get(u)
        j = inv.get(v)
        if i is None or j is None or i == j:
            continue
        edge = (min(i, j), max(i, j))
        if I.has_edge(i, j):
            counts[edge] += 1
    return counts


def is_deletable(
    u: NodeH,
    i: NodeI,
    phi: Phi,
    I: nx.Graph,
    H: nx.Graph,
    inv: InvPhi,
    repr_counts: Dict[Tuple[NodeI, NodeI], int],
) -> bool:
    """
    Return True if u can be removed from φ(i) without violating M1 or M3.

    (p1) φ(i) \ {u} is non-empty and connected.
    (p2) Every edge (i,j) ∈ E(I) that u helps represent has ≥1 other
         hardware edge still representing it after u is removed.

    Paper Appendix 8.2 — bit-pattern approach for (p1) is equivalent to the
    connectivity check used here.
    """
    sv = phi[i]

    # (p1): must keep ≥1 node and connectivity
    if len(sv) <= 1:
        return False
    remaining = [w for w in sv if w != u]
    if not nx.is_connected(H.subgraph(remaining)):
        return False

    # (p2): for every edge (i,j) that u contributes to, check redundancy
    for v in H.neighbors(u):
        j = inv.get(v)
        if j is None or j == i:
            continue
        if not I.has_edge(i, j):
            continue
        edge = (min(i, j), max(i, j))
        # How many of the total representations are via u?
        via_u = sum(
            1 for w in H.neighbors(u)
            if inv.get(w) == j
        )
        if repr_counts.get(edge, 0) - via_u <= 0:
            return False          # would lose coverage of this edge

    return True


# ===========================================================================
# bfs_path  (Appendix 8.2)
# ===========================================================================

def bfs_path(
    i: NodeI,
    j: NodeI,
    phi: Phi,
    H: nx.Graph,
    free: Set[NodeH],
) -> Optional[List[NodeH]]:
    """
    BFS from φ(i) through free vertices U to reach φ(j).

    Colour scheme (paper Appendix 8.2):
      φ(i) vertices → gray  (source / in queue)
      free U        → white (unvisited, traversable)
      φ(j) vertices → green (target)
      all others    → red   (occupied, blocked)

    Returns the free-vertex path (excluding φ(i) start nodes) if found,
    else None.  The path is assigned to φ(i) by the caller.
    """
    source  = set(phi[i])
    target  = set(phi[j])

    queue   = deque(source)
    parent: Dict[NodeH, Optional[NodeH]] = {u: None for u in source}
    visited = set(source)

    while queue:
        u = queue.popleft()
        for v in H.neighbors(u):
            if v in visited:
                continue
            if v not in free and v not in target:
                continue          # red (occupied) — blocked

            if v in target:
                # Reconstruct path of free nodes from u back to source boundary
                path: List[NodeH] = []
                cur = u
                while cur not in source:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path        # free nodes forming the bridge

            visited.add(v)
            parent[v] = u
            queue.append(v)

    return None   # no path found


# ===========================================================================
# Terminal search  (Algorithm 2)
# ===========================================================================

def terminal_search(
    phi: Phi,
    I:   nx.Graph,
    H:   nx.Graph,
) -> Phi:
    """
    Algorithm 2 — Terminal search phase of Improved PSSA (Section 4.1).

    Modifies phi in-place logic but returns a new copy for safety.
    Never decreases Eemb(φ).
    """
    # Work on a copy
    phi  = {i: list(p) for i, p in phi.items()}
    inv  = invert(phi)
    rc   = _repr_counts(phi, I, H, inv)

    n_hw  = H.number_of_nodes()
    hw_nodes = list(H.nodes())

    # ----------------------------------------------------------------
    # Phase 1: Create free vertices  (Algorithm 2, lines 2-13)
    # ----------------------------------------------------------------
    free: Set[NodeH] = set()
    no_del = 0
    idx    = 0

    while no_del < n_hw:
        u = hw_nodes[idx % n_hw]
        idx += 1

        i = inv.get(u)
        if i is None or u in free:
            no_del += 1
            continue

        if is_deletable(u, i, phi, I, H, inv, rc):
            # Remove u from φ(i)
            phi[i] = [w for w in phi[i] if w != u]
            del inv[u]
            free.add(u)
            # Update repr_counts for edges u was contributing to
            for v in H.neighbors(u):
                j = inv.get(v)
                if j is None or j == i:
                    continue
                edge = (min(i, j), max(i, j))
                if I.has_edge(i, j):
                    via_u = sum(1 for w in H.neighbors(u) if inv.get(w) == j)
                    rc[edge] = max(0, rc.get(edge, 0) - via_u)
            no_del = 0
        else:
            no_del += 1

    # ----------------------------------------------------------------
    # Phase 2: BFS linking  (Algorithm 2, lines 14-16)
    # ----------------------------------------------------------------
    nodes_I = sorted(I.nodes())

    for i in nodes_I:
        for j in I.neighbors(i):
            if j <= i:
                continue
            # Check if φ(i) and φ(j) already linked on H
            linked = any(
                inv.get(v) == j
                for u in phi[i]
                for v in H.neighbors(u)
            )
            if linked:
                continue

            path = bfs_path(i, j, phi, H, free)
            if path is not None:
                for v in path:
                    phi[i].append(v)
                    inv[v] = i
                    free.discard(v)
                edge = (min(i, j), max(i, j))
                if I.has_edge(i, j):
                    rc[edge] = rc.get(edge, 0) + 1

    return phi
