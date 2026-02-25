"""
pssa/graphs.py
==============
Random input graph generators — Appendix 8.1, Sugie et al. (2020).

Three classes used throughout the paper:
  1. Random cubic  (d=3 regular, |E| = 3n/2)
  2. Barabási-Albert  (m=2 preferential attachment, |E| ≈ 2n)
  3. Erdős-Rényi  (ρ=0.2 density, |E| ≈ 0.1n²)
"""

import random
from typing import Optional

import networkx as nx


def random_cubic(n: int, seed: Optional[int] = None) -> nx.Graph:
    """
    Random 3-regular graph on n vertices.

    Paper Appendix 8.1: "generated using Algorithm 1 from Steger and Wormald
    (1999) for a target of |V(I)| vertices of degree d=3."
    |E| = 3n/2  (requires even n).

    networkx.random_regular_graph implements the Steger-Wormald algorithm.
    """
    if n % 2 != 0:
        n += 1   # 3-regular requires even n
    rng = random.Random(seed)
    for _ in range(50):
        G = nx.random_regular_graph(3, n, seed=rng.randint(0, 2**31))
        if nx.is_connected(G):
            return nx.convert_node_labels_to_integers(G)
    return nx.convert_node_labels_to_integers(G)  # best effort


def barabasi_albert(n: int, m0: int = 2, m: int = 2,
                    seed: Optional[int] = None) -> nx.Graph:
    """
    Barabási-Albert scale-free graph.

    Paper Appendix 8.1: "start with m0=2 connected vertices, then
    successively add new vertices connecting to m=2 existing vertices
    by preferential attachment."
    |E| = m0(m0-1)/2 + m(n - m0)
    """
    rng = random.Random(seed)
    G = nx.complete_graph(m0)

    # Preferential attachment sampling via repeated-node list
    rep = list(range(m0)) * m0  # degree of seed nodes = m0-1 each
    for new in range(m0, n):
        targets: set = set()
        while len(targets) < min(m, len(G)):
            targets.add(rng.choice(rep))
        G.add_node(new)
        for t in targets:
            G.add_edge(new, t)
            rep.extend([new, t])

    return nx.convert_node_labels_to_integers(G)


def erdos_renyi(n: int, rho: float = 0.2,
                seed: Optional[int] = None) -> nx.Graph:
    """
    Erdős-Rényi graph with edge density ρ, guaranteed connected.

    Paper Appendix 8.1: "grow a spanning tree up to desired vertices,
    then fill unoccupied edges until density ρ is reached."
    |E| = ρ·n(n-1)/2
    """
    rng = random.Random(seed)
    G   = nx.Graph()
    G.add_nodes_from(range(n))

    # Spanning tree for connectivity
    nodes = list(range(n))
    rng.shuffle(nodes)
    for i in range(1, n):
        j = rng.randint(0, i - 1)
        G.add_edge(nodes[i], nodes[j])

    # Fill to density
    target = int(rho * n * (n - 1) / 2)
    extras = [(i, j) for i in range(n) for j in range(i+1, n)
              if not G.has_edge(i, j)]
    rng.shuffle(extras)
    cur = G.number_of_edges()
    for u, v in extras:
        if cur >= target:
            break
        G.add_edge(u, v)
        cur += 1

    return G


def make_graph(graph_class: str, n: int, seed: Optional[int] = None) -> nx.Graph:
    """
    Factory function.  graph_class ∈ {"cubic", "ba", "er"}.
    """
    if graph_class == "cubic":
        return random_cubic(n, seed=seed)
    elif graph_class == "ba":
        return barabasi_albert(n, seed=seed)
    elif graph_class == "er":
        return erdos_renyi(n, rho=0.2, seed=seed)
    else:
        raise ValueError(f"Unknown graph class '{graph_class}'. "
                         f"Choose from: cubic, ba, er")
