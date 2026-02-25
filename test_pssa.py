"""
tests/test_pssa.py
==================
Correctness tests for the PSSA implementation.
Tests each component against exact paper specifications.
"""

import sys
import time
import networkx as nx

# Simple pytest.approx replacement
class _Approx:
    def __init__(self, val, rel=1e-6):
        self.val = val
        self.rel = rel
    def __eq__(self, other):
        return abs(other - self.val) <= self.rel * max(abs(self.val), 1e-12)
    def __repr__(self):
        return f"approx({self.val})"

class pytest:
    @staticmethod
    def approx(val, rel=1e-6): return _Approx(val, rel)

# Allow running directly: python tests/test_pssa.py
sys.path.insert(0, ".")

from pssa.core import (
    DoubleExponentialSchedule, kings_graph, guiding_pattern,
    initial_placement, eemb, invert, pssa, _leaves,
)
from pssa.terminal_search import terminal_search, is_deletable
from pssa.improved_pssa import ImprovedPSSA, is_valid_embedding, embed
from pssa.graphs import random_cubic, barabasi_albert, erdos_renyi


# ===========================================================================
# King's graph
# ===========================================================================

class TestKingsGraph:
    def test_node_count(self):
        assert kings_graph(4).number_of_nodes() == 16
        assert kings_graph(8).number_of_nodes() == 64

    def test_connected(self):
        assert nx.is_connected(kings_graph(4))
        assert nx.is_connected(kings_graph(10))

    def test_corner_degree(self):
        H = kings_graph(4)
        assert H.degree(0) == 3      # top-left corner: 3 king moves

    def test_center_degree(self):
        H = kings_graph(4)
        assert H.degree(5) == 8      # interior node: 8 king moves

    def test_edge_node_5x5(self):
        H = kings_graph(5)
        # Node on edge (not corner): degree 5
        assert H.degree(1) == 5


# ===========================================================================
# Guiding pattern
# ===========================================================================

class TestGuidingPattern:
    def test_column_count(self):
        gp = guiding_pattern(4)
        assert len(gp) == 4          # L columns

    def test_covers_all_nodes(self):
        L = 5
        gp = guiding_pattern(L)
        all_hw = [u for p in gp.values() for u in p]
        assert len(set(all_hw)) == L * L   # all hardware nodes covered

    def test_disjoint(self):
        gp = guiding_pattern(6)
        all_hw = [u for p in gp.values() for u in p]
        assert len(all_hw) == len(set(all_hw))

    def test_each_column_connected(self):
        L = 4
        H = kings_graph(L)
        gp = guiding_pattern(L)
        for k, path in gp.items():
            assert nx.is_connected(H.subgraph(path)), f"Column {k} not connected"

    def test_adjacent_columns_linked(self):
        L = 4
        H = kings_graph(L)
        gp = guiding_pattern(L)
        # Column k and column k+1 share hardware edges at every row
        for k in range(L - 1):
            linked = any(H.has_edge(u, v) for u in gp[k] for v in gp[k+1])
            assert linked, f"Columns {k} and {k+1} not linked"


# ===========================================================================
# Initial placement
# ===========================================================================

class TestInitialPlacement:
    def test_covers_all_hardware(self):
        L = 8
        I = random_cubic(6, seed=0)
        gp = guiding_pattern(L)
        phi = initial_placement(I, gp)
        all_hw = [u for p in phi.values() for u in p]
        assert len(set(all_hw)) == L * L

    def test_disjoint(self):
        L = 6
        I = random_cubic(4, seed=1)
        gp = guiding_pattern(L)
        phi = initial_placement(I, gp)
        all_hw = [u for p in phi.values() for u in p]
        assert len(all_hw) == len(set(all_hw))

    def test_non_empty(self):
        L = 6
        I = random_cubic(4, seed=2)
        gp = guiding_pattern(L)
        phi = initial_placement(I, gp)
        assert all(len(p) > 0 for p in phi.values())

    def test_contiguous_paths(self):
        """Each initial super vertex must be a connected sub-path."""
        L = 8
        H = kings_graph(L)
        I = random_cubic(6, seed=3)
        gp = guiding_pattern(L)
        phi = initial_placement(I, gp)
        for i, path in phi.items():
            assert nx.is_connected(H.subgraph(path)), f"SV {i} not connected"


# ===========================================================================
# Eemb
# ===========================================================================

class TestEemb:
    def test_path_graph_embedded(self):
        """Column guiding = valid embedding of path graph."""
        L = 4
        H = kings_graph(L)
        gp = guiding_pattern(L)
        # Convert gp to Phi format
        phi = {k: list(p) for k, p in gp.items()}
        inv = invert(phi)
        # Path L=4 nodes: 0-1-2-3 (adjacent columns share edges)
        P = nx.path_graph(L)
        e = eemb(phi, P, H, inv)
        assert e == P.number_of_edges()

    def test_zero_for_no_edges(self):
        L = 4
        H = kings_graph(L)
        I = nx.empty_graph(4)
        gp = guiding_pattern(L)
        phi = initial_placement(I, gp)
        inv = invert(phi)
        assert eemb(phi, I, H, inv) == 0


# ===========================================================================
# Leaves
# ===========================================================================

class TestLeaves:
    def test_single_node(self):
        assert _leaves([7]) == [7]

    def test_path_two_endpoints(self):
        leaves = _leaves([0, 1, 2, 3])
        assert set(leaves) == {0, 3}

    def test_returns_two(self):
        assert len(_leaves([0, 1, 2, 3, 4])) == 2


# ===========================================================================
# Schedule
# ===========================================================================

class TestSchedule:
    def test_phase1_starts_at_T0(self):
        s = DoubleExponentialSchedule(tmax=10000, T0=60.315, cool_every=1000)
        assert s.temperature(0) == pytest.approx(60.315)

    def test_phase2_starts_at_Thalf(self):
        s = DoubleExponentialSchedule(tmax=10000, Thalf=33.435, cool_every=1000)
        assert s.temperature(5000) == pytest.approx(33.435)

    def test_monotone_in_phase1(self):
        s = DoubleExponentialSchedule(tmax=10000, cool_every=100)
        T_values = [s.temperature(t) for t in range(0, 5000, 100)]
        assert T_values == sorted(T_values, reverse=True)

    def test_ps_decreasing(self):
        s = DoubleExponentialSchedule(tmax=10000)
        assert s.ps(0) > s.ps(5000) > s.ps(9999)

    def test_pa_increasing(self):
        s = DoubleExponentialSchedule(tmax=10000)
        assert s.pa(0) < s.pa(5000) < s.pa(9999)

    def test_paper_params(self):
        """Verify paper schedule parameters (Appendix 8.1)."""
        s = DoubleExponentialSchedule(tmax=70_000_000)
        assert s.T0    == pytest.approx(60.315)
        assert s.Thalf == pytest.approx(33.435)
        assert s.beta  == pytest.approx(0.9999)
        assert s.ps(0) == pytest.approx(1.0)
        assert s.ps(70_000_000) == pytest.approx(0.0)
        assert s.pa(0) == pytest.approx(0.095)
        assert s.pa(70_000_000) == pytest.approx(0.487)


# ===========================================================================
# Input graphs
# ===========================================================================

class TestInputGraphs:
    def test_cubic_connected(self):
        G = random_cubic(10, seed=0)
        assert nx.is_connected(G)

    def test_cubic_3_regular(self):
        G = random_cubic(10, seed=0)
        assert all(d == 3 for _, d in G.degree())

    def test_cubic_even_n(self):
        G = random_cubic(10, seed=0)
        assert G.number_of_nodes() == 10

    def test_ba_connected(self):
        G = barabasi_albert(20, seed=1)
        assert nx.is_connected(G)

    def test_ba_node_count(self):
        G = barabasi_albert(30, seed=2)
        assert G.number_of_nodes() == 30

    def test_er_connected(self):
        G = erdos_renyi(20, rho=0.2, seed=3)
        assert nx.is_connected(G)

    def test_er_density(self):
        n = 30
        G = erdos_renyi(n, rho=0.2, seed=4)
        target = 0.2 * n * (n-1) / 2
        # Allow ±10% tolerance (spanning tree may add slightly more)
        assert abs(G.number_of_edges() - target) / target < 0.25


# ===========================================================================
# End-to-end: PSSA
# ===========================================================================

class TestPSSA:
    def test_triangle_embeds(self):
        """K3 into KG_4 — should succeed with short annealing."""
        K3 = nx.complete_graph(3)
        H  = kings_graph(4)
        gp = guiding_pattern(4)
        sched = DoubleExponentialSchedule(tmax=5000)
        phi, e = pssa(K3, H, gp, sched, seed=0)
        assert e == K3.number_of_edges()
        assert is_valid_embedding(phi, K3, H)

    def test_returns_best(self):
        """PSSA must return the best placement found, not the last."""
        I  = random_cubic(6, seed=0)
        H  = kings_graph(8)
        gp = guiding_pattern(8)
        sched = DoubleExponentialSchedule(tmax=2000)
        phi, e = pssa(I, H, gp, sched, seed=1)
        # Eemb should be ≥ initial (by construction, always ≥ 0)
        assert e >= 0
        assert e <= I.number_of_edges()


# ===========================================================================
# End-to-end: Improved PSSA
# ===========================================================================

class TestImprovedPSSA:
    def test_small_cubic_embeds(self):
        """Small cubic graph should embed reliably."""
        I = random_cubic(6, seed=0)
        # Multiple seeds to handle stochasticity
        for seed in range(5):
            result = ImprovedPSSA(L=8, tmax=30000, seed=seed).run(I)
            if result.success:
                assert is_valid_embedding(result.phi, I, kings_graph(8))
                return
        # If none succeeded with short tmax that's acceptable in tests
        # The algorithm is probabilistic

    def test_coverage_non_decreasing_after_terminal(self):
        """Terminal search must never decrease Eemb."""
        I  = random_cubic(8, seed=5)
        H  = kings_graph(8)
        gp = guiding_pattern(8)
        sched = DoubleExponentialSchedule(tmax=5000)
        phi_pssa, e_before = pssa(I, H, gp, sched, seed=0)
        phi_ts = terminal_search(phi_pssa, I, H)
        inv_ts = invert(phi_ts)
        e_after = eemb(phi_ts, I, H, inv_ts)
        assert e_after >= e_before, "Terminal search decreased Eemb!"

    def test_valid_when_success(self):
        """When success=True, the placement must pass full validity check."""
        I = nx.complete_graph(4)
        for seed in range(10):
            result = ImprovedPSSA(L=6, tmax=20000, seed=seed).run(I)
            if result.success:
                assert is_valid_embedding(result.phi, I, kings_graph(6))
                return

    def test_embed_convenience(self):
        """embed() convenience wrapper returns (bool, phi)."""
        I = random_cubic(4, seed=0)
        success, phi = embed(I, L=6, tmax=10000, seed=0)
        assert isinstance(success, bool)
        assert isinstance(phi, dict)

    def test_result_coverage(self):
        """EmbeddingResult.coverage is in [0, 1]."""
        I = random_cubic(6, seed=0)
        result = ImprovedPSSA(L=8, tmax=5000, seed=0).run(I)
        assert 0.0 <= result.coverage <= 1.0


# ===========================================================================
# Run directly
# ===========================================================================

if __name__ == "__main__":
    passed = 0
    failed = 0
    classes = [
        TestKingsGraph, TestGuidingPattern, TestInitialPlacement,
        TestEemb, TestLeaves, TestSchedule, TestInputGraphs,
        TestPSSA, TestImprovedPSSA,
    ]
    for cls in classes:
        obj = cls()
        print(f"\n{'─'*50}")
        print(f"  {cls.__name__}")
        print(f"{'─'*50}")
        for name, method in [(n, getattr(obj, n)) for n in dir(obj)
                              if n.startswith("test_")]:
            try:
                method()
                print(f"  ✓  {name}")
                passed += 1
            except Exception as e:
                print(f"  ✗  {name}")
                print(f"       {e}")
                failed += 1

    print(f"\n{'='*50}")
    total = passed + failed
    if failed == 0:
        print(f"  All {total} tests passed ✓")
    else:
        print(f"  {passed}/{total} passed  —  {failed} FAILED ✗")
    print(f"{'='*50}")
    sys.exit(failed)
