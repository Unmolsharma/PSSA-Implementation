"""
pssa — Improved PSSA for minor embedding on large-scale annealers.

Based on: Sugie et al. (2020), arXiv:2004.03819v1
  "Minor-embedding heuristics for large-scale annealing processors
   with sparse hardware graphs of up to 102,400 nodes"

Best configuration: double-exponential schedule + terminal search (Section 4.3, Fig. 5).
"""

from pssa.core import kings_graph, guiding_pattern, DoubleExponentialSchedule, pssa
from pssa.terminal_search import terminal_search
from pssa.improved_pssa import ImprovedPSSA, EmbeddingResult, embed, is_valid_embedding
from pssa.graphs import random_cubic, barabasi_albert, erdos_renyi, make_graph
from pssa.benchmark import embedding_probability, embedding_threshold, scaling_experiment

__all__ = [
    # Hardware
    "kings_graph",
    "guiding_pattern",
    # Schedule
    "DoubleExponentialSchedule",
    # Algorithms
    "pssa",
    "terminal_search",
    "ImprovedPSSA",
    "EmbeddingResult",
    "embed",
    "is_valid_embedding",
    # Input graphs
    "random_cubic",
    "barabasi_albert",
    "erdos_renyi",
    "make_graph",
    # Benchmarking
    "embedding_probability",
    "embedding_threshold",
    "scaling_experiment",
]

__version__ = "1.0.0"
