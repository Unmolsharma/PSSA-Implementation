# PSSA — Improved Probabilistic-Swap-Shift-Annealing

Python replication of **Sugie et al. (2020)**:
> *"Minor-embedding heuristics for large-scale annealing processors with sparse hardware graphs of up to 102,400 nodes"*  
> arXiv:2004.03819v1 · Soft Computing

---

## What this does

Annealing processors (D-Wave quantum, Hitachi CMOS) solve optimization problems whose spin-spin couplings form an arbitrary **input graph** *I*, but the hardware only supports a sparse **hardware graph** *H* (King's graph for CMOS, Chimera for D-Wave). **Minor embedding** maps *I* into *H* by representing each input spin as a connected cluster of hardware spins called a **super vertex**.

This repo implements the **best configuration** from the paper:

| Component | Paper section | What it does |
|-----------|--------------|--------------|
| **Algorithm 1: PSSA** | §3 | Simulated annealing with swap + shift moves on path super vertices |
| **Double-exponential schedule** | §4.3, s3 | Best-performing temperature schedule (Fig. 5) |
| **Algorithm 2: Terminal search** | §4.1 | Frees wasted hardware nodes, BFS-links remaining gaps |
| **Degree-weighted shifts** | §4.2 | Optional: improves cubic graphs, hurts BA graphs |

**Main result** (Fig. 6): For random cubic and Barabási-Albert graphs, improved PSSA achieves an embedding threshold of **V̄(L) ≈ 3.2×L** and **2.8×L** respectively — consistently exceeding the best-known complete graph embedding baseline of just L+1, all the way up to 102,400-node hardware.

---

## Installation

```bash
pip install networkx numpy matplotlib
```

No other dependencies required.

---

## Quick start

```python
import networkx as nx
from pssa import embed, random_cubic

# Embed a random cubic graph into a 20×20 King's graph
I = random_cubic(30, seed=0)
success, phi = embed(I, L=20, tmax=500_000, seed=42)

print(f"Success: {success}")
print(f"Input vertices: {I.number_of_nodes()}")
print(f"Super vertex sizes: {[len(sv) for sv in phi.values()]}")
```

Full control:

```python
from pssa import ImprovedPSSA, random_cubic

I      = random_cubic(40, seed=0)
algo   = ImprovedPSSA(
    L         = 20,          # King's graph KG_{20,20}
    tmax      = 7_000_000,   # paper value
    weighted  = True,        # degree-weighted shifts (cubic only)
    seed      = 42,
)
result = algo.run(I)

print(f"Success:   {result.success}")
print(f"Coverage:  {result.coverage:.1%}  ({result.eemb}/{result.m_I} edges)")
print(f"Time:      {result.wall_time:.1f}s")
```

---

## Repository structure

```
pssa/
├── __init__.py           # Public API
├── core.py               # Algorithm 1 (PSSA) + schedule + King's graph
├── terminal_search.py    # Algorithm 2 (terminal search)
├── improved_pssa.py      # Combined: PSSA + terminal search (main interface)
├── graphs.py             # Input graph generators (Appendix 8.1)
├── benchmark.py          # Embedding probability, threshold, scaling (§5)
└── plots.py              # Figure replication (Figs. 3–6)

tests/
└── test_pssa.py          # Full test suite

experiments/
└── run_experiments.py    # CLI experiment runner
```

---

## Running tests

```bash
python tests/test_pssa.py
```

Or with pytest:

```bash
pytest tests/ -v
```

---

## Running experiments

```bash
# Fast smoke run (small hardware, few samples)
python experiments/run_experiments.py --mode quick

# Replicate Fig. 6 (scaling) for cubic graphs — full paper scale (hours)
python experiments/run_experiments.py --mode full --exp fig6_cubic

# All experiments, quick mode
python experiments/run_experiments.py --mode quick --exp all
```

Figures saved to `experiments/output/`.

---

## Algorithm overview

### PSSA (Algorithm 1, §3)

```
φ ← guiding pattern split into |V(I)| path super vertices   (Fig. 2a)

for t = 0 to tmax:
    if random() < ps(t):   ← SHIFT (Fig. 2c,d)
        pick leaf u of φ(i),  leaf v of neighbouring φ(j)
        decide direction by degree-weight (§4.2)
        move u from φ(i) to φ(j)  [or v the other way]
    else:                  ← SWAP (Fig. 2b)
        pick edge (i,k) ∈ E(I),  find φ(j) adjacent to φ(k)
        exchange entire φ(i) ↔ φ(j)

    accept if exp(ΔEemb / T(t)) > uniform[0,1)
```

### Terminal search (Algorithm 2, §4.1)

```
Phase 1 — Free wasted nodes:
    repeat until no more deletions:
        for u in V(H):
            if removing u keeps φ(i) connected (p1)
            and doesn't lose any edge coverage (p2):
                remove u → free set U

Phase 2 — BFS linking:
    for each (i,j) ∈ E(I) not yet linked:
        BFS from φ(i) through U → reach φ(j)
        if path found: absorb into φ(i)
```

### Double-exponential schedule (§4.3, s3 — best)

```
Phase 1 (t < tmax/2):  T = T₀    × β^(t // 1000)
Phase 2 (t ≥ tmax/2):  T = T₁/₂  × β^((t - tmax/2) // 1000)

T₀ = 60.315,  T₁/₂ = 33.435,  β = 0.9999
```

---

## Paper parameters (Appendix 8.1)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `tmax` | 7 × 10⁷ | Total annealing steps |
| `T0` | 60.315 | Phase 1 initial temperature |
| `Thalf` | 33.435 | Phase 2 initial temperature |
| `beta` | 0.9999 | Exponential cooling factor |
| `cool_every` | 1000 | Steps between temperature updates |
| `ps(0)` | 1.0 | Initial shift probability |
| `ps(tmax)` | 0.0 | Final shift probability |
| `pa(0)` | 0.095 | Initial any-direction shift prob. |
| `pa(tmax)` | 0.487 | Final any-direction shift prob. |
| `n_samples` | 20 | Samples per embedding probability |
| `p` | 0.95 | Threshold for V̄(L) |

---

## Key results from paper

| Graph class | V̄(L) | vs baseline (L+1) | Gain over old PSSA |
|-------------|--------|-------------------|---------------------|
| Random cubic | ≈ 3.2×L | +219% | +42% |
| Barabási-Albert | ≈ 2.8×L | +180% | +28% |
| Erdős-Rényi (ρ=0.2) | ≈ L+1 | — | — |

On 320×320 hardware (102,400 nodes): cubic graphs up to ~1024 vertices, BA graphs up to ~896.

---

## Citation

```bibtex
@article{sugie2020pssa,
  title   = {Minor-embedding heuristics for large-scale annealing processors
             with sparse hardware graphs of up to 102,400 nodes},
  author  = {Sugie, Yuya and Yoshida, Yuki and Mertig, Normann and
             Takemoto, Takashi and Teramoto, Hiroshi and Nakamura, Atsuyoshi
             and Takigawa, Ichigaku and Minato, Shin-ichi and
             Yamaoka, Masanao and Komatsuzaki, Tamiki},
  journal = {Soft Computing},
  year    = {2020},
  note    = {arXiv:2004.03819}
}
```
