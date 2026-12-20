# qutrit-depth5-qldpc

**Zero-Idle Depth-5 Negative-Twist Qutrit ($\mathbb{F}_3$) Lifted-Product & Antisymmetric Non-CSS Symplectic qLDPC Codes**, with a zero-dependency native Rust exact GF(3) ternary sum-product serial BP + OSD-CS decoder.

[![CI](https://github.com/Andyi955/qutrit-depth5-qldpc/actions/workflows/ci.yml/badge.svg)](https://github.com/Andyi955/qutrit-depth5-qldpc/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Key Verified Discoveries

Moving from qubits ($\mathbb{F}_2$) to **qutrits ($\mathbb{F}_3$)** unlocks two algebraic constructions that are mathematically impossible over $\mathbb{F}_2$, paired with a zero-idle depth-5 two-qutrit extraction schedule and a biplanar (thickness-2) layout:

1. **Negative-Twist Cyclotomic Weight-5 Qutrit LP-2x2 Codes** over $\mathbb{F}_3[x]/(x^m - 1)$ with $B = 1 + x^c$ (introducing the negative twist $x^c = -1$, impossible over $\mathbb{F}_2$ where $-1 = +1$):
   - **$c = 2$ ($\det \bar{A} = 2(x^2 + 1)$):** algebraic family `[[8L, 4, L]]_3`, achieving a **33.3% physical qudit reduction** relative to the qubit $c=3$ family `[[12L, 4, L]]_2` at matched $(k, d)$. Exact CaDiCaL195 SAT-certified instances include `[[48,4,6]]_3*` ($Q=3.00$), `[[64,4,8]]_3*` ($Q=4.00$), `[[80,4,9]]_3*` ($Q=4.05$), and `[[96,4,10]]_3*` ($Q=4.17$).
   - **$c = 4$ ($\det \bar{A} = 2(x^4 + 1)$):** algebraic family `[[16L, 8, L]]_3`, achieving a **20.0% physical qudit reduction** relative to the qubit $c=5$ family `[[20L, 8, L]]_2`. Exact SAT-certified instances include `[[96,8,6]]_3*` ($Q=3.00$), `[[128,8,8]]_3*` ($Q=4.00$), `[[160,8,9]]_3*` ($Q=4.05$), and SAT lower-bounded `[[192,8,>=11]]_3`.
   - **$c = 5$ ($\Phi_5$):** exact SAT-certified `[[80,8,4]]_3*` through `[[160,8,8]]_3*`.
2. **Zero-Idle Depth-5 $\mathbb{F}_3$ CSUM Extraction & Exact Thickness-2 Biplanarity:**
   - The mirror rule $t_Z = 4 - t_X$ yields collision-free, commutation-preserving **depth-5** syndrome extraction with **0 idle data/ancilla slots** and **hook weight $\le 2$ (mod stabilizer)** on all 13 catalog LP-2x2 codes, verified against explicit $3 \times 3$ and $9 \times 9$ unitary matrices (`CSUM`, `CSUM⁻¹`, `H_3`, `S_3`, 20/20 checks passing).
   - Every LP-2x2 Tanner graph has **exact thickness 2** (constructively decomposed into a 2-regular cycle layer and disjoint planar prisms $C_L \square K_2$) and verified depth-$\le 1$ fold-transversal logical Cliffords (`cyclic_shift`, `charge_conjugation_C`, exact subgroup order $|\mathrm{Sp}_{\mathrm{sub}}| = 4$ for $c=2$, $8$ for $c=4$, $10$ for $\Phi_5$).
   - By contrast, weight-6 Qutrit Bivariate Bicycle (BB) baselines fail depth-6 mirror commutation and require **depth 7** with **144–288 idle slots/round** and **hook weight 3**.
3. **Antisymmetric Non-CSS Symplectic Qutrit Codes** ($A^T = -A, B^T = -B \bmod 3$):
   - Unconditionally satisfy $AB^T - BA^T \equiv -AB + BA \equiv 0 \pmod{3}$ (impossible over $\mathbb{F}_2$). Exact SAT-certified examples include weight-4 `[[72,4,6]]_3*` and weight-6 `[[36,8,3]]_3*` and `[[54,2,8]]_3*`.

> **Scientific trade-off note:** Weight-6 Qutrit BB codes achieve higher *static code-capacity* encoding quality $Q = kd^2/n$ (`QutritBB_[[108,8,10]]_3*` reaches $Q=7.41$; `QutritBB_[[72,6,8]]_3*` reaches $Q=5.33$). Under **4-round circuit-level noise** (including idle errors, 80 two-qutrit depolarizing Paulis, reset, and readout), however, the zero-idle depth-5 hook-weight-2 schedule of Negative-Twist LP-2x2 cuts logical error rates per logical qutrit per round by **1.65× to 17.65×** at $p = 0.005$ and **3.68× to 6.77×** at $p = 0.010$ compared to the depth-7 Qutrit BB baselines tested here.

---

## Publication Figures

### 1. Encoding Quality Frontier & Zero-Idle Depth-5 Schedule
![Negative-Twist Qutrit LP-2x2 Frontier and Zero-Idle Depth-5 Schedule](figures/fig1_qutrit_negative_twist_frontier.png)

### 2. Multi-Round Circuit-Level Depolarizing & Z-Biased Performance
![Head-to-Head Multi-Round Circuit-Level LER](figures/fig2_qutrit_circuit_depolarizing_ler.png)

### 3. Antisymmetric Non-CSS Symplectic Codes & Native Rust GF(3) BP+OSD-CS Scaling
![Antisymmetric Non-CSS Codes and Rust BP+OSD-CS Decoder Scaling](figures/fig3_qutrit_noncss_and_decoder.png)

---

## Machine-Verified Code Catalog

All distances marked `*` are exact CaDiCaL195 SAT-certified minimum symplectic distances ($d_X = d_Z = d$). Equivalent qubit count uses $1\text{ qutrit} = \log_2 3 \approx 1.58496\text{ qubits}$. Every value below comes directly from [`benchmarks/results.json`](benchmarks/results.json).

| Code | Family | $n$ | $k$ | $k_{\text{eq}}$ (qubits) | $d$ | $Q = kd^2/n$ | Depth | Idle/rd | Hook (mod) | Thickness | $\|\mathrm{Sp}_{\mathrm{sub}}\|$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `LP_c2_[[48,4,6]]_3*` | `negative_twist_c2` | 48 | 4 | 6.34 | 6* | 3.00 | 5 | 0 | 2 | 2 | 4 |
| `LP_c2_[[64,4,8]]_3*` | `negative_twist_c2` | 64 | 4 | 6.34 | 8* | 4.00 | 5 | 0 | 2 | 2 | 4 |
| `LP_c2_[[80,4,9]]_3*` | `negative_twist_c2` | 80 | 4 | 6.34 | 9* | 4.05 | 5 | 0 | 2 | 2 | 4 |
| `LP_c2_[[96,4,10]]_3*` | `negative_twist_c2` | 96 | 4 | 6.34 | 10* | 4.17 | 5 | 0 | 2 | 2 | 4 |
| `LP_c4_[[96,8,6]]_3*` | `negative_twist_c4` | 96 | 8 | 12.68 | 6* | 3.00 | 5 | 0 | 2 | 2 | 8 |
| `LP_c4_[[128,8,8]]_3*` | `negative_twist_c4` | 128 | 8 | 12.68 | 8* | 4.00 | 5 | 0 | 2 | 2 | 8 |
| `LP_c4_[[160,8,9]]_3*` | `negative_twist_c4` | 160 | 8 | 12.68 | 9* | 4.05 | 5 | 0 | 2 | 2 | 8 |
| `LP_c4_[[192,8,>=11]]_3` | `negative_twist_c4` | 192 | 8 | 12.68 | $\ge 11$ | — | 5 | 0 | 2 | 2 | 8 |
| `LP_Phi5_[[80,8,4]]_3*` | `negative_twist_phi5` | 80 | 8 | 12.68 | 4* | 1.60 | 5 | 0 | 2 | 2 | 10 |
| `LP_Phi5_[[100,8,5]]_3*` | `negative_twist_phi5` | 100 | 8 | 12.68 | 5* | 2.00 | 5 | 0 | 2 | 2 | 10 |
| `LP_Phi5_[[120,8,6]]_3*` | `negative_twist_phi5` | 120 | 8 | 12.68 | 6* | 2.40 | 5 | 0 | 2 | 2 | 10 |
| `LP_Phi5_[[140,8,7]]_3*` | `negative_twist_phi5` | 140 | 8 | 12.68 | 7* | 2.80 | 5 | 0 | 2 | 2 | 10 |
| `LP_Phi5_[[160,8,8]]_3*` | `negative_twist_phi5` | 160 | 8 | 12.68 | 8* | 3.20 | 5 | 0 | 2 | 2 | 10 |
| `NonCSS_w4_[[36,4,3]]_3*` | `antisymmetric_noncss` | 36 | 4 | 6.34 | 3* | 1.00 | — | — | — | — | — |
| `NonCSS_w4_[[48,4,4]]_3*` | `antisymmetric_noncss` | 48 | 4 | 6.34 | 4* | 1.33 | — | — | — | — | — |
| `NonCSS_w4_[[54,6,3]]_3*` | `antisymmetric_noncss` | 54 | 6 | 9.51 | 3* | 1.00 | — | — | — | — | — |
| `NonCSS_w4_[[60,4,5]]_3*` | `antisymmetric_noncss` | 60 | 4 | 6.34 | 5* | 1.67 | — | — | — | — | — |
| `NonCSS_w4_[[72,4,6]]_3*` | `antisymmetric_noncss` | 72 | 4 | 6.34 | 6* | 2.00 | — | — | — | — | — |
| `NonCSS_w6_[[36,8,3]]_3*` | `antisymmetric_noncss` | 36 | 8 | 12.68 | 3* | 2.00 | — | — | — | — | — |
| `NonCSS_w6_[[48,4,4]]_3*` | `antisymmetric_noncss` | 48 | 4 | 6.34 | 4* | 1.33 | — | — | — | — | — |
| `NonCSS_w6_[[54,2,8]]_3*` | `antisymmetric_noncss` | 54 | 2 | 3.17 | 8* | 2.37 | — | — | — | — | — |
| `QutritBB_[[72,8,6]]_3*` | `qutrit_bb` | 72 | 8 | 12.68 | 6* | 4.00 | 7 | 144 | 3 | — | — |
| `QutritBB_[[72,6,8]]_3*` | `qutrit_bb` | 72 | 6 | 9.51 | 8* | 5.33 | 7 | 144 | 3 | — | — |
| `QutritBB_[[108,8,10]]_3*` | `qutrit_bb` | 108 | 8 | 12.68 | 10* | 7.41 | 7 | 216 | 3 | — | — |
| `QutritBB_[[144,6,10]]_3*` | `qutrit_bb` | 144 | 6 | 9.51 | 10* | 4.17 | 7 | 288 | 3 | — | — |
| `QutritSurface_d3_[[9,1,3]]_3` | `qutrit_surface` | 9 | 1 | 1.58 | 3 | 1.00 | 4 | 20 | 2 | — | — |
| `QutritSurface_d5_[[25,1,5]]_3` | `qutrit_surface` | 25 | 1 | 1.58 | 5 | 1.00 | 4 | 36 | 2 | — | — |
| `QutritSurface_d7_[[49,1,7]]_3` | `qutrit_surface` | 49 | 1 | 1.58 | 7 | 1.00 | 4 | 52 | 2 | — | — |

---

## Verified Benchmark Highlights

Across **756,000 decoded shots** in [`benchmarks/results.json`](benchmarks/results.json), the native Rust decoder recorded **0 syndrome mismatches**.

### Benchmark 1: 4-Round Circuit-Level Isotropic Depolarizing Noise (Z-Memory)

Noise model includes all 8 non-identity 1-qutrit Paulis ($p/8$ each), all 80 non-identity 2-qutrit Paulis on every `CSUM` ($p/80$ each), idle errors on every idle slot ($p/8$ each), reset errors ($p$), and readout errors ($p$). Values are logical error rate per logical qutrit per round (`ler_q/r`) and per equivalent logical qubit per round (`ler_eq/r = 1 - (1 - ler_q/r)^(1/log2(3))`).

| Code | Depth | Idle/rd | Hook (mod) | Slope $s$ | $p=0.005$ `ler_q/r` | $p=0.005$ `ler_eq/r` | $p=0.005$ `ler_any` | $p=0.010$ `ler_q/r` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `LP_c2_[[48,4,6]]_3*` | 5 | 0 | 2 | 3.80 | 0.00127 | 0.00080 | 0.0135 | 0.01527 |
| `LP_c2_[[64,4,8]]_3*` | 5 | 0 | 2 | 5.51 | 0.00028 | 0.00018 | 0.0018 | 0.01290 |
| `LP_c2_[[96,4,10]]_3*` | 5 | 0 | 2 | 5.50 | 0.00006 | 0.00004 | 0.0003 | 0.00867 |
| `LP_c4_[[96,8,6]]_3*` | 5 | 0 | 2 | 3.99 | 0.00097 | 0.00061 | 0.0110 | 0.01774 |
| `LP_c4_[[128,8,8]]_3*` | 5 | 0 | 2 | 5.03 | 0.00045 | 0.00028 | 0.0053 | 0.01350 |
| `QutritBB_[[72,8,6]]_3*` | 7 | 144 | 3 | 4.70 | 0.00160 | 0.00101 | 0.0105 | 0.06524 |
| `QutritBB_[[108,8,10]]_3*` | 7 | 216 | 3 | 6.33 | 0.00110 | 0.00070 | 0.0067 | 0.05876 |
| `QutritSurface_d5_[[25,1,5]]_3` | 4 | 36 | 2 | 3.11 | 0.00129 | 0.00082 | 0.0052 | 0.00908 |
| `QutritSurface_d7_[[49,1,7]]_3` | 4 | 52 | 2 | 3.61 | 0.00046 | 0.00029 | 0.0018 | 0.00555 |

Selected exact unrounded ratios from `benchmarks/results.json`:
- At $p = 0.005$: `LP_c2_[[96,4,10]]_3*` is **17.65× lower** than `QutritBB_[[108,8,10]]_3*` and **7.34× lower** than `QutritSurface_d7_[[49,1,7]]_3`; `LP_c2_[[64,4,8]]_3*` is **5.68× lower** than `QutritBB_[[72,8,6]]_3*` and **1.63× lower** than `QutritSurface_d7_[[49,1,7]]_3`; `LP_c4_[[96,8,6]]_3*` is **1.65× lower** than `QutritBB_[[72,8,6]]_3*` (matched $k=8, d=6$); `LP_c4_[[128,8,8]]_3*` is **2.48× lower** than `QutritBB_[[108,8,10]]_3*`.
- At $p = 0.010$: `LP_c2_[[96,4,10]]_3*` is **6.77× lower** than `QutritBB_[[108,8,10]]_3*`; `LP_c2_[[64,4,8]]_3*` is **5.06× lower** than `QutritBB_[[72,8,6]]_3*`; `LP_c4_[[96,8,6]]_3*` is **3.68× lower** than `QutritBB_[[72,8,6]]_3*`; `LP_c4_[[128,8,8]]_3*` is **4.35× lower** than `QutritBB_[[108,8,10]]_3*`.

### Benchmark 2a: 4-Round Z-Dephasing Biased Noise ($\eta = 100$)

X-memory (`basis="X"`) is directly exposed to the dominant Z-dephasing channel ($p_Z = 100p/101$); Z-memory (`basis="Z"`) serves as a sanity check at $p = 0.01$.

| Code | Depth | Idle/rd | X-mem Slope | X-mem $p=0.005$ | X-mem $p=0.012$ | Z-mem $p=0.010$ |
|---|---:|---:|---:|---:|---:|---:|
| `LP_c2_[[64,4,8]]_3*` | 5 | 0 | 4.38 | 0.00052 | 0.03913 | 0.00000 |
| `LP_c4_[[96,8,6]]_3*` | 5 | 0 | 3.82 | 0.00106 | 0.03861 | 0.00000 |
| `LP_c4_[[128,8,8]]_3*` | 5 | 0 | 4.60 | 0.00078 | 0.04008 | 0.00000 |
| `QutritBB_[[72,8,6]]_3*` | 7 | 144 | 3.58 | 0.00514 | 0.16442 | 0.00000 |
| `QutritBB_[[108,8,10]]_3*` | 7 | 216 | 4.58 | 0.00168 | 0.17994 | 0.00000 |

### Benchmark 2b: Antisymmetric Non-CSS Symplectic Codes (Code-Capacity, 5,000 shots/point)

| Code | Depol $p=0.06$ `ler_any` | Depol $p=0.06$ `ler_obs` | Erasure $e=0.20$ `ler_any` | Erasure $e=0.25$ `ler_any` |
|---|---:|---:|---:|---:|
| `NonCSS_w4_[[48,4,4]]_3*` | 0.0478 | 0.0150 | 0.0788 | 0.1742 |
| `NonCSS_w4_[[60,4,5]]_3*` | 0.0154 | 0.0029 | 0.0462 | 0.1138 |
| `NonCSS_w4_[[72,4,6]]_3*` | 0.0104 | 0.0023 | 0.0242 | 0.0804 |
| `NonCSS_w6_[[36,8,3]]_3*` | 0.0772 | 0.0145 | 0.1252 | 0.2632 |
| `NonCSS_w6_[[54,2,8]]_3*` | 0.0132 | 0.0048 | 0.0024 | 0.0170 |

Erasure runs model exact physical 9-state qutrit erasure (uniform over $\mathbb{F}_3^2$) with residual depolarizing error $p_{\mathrm{res}} = 0.002$ on non-erased qudits, passed via `--erasures` to `qutrit-decode.exe`.

### Benchmark 3: Native Rust GF(3) Sum-Product Serial BP + OSD-CS Scaling

Zero external Rust crates (`std` only). Messages are exact log-domain 3-element distributions evaluated with forward-backward 3-point cyclic convolution at check nodes (no min-sum approximation) under a damped serial schedule, backed by bit-sliced GF(3) Gaussian elimination and order-1/2 combination-sweep OSD minimizing exact channel negative log-likelihood.

| Code (4-rd Depol) | $p$ | Detectors $M$ | Faults $N$ | BP Conv. | Avg Iters | Latency ($\mu$s/shot) |
|---|---:|---:|---:|---:|---:|---:|
| `QutritSurface_d5_[[25,1,5]]_3` | 0.003 | 60 | 453 | 96.9% | 2.7 | 13.9 |
| `QutritSurface_d5_[[25,1,5]]_3` | 0.005 | 60 | 453 | 91.7% | 5.6 | 24.2 |
| `QutritSurface_d7_[[49,1,7]]_3` | 0.003 | 120 | 979 | 94.9% | 4.0 | 41.7 |
| `QutritSurface_d7_[[49,1,7]]_3` | 0.005 | 120 | 979 | 86.5% | 8.5 | 79.9 |
| `LP_c2_[[64,4,8]]_3*` | 0.003 | 160 | 2112 | 97.6% | 2.9 | 93.9 |
| `LP_c2_[[64,4,8]]_3*` | 0.005 | 160 | 2112 | 91.4% | 6.7 | 196.3 |
| `QutritBB_[[72,8,6]]_3*` | 0.003 | 180 | 2952 | 99.3% | 2.4 | 137.2 |
| `QutritBB_[[72,8,6]]_3*` | 0.005 | 180 | 2952 | 95.4% | 5.6 | 247.2 |
| `LP_c4_[[96,8,6]]_3*` | 0.003 | 240 | 3168 | 96.5% | 3.6 | 165.8 |
| `LP_c4_[[96,8,6]]_3*` | 0.005 | 240 | 3168 | 87.3% | 9.2 | 367.1 |
| `QutritBB_[[108,8,10]]_3*` | 0.003 | 270 | 4428 | 98.9% | 2.9 | 205.1 |
| `QutritBB_[[108,8,10]]_3*` | 0.005 | 270 | 4428 | 94.0% | 6.9 | 470.0 |
| `LP_c4_[[128,8,8]]_3*` | 0.003 | 320 | 4224 | 96.2% | 4.1 | 224.6 |
| `LP_c4_[[128,8,8]]_3*` | 0.005 | 320 | 4224 | 82.7% | 11.6 | 622.6 |
| `LP_c4_[[160,8,9]]_3*` | 0.003 | 400 | 5280 | 94.7% | 5.0 | 361.6 |
| `LP_c4_[[160,8,9]]_3*` | 0.005 | 400 | 5280 | 79.8% | 13.3 | 850.4 |

**OSD-CS Ablation (`LP_c4_[[96,8,6]]_3*`, $p = 0.005$, 4,000 shots, 86.5% BP convergence, 539 OSD calls):**

| Post-processor | `ler_q/r` | `ler_any` | Block Errors | Obs Errors | Latency ($\mu$s/shot) |
|---|---:|---:|---:|---:|---:|
| `OSD-0` | 0.00135 | 0.01525 | 61 | 172 | 382.8 |
| `OSD-CS1 (w=12)` | 0.00126 | 0.01425 | 57 | 161 | 378.7 |
| `OSD-CS2 (w=20)` | 0.00119 | 0.01300 | 52 | 152 | 398.0 |

---

## TDEM v1 Format & Rust Decoder CLI

`qutrit-decode` accepts a simple UTF-8 Ternary Detector Error Model (`*.tdem`) and contiguous row-major `uint8` shot files (values in `{0, 1, 2}`):

```text
TDEM 1
num_detectors <M>
num_faults <N>
num_observables <K>
fault <p0> <p1> <p2> D<d_idx>:<c> ... L<l_idx>:<c> ...
```

where `c in {1, 2}` specifies the GF(3) coefficient on detector `d_idx` or observable `l_idx`, and `p0 + p1 + p2 = 1` supports both symmetric and asymmetric ternary priors.

```bash
qutrit-decode --tdem model.tdem --syns syns.u8 --obs obs.u8 \
  [--erasures er.u8] [--shots N] [--threads T] \
  [--bp-iters 50] [--damp 0.85] [--osd-order 2] [--osd-w 20] \
  [--out-pred pred.u8] [--json]
```

---

## Quickstart & Reproduction

```powershell
# 1. Install the Python SDK (editable) and run the test suite (32 tests)
python -m pip install -e . --no-deps
python -m pytest -v

# 2. Build and test the zero-dependency Rust GF(3) BP+OSD-CS decoder (8 tests, 0 warnings)
cd rust
cargo test --release
cargo build --release
cd ..

# 3. Reproduce benchmarks/results.json and all 3 publication figures
python scripts/run_benchmarks.py
python scripts/generate_figures.py
```

---

## Prior Art & Citations

- D. J. Spencer, A. Tanggara, T. Haug, D. Khu, and K. Bharti, *"Qudit low-density parity-check codes,"* *Quantum* **10**, 2023 (2026), [arXiv:2510.06495](https://arxiv.org/abs/2510.06495).
- M. Halla, *"Qudit Twisted-Torus Codes in the Bivariate Bicycle Framework"* (2026), [arXiv:2602.04443](https://arxiv.org/abs/2602.04443).
- Z. Liang and Y.-A. Chen, *"Generalized $\mathbb{Z}_p$ toric codes as qudit low-density parity-check codes"* (2026), [arXiv:2602.20158](https://arxiv.org/abs/2602.20158).
- S. K. Borah, A. Vaishya, V. Lalitha, A. K. Pradhan, B. Vasić, and N. Rengaswamy, *"Quasi-Cyclic Qudit Lifted Product Codes with Almost Linear Minimum Distance"* (2026), [arXiv:2611.15952](https://arxiv.org/abs/2611.15952).

---

## Citation

See [`CITATION.cff`](CITATION.cff) for machine-readable citation metadata.

- **Author:** Andrew Ivory (`47563948+Andyi955@users.noreply.github.com`)
- **License:** [MIT](LICENSE)

## Acknowledgments

Conceived, directed, and validated by **Andrew Ivory**. Implementation, theorem-verification scripts, native Rust GF(3) BP+OSD-CS decoder, benchmark automation, and figure generation were developed with **Gemini 4 Neon**.
