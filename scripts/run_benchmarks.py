"""Reproducible benchmark suite for qutrit-depth5-qldpc.

Runs the native zero-dependency Rust GF(3) exact ternary sum-product serial BP
+ OSD-CS decoder (`qutrit-decode.exe`) on exact multi-round circuit-level
TDEMs and code-capacity Non-CSS symplectic TDEMs, saving all live machine-
verified measurements to `benchmarks/results.json`.
"""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

import qutrit_depth5 as qd

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXE = ROOT / "rust" / "target" / "release" / "qutrit-decode.exe"
OUT_JSON = ROOT / "benchmarks" / "results.json"
LOG2_3 = math.log2(3.0)


def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    """95% Wilson score confidence interval for binomial proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def per_round_rate(p_total: float, rounds: int) -> float:
    p_total = min(max(p_total, 0.0), 1.0 - 1e-15)
    return 1.0 - (1.0 - p_total) ** (1.0 / rounds)


def per_eq_qubit_rate(p_qutrit: float) -> float:
    p_qutrit = min(max(p_qutrit, 0.0), 1.0 - 1e-15)
    return 1.0 - (1.0 - p_qutrit) ** (1.0 / LOG2_3)


def fit_power_law_slope(points: List[Dict], y_key: str = "ler_per_qutrit_per_round", min_err: int = 5) -> Optional[float]:
    xs, ys = [], []
    for pt in points:
        if pt.get("logical_obs_mismatches", 0) >= min_err and pt[y_key] > 0.0:
            xs.append(math.log10(pt["p"]))
            ys.append(math.log10(pt[y_key]))
    if len(xs) < 2:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.std(x) < 1e-12:
        return None
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def run_rust_decoder(
    tdem: qd.TernaryDEM,
    syn: np.ndarray,
    obs: np.ndarray,
    tmp_dir: pathlib.Path,
    erasures: Optional[np.ndarray] = None,
    bp_iters: int = 50,
    damp: float = 0.85,
    osd_order: int = 2,
    osd_w: int = 20,
    threads: Optional[int] = None,
) -> Dict:
    shots = int(syn.shape[0])
    tp = tmp_dir / "model.tdem"
    sp = tmp_dir / "syns.u8"
    op = tmp_dir / "obs.u8"
    ep = tmp_dir / "er.u8"
    pp = tmp_dir / "pred.u8"

    qd.write_tdem(tdem, tp)
    qd.write_shots(syn, obs, sp, op, erasures=erasures, erasure_path=ep if erasures is not None else None)

    cmd = [
        str(EXE),
        "--tdem", str(tp),
        "--syns", str(sp),
        "--obs", str(op),
        "--shots", str(shots),
        "--bp-iters", str(bp_iters),
        "--damp", str(damp),
        "--osd-order", str(osd_order),
        "--osd-w", str(osd_w),
        "--out-pred", str(pp),
        "--json",
    ]
    if erasures is not None:
        cmd.extend(["--erasures", str(ep)])
    if threads is not None:
        cmd.extend(["--threads", str(threads)])

    raw = subprocess.check_output(cmd, text=True)
    res = json.loads(raw)

    # Independently verify observable mismatches in Python from predicted uint8 array.
    pred = np.fromfile(str(pp), dtype=np.uint8).reshape((shots, tdem.num_observables))
    mism = pred != obs
    py_any = int(np.sum(np.any(mism, axis=1)))
    py_obs = int(np.sum(mism))
    assert py_any == res["logical_errors_any"], f"Mismatch any: {py_any} vs {res['logical_errors_any']}"
    assert py_obs == res["logical_obs_mismatches"], f"Mismatch obs: {py_obs} vs {res['logical_obs_mismatches']}"
    assert res["syndrome_mismatches"] == 0, f"Non-zero syndrome mismatches: {res['syndrome_mismatches']}"
    return res


def sample_physical_erasure_symplectic(
    code,
    erasure_prob: float,
    residual_p: float,
    num_shots: int,
    seed: int,
) -> Tuple[qd.TernaryDEM, np.ndarray, np.ndarray, np.ndarray]:
    """Exact physical qutrit erasure + residual depolarizing model for Non-CSS codes.

    Each qudit j has 4 canonical Pauli fault lines (X, Z, XZ, XZ^2) in compile_symplectic_tdem.
    With probability `erasure_prob`, qudit j suffers a heralded erasure: a uniform Pauli
    (ex, ez) in F_3^2 (all 9 qutrit Paulis with prob 1/9 each) is injected via its X and Z
    lines, and BOTH X and Z lines are flagged erased (er=1) for the decoder.
    Non-erased qudits suffer independent residual depolarizing noise of total rate `residual_p`.
    """
    tdem = qd.circuits.compile_symplectic_tdem(code, residual_p)
    n = code.n
    M = tdem.num_detectors
    N = tdem.num_faults
    K = tdem.num_observables
    assert N == 4 * n

    rng = np.random.default_rng(seed)
    qudit_er = rng.random((num_shots, n)) < erasure_prob  # (shots, n)
    er_mask = np.zeros((num_shots, N), dtype=np.uint8)
    syn = np.zeros((num_shots, M), dtype=np.int32)
    obs = np.zeros((num_shots, K), dtype=np.int32)

    for j in range(n):
        em = qudit_er[:, j]
        n_er = int(np.sum(em))
        # X line (4*j) and Z line (4*j+1) receive uniform {0,1,2} when erased.
        er_mask[em, 4 * j] = 1
        er_mask[em, 4 * j + 1] = 1

        for off in range(4):
            fid = 4 * j + off
            p0, p1, p2, d_terms, o_terms = tdem.faults[fid]
            r = rng.random(num_shots)
            err = np.zeros(num_shots, dtype=np.int32)
            err[r >= p0] = 1
            err[r >= (p0 + p1)] = 2
            if n_er > 0:
                if off in (0, 1):
                    err[em] = rng.integers(0, 3, size=n_er, dtype=np.int32)
                else:
                    err[em] = 0
            nz = np.flatnonzero(err)
            if nz.size == 0:
                continue
            ev = err[nz]
            for d, c in d_terms:
                syn[nz, d] = (syn[nz, d] + c * ev) % 3
            for l, c in o_terms:
                obs[nz, l] = (obs[nz, l] + c * ev) % 3

    return tdem, (syn % 3).astype(np.uint8), (obs % 3).astype(np.uint8), er_mask


def main() -> None:
    t_start = time.time()
    assert EXE.exists(), f"Missing Rust binary: {EXE}"
    cat = qd.get_code_catalog()

    results: Dict = {
        "meta": {
            "package": "qutrit-depth5-qldpc",
            "version": qd.__version__,
            "decoder": "rust-exact-gf3-sum-product-serial-bp-osd-cs",
            "rounds_circuit": 4,
            "log2_3": LOG2_3,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "catalog_and_theorems": {},
        "benchmark1_circuit_depolarizing": {},
        "benchmark2_z_biased_x_memory": {},
        "benchmark2_z_biased_z_memory_check": {},
        "benchmark2_noncss_depolarizing": {},
        "benchmark2_noncss_erasure": {},
        "benchmark3_decoder_scaling": [],
        "benchmark3_ablation_osd": [],
    }

    # ------------------------------------------------------------------
    # 0. Catalog & Theorem Verification
    # ------------------------------------------------------------------
    unitary_ok = qd.verify_unitary_symplectic_rules()
    if isinstance(unitary_ok, dict):
        unitary_summary = unitary_ok
    else:
        unitary_summary = {"all_passed": bool(unitary_ok)}

    catalog_entries = []
    for key, code in cat.items():
        entry: Dict = {
            "key": key,
            "name": code.name,
            "family": code.family,
            "n": int(code.n),
            "k": int(code.k),
            "k_eq_qubits": float(code.k * LOG2_3),
            "d_verified": int(code.d_verified) if code.d_verified is not None else None,
            "d_label": f"={code.d_verified}" if code.d_verified is not None else str(code.meta.get("d_lower_bound", ">=11")),
            "encoding_quality": float(code.encoding_quality) if code.encoding_quality is not None else None,
            "rate": float(code.k / code.n),
        }
        if code.family.startswith("negative_twist"):
            sched = qd.verify_depth5_lp_schedule(code)
            bip = qd.verify_biplanarity(code)
            cliff = qd.verify_fold_transversal_cliffords(code)
            entry["shifts"] = list(code.meta.get("shifts", [])) if hasattr(code, "meta") else []
            entry["c"] = code.meta.get("c")
            entry["schedule"] = {
                "depth": int(sched.depth),
                "collision_free": bool(sched.collision_free),
                "zero_idle_data": bool(sched.zero_idle_data),
                "zero_idle_ancilla": bool(sched.zero_idle_ancilla),
                "num_idle_slots": int(sched.num_idle_slots),
                "commutation_preserved": bool(sched.commutation_preserved),
                "exact_stabilizers": bool(sched.exact_stabilizers),
                "max_hook_weight_raw": int(sched.max_hook_weight_raw),
                "max_hook_weight_mod_stab": int(sched.max_hook_weight_mod_stab),
            }
            entry["thickness"] = int(bip.get("thickness", 2)) if isinstance(bip, dict) else int(bip)
            if isinstance(cliff, dict):
                entry["clifford_subgroup_order"] = int(cliff.get("logical_sp_subgroup_order", 0))
                entry["clifford_generators"] = list(cliff.get("verified_ops", {}).keys())
                entry["clifford_order_exact"] = bool(cliff.get("order_exact", False))
            else:
                entry["clifford_subgroup_order"] = 0
                entry["clifford_generators"] = []
                entry["clifford_order_exact"] = False
        elif code.family == "qutrit_bb":
            sched = qd.verify_depth7_bb_schedule(code)
            entry["schedule"] = {
                "depth": int(sched.depth),
                "collision_free": bool(sched.collision_free),
                "zero_idle_data": bool(sched.zero_idle_data),
                "zero_idle_ancilla": bool(sched.zero_idle_ancilla),
                "num_idle_slots": int(sched.num_idle_slots),
                "commutation_preserved": bool(sched.commutation_preserved),
                "exact_stabilizers": bool(sched.exact_stabilizers),
                "max_hook_weight_raw": int(sched.max_hook_weight_raw),
                "max_hook_weight_mod_stab": int(sched.max_hook_weight_mod_stab),
            }
        elif code.family == "qutrit_surface":
            sched = qd.verify_depth4_surface_schedule(code)
            entry["schedule"] = {
                "depth": int(sched.depth),
                "collision_free": bool(sched.collision_free),
                "zero_idle_data": bool(sched.zero_idle_data),
                "zero_idle_ancilla": bool(sched.zero_idle_ancilla),
                "num_idle_slots": int(sched.num_idle_slots),
                "commutation_preserved": bool(sched.commutation_preserved),
                "exact_stabilizers": bool(sched.exact_stabilizers),
                "max_hook_weight_raw": int(sched.max_hook_weight_raw),
                "max_hook_weight_mod_stab": int(sched.max_hook_weight_mod_stab),
            }
        catalog_entries.append(entry)

    results["catalog_and_theorems"] = {
        "unitary_symplectic_check": unitary_summary,
        "codes": catalog_entries,
    }
    print(f"[0] Verified catalog ({len(catalog_entries)} codes) & theorems.")

    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)

        # ------------------------------------------------------------------
        # Benchmark 1: Multi-Round Circuit-Level Depolarizing Noise (Z-mem)
        # ------------------------------------------------------------------
        print("[1] Benchmark 1: 4-round circuit-level depolarizing noise...")
        b1_codes = [
            ("lp_c2_48_4_6", qd.verify_depth5_lp_schedule),
            ("lp_c2_64_4_8", qd.verify_depth5_lp_schedule),
            ("lp_c2_96_4_10", qd.verify_depth5_lp_schedule),
            ("lp_c4_96_8_6", qd.verify_depth5_lp_schedule),
            ("lp_c4_128_8_8", qd.verify_depth5_lp_schedule),
            ("bb_72_8_6", qd.verify_depth7_bb_schedule),
            ("bb_108_8_10", qd.verify_depth7_bb_schedule),
            ("surface_d5", qd.verify_depth4_surface_schedule),
            ("surface_d7", qd.verify_depth4_surface_schedule),
        ]
        p_grid_b1 = [0.002, 0.003, 0.004, 0.005, 0.007, 0.010]
        rounds = 4

        for ci, (key, sfn) in enumerate(b1_codes):
            code = cat[key]
            sched = sfn(code)
            sim = qd.QutritCircuitSimulator(code, sched, rounds=rounds, basis="Z")
            pts = []
            for pi, p in enumerate(p_grid_b1):
                shots = 6000 if (key.startswith("surface") or p <= 0.003) else 4000
                # Cap largest d=10/n=128 codes at 3000 for high-p points if needed; keep fast & clean!
                if key in ("lp_c4_128_8_8", "bb_108_8_10") and p >= 0.007:
                    shots = 3000
                tdem = sim.compile_tdem(p, noise_model="depolarizing")
                syn, obs, _ = tdem.sample_shots(shots, seed=1000 + 37 * ci + pi)
                r = run_rust_decoder(tdem, syn, obs, td, bp_iters=50, damp=0.85, osd_order=2, osd_w=20)
                ler_qr = per_round_rate(r["ler_per_obs"], rounds)
                ler_eq = per_eq_qubit_rate(ler_qr)
                lo, hi = wilson_ci_95(r["logical_obs_mismatches"], shots * code.k)
                pt = {
                    "p": p,
                    "shots": shots,
                    "num_detectors": r["num_detectors"],
                    "num_faults": r["num_faults"],
                    "num_observables": r["num_observables"],
                    "logical_errors_any": r["logical_errors_any"],
                    "ler_any": r["ler_any"],
                    "logical_obs_mismatches": r["logical_obs_mismatches"],
                    "ler_per_obs": r["ler_per_obs"],
                    "ler_per_qutrit_per_round": ler_qr,
                    "ler_per_eq_qubit_per_round": ler_eq,
                    "ler_obs_ci95_lo": lo,
                    "ler_obs_ci95_hi": hi,
                    "convergence_rate": r["convergence_rate"],
                    "osd_invoked": r["osd_invoked"],
                    "avg_bp_iters": r["avg_bp_iters"],
                    "us_per_shot": r["us_per_shot"],
                    "syndrome_mismatches": r["syndrome_mismatches"],
                }
                pts.append(pt)
                print(
                    f"  {key:14s} p={p:.3f} shots={shots} | ler_q/r={ler_qr:.5f} ler_eq={ler_eq:.5f} "
                    f"conv={r['convergence_rate']*100:5.1f}% {r['us_per_shot']:6.1f} us"
                )
            slope = fit_power_law_slope(pts, y_key="ler_per_qutrit_per_round", min_err=5)
            results["benchmark1_circuit_depolarizing"][key] = {
                "name": code.name,
                "family": code.family,
                "n": int(code.n),
                "k": int(code.k),
                "d": int(code.d_verified) if code.d_verified is not None else None,
                "depth": int(sched.depth),
                "idle_slots_per_round": int(sched.num_idle_slots),
                "max_hook_weight_mod_stab": int(sched.max_hook_weight_mod_stab),
                "power_law_slope": slope,
                "points": pts,
            }

        # ------------------------------------------------------------------
        # Benchmark 2a: Z-Dephasing Biased Noise (eta=100, X-memory)
        # ------------------------------------------------------------------
        print("[2a] Benchmark 2a: Z-biased eta=100 (4-round X-memory)...")
        b2_codes = [
            ("lp_c2_64_4_8", qd.verify_depth5_lp_schedule),
            ("lp_c4_96_8_6", qd.verify_depth5_lp_schedule),
            ("lp_c4_128_8_8", qd.verify_depth5_lp_schedule),
            ("bb_72_8_6", qd.verify_depth7_bb_schedule),
            ("bb_108_8_10", qd.verify_depth7_bb_schedule),
        ]
        p_grid_bias = [0.003, 0.005, 0.008, 0.012, 0.018]
        for ci, (key, sfn) in enumerate(b2_codes):
            code = cat[key]
            sched = sfn(code)
            sim = qd.QutritCircuitSimulator(code, sched, rounds=rounds, basis="X")
            pts = []
            for pi, p in enumerate(p_grid_bias):
                shots = 4000
                tdem = sim.compile_tdem(p, noise_model="z_biased", eta=100.0)
                syn, obs, _ = tdem.sample_shots(shots, seed=2000 + 37 * ci + pi)
                r = run_rust_decoder(tdem, syn, obs, td, bp_iters=50, damp=0.85, osd_order=2, osd_w=20)
                ler_qr = per_round_rate(r["ler_per_obs"], rounds)
                pts.append({
                    "p": p,
                    "eta": 100.0,
                    "shots": shots,
                    "logical_errors_any": r["logical_errors_any"],
                    "ler_any": r["ler_any"],
                    "logical_obs_mismatches": r["logical_obs_mismatches"],
                    "ler_per_obs": r["ler_per_obs"],
                    "ler_per_qutrit_per_round": ler_qr,
                    "convergence_rate": r["convergence_rate"],
                    "osd_invoked": r["osd_invoked"],
                    "us_per_shot": r["us_per_shot"],
                    "syndrome_mismatches": r["syndrome_mismatches"],
                })
                print(
                    f"  {key:14s} p={p:.3f} (X-mem) | ler_q/r={ler_qr:.5f} "
                    f"conv={r['convergence_rate']*100:5.1f}% {r['us_per_shot']:6.1f} us"
                )
            results["benchmark2_z_biased_x_memory"][key] = {
                "name": code.name,
                "family": code.family,
                "depth": int(sched.depth),
                "idle_slots_per_round": int(sched.num_idle_slots),
                "max_hook_weight_mod_stab": int(sched.max_hook_weight_mod_stab),
                "power_law_slope": fit_power_law_slope(pts, y_key="ler_per_qutrit_per_round", min_err=5),
                "points": pts,
            }

            # Z-memory sanity check at p=0.01 (eta=100)
            sim_z = qd.QutritCircuitSimulator(code, sched, rounds=rounds, basis="Z")
            tdem_z = sim_z.compile_tdem(0.01, noise_model="z_biased", eta=100.0)
            sz, oz, _ = tdem_z.sample_shots(4000, seed=2500 + ci)
            rz = run_rust_decoder(tdem_z, sz, oz, td, bp_iters=50, damp=0.85, osd_order=2, osd_w=20)
            results["benchmark2_z_biased_z_memory_check"][key] = {
                "p": 0.01,
                "eta": 100.0,
                "shots": 4000,
                "ler_per_obs": rz["ler_per_obs"],
                "ler_per_qutrit_per_round": per_round_rate(rz["ler_per_obs"], rounds),
                "logical_obs_mismatches": rz["logical_obs_mismatches"],
                "convergence_rate": rz["convergence_rate"],
            }

        # ------------------------------------------------------------------
        # Benchmark 2b: Antisymmetric Non-CSS Qutrit Codes (Depol + Erasure)
        # ------------------------------------------------------------------
        print("[2b] Benchmark 2b: Antisymmetric Non-CSS codes (depolarizing & erasure)...")
        noncss_keys = [
            "noncss_w4_48_4_4",
            "noncss_w4_60_4_5",
            "noncss_w4_72_4_6",
            "noncss_w6_36_8_3",
            "noncss_w6_54_2_8",
        ]
        p_grid_nc = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]
        for ci, key in enumerate(noncss_keys):
            code = cat[key]
            pts_dep = []
            for pi, p in enumerate(p_grid_nc):
                shots = 5000
                tdem = qd.circuits.compile_symplectic_tdem(code, p)
                syn, obs, _ = tdem.sample_shots(shots, seed=3000 + 37 * ci + pi)
                r = run_rust_decoder(tdem, syn, obs, td, bp_iters=50, damp=0.85, osd_order=2, osd_w=20)
                pts_dep.append({
                    "p": p,
                    "shots": shots,
                    "logical_errors_any": r["logical_errors_any"],
                    "ler_any": r["ler_any"],
                    "logical_obs_mismatches": r["logical_obs_mismatches"],
                    "ler_per_obs": r["ler_per_obs"],
                    "convergence_rate": r["convergence_rate"],
                    "osd_invoked": r["osd_invoked"],
                    "us_per_shot": r["us_per_shot"],
                })
                print(
                    f"  {key:18s} depol p={p:.2f} | ler_any={r['ler_any']:.4f} ler_obs={r['ler_per_obs']:.4f} "
                    f"conv={r['convergence_rate']*100:5.1f}%"
                )
            results["benchmark2_noncss_depolarizing"][key] = {
                "name": code.name,
                "n": int(code.n),
                "k": int(code.k),
                "d": int(code.d_verified),
                "weight": int(code.meta.get("weight", 4)),
                "points": pts_dep,
            }

            # Heralded erasure channel (physical qudit erasure + 0.002 residual depolarizing)
            e_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
            pts_er = []
            for ei, ep in enumerate(e_grid):
                shots = 5000
                tdem, syn, obs, er_mask = sample_physical_erasure_symplectic(
                    code, erasure_prob=ep, residual_p=0.002, num_shots=shots, seed=4000 + 37 * ci + ei
                )
                r = run_rust_decoder(
                    tdem, syn, obs, td, erasures=er_mask, bp_iters=50, damp=0.85, osd_order=2, osd_w=20
                )
                pts_er.append({
                    "erasure_prob": ep,
                    "residual_p": 0.002,
                    "shots": shots,
                    "logical_errors_any": r["logical_errors_any"],
                    "ler_any": r["ler_any"],
                    "logical_obs_mismatches": r["logical_obs_mismatches"],
                    "ler_per_obs": r["ler_per_obs"],
                    "convergence_rate": r["convergence_rate"],
                    "osd_invoked": r["osd_invoked"],
                    "us_per_shot": r["us_per_shot"],
                })
                print(
                    f"  {key:18s} eras  e={ep:.2f} | ler_any={r['ler_any']:.4f} ler_obs={r['ler_per_obs']:.4f} "
                    f"conv={r['convergence_rate']*100:5.1f}%"
                )
            results["benchmark2_noncss_erasure"][key] = {
                "name": code.name,
                "n": int(code.n),
                "k": int(code.k),
                "d": int(code.d_verified),
                "weight": int(code.meta.get("weight", 4)),
                "points": pts_er,
            }

        # ------------------------------------------------------------------
        # Benchmark 3: Rust Decoder Scaling & OSD-CS Ablation
        # ------------------------------------------------------------------
        print("[3] Benchmark 3: Rust GF(3) BP+OSD-CS scaling & ablation...")
        scale_specs = [
            ("surface_d5", qd.verify_depth4_surface_schedule),
            ("surface_d7", qd.verify_depth4_surface_schedule),
            ("lp_c2_48_4_6", qd.verify_depth5_lp_schedule),
            ("lp_c2_64_4_8", qd.verify_depth5_lp_schedule),
            ("bb_72_8_6", qd.verify_depth7_bb_schedule),
            ("lp_c2_96_4_10", qd.verify_depth5_lp_schedule),
            ("lp_c4_96_8_6", qd.verify_depth5_lp_schedule),
            ("bb_108_8_10", qd.verify_depth7_bb_schedule),
            ("lp_c4_128_8_8", qd.verify_depth5_lp_schedule),
            ("lp_c4_160_8_9", qd.verify_depth5_lp_schedule),
        ]
        for si, (key, sfn) in enumerate(scale_specs):
            code = cat[key]
            sched = sfn(code)
            sim = qd.QutritCircuitSimulator(code, sched, rounds=4, basis="Z")
            for p in [0.003, 0.005]:
                shots = 3000
                tdem = sim.compile_tdem(p, noise_model="depolarizing")
                syn, obs, _ = tdem.sample_shots(shots, seed=5000 + 19 * si + int(p * 1000))
                r = run_rust_decoder(tdem, syn, obs, td, bp_iters=50, damp=0.85, osd_order=2, osd_w=20)
                results["benchmark3_decoder_scaling"].append({
                    "key": key,
                    "name": code.name,
                    "family": code.family,
                    "n": int(code.n),
                    "k": int(code.k),
                    "p": p,
                    "shots": shots,
                    "threads": r["threads"],
                    "num_detectors": r["num_detectors"],
                    "num_faults": r["num_faults"],
                    "convergence_rate": r["convergence_rate"],
                    "osd_invoked": r["osd_invoked"],
                    "avg_bp_iters": r["avg_bp_iters"],
                    "us_per_shot": r["us_per_shot"],
                    "ler_per_obs": r["ler_per_obs"],
                    "syndrome_mismatches": r["syndrome_mismatches"],
                })
                print(
                    f"  scale {key:14s} p={p:.3f} M={r['num_detectors']:3d} N={r['num_faults']:4d} | "
                    f"conv={r['convergence_rate']*100:5.1f}% iters={r['avg_bp_iters']:4.1f} {r['us_per_shot']:6.1f} us"
                )

        # OSD ablation on lp_c4_96_8_6 at p=0.005 (4000 shots)
        abl_code = cat["lp_c4_96_8_6"]
        abl_sched = qd.verify_depth5_lp_schedule(abl_code)
        abl_sim = qd.QutritCircuitSimulator(abl_code, abl_sched, rounds=4, basis="Z")
        abl_tdem = abl_sim.compile_tdem(0.005, noise_model="depolarizing")
        abl_syn, abl_obs, _ = abl_tdem.sample_shots(4000, seed=6001)
        for label, order, w in [
            ("OSD-0", 0, 0),
            ("OSD-CS1 (w=12)", 1, 12),
            ("OSD-CS2 (w=20)", 2, 20),
        ]:
            r = run_rust_decoder(abl_tdem, abl_syn, abl_obs, td, bp_iters=50, damp=0.85, osd_order=order, osd_w=w)
            results["benchmark3_ablation_osd"].append({
                "label": label,
                "osd_order": order,
                "osd_w": w,
                "code": abl_code.name,
                "p": 0.005,
                "shots": 4000,
                "convergence_rate": r["convergence_rate"],
                "osd_invoked": r["osd_invoked"],
                "logical_errors_any": r["logical_errors_any"],
                "ler_any": r["ler_any"],
                "logical_obs_mismatches": r["logical_obs_mismatches"],
                "ler_per_obs": r["ler_per_obs"],
                "ler_per_qutrit_per_round": per_round_rate(r["ler_per_obs"], 4),
                "us_per_shot": r["us_per_shot"],
                "syndrome_mismatches": r["syndrome_mismatches"],
            })
            print(
                f"  ablation {label:16s} | ler_q/r={per_round_rate(r['ler_per_obs'],4):.5f} "
                f"ler_any={r['ler_any']:.4f} {r['us_per_shot']:6.1f} us"
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved verified results to {OUT_JSON} in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
