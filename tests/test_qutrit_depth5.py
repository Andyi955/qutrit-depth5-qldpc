"""Comprehensive machine-verified test suite for qutrit_depth5."""

from __future__ import annotations

import numpy as np
import pytest

from qutrit_depth5 import (
    gf3_mod,
    gf3_neg,
    gf3_inv,
    gf3_rref,
    gf3_rank,
    gf3_nullspace,
    gf3_rowspace_contains,
    symplectic_form,
    symplectic_commutes_css,
    symplectic_commutes,
    logical_basis_css,
    logical_basis_symplectic,
    exact_distance_css_sat,
    exact_distance_symplectic_sat,
    check_css_distance_gt_sat,
    check_symplectic_distance_gt_sat,
    build_negative_twist_lp,
    build_antisymmetric_noncss,
    build_qutrit_bb,
    build_qutrit_rotated_surface,
    get_code_catalog,
    verify_unitary_symplectic_rules,
    verify_depth5_lp_schedule,
    verify_depth7_bb_schedule,
    verify_depth4_surface_schedule,
    verify_fold_transversal_cliffords,
    verify_biplanarity,
    QutritCircuitSimulator,
    compile_css_tdem,
    write_tdem,
    read_tdem,
    write_shots,
    read_shots,
)
from qutrit_depth5.circuits import compile_symplectic_tdem


# ---------------------------------------------------------------------------
# 1. GF(3) Linear Algebra
# ---------------------------------------------------------------------------

def test_gf3_basic_ops():
    arr = np.array([-3, -2, -1, 0, 1, 2, 3])
    assert np.array_equal(gf3_mod(arr), np.array([0, 1, 2, 0, 1, 2, 0], dtype=np.uint8))
    assert np.array_equal(gf3_neg([0, 1, 2]), np.array([0, 2, 1], dtype=np.uint8))
    assert gf3_inv(1) == 1
    assert gf3_inv(2) == 2
    with pytest.raises(ZeroDivisionError):
        gf3_inv(0)


def test_gf3_rref_rank_nullspace():
    rng = np.random.default_rng(7)
    A = rng.integers(0, 3, size=(8, 12), dtype=np.uint8)
    rref, pivots, rank = gf3_rref(A)
    assert rank == len(pivots)
    assert rank == gf3_rank(A)
    N = gf3_nullspace(A)
    assert N.shape == (12 - rank, 12)
    assert np.all((A.astype(np.int32) @ N.astype(np.int32).T) % 3 == 0)
    assert gf3_rank(N) == 12 - rank
    # Rowspace containment
    basis = rref[:rank]
    combo = (2 * A[0] + A[3]) % 3
    assert gf3_rowspace_contains(basis, combo)


# ---------------------------------------------------------------------------
# 2. Explicit 3x3 & 9x9 Unitary Matrix Verification (Theorem 2 prerequisites)
# ---------------------------------------------------------------------------

def test_unitary_symplectic_rules():
    checks = verify_unitary_symplectic_rules()
    assert len(checks) >= 20
    failed = [k for k, v in checks.items() if not v]
    assert not failed, f"Failed unitary checks: {failed}"


# ---------------------------------------------------------------------------
# 3. Code Catalog Commutation, Parameters, and Exact SAT Distance Certification
# ---------------------------------------------------------------------------

def test_catalog_commutation_and_parameters():
    cat = get_code_catalog()
    assert len(cat) >= 20
    for key, code in cat.items():
        if hasattr(code, "hx"):
            assert symplectic_commutes_css(code.hx, code.hz), f"{key} failed CSS commutation"
            assert code.n - gf3_rank(code.hx) - gf3_rank(code.hz) == code.k
            lx, lz = logical_basis_css(code.hx, code.hz)
            assert lx.shape == (code.k, code.n)
            assert lz.shape == (code.k, code.n)
            assert np.all((lx.astype(np.int32) @ lz.astype(np.int32).T) % 3 == np.eye(code.k, dtype=np.int32))
        else:
            assert symplectic_commutes(code.h), f"{key} failed symplectic commutation"
            assert code.n - gf3_rank(code.h) == code.k
            lx, lz = logical_basis_symplectic(code.h)
            assert lx.shape == (code.k, 2 * code.n)
            assert np.all(symplectic_form(lx, lz) == np.eye(code.k, dtype=np.uint8))


@pytest.mark.parametrize(
    "key,expected_n,expected_k,expected_d,expected_w",
    [
        ("lp_c2_48_4_6", 48, 4, 6, 5),
        ("lp_c2_64_4_8", 64, 4, 8, 5),
        ("lp_c4_96_8_6", 96, 8, 6, 5),
        ("lp_c4_128_8_8", 128, 8, 8, 5),
        ("lp_phi5_80_8_4", 80, 8, 4, 5),
        ("lp_phi5_100_8_5", 100, 8, 5, 5),
        ("lp_phi5_120_8_6", 120, 8, 6, 5),
        ("lp_phi5_140_8_7", 140, 8, 7, 5),
        ("bb_72_8_6", 72, 8, 6, 6),
        ("bb_72_6_8", 72, 6, 8, 6),
    ],
)
def test_exact_css_distances_sat(key, expected_n, expected_k, expected_d, expected_w):
    code = get_code_catalog()[key]
    assert (code.n, code.k, code.weight_x, code.weight_z) == (expected_n, expected_k, expected_w, expected_w)
    res = exact_distance_css_sat(code.hx, code.hz, side="both", max_w=expected_d + 1, orbit_reps=code.orbit_reps)
    assert res["certified"] is True
    assert res["d"] == expected_d
    assert res["dX"] == expected_d
    assert res["dZ"] == expected_d


@pytest.mark.parametrize(
    "key,expected_n,expected_k,expected_d,expected_w",
    [
        ("noncss_w4_36_4_3", 36, 4, 3, 4),
        ("noncss_w4_48_4_4", 48, 4, 4, 4),
        ("noncss_w4_54_6_3", 54, 6, 3, 4),
        ("noncss_w4_60_4_5", 60, 4, 5, 4),
        ("noncss_w4_72_4_6", 72, 4, 6, 4),
        ("noncss_w6_36_8_3", 36, 8, 3, 6),
        ("noncss_w6_48_4_4", 48, 4, 4, 6),
        ("noncss_w6_54_2_8", 54, 2, 8, 6),
    ],
)
def test_exact_antisymmetric_noncss_distances_sat(key, expected_n, expected_k, expected_d, expected_w):
    code = get_code_catalog()[key]
    assert (code.n, code.k, code.weight) == (expected_n, expected_k, expected_w)
    # Verify exact antisymmetry A^T = -A, B^T = -B mod 3
    A = code.h[:, :code.n].astype(np.int32)
    B = code.h[:, code.n:].astype(np.int32)
    assert np.all((A + A.T) % 3 == 0)
    assert np.all((B + B.T) % 3 == 0)
    res = exact_distance_symplectic_sat(code.h, max_w=expected_d + 1, orbit_reps=code.orbit_reps)
    assert res["certified"] is True
    assert res["d"] == expected_d


def test_surface_code_distances_sat():
    for d in (3, 5):
        code = build_qutrit_rotated_surface(d)
        assert (code.n, code.k) == (d * d, 1)
        res = exact_distance_css_sat(code.hx, code.hz, side="both", max_w=d + 1)
        assert res["certified"] is True
        assert res["d"] == d


def test_symmetry_breaking_matches_unbroken_on_small_codes():
    # Confirm exact orbit-representative symmetry breaking gives identical result to full SAT
    lp = get_code_catalog()["lp_c2_48_4_6"]
    ok_sym, _ = check_css_distance_gt_sat(lp.hx, lp.hz, 5, side="X", orbit_reps=lp.orbit_reps)
    ok_full, _ = check_css_distance_gt_sat(lp.hx, lp.hz, 5, side="X", orbit_reps=None)
    assert ok_sym is True and ok_full is True

    nc = get_code_catalog()["noncss_w4_36_4_3"]
    ok_sym2, _ = check_symplectic_distance_gt_sat(nc.h, 2, orbit_reps=nc.orbit_reps)
    ok_full2, _ = check_symplectic_distance_gt_sat(nc.h, 2, orbit_reps=None)
    assert ok_sym2 is True and ok_full2 is True


# ---------------------------------------------------------------------------
# 4. Schedules (Theorem 2): Depth-5 LP, Depth-7 BB, Depth-4 Surface
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "key",
    ["lp_c2_48_4_6", "lp_c2_64_4_8", "lp_c4_96_8_6", "lp_c4_128_8_8", "lp_phi5_80_8_4"],
)
def test_depth5_zero_idle_lp_schedules(key):
    code = get_code_catalog()[key]
    sched = verify_depth5_lp_schedule(code)
    assert sched.depth == 5
    assert sched.collision_free is True
    assert sched.zero_idle_data is True
    assert sched.zero_idle_ancilla is True
    assert sched.num_idle_slots == 0
    assert sched.commutation_preserved is True
    assert sched.exact_stabilizers is True
    assert sched.max_hook_weight_mod_stab <= 2


def test_depth7_bb_and_depth4_surface_schedules():
    cat = get_code_catalog()
    for key in ("bb_72_8_6", "bb_72_6_8", "bb_108_8_10"):
        sched = verify_depth7_bb_schedule(cat[key])
        assert sched.depth == 7
        assert sched.collision_free is True
        assert sched.commutation_preserved is True
        assert sched.exact_stabilizers is True
        assert sched.num_idle_slots > 0  # BB depth-7 has idle slots

    for key in ("surface_d3", "surface_d5", "surface_d7"):
        sched = verify_depth4_surface_schedule(cat[key])
        assert sched.depth == 4
        assert sched.collision_free is True
        assert sched.commutation_preserved is True
        assert sched.exact_stabilizers is True


# ---------------------------------------------------------------------------
# 5. Fold-Transversal Symplectic Cliffords & Biplanarity (Theorem 3)
# ---------------------------------------------------------------------------

def test_fold_transversal_cliffords_and_biplanarity():
    cat = get_code_catalog()
    for key in ("lp_c2_48_4_6", "lp_c2_64_4_8", "lp_c4_96_8_6"):
        code = cat[key]
        res = verify_fold_transversal_cliffords(code)
        ops = res["verified_ops"]
        assert "cyclic_shift" in ops
        assert "charge_conjugation_C" in ops
        assert ops["charge_conjugation_C"]["is_identity_logical"] is False
        assert res["logical_sp_subgroup_order"] >= 2

        bp = verify_biplanarity(code)
        assert bp["layer1_edges"] + bp["layer2_edges"] == bp["n_edges"]
        assert bp["layer1_planar"] is True
        assert bp["layer2_planar"] is True
        assert bp["layer2_prism_verified"] is True
        assert bp["is_biplanar"] is True
        assert bp["thickness_exact"] == 2


# ---------------------------------------------------------------------------
# 6. Multi-Round Circuit-Level TDEM Compiler & Shot Sampler
# ---------------------------------------------------------------------------

def test_tdem_compile_roundtrip_and_sampling(tmp_path):
    code = get_code_catalog()["lp_c2_48_4_6"]
    sched = verify_depth5_lp_schedule(code)
    sim = QutritCircuitSimulator(code, sched, rounds=4, basis="Z")

    # Depolarizing TDEM
    tdem = sim.compile_tdem(p=0.005, noise_model="depolarizing")
    assert tdem.num_detectors == 5 * code.hz.shape[0]
    assert tdem.num_observables == code.k
    assert tdem.num_faults > 0
    for p0, p1, p2, d_terms, o_terms in tdem.faults:
        assert abs((p0 + p1 + p2) - 1.0) < 1e-9
        assert p0 > 0.0 and p1 >= 0.0 and p2 >= 0.0
        for d, c in d_terms:
            assert 0 <= d < tdem.num_detectors and c in (1, 2)
        for l, c in o_terms:
            assert 0 <= l < tdem.num_observables and c in (1, 2)

    # Roundtrip file I/O
    tdem_path = tmp_path / "lp48.tdem"
    syn_path = tmp_path / "lp48.syn"
    obs_path = tmp_path / "lp48.obs"
    write_tdem(tdem, tdem_path)
    parsed = read_tdem(tdem_path)
    assert parsed.num_detectors == tdem.num_detectors
    assert parsed.num_faults == tdem.num_faults
    assert parsed.num_observables == tdem.num_observables

    syn, obs, er = tdem.sample_shots(num_shots=128, seed=42)
    assert syn.shape == (128, tdem.num_detectors) and syn.dtype == np.uint8
    assert obs.shape == (128, tdem.num_observables) and obs.dtype == np.uint8
    assert er is None
    assert np.all(syn <= 2) and np.all(obs <= 2)
    write_shots(syn, obs, syn_path, obs_path)
    syn2, obs2 = read_shots(syn_path, obs_path, tdem.num_detectors, tdem.num_observables)
    assert np.array_equal(syn, syn2) and np.array_equal(obs, obs2)

    # Z-biased noise TDEM (X-memory stresses Z errors!)
    sim_x = QutritCircuitSimulator(code, sched, rounds=4, basis="X")
    tdem_b = sim_x.compile_tdem(p=0.005, noise_model="z_biased", eta=100.0)
    assert tdem_b.num_faults > 0
    assert tdem_b.metadata["eta"] == 100.0

    # Symplectic Non-CSS code-capacity TDEM + erasure
    nc = get_code_catalog()["noncss_w4_60_4_5"]
    tdem_nc = compile_symplectic_tdem(nc, p=0.02, erasure_prob=0.1)
    assert tdem_nc.num_detectors == nc.h.shape[0]
    assert tdem_nc.num_observables == 2 * nc.k
    assert tdem_nc.num_faults == 4 * nc.n
    syn_nc, obs_nc, er_nc = tdem_nc.sample_shots(64, seed=7, erasure_prob=0.1)
    assert er_nc is not None and er_nc.shape == (64, tdem_nc.num_faults)
    assert np.all(er_nc <= 1)

    # CSS code-capacity TDEM
    tdem_cc = compile_css_tdem(code, p=0.03, side="Z")
    assert tdem_cc.num_faults == code.n
    assert tdem_cc.num_observables == code.k
