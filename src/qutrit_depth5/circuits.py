"""Exact multi-round circuit-level GF(3) noise simulator and Ternary DEM (TDEM v1) compiler.

Implements:
- Exact GF(3) symplectic fault propagation for multi-round syndrome extraction
  circuits (Depth-5 Qutrit LP-2x2, Depth-7 Weight-6 Qutrit BB, Depth-4 Qutrit
  Rotated Surface Code).
- Two physically faithful qutrit noise models:
  1. 'depolarizing': exact isotropic qutrit depolarizing noise — all 8 non-identity
     1-qutrit Paulis (prob p/8 each), all 80 non-identity 2-qutrit Paulis on every
     CSUM gate (prob p/80 each), idle errors on every idle qudit slot (prob p/8),
     reset errors (prob p), and readout errors (prob p).
  2. 'z_biased': Z-dephasing biased qutrit noise with bias eta = p_Z / (p_X + p_Y),
     where p_Z = p * eta / (eta + 1). For 1-qutrit gates, the 2 pure-Z Paulis share
     p_Z and the 6 X/mixed Paulis share p - p_Z; for 2-qutrit gates, the 8 pure-Z
     Paulis share p_Z and the 72 other non-identity Paulis share p - p_Z.
- Exact TDEM v1 compiler merging equivalent fault signatures (up to GF(3) scalar
  multiplication by 2, swapping p1 <-> p2) via exact 3-point cyclic convolution.
- Fast vectorized ternary shot sampler emitting contiguous uint8 arrays in {0, 1, 2}.
- Code-capacity TDEM & shot generator for general (including Non-CSS symplectic!)
  qutrit stabilizer codes under depolarizing and heralded-erasure channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .gf3 import logical_basis_css, logical_basis_symplectic, symplectic_form
from .schedules import Depth5Schedule, GateOp


def _conv3(p: Tuple[float, float, float], q: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Exact 3-point cyclic convolution of two GF(3) probability distributions."""
    r0 = p[0] * q[0] + p[1] * q[2] + p[2] * q[1]
    r1 = p[0] * q[1] + p[1] * q[0] + p[2] * q[2]
    r2 = p[0] * q[2] + p[1] * q[1] + p[2] * q[0]
    s = r0 + r1 + r2
    if s > 0.0:
        return (r0 / s, r1 / s, r2 / s)
    return (1.0, 0.0, 0.0)


def _canonical_signature(
    det_dict: Dict[int, int],
    obs_dict: Dict[int, int],
) -> Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...], bool]:
    """Canonicalize a sparse GF(3) (D, L) signature up to multiplication by 2 mod 3.

    Returns (canon_dets, canon_obs, flipped) where flipped=True iff the signature
    was multiplied by 2 mod 3 (so p1 <-> p2 must be swapped).
    """
    d_items = sorted((int(k), int(v) % 3) for k, v in det_dict.items() if int(v) % 3 != 0)
    o_items = sorted((int(k), int(v) % 3) for k, v in obs_dict.items() if int(v) % 3 != 0)
    if not d_items and not o_items:
        return (), (), False
    first_val = d_items[0][1] if d_items else o_items[0][1]
    if first_val == 2:
        d_items = [(k, (2 * v) % 3) for k, v in d_items]
        o_items = [(k, (2 * v) % 3) for k, v in o_items]
        return tuple(d_items), tuple(o_items), True
    return tuple(d_items), tuple(o_items), False


@dataclass
class TernaryDEM:
    """Ternary Detector Error Model (TDEM v1) over GF(3)."""
    num_detectors: int
    num_observables: int
    # Each fault: (p0, p1, p2, det_terms, obs_terms)
    faults: List[Tuple[float, float, float, Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]]]
    metadata: Dict[str, object]

    @property
    def num_faults(self) -> int:
        return len(self.faults)

    def to_text(self) -> str:
        lines = [
            "TDEM 1",
            f"num_detectors {self.num_detectors}",
            f"num_faults {self.num_faults}",
            f"num_observables {self.num_observables}",
        ]
        for p0, p1, p2, d_terms, o_terms in self.faults:
            parts = [f"fault {p0:.12g} {p1:.12g} {p2:.12g}"]
            for d, c in d_terms:
                parts.append(f"D{d}:{c}")
            for l, c in o_terms:
                parts.append(f"L{l}:{c}")
            lines.append(" ".join(parts))
        return "\n".join(lines) + "\n"

    def sample_shots(
        self,
        num_shots: int,
        seed: int = 0,
        erasure_prob: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Sample independent ternary fault realizations directly from this DEM.

        Returns (syndromes, observables, erasures) with dtype uint8 in {0, 1, 2}.
        If erasure_prob > 0, erasures is uint8 (num_shots, num_faults) in {0, 1}
        where erased faults receive a uniform GF(3) error in {0, 1, 2}.
        """
        rng = np.random.default_rng(seed)
        M = self.num_detectors
        N = self.num_faults
        K = self.num_observables
        syn = np.zeros((num_shots, M), dtype=np.int32)
        obs = np.zeros((num_shots, K), dtype=np.int32)
        er_mask = None
        if erasure_prob > 0.0:
            er_mask = (rng.random((num_shots, N)) < erasure_prob).astype(np.uint8)
        for j, (p0, p1, p2, d_terms, o_terms) in enumerate(self.faults):
            if not d_terms and not o_terms:
                continue
            r = rng.random(num_shots)
            err = np.zeros(num_shots, dtype=np.int32)
            err[r >= p0] = 1
            err[r >= (p0 + p1)] = 2
            if er_mask is not None:
                em = er_mask[:, j] == 1
                if np.any(em):
                    err[em] = rng.integers(0, 3, size=int(np.sum(em)), dtype=np.int32)
            nz = np.flatnonzero(err)
            if nz.size == 0:
                continue
            ev = err[nz]
            for d, c in d_terms:
                syn[nz, d] = (syn[nz, d] + c * ev) % 3
            for l, c in o_terms:
                obs[nz, l] = (obs[nz, l] + c * ev) % 3
        return (syn % 3).astype(np.uint8), (obs % 3).astype(np.uint8), er_mask

    def verify_dense_mats(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return dense (H, L, probs) arrays for small-code inspection and testing."""
        M = self.num_detectors
        N = self.num_faults
        K = self.num_observables
        H = np.zeros((M, N), dtype=np.uint8)
        L = np.zeros((K, N), dtype=np.uint8)
        probs = np.zeros((N, 3), dtype=np.float64)
        for j, (p0, p1, p2, d_terms, o_terms) in enumerate(self.faults):
            probs[j] = (p0, p1, p2)
            for d, c in d_terms:
                H[d, j] = c
            for l, c in o_terms:
                L[l, j] = c
        return H, L, probs


def write_tdem(tdem: TernaryDEM, path: str | Path) -> None:
    """Write a TernaryDEM to a UTF-8 TDEM v1 text file."""
    Path(path).write_text(tdem.to_text(), encoding="utf-8")


def read_tdem(path: str | Path) -> TernaryDEM:
    """Parse a TDEM v1 text file back into a TernaryDEM."""
    text = Path(path).read_text(encoding="utf-8")
    M = N = K = None
    faults = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        toks = line.split()
        head = toks[0]
        if head == "TDEM":
            if toks[1] != "1":
                raise ValueError(f"Unsupported TDEM version: {toks[1]}")
        elif head == "num_detectors":
            M = int(toks[1])
        elif head == "num_faults":
            N = int(toks[1])
        elif head == "num_observables":
            K = int(toks[1])
        elif head == "fault":
            p0, p1, p2 = float(toks[1]), float(toks[2]), float(toks[3])
            d_terms = []
            o_terms = []
            for t in toks[4:]:
                if t.startswith("D"):
                    idx, c = t[1:].split(":")
                    d_terms.append((int(idx), int(c)))
                elif t.startswith("L"):
                    idx, c = t[1:].split(":")
                    o_terms.append((int(idx), int(c)))
                else:
                    raise ValueError(f"Unknown TDEM token: {t!r}")
            faults.append((p0, p1, p2, tuple(d_terms), tuple(o_terms)))
        else:
            raise ValueError(f"Unknown TDEM directive: {head!r}")
    assert M is not None and K is not None
    if N is not None and N != len(faults):
        raise ValueError(f"TDEM fault count mismatch: header {N} vs parsed {len(faults)}")
    return TernaryDEM(num_detectors=M, num_observables=K, faults=faults, metadata={})


def write_shots(
    syndromes: np.ndarray,
    observables: np.ndarray,
    syn_path: str | Path,
    obs_path: str | Path,
    erasures: Optional[np.ndarray] = None,
    erasure_path: Optional[str | Path] = None,
) -> None:
    """Write contiguous row-major uint8 shot files for qutrit-decode.exe."""
    syn = np.ascontiguousarray(syndromes, dtype=np.uint8)
    obs = np.ascontiguousarray(observables, dtype=np.uint8)
    assert np.all(syn <= 2) and np.all(obs <= 2)
    syn.tofile(str(syn_path))
    obs.tofile(str(obs_path))
    if erasures is not None and erasure_path is not None:
        er = np.ascontiguousarray(erasures, dtype=np.uint8)
        assert np.all(er <= 1)
        er.tofile(str(erasure_path))


def read_shots(
    syn_path: str | Path,
    obs_path: str | Path,
    num_detectors: int,
    num_observables: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read raw row-major uint8 syndrome and observable shot files."""
    syn = np.fromfile(str(syn_path), dtype=np.uint8).reshape((-1, num_detectors))
    obs = np.fromfile(str(obs_path), dtype=np.uint8).reshape((-1, num_observables))
    return syn, obs


# ---------------------------------------------------------------------------
# Single-round exact GF(3) fault propagation through a CSUM schedule
# ---------------------------------------------------------------------------

def _propagate_unit_pauli_through_schedule(
    sched: Depth5Schedule,
    start_layer: int,
    init_qtype: str,   # "D", "X", or "Z"
    init_idx: int,
    init_kind: str,    # "X" or "Z"
) -> Tuple[Dict[int, int], Dict[int, int], Dict[int, int], Dict[int, int]]:
    """Propagate a single unit X^1 or Z^1 Pauli injected immediately after start_layer.

    Returns (data_x, data_z, meas_x_flip, meas_z_flip) as sparse {idx: coeff in {1,2}} dicts.
    """
    dx: Dict[int, int] = {}
    dz: Dict[int, int] = {}
    xa_x: Dict[int, int] = {}
    xa_z: Dict[int, int] = {}
    za_x: Dict[int, int] = {}
    za_z: Dict[int, int] = {}

    if init_qtype == "D":
        (dx if init_kind == "X" else dz)[init_idx] = 1
    elif init_qtype == "X":
        (xa_x if init_kind == "X" else xa_z)[init_idx] = 1
    elif init_qtype == "Z":
        (za_x if init_kind == "X" else za_z)[init_idx] = 1
    else:
        raise ValueError(init_qtype)

    def _add(dct: Dict[int, int], k: int, v: int) -> None:
        nv = (dct.get(k, 0) + v) % 3
        if nv == 0:
            dct.pop(k, None)
        else:
            dct[k] = nv

    for ly in range(start_layer, sched.depth):
        for g in sched.layers[ly]:
            d = g.data_idx
            p = g.power % 3
            if g.check_type == "X":
                a = g.check_idx
                # CSUM^p(a_X -> d): X_a -> X_a X_d^p, Z_d -> Z_a^{-p} Z_d
                vx = xa_x.get(a, 0)
                if vx:
                    _add(dx, d, p * vx)
                vz = dz.get(d, 0)
                if vz:
                    _add(xa_z, a, -p * vz)
            else:
                a = g.check_idx
                # CSUM^p(d -> a_Z): X_d -> X_d X_a^p, Z_a -> Z_d^{-p} Z_a
                vx = dx.get(d, 0)
                if vx:
                    _add(za_x, a, p * vx)
                vz = za_z.get(a, 0)
                if vz:
                    _add(dz, d, -p * vz)

    # X-ancilla measured in X-basis: Z^e flips outcome by (-e) mod 3 (consistent sign convention)
    meas_x = {k: (3 - v) % 3 for k, v in xa_z.items() if v % 3 != 0}
    # Z-ancilla measured in Z-basis: X^e flips outcome by (+e) mod 3
    meas_z = {k: v % 3 for k, v in za_x.items() if v % 3 != 0}
    return dx, dz, meas_x, meas_z


def _pauli_probs_1q(p: float, noise_model: str, eta: float) -> Dict[Tuple[int, int], float]:
    """Return prob map over the 8 non-identity 1-qutrit Paulis (x, z) in F_3^2 \\ {0}."""
    probs: Dict[Tuple[int, int], float] = {}
    if p <= 0.0:
        return probs
    if noise_model == "depolarizing":
        q = p / 8.0
        for x in (0, 1, 2):
            for z in (0, 1, 2):
                if x == 0 and z == 0:
                    continue
                probs[(x, z)] = q
    elif noise_model == "z_biased":
        pz = p * (eta / (eta + 1.0))
        po = p - pz
        for x in (0, 1, 2):
            for z in (0, 1, 2):
                if x == 0 and z == 0:
                    continue
                probs[(x, z)] = (pz / 2.0) if x == 0 else (po / 6.0)
    else:
        raise ValueError(f"Unknown noise_model: {noise_model!r}")
    return probs


def _pauli_probs_2q(p: float, noise_model: str, eta: float) -> Dict[Tuple[int, int, int, int], float]:
    """Return prob map over the 80 non-identity 2-qutrit Paulis (x1, z1, x2, z2) in F_3^4 \\ {0}."""
    probs: Dict[Tuple[int, int, int, int], float] = {}
    if p <= 0.0:
        return probs
    if noise_model == "depolarizing":
        q = p / 80.0
        for x1 in (0, 1, 2):
            for z1 in (0, 1, 2):
                for x2 in (0, 1, 2):
                    for z2 in (0, 1, 2):
                        if (x1 | z1 | x2 | z2) == 0:
                            continue
                        probs[(x1, z1, x2, z2)] = q
    elif noise_model == "z_biased":
        pz = p * (eta / (eta + 1.0))
        po = p - pz
        for x1 in (0, 1, 2):
            for z1 in (0, 1, 2):
                for x2 in (0, 1, 2):
                    for z2 in (0, 1, 2):
                        if (x1 | z1 | x2 | z2) == 0:
                            continue
                        is_pure_z = (x1 == 0 and x2 == 0)
                        probs[(x1, z1, x2, z2)] = (pz / 8.0) if is_pure_z else (po / 72.0)
    else:
        raise ValueError(f"Unknown noise_model: {noise_model!r}")
    return probs


def _canonical_axes_1q(probs: Dict[Tuple[int, int], float]) -> List[Tuple[Tuple[int, int], float]]:
    """Group opposite pairs {e, 2e} into 4 canonical 1-qutrit Pauli axes."""
    seen = set()
    axes = []
    for e, pe in probs.items():
        if e in seen or pe <= 0.0:
            continue
        e2 = ((2 * e[0]) % 3, (2 * e[1]) % 3)
        seen.add(e)
        seen.add(e2)
        # Note: e and e2 always have identical prob in both models
        axes.append((e, pe))
    return axes


def _canonical_axes_2q(probs: Dict[Tuple[int, int, int, int], float]) -> List[Tuple[Tuple[int, int, int, int], float]]:
    """Group opposite pairs {e, 2e} into 40 canonical 2-qutrit Pauli axes."""
    seen = set()
    axes = []
    for e, pe in probs.items():
        if e in seen or pe <= 0.0:
            continue
        e2 = ((2 * e[0]) % 3, (2 * e[1]) % 3, (2 * e[2]) % 3, (2 * e[3]) % 3)
        seen.add(e)
        seen.add(e2)
        axes.append((e, pe))
    return axes


def _combine_unit_effects(
    coeffs: Sequence[Tuple[int, Tuple[Dict[int, int], Dict[int, int], Dict[int, int], Dict[int, int]]]],
) -> Tuple[Dict[int, int], Dict[int, int], Dict[int, int], Dict[int, int]]:
    dx: Dict[int, int] = {}
    dz: Dict[int, int] = {}
    mx: Dict[int, int] = {}
    mz: Dict[int, int] = {}
    for c, (ux, uz, umx, umz) in coeffs:
        cc = c % 3
        if cc == 0:
            continue
        for src, dst in ((ux, dx), (uz, dz), (umx, mx), (umz, mz)):
            for k, v in src.items():
                nv = (dst.get(k, 0) + cc * v) % 3
                if nv == 0:
                    dst.pop(k, None)
                else:
                    dst[k] = nv
    return dx, dz, mx, mz


class QutritCircuitSimulator:
    """Exact multi-round circuit-level GF(3) noise simulator and TDEM compiler."""

    def __init__(
        self,
        code,
        schedule: Depth5Schedule,
        rounds: int = 4,
        basis: str = "Z",
    ) -> None:
        self.code = code
        self.schedule = schedule
        self.rounds = int(rounds)
        self.basis = basis.upper()
        if self.basis not in ("X", "Z"):
            raise ValueError(f"basis must be 'X' or 'Z', got {basis!r}")
        self.lx, self.lz = logical_basis_css(code.hx, code.hz)
        self.hx = np.asarray(code.hx, dtype=np.int32) % 3
        self.hz = np.asarray(code.hz, dtype=np.int32) % 3
        self.k = self.lx.shape[0]
        self.n_data = code.n
        self.n_x = self.hx.shape[0]
        self.n_z = self.hz.shape[0]
        self.n_checks = self.n_z if self.basis == "Z" else self.n_x
        self.num_detectors = (self.rounds + 1) * self.n_checks
        self.num_observables = self.k

        # Sparse check columns for fast syndrome evaluation
        H_check = self.hz if self.basis == "Z" else self.hx
        L_obs = self.lz if self.basis == "Z" else self.lx
        self._H_cols: List[List[Tuple[int, int]]] = [
            [(int(i), int(H_check[i, j])) for i in np.flatnonzero(H_check[:, j])]
            for j in range(self.n_data)
        ]
        self._L_cols: List[List[Tuple[int, int]]] = [
            [(int(i), int(L_obs[i, j])) for i in np.flatnonzero(L_obs[:, j])]
            for j in range(self.n_data)
        ]

        # Precompute single-round unit Pauli propagations for every fault site!
        self._unit_cache: Dict[
            Tuple[int, str, int, str],
            Tuple[Dict[int, int], Dict[int, int], Dict[int, int], Dict[int, int]],
        ] = {}
        self._idle_sites: List[Tuple[int, str, int]] = []
        self._gate_sites: List[Tuple[int, GateOp]] = []

        for ly in range(schedule.depth):
            active_d = set()
            active_x = set()
            active_z = set()
            for g in schedule.layers[ly]:
                self._gate_sites.append((ly, g))
                active_d.add(g.data_idx)
                if g.check_type == "X":
                    active_x.add(g.check_idx)
                else:
                    active_z.add(g.check_idx)
            # Idle sites during layer ly
            for d in range(self.n_data):
                if d not in active_d:
                    self._idle_sites.append((ly, "D", d))
            for a in range(self.n_x):
                if a not in active_x:
                    self._idle_sites.append((ly, "X", a))
            for a in range(self.n_z):
                if a not in active_z:
                    self._idle_sites.append((ly, "Z", a))

    def _get_unit(self, start_layer: int, qtype: str, idx: int, kind: str):
        key = (start_layer, qtype, idx, kind)
        res = self._unit_cache.get(key)
        if res is None:
            res = _propagate_unit_pauli_through_schedule(self.schedule, start_layer, qtype, idx, kind)
            self._unit_cache[key] = res
        return res

    def _effect_to_det_obs(
        self,
        r: int,
        dx: Dict[int, int],
        dz: Dict[int, int],
        mx: Dict[int, int],
        mz: Dict[int, int],
    ) -> Tuple[Dict[int, int], Dict[int, int]]:
        """Map a single-round fault effect in round r to difference detectors + logical obs."""
        det: Dict[int, int] = {}
        obs: Dict[int, int] = {}
        data_err = dx if self.basis == "Z" else dz
        meas_err = mz if self.basis == "Z" else mx

        # Syndrome induced on all subsequent rounds by surviving data error
        syn_data: Dict[int, int] = {}
        for d_idx, val in data_err.items():
            for ci, hc in self._H_cols[d_idx]:
                nv = (syn_data.get(ci, 0) + hc * val) % 3
                if nv == 0:
                    syn_data.pop(ci, None)
                else:
                    syn_data[ci] = nv
            for li, lc in self._L_cols[d_idx]:
                nv = (obs.get(li, 0) + lc * val) % 3
                if nv == 0:
                    obs.pop(li, None)
                else:
                    obs[li] = nv

        # Difference detector in round r: meas_err
        base_r = r * self.n_checks
        for ci, val in meas_err.items():
            if val % 3 != 0:
                det[base_r + ci] = val % 3

        # Difference detector in round r + 1: syn_data - meas_err (mod 3)
        base_r1 = (r + 1) * self.n_checks
        keys_next = set(syn_data.keys()) | set(meas_err.keys())
        for ci in keys_next:
            val = (syn_data.get(ci, 0) - meas_err.get(ci, 0)) % 3
            if val != 0:
                det[base_r1 + ci] = val
        return det, obs

    def _build_single_round_fault_table(
        self,
        p: float,
        noise_model: str = "depolarizing",
        eta: float = 100.0,
    ) -> List[Tuple[float, Tuple[Dict[int, int], Dict[int, int], Dict[int, int], Dict[int, int]]]]:
        """Build list of (axis_prob_per_nonzero_value, (dx, dz, mx, mz)) for one round."""
        axes_1q = _canonical_axes_1q(_pauli_probs_1q(p, noise_model, eta))
        axes_2q = _canonical_axes_2q(_pauli_probs_2q(p, noise_model, eta))
        table: List[Tuple[float, Tuple[Dict[int, int], Dict[int, int], Dict[int, int], Dict[int, int]]]] = []

        # 1. Reset noise (before layer 0):
        #    X-ancilla reset to |+> -> Z flips it (1/3 prob for each of 1, 2? Match p: p/2 each!)
        #    Z-ancilla reset to |0> -> X flips it (p/2 each)
        #    Plus 1-qutrit reset noise on X/Z ancillas:
        p_reset_axis = p / 2.0
        if p_reset_axis > 0.0:
            for a in range(self.n_x):
                u = self._get_unit(0, "X", a, "Z")
                table.append((p_reset_axis, u))
            for a in range(self.n_z):
                u = self._get_unit(0, "Z", a, "X")
                table.append((p_reset_axis, u))

        # 2. Active two-qutrit CSUM gate noise (after each gate in layer ly)
        for ly, g in self._gate_sites:
            next_ly = ly + 1
            if g.check_type == "X":
                q1_t, q1_i = "X", g.check_idx
                q2_t, q2_i = "D", g.data_idx
            else:
                q1_t, q1_i = "D", g.data_idx
                q2_t, q2_i = "Z", g.check_idx
            u1x = self._get_unit(next_ly, q1_t, q1_i, "X")
            u1z = self._get_unit(next_ly, q1_t, q1_i, "Z")
            u2x = self._get_unit(next_ly, q2_t, q2_i, "X")
            u2z = self._get_unit(next_ly, q2_t, q2_i, "Z")
            for (x1, z1, x2, z2), prob in axes_2q:
                eff = _combine_unit_effects([(x1, u1x), (z1, u1z), (x2, u2x), (z2, u2z)])
                table.append((prob, eff))

        # 3. Idle one-qutrit noise during every idle slot in layer ly
        for ly, qt, qi in self._idle_sites:
            next_ly = ly + 1
            ux = self._get_unit(next_ly, qt, qi, "X")
            uz = self._get_unit(next_ly, qt, qi, "Z")
            for (x, z), prob in axes_1q:
                eff = _combine_unit_effects([(x, ux), (z, uz)])
                table.append((prob, eff))

        # 4. Measurement readout flip noise (p/2 for +1, p/2 for +2)
        p_meas_axis = p / 2.0
        if p_meas_axis > 0.0:
            for a in range(self.n_x):
                table.append((p_meas_axis, ({}, {}, {a: 1}, {})))
            for a in range(self.n_z):
                table.append((p_meas_axis, ({}, {}, {}, {a: 1})))

        return table

    def compile_tdem(
        self,
        p: float,
        noise_model: str = "depolarizing",
        eta: float = 100.0,
    ) -> TernaryDEM:
        """Compile the exact multi-round circuit-level Ternary DEM (TDEM v1)."""
        merged: Dict[
            Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]],
            Tuple[float, float, float],
        ] = {}

        def _add_fault(det: Dict[int, int], obs: Dict[int, int], q_axis: float) -> None:
            if q_axis <= 0.0:
                return
            d_can, o_can, _ = _canonical_signature(det, obs)
            if not d_can and not o_can:
                return
            # Symmetric qutrit axis: (1 - 2q, q, q)
            dist = (max(0.0, 1.0 - 2.0 * q_axis), q_axis, q_axis)
            key = (d_can, o_can)
            prev = merged.get(key)
            merged[key] = dist if prev is None else _conv3(prev, dist)

        # Single-round faults replicated across rounds 0 .. R-1
        round_table = self._build_single_round_fault_table(p, noise_model=noise_model, eta=eta)
        for r in range(self.rounds):
            for q_axis, (dx, dz, mx, mz) in round_table:
                det, obs = self._effect_to_det_obs(r, dx, dz, mx, mz)
                _add_fault(det, obs, q_axis)

        # Final transversal data readout noise on round R
        p_ro = p / 2.0
        if p_ro > 0.0:
            base_last = self.rounds * self.n_checks
            for d in range(self.n_data):
                det = {base_last + ci: hc for ci, hc in self._H_cols[d]}
                obs = {li: lc for li, lc in self._L_cols[d]}
                _add_fault(det, obs, p_ro)

        faults = [
            (p0, p1, p2, d_can, o_can)
            for (d_can, o_can), (p0, p1, p2) in merged.items()
        ]
        return TernaryDEM(
            num_detectors=self.num_detectors,
            num_observables=self.num_observables,
            faults=faults,
            metadata={
                "code": getattr(self.code, "name", "qutrit_css"),
                "depth": self.schedule.depth,
                "rounds": self.rounds,
                "basis": self.basis,
                "p": p,
                "noise_model": noise_model,
                "eta": eta,
                "num_idle_slots_per_round": self.schedule.num_idle_slots,
            },
        )


def compile_css_tdem(
    code,
    p: float,
    side: str = "Z",
    erasure_prob: float = 0.0,
) -> TernaryDEM:
    """Compile a code-capacity TDEM v1 for a CSS qutrit code (Z errors vs H_X, or X errors vs H_Z)."""
    lx, lz = logical_basis_css(code.hx, code.hz)
    if side.upper() == "Z":
        H = np.asarray(code.hx, dtype=np.int32) % 3
        L = np.asarray(lx, dtype=np.int32) % 3
    elif side.upper() == "X":
        H = np.asarray(code.hz, dtype=np.int32) % 3
        L = np.asarray(lz, dtype=np.int32) % 3
    else:
        raise ValueError(side)
    m, n = H.shape
    k = L.shape[0]
    p_each = p / 2.0
    p0 = max(0.0, 1.0 - p)
    faults = []
    for j in range(n):
        d_terms = tuple((int(i), int(H[i, j])) for i in np.flatnonzero(H[:, j]))
        o_terms = tuple((int(i), int(L[i, j])) for i in np.flatnonzero(L[:, j]))
        faults.append((p0, p_each, p_each, d_terms, o_terms))
    return TernaryDEM(
        num_detectors=m,
        num_observables=k,
        faults=faults,
        metadata={"code": getattr(code, "name", "css"), "mode": "code_capacity", "side": side, "p": p, "erasure_prob": erasure_prob},
    )


def compile_symplectic_tdem(
    code,
    p: float,
    erasure_prob: float = 0.0,
) -> TernaryDEM:
    """Compile a code-capacity TDEM v1 for a general (Non-CSS!) symplectic qutrit code.

    Under depolarizing noise with error rate p, each qudit experiences one of the 8
    non-identity Paulis (x, z) in F_3^2 \\ {0} with probability p/8 each, decomposed
    into 4 canonical ternary fault channels (1 - p/4, p/8, p/8).
    """
    H = np.asarray(code.h, dtype=np.int32) % 3
    m, two_n = H.shape
    n = two_n // 2
    lx, lz = logical_basis_symplectic(H)
    log_all = np.vstack([lx, lz]).astype(np.int32)
    k2 = log_all.shape[0]
    axes = [(1, 0), (0, 1), (1, 1), (1, 2)]
    q = p / 8.0
    p0 = max(0.0, 1.0 - 2.0 * q)
    faults = []
    for j in range(n):
        for ex, ez in axes:
            vec = np.zeros(two_n, dtype=np.uint8)
            vec[j] = ex
            vec[n + j] = ez
            syn = symplectic_form(H, vec)[:, 0]
            obs = symplectic_form(log_all, vec)[:, 0]
            d_terms = tuple((int(i), int(syn[i])) for i in np.flatnonzero(syn))
            o_terms = tuple((int(i), int(obs[i])) for i in np.flatnonzero(obs))
            faults.append((p0, q, q, d_terms, o_terms))
    return TernaryDEM(
        num_detectors=m,
        num_observables=k2,
        faults=faults,
        metadata={
            "code": getattr(code, "name", "symplectic"),
            "mode": "code_capacity_symplectic",
            "p": p,
            "erasure_prob": erasure_prob,
            "num_qudits": n,
        },
    )
