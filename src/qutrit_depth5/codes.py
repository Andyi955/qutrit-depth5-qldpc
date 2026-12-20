"""Verified catalog and builders for Negative-Twist Qutrit LP-2x2, Antisymmetric Non-CSS,
Weight-6 Qutrit Bivariate Bicycle, and Qutrit Rotated Surface codes over GF(3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .gf3 import (
    gf3_rank,
    symplectic_commutes_css,
    symplectic_commutes,
    exact_distance_css_sat,
    exact_distance_symplectic_sat,
)


@dataclass
class QutritCSSCode:
    """CSS qutrit (F_3) stabilizer code defined by H_X H_Z^T == 0 (mod 3)."""
    name: str
    family: str
    hx: np.ndarray
    hz: np.ndarray
    n: int
    k: int
    d_verified: Optional[int] = None
    weight_x: int = 0
    weight_z: int = 0
    orbit_reps: Optional[List[int]] = None
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def rate(self) -> float:
        return self.k / self.n

    @property
    def encoding_quality(self) -> Optional[float]:
        """Q = k d^2 / n."""
        if self.d_verified is None:
            return None
        return self.k * (self.d_verified ** 2) / self.n

    def verify_distance(self, max_w: Optional[int] = None) -> Dict[str, object]:
        return exact_distance_css_sat(
            self.hx, self.hz, side="both", max_w=max_w, orbit_reps=self.orbit_reps
        )


@dataclass
class QutritSymplecticCode:
    """General (possibly Non-CSS) symplectic qutrit (F_3) stabilizer code."""
    name: str
    family: str
    h: np.ndarray  # shape (m, 2n) = [H_X | H_Z]
    n: int
    k: int
    d_verified: Optional[int] = None
    weight: int = 0
    orbit_reps: Optional[List[int]] = None
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def rate(self) -> float:
        return self.k / self.n

    @property
    def encoding_quality(self) -> Optional[float]:
        if self.d_verified is None:
            return None
        return self.k * (self.d_verified ** 2) / self.n

    def verify_distance(self, max_w: Optional[int] = None) -> Dict[str, object]:
        return exact_distance_symplectic_sat(
            self.h, max_w=max_w, orbit_reps=self.orbit_reps
        )


def circulant_gf3(m: int, terms: Sequence[Tuple[int, int]]) -> np.ndarray:
    """Build m x m circulant matrix over GF(3) for polynomial sum_i coeff_i * x^{shift_i}."""
    M = np.zeros((m, m), dtype=np.int32)
    for coeff, s in terms:
        for i in range(m):
            M[i, (i + s) % m] = (M[i, (i + s) % m] + int(coeff)) % 3
    return (M % 3).astype(np.uint8)


def bivariate_circulant_gf3(
    ell: int, mm: int, terms: Sequence[Tuple[int, Tuple[int, int]]]
) -> np.ndarray:
    """Build (ell*mm) x (ell*mm) bivariate circulant over F_3[x,y]/(x^ell-1, y^mm-1)."""
    n = ell * mm
    M = np.zeros((n, n), dtype=np.int32)
    for coeff, (a, b) in terms:
        for i in range(ell):
            for j in range(mm):
                r = i * mm + j
                c = ((i + a) % ell) * mm + ((j + b) % mm)
                M[r, c] = (M[r, c] + int(coeff)) % 3
    return (M % 3).astype(np.uint8)


def build_negative_twist_lp(
    m: int,
    c: int,
    shifts: Tuple[int, int, int, int],
    b_coeff: int = 1,
    off_coeff: Tuple[int, int] = (1, 1),
    diag_coeff: Tuple[int, int] = (1, 1),
    name: Optional[str] = None,
    d_verified: Optional[int] = None,
    family: str = "negative_twist_lp",
) -> QutritCSSCode:
    """Build a weight-5 Negative-Twist Cyclotomic Qutrit LP-2x2 code over F_3[x]/(x^m - 1).

    H_X = [A | B I_2],  H_Z = [B^T I_2 | -A^T]
    where:
      B = 1 + b_coeff * x^c   (default 1 + x^c, twist x^c = -1, impossible over F_2 for c=2^r!)
      A = [[1 + d0*x^a, o0*x^b], [o1*x^c_s, 1 + d1*x^d]]
    with shifts = (a, b, c_s, d).
    """
    a, b, c_s, d = shifts
    b_terms = [(1, 0), (b_coeff % 3, c % m)]
    A_terms = [
        [[(1, 0), (diag_coeff[0] % 3, a % m)], [(off_coeff[0] % 3, b % m)]],
        [[(off_coeff[1] % 3, c_s % m)], [(1, 0), (diag_coeff[1] % 3, d % m)]],
    ]
    B = circulant_gf3(m, b_terms).astype(np.int32)
    A = np.block([
        [circulant_gf3(m, A_terms[0][0]).astype(np.int32), circulant_gf3(m, A_terms[0][1]).astype(np.int32)],
        [circulant_gf3(m, A_terms[1][0]).astype(np.int32), circulant_gf3(m, A_terms[1][1]).astype(np.int32)],
    ])
    Z = np.zeros((m, m), dtype=np.int32)
    BI = np.block([[B, Z], [Z, B]])
    hx = (np.hstack([A, BI]) % 3).astype(np.uint8)
    hz = (np.hstack([BI.T, (2 * A.T) % 3]) % 3).astype(np.uint8)
    assert symplectic_commutes_css(hx, hz), "LP-2x2 checks failed GF(3) commutation!"
    n = 4 * m
    k = n - gf3_rank(hx) - gf3_rank(hz)
    wx = int(np.max(np.sum(hx != 0, axis=1)))
    wz = int(np.max(np.sum(hz != 0, axis=1)))
    label = name or f"LP_c{c}_m{m}_[[{n},{k},{d_verified or '?'}]]_3"
    return QutritCSSCode(
        name=label,
        family=family,
        hx=hx,
        hz=hz,
        n=n,
        k=k,
        d_verified=d_verified,
        weight_x=wx,
        weight_z=wz,
        orbit_reps=[0, m, 2 * m, 3 * m],
        meta={
            "m": m,
            "c": c,
            "shifts": shifts,
            "b_terms": b_terms,
            "A_terms": A_terms,
            "b_coeff": b_coeff % 3,
            "off_coeff": off_coeff,
            "diag_coeff": diag_coeff,
        },
    )


def build_antisymmetric_noncss(
    ell: int,
    mm: int,
    a_shifts: Sequence[Tuple[int, int]],
    b_shifts: Sequence[Tuple[int, int]],
    name: Optional[str] = None,
    d_verified: Optional[int] = None,
) -> QutritSymplecticCode:
    """Build an Antisymmetric Non-CSS Qutrit Symplectic code H = [A | B] over GF(3).

    For any commuting matrices A, B over F_3[Z_ell x Z_mm] with A^T = -A and B^T = -B:
      A B^T - B A^T = -A B + B A = 0 (mod 3)
    unconditionally (mathematically impossible as a non-trivial antisymmetric family over F_2!).
    Each shift (dx, dy) contributes x^{dx} y^{dy} - x^{-dx} y^{-dy} (weight 2, antisymmetric).
    """
    a_terms = []
    for dx, dy in a_shifts:
        a_terms.append((1, (dx, dy)))
        a_terms.append((2, (-dx, -dy)))
    b_terms = []
    for dx, dy in b_shifts:
        b_terms.append((1, (dx, dy)))
        b_terms.append((2, (-dx, -dy)))
    A = bivariate_circulant_gf3(ell, mm, a_terms).astype(np.int32)
    B = bivariate_circulant_gf3(ell, mm, b_terms).astype(np.int32)
    assert np.all((A + A.T) % 3 == 0), "A is not antisymmetric mod 3!"
    assert np.all((B + B.T) % 3 == 0), "B is not antisymmetric mod 3!"
    h = (np.hstack([A, B]) % 3).astype(np.uint8)
    assert symplectic_commutes(h), "Non-CSS checks failed symplectic commutation!"
    n = ell * mm
    k = n - gf3_rank(h)
    w = int(np.max(np.sum((h[:, :n] != 0) | (h[:, n:] != 0), axis=1)))
    label = name or f"AntisymNonCSS_w{w}_{ell}x{mm}_[[{n},{k},{d_verified or '?'}]]_3"
    return QutritSymplecticCode(
        name=label,
        family="antisymmetric_noncss",
        h=h,
        n=n,
        k=k,
        d_verified=d_verified,
        weight=w,
        orbit_reps=[0],
        meta={
            "ell": ell,
            "mm": mm,
            "a_shifts": list(a_shifts),
            "b_shifts": list(b_shifts),
        },
    )


def build_qutrit_bb(
    ell: int,
    mm: int,
    A_terms: Sequence[Tuple[int, Tuple[int, int]]],
    B_terms: Sequence[Tuple[int, Tuple[int, int]]],
    name: Optional[str] = None,
    d_verified: Optional[int] = None,
) -> QutritCSSCode:
    """Build a weight-6 Qutrit Bivariate Bicycle (Haug-Khu-Bharti 2026 style) CSS code.

    H_X = [A | B],  H_Z = [B^T | -A^T] over F_3[x, y] / (x^ell - 1, y^mm - 1).
    """
    m = ell * mm
    A = bivariate_circulant_gf3(ell, mm, A_terms).astype(np.int32)
    B = bivariate_circulant_gf3(ell, mm, B_terms).astype(np.int32)
    hx = (np.hstack([A, B]) % 3).astype(np.uint8)
    hz = (np.hstack([B.T, (2 * A.T) % 3]) % 3).astype(np.uint8)
    assert symplectic_commutes_css(hx, hz), "Qutrit BB checks failed commutation!"
    n = 2 * m
    k = n - gf3_rank(hx) - gf3_rank(hz)
    wx = int(np.max(np.sum(hx != 0, axis=1)))
    wz = int(np.max(np.sum(hz != 0, axis=1)))
    label = name or f"QutritBB_{ell}x{mm}_[[{n},{k},{d_verified or '?'}]]_3"
    return QutritCSSCode(
        name=label,
        family="qutrit_bb",
        hx=hx,
        hz=hz,
        n=n,
        k=k,
        d_verified=d_verified,
        weight_x=wx,
        weight_z=wz,
        orbit_reps=[0, m],
        meta={
            "ell": ell,
            "mm": mm,
            "A_terms": list(A_terms),
            "B_terms": list(B_terms),
        },
    )


def build_qutrit_rotated_surface(d: int) -> QutritCSSCode:
    """Build a [[d^2, 1, d]]_3 Qutrit Rotated Surface Code for odd d >= 3.

    Uses alternating signs (+1, -1, -1, +1) on X-plaquettes and (+1, +1, +1, +1)
    on Z-plaquettes so H_X H_Z^T == 0 (mod 3) everywhere, paired with an exact
    collision-free commuting depth-4 CSUM schedule.
    """
    if d < 3 or d % 2 == 0:
        raise ValueError(f"Rotated surface code requires odd d >= 3, got {d}")
    n = d * d

    def qidx(r: int, c: int) -> int:
        return r * d + c

    x_rows: List[np.ndarray] = []
    z_rows: List[np.ndarray] = []
    x_sched: List[Tuple[int, int, int, int]] = []  # (layer, check_idx, data_idx, power)
    z_sched: List[Tuple[int, int, int, int]] = []

    # Layer convention for corner (TL, BL, TR, BR):
    #   X: TL->0, BL->1, TR->2, BR->3   with signs (TL:+1, TR:-1, BL:-1, BR:+1)
    #   Z: TL->0, TR->1, BL->2, BR->3   with signs (+1, +1, +1, +1)
    x_corners = [("TL", 0, 1), ("BL", 1, 2), ("TR", 2, 2), ("BR", 3, 1)]
    z_corners = [("TL", 0, 1), ("TR", 1, 1), ("BL", 2, 1), ("BR", 3, 1)]

    def corner_coord(r: int, c: int, tag: str) -> Tuple[int, int]:
        if tag == "TL":
            return r, c
        if tag == "TR":
            return r, c + 1
        if tag == "BL":
            return r + 1, c
        return r + 1, c + 1

    # Enumerate all interior and boundary plaquettes on r in -1..d-1, c in -1..d-1
    for r in range(-1, d):
        for c in range(-1, d):
            is_interior = (0 <= r < d - 1) and (0 <= c < d - 1)
            is_top_bot = (r == -1 or r == d - 1) and (0 <= c < d - 1)
            is_left_right = (c == -1 or c == d - 1) and (0 <= r < d - 1)
            is_x = ((r + c) % 2 == 0)
            if is_interior:
                if is_x:
                    ci = len(x_rows)
                    row = np.zeros(n, dtype=np.uint8)
                    for tag, ly, pwr in x_corners:
                        rr, cc = corner_coord(r, c, tag)
                        row[qidx(rr, cc)] = pwr
                        x_sched.append((ly, ci, qidx(rr, cc), pwr))
                    x_rows.append(row)
                else:
                    ci = len(z_rows)
                    row = np.zeros(n, dtype=np.uint8)
                    for tag, ly, pwr in z_corners:
                        rr, cc = corner_coord(r, c, tag)
                        row[qidx(rr, cc)] = pwr
                        z_sched.append((ly, ci, qidx(rr, cc), pwr))
                    z_rows.append(row)
            elif is_top_bot and not is_x:
                ci = len(z_rows)
                row = np.zeros(n, dtype=np.uint8)
                for tag, ly, pwr in z_corners:
                    rr, cc = corner_coord(r, c, tag)
                    if 0 <= rr < d and 0 <= cc < d:
                        row[qidx(rr, cc)] = pwr
                        z_sched.append((ly, ci, qidx(rr, cc), pwr))
                z_rows.append(row)
            elif is_left_right and is_x:
                ci = len(x_rows)
                row = np.zeros(n, dtype=np.uint8)
                for tag, ly, pwr in x_corners:
                    rr, cc = corner_coord(r, c, tag)
                    if 0 <= rr < d and 0 <= cc < d:
                        row[qidx(rr, cc)] = pwr
                        x_sched.append((ly, ci, qidx(rr, cc), pwr))
                x_rows.append(row)

    hx = np.vstack(x_rows)
    hz = np.vstack(z_rows)
    assert symplectic_commutes_css(hx, hz), f"Surface code d={d} failed GF(3) commutation!"
    k = n - gf3_rank(hx) - gf3_rank(hz)
    assert k == 1, f"Expected k=1 for rotated surface code d={d}, got k={k}"
    return QutritCSSCode(
        name=f"QutritSurface_d{d}_[[{n},1,{d}]]_3",
        family="qutrit_surface",
        hx=hx,
        hz=hz,
        n=n,
        k=k,
        d_verified=d,
        weight_x=int(np.max(np.sum(hx != 0, axis=1))),
        weight_z=int(np.max(np.sum(hz != 0, axis=1))),
        orbit_reps=None,
        meta={"d": d, "x_schedule": x_sched, "z_schedule": z_sched},
    )


def get_code_catalog() -> Dict[str, object]:
    """Return the complete catalog of machine-verified, SAT-certified qutrit qLDPC codes."""
    return {
        # Negative-Twist c=2 Weight-5 Qutrit LP-2x2: [[8L, 4, L]]_3
        "lp_c2_48_4_6": build_negative_twist_lp(
            m=12, c=2, shifts=(1, 1, 5, 3), name="LP_c2_[[48,4,6]]_3*", d_verified=6, family="negative_twist_c2"
        ),
        "lp_c2_64_4_8": build_negative_twist_lp(
            m=16, c=2, shifts=(1, 1, 5, 11), name="LP_c2_[[64,4,8]]_3*", d_verified=8, family="negative_twist_c2"
        ),
        "lp_c2_80_4_9": build_negative_twist_lp(
            m=20, c=2, shifts=(1, 2, 8, 15), name="LP_c2_[[80,4,9]]_3*", d_verified=9, family="negative_twist_c2"
        ),
        "lp_c2_96_4_10": build_negative_twist_lp(
            m=24, c=2, shifts=(1, 13, 17, 15), name="LP_c2_[[96,4,10]]_3*", d_verified=10, family="negative_twist_c2"
        ),
        # Negative-Twist c=4 Weight-5 Qutrit LP-2x2: [[16L, 8, L]]_3
        "lp_c4_96_8_6": build_negative_twist_lp(
            m=24, c=4, shifts=(2, 1, 11, 14), name="LP_c4_[[96,8,6]]_3*", d_verified=6, family="negative_twist_c4"
        ),
        "lp_c4_128_8_8": build_negative_twist_lp(
            m=32, c=4, shifts=(2, 9, 3, 22), name="LP_c4_[[128,8,8]]_3*", d_verified=8, family="negative_twist_c4"
        ),
        "lp_c4_160_8_9": build_negative_twist_lp(
            m=40, c=4, shifts=(34, 10, 2, 14), name="LP_c4_[[160,8,9]]_3*", d_verified=9, family="negative_twist_c4"
        ),
        "lp_c4_192_8_ge11": build_negative_twist_lp(
            m=48, c=4, shifts=(18, 26, 2, 30), name="LP_c4_[[192,8,>=11]]_3", d_verified=None, family="negative_twist_c4"
        ),
        # Negative-Twist c=5 Phi_5 Weight-5 Qutrit LP-2x2: [[20L, 8, L]]_3
        "lp_phi5_80_8_4": build_negative_twist_lp(
            m=20, c=5, shifts=(11, 4, 5, 2), b_coeff=2, off_coeff=(2, 1),
            name="LP_Phi5_[[80,8,4]]_3*", d_verified=4, family="negative_twist_phi5"
        ),
        "lp_phi5_100_8_5": build_negative_twist_lp(
            m=25, c=5, shifts=(21, 1, 3, 17), b_coeff=2, off_coeff=(2, 1),
            name="LP_Phi5_[[100,8,5]]_3*", d_verified=5, family="negative_twist_phi5"
        ),
        "lp_phi5_120_8_6": build_negative_twist_lp(
            m=30, c=5, shifts=(21, 27, 12, 2), b_coeff=2, off_coeff=(2, 1),
            name="LP_Phi5_[[120,8,6]]_3*", d_verified=6, family="negative_twist_phi5"
        ),
        "lp_phi5_140_8_7": build_negative_twist_lp(
            m=35, c=5, shifts=(21, 4, 25, 12), b_coeff=2, off_coeff=(2, 1),
            name="LP_Phi5_[[140,8,7]]_3*", d_verified=7, family="negative_twist_phi5"
        ),
        "lp_phi5_160_8_8": build_negative_twist_lp(
            m=40, c=5, shifts=(16, 3, 36, 22), b_coeff=2, off_coeff=(2, 1),
            name="LP_Phi5_[[160,8,8]]_3*", d_verified=8, family="negative_twist_phi5"
        ),
        # Antisymmetric Non-CSS Qutrit Symplectic Codes (impossible over F_2!)
        "noncss_w4_36_4_3": build_antisymmetric_noncss(
            6, 6, [(1, 0)], [(0, 1)], name="NonCSS_w4_[[36,4,3]]_3*", d_verified=3
        ),
        "noncss_w4_48_4_4": build_antisymmetric_noncss(
            8, 6, [(1, 2)], [(1, 1)], name="NonCSS_w4_[[48,4,4]]_3*", d_verified=4
        ),
        "noncss_w4_54_6_3": build_antisymmetric_noncss(
            9, 6, [(1, 2)], [(2, 1)], name="NonCSS_w4_[[54,6,3]]_3*", d_verified=3
        ),
        "noncss_w4_60_4_5": build_antisymmetric_noncss(
            10, 6, [(1, 2)], [(1, 1)], name="NonCSS_w4_[[60,4,5]]_3*", d_verified=5
        ),
        "noncss_w4_72_4_6": build_antisymmetric_noncss(
            12, 6, [(1, 2)], [(1, 1)], name="NonCSS_w4_[[72,4,6]]_3*", d_verified=6
        ),
        "noncss_w6_36_8_3": build_antisymmetric_noncss(
            6, 6, [(1, 0), (0, 1)], [(1, 1)], name="NonCSS_w6_[[36,8,3]]_3*", d_verified=3
        ),
        "noncss_w6_48_4_4": build_antisymmetric_noncss(
            8, 6, [(1, 0), (0, 1)], [(1, 1)], name="NonCSS_w6_[[48,4,4]]_3*", d_verified=4
        ),
        "noncss_w6_54_2_8": build_antisymmetric_noncss(
            9, 6, [(1, 1), (1, -1)], [(2, 1)], name="NonCSS_w6_[[54,2,8]]_3*", d_verified=8
        ),
        # Fair Baselines: Weight-6 Qutrit Bivariate Bicycle (Haug-Khu-Bharti 2026 style)
        "bb_72_8_6": build_qutrit_bb(
            6, 6,
            [(1, (3, 0)), (1, (0, 1)), (2, (0, 2))],
            [(1, (0, 3)), (1, (1, 0)), (2, (2, 0))],
            name="QutritBB_[[72,8,6]]_3*", d_verified=6,
        ),
        "bb_72_6_8": build_qutrit_bb(
            6, 6,
            [(1, (1, 0)), (1, (0, 1)), (1, (0, 2))],
            [(1, (0, 3)), (1, (1, 0)), (1, (2, 0))],
            name="QutritBB_[[72,6,8]]_3*", d_verified=8,
        ),
        "bb_108_8_10": build_qutrit_bb(
            9, 6,
            [(1, (3, 0)), (1, (0, 1)), (1, (0, 2))],
            [(1, (0, 3)), (1, (1, 0)), (1, (2, 0))],
            name="QutritBB_[[108,8,10]]_3*", d_verified=10,
        ),
        "bb_144_6_10": build_qutrit_bb(
            12, 6,
            [(1, (1, 0)), (1, (0, 1)), (1, (0, 2))],
            [(1, (0, 3)), (1, (1, 0)), (1, (2, 0))],
            name="QutritBB_[[144,6,10]]_3*", d_verified=10,
        ),
        # Fair Baselines: Qutrit Rotated Surface Code
        "surface_d3": build_qutrit_rotated_surface(3),
        "surface_d5": build_qutrit_rotated_surface(5),
        "surface_d7": build_qutrit_rotated_surface(7),
    }
