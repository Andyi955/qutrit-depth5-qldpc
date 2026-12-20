"""Fast GF(3) linear algebra and exact CaDiCaL195 SAT minimum-distance prover.

Supports both CSS and general Non-CSS symplectic qutrit (F_3) stabilizer codes.
All internal GF(3) arithmetic uses signed int32 to avoid unsigned underflow and
returns uint8 arrays with entries strictly in {0, 1, 2}.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from pysat.card import CardEnc, EncType
from pysat.solvers import Cadical195


def gf3_mod(a: np.ndarray | Sequence) -> np.ndarray:
    """Reduce array entries modulo 3 into uint8 in {0, 1, 2}."""
    return (np.asarray(a, dtype=np.int32) % 3).astype(np.uint8)


def gf3_neg(a: np.ndarray | Sequence) -> np.ndarray:
    """Negate array entries modulo 3 into uint8 in {0, 1, 2}."""
    return ((-np.asarray(a, dtype=np.int32)) % 3).astype(np.uint8)


def gf3_inv(x: int) -> int:
    """Multiplicative inverse of a nonzero scalar in GF(3)."""
    r = int(x) % 3
    if r == 0:
        raise ZeroDivisionError("0 has no inverse in GF(3)")
    return r  # 1^-1 = 1, 2^-1 = 2


def gf3_rref(mat: np.ndarray) -> Tuple[np.ndarray, List[int], int]:
    """Compute row-reduced echelon form over GF(3).

    Returns (rref_mat, pivot_cols, rank).
    """
    A = (np.asarray(mat, dtype=np.int32) % 3).copy()
    if A.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {A.shape}")
    m, n = A.shape
    pivots: List[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        col = A[r:, c]
        nz = np.flatnonzero(col)
        if nz.size == 0:
            continue
        piv = r + int(nz[0])
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        if A[r, c] == 2:
            A[r] = (A[r] * 2) % 3
        other_nz = np.flatnonzero(A[:, c])
        other_nz = other_nz[other_nz != r]
        if other_nz.size > 0:
            factors = A[other_nz, c][:, None]
            A[other_nz] = (A[other_nz] - factors * A[r][None, :]) % 3
        pivots.append(c)
        r += 1
    return A.astype(np.uint8), pivots, r


def gf3_rank(mat: np.ndarray) -> int:
    """Return the exact rank of a matrix over GF(3)."""
    _, _, r = gf3_rref(mat)
    return r


def gf3_nullspace(mat: np.ndarray) -> np.ndarray:
    """Return a basis matrix N (shape (n - rank, n)) with mat @ N.T == 0 mod 3."""
    A = np.asarray(mat, dtype=np.int32) % 3
    if A.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {A.shape}")
    _, n = A.shape
    rref, pivots, _ = gf3_rref(A)
    pivot_set = set(pivots)
    free_cols = [c for c in range(n) if c not in pivot_set]
    if not free_cols:
        return np.zeros((0, n), dtype=np.uint8)
    basis = np.zeros((len(free_cols), n), dtype=np.uint8)
    for row_idx, f in enumerate(free_cols):
        basis[row_idx, f] = 1
        for piv_row, p in enumerate(pivots):
            val = int(rref[piv_row, f])
            if val != 0:
                basis[row_idx, p] = (3 - val) % 3
    return basis


def gf3_inverse(mat: np.ndarray) -> np.ndarray:
    """Invert a square full-rank matrix over GF(3)."""
    A = np.asarray(mat, dtype=np.int32) % 3
    n, m = A.shape
    if n != m:
        raise ValueError("Matrix must be square")
    aug = np.hstack([A, np.eye(n, dtype=np.int32)])
    rref, _, rank = gf3_rref(aug)
    if rank != n:
        raise ValueError("Matrix is singular over GF(3)")
    return rref[:, n:].astype(np.uint8)


def gf3_rowspace_contains(basis_rref: np.ndarray, vec: np.ndarray) -> bool:
    """Check whether vec (1D) lies in the GF(3) rowspace of basis_rref."""
    v = (np.asarray(vec, dtype=np.int32) % 3).copy()
    if basis_rref.size == 0:
        return not np.any(v)
    B = basis_rref.astype(np.int32)
    for row in B:
        nz = np.flatnonzero(row)
        if nz.size == 0:
            break
        p = int(nz[0])
        if v[p] != 0:
            factor = (v[p] * int(row[p])) % 3  # row[p] is 1 in RREF
            v = (v - factor * row) % 3
    return not np.any(v)


def symplectic_form(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute GF(3) symplectic inner product matrix <a_i, b_j>_s = a_X b_Z^T - a_Z b_X^T mod 3."""
    A = np.asarray(a, dtype=np.int32) % 3
    B = np.asarray(b, dtype=np.int32) % 3
    if A.ndim == 1:
        A = A[None, :]
    if B.ndim == 1:
        B = B[None, :]
    if A.shape[1] != B.shape[1] or A.shape[1] % 2 != 0:
        raise ValueError("Symplectic matrices must have equal even number of columns")
    n = A.shape[1] // 2
    res = (A[:, :n] @ B[:, n:].T - A[:, n:] @ B[:, :n].T) % 3
    return res.astype(np.uint8)


def symplectic_commutes_css(hx: np.ndarray, hz: np.ndarray) -> bool:
    """Check CSS commutation H_X H_Z^T == 0 (mod 3)."""
    X = np.asarray(hx, dtype=np.int32) % 3
    Z = np.asarray(hz, dtype=np.int32) % 3
    return bool(np.all((X @ Z.T) % 3 == 0))


def symplectic_commutes(h: np.ndarray) -> bool:
    """Check general symplectic commutation H_X H_Z^T - H_Z H_X^T == 0 (mod 3)."""
    return bool(np.all(symplectic_form(h, h) == 0))


def _independent_extensions(base: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    """Select rows from candidates that extend the GF(3) rowspace of base."""
    n = base.shape[1] if base.ndim == 2 and base.size > 0 else candidates.shape[1]
    if base.size == 0:
        current = np.zeros((0, n), dtype=np.int32)
        pivots: List[int] = []
    else:
        rref, pivots, rank = gf3_rref(base)
        current = rref[:rank].astype(np.int32)
    selected: List[np.ndarray] = []
    for row in candidates:
        v = (np.asarray(row, dtype=np.int32) % 3).copy()
        w = v.copy()
        for r_idx, p in enumerate(pivots):
            if w[p] != 0:
                w = (w - w[p] * current[r_idx]) % 3
        nz = np.flatnonzero(w)
        if nz.size == 0:
            continue
        p = int(nz[0])
        if w[p] == 2:
            w = (w * 2) % 3
        # Reduce existing rows against new pivot if needed (keep simple echelon)
        current = np.vstack([current, w[None, :]])
        pivots.append(p)
        selected.append(v.astype(np.uint8))
    if not selected:
        return np.zeros((0, n), dtype=np.uint8)
    return np.vstack(selected)


def logical_basis_css(hx: np.ndarray, hz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract canonically paired logical basis (L_X, L_Z) for a GF(3) CSS code.

    Satisfies:
      H_Z L_X^T == 0 (mod 3),
      H_X L_Z^T == 0 (mod 3),
      L_X L_Z^T == I_k (mod 3).
    """
    X = np.asarray(hx, dtype=np.int32) % 3
    Z = np.asarray(hz, dtype=np.int32) % 3
    if not symplectic_commutes_css(X, Z):
        raise ValueError("H_X and H_Z do not commute over GF(3)")
    n = X.shape[1]
    ker_z = gf3_nullspace(Z)
    ker_x = gf3_nullspace(X)
    lx_raw = _independent_extensions(X, ker_z)
    lz_raw = _independent_extensions(Z, ker_x)
    k = lx_raw.shape[0]
    if k != lz_raw.shape[0]:
        raise RuntimeError(f"Mismatched logical dimension: {k} vs {lz_raw.shape[0]}")
    if k == 0:
        return np.zeros((0, n), dtype=np.uint8), np.zeros((0, n), dtype=np.uint8)
    pairing = (lx_raw.astype(np.int32) @ lz_raw.astype(np.int32).T) % 3
    p_inv = gf3_inverse(pairing).astype(np.int32)
    lz = (p_inv.T @ lz_raw.astype(np.int32)) % 3
    lx = lx_raw.astype(np.uint8)
    lz = lz.astype(np.uint8)
    assert np.all((lx.astype(np.int32) @ lz.astype(np.int32).T) % 3 == np.eye(k, dtype=np.int32))
    assert np.all((Z @ lx.astype(np.int32).T) % 3 == 0)
    assert np.all((X @ lz.astype(np.int32).T) % 3 == 0)
    return lx, lz


def logical_basis_symplectic(h: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract canonically paired symplectic logical basis (L_X, L_Z) for a GF(3) stabilizer code.

    Each returned matrix has shape (k, 2n) with rows representing (x | z) Pauli operators
    satisfying:
      <h_i, L_X,j>_s == 0, <h_i, L_Z,j>_s == 0,
      <L_X,i, L_X,j>_s == 0, <L_Z,i, L_Z,j>_s == 0,
      <L_X,i, L_Z,j>_s == delta_ij (mod 3).
    """
    H = np.asarray(h, dtype=np.int32) % 3
    if not symplectic_commutes(H):
        raise ValueError("Stabilizer generators do not commute symplectically over GF(3)")
    m, two_n = H.shape
    n = two_n // 2
    # Symplectic dual of H: [-H_Z | H_X] @ v^T == 0 mod 3
    H_dual = np.hstack([(-H[:, n:]) % 3, H[:, :n]])
    cent = gf3_nullspace(H_dual)
    ext = _independent_extensions(H, cent).astype(np.int32)
    if ext.shape[0] % 2 != 0:
        raise RuntimeError(f"Odd centralizer quotient dimension: {ext.shape[0]}")
    k = ext.shape[0] // 2
    if k == 0:
        return np.zeros((0, two_n), dtype=np.uint8), np.zeros((0, two_n), dtype=np.uint8)

    pool = [ext[i].copy() for i in range(ext.shape[0])]
    lx_list: List[np.ndarray] = []
    lz_list: List[np.ndarray] = []
    while pool:
        u = pool.pop(0)
        partner_idx = None
        partner_val = 0
        for idx, v in enumerate(pool):
            val = int(symplectic_form(u, v)[0, 0])
            if val != 0:
                partner_idx = idx
                partner_val = val
                break
        if partner_idx is None:
            raise RuntimeError("Degenerate symplectic form on centralizer quotient")
        v = pool.pop(partner_idx)
        # Scale v so <u, v>_s = 1
        v = (v * gf3_inv(partner_val)) % 3
        new_pool: List[np.ndarray] = []
        for w in pool:
            alpha = int(symplectic_form(w, v)[0, 0])
            beta = int(symplectic_form(w, u)[0, 0])
            w_orth = (w - alpha * u + beta * v) % 3
            new_pool.append(w_orth)
        pool = new_pool
        lx_list.append(u.astype(np.uint8))
        lz_list.append(v.astype(np.uint8))

    lx = np.vstack(lx_list)
    lz = np.vstack(lz_list)
    assert np.all(symplectic_form(lx, lz) == np.eye(k, dtype=np.uint8))
    assert np.all(symplectic_form(lx, lx) == 0)
    assert np.all(symplectic_form(lz, lz) == 0)
    assert np.all(symplectic_form(H, lx) == 0)
    assert np.all(symplectic_form(H, lz) == 0)
    return lx, lz


# ---------------------------------------------------------------------------
# Exact CaDiCaL195 SAT Minimum-Distance Prover over GF(3)
# ---------------------------------------------------------------------------

class _GF3SATBuilder:
    """Helper constructing CNF clauses for GF(3) linear constraints.

    Each GF(3) variable is represented by a pair of Boolean variables (a, b):
      (0, 0) -> 0
      (1, 0) -> 1
      (0, 1) -> 2
    with clause (-a, -b) forbidding (1, 1).
    """

    def __init__(self) -> None:
        self.next_var = 1
        self.clauses: List[List[int]] = []

    def new_var(self) -> int:
        v = self.next_var
        self.next_var += 1
        return v

    def new_trit(self) -> Tuple[int, int]:
        a = self.new_var()
        b = self.new_var()
        self.clauses.append([-a, -b])
        return a, b

    def _trit_lits(self, t: Tuple[int, int], val: int) -> Tuple[int, ...]:
        a, b = t
        if val == 0:
            return (-a, -b)
        if val == 1:
            return (a,)
        return (b,)

    def _force_trit_eq_clause(self, prefix: List[int], t: Tuple[int, int], val: int) -> None:
        a, b = t
        if val == 0:
            self.clauses.append(prefix + [-a])
            self.clauses.append(prefix + [-b])
        elif val == 1:
            self.clauses.append(prefix + [a])
            self.clauses.append(prefix + [-b])
        else:
            self.clauses.append(prefix + [-a])
            self.clauses.append(prefix + [b])

    def add_sum_constraint(
        self,
        terms: List[Tuple[int, Tuple[int, int]]],
        require_zero: bool = True,
    ) -> Optional[Tuple[int, int]]:
        """Encode S = sum_i c_i * x_i mod 3.

        If require_zero is True, constrains S == 0 and returns None.
        Otherwise returns the trit variable pair (a, b) representing S.
        """
        filtered = [(c % 3, t) for c, t in terms if c % 3 != 0]
        if not filtered:
            if not require_zero:
                z = self.new_trit()
                self.clauses.append([-z[0]])
                self.clauses.append([-z[1]])
                return z
            return None

        if len(filtered) == 1:
            c, t = filtered[0]
            if require_zero:
                self.clauses.append([-t[0]])
                self.clauses.append([-t[1]])
                return None
            if c == 1:
                return t
            return (t[1], t[0])

        # First accumulator = c0 * x0
        c0, t0 = filtered[0]
        acc = t0 if c0 == 1 else (t0[1], t0[0])

        last_idx = len(filtered) - 1
        for idx in range(1, len(filtered)):
            c, t = filtered[idx]
            is_last = idx == last_idx
            if is_last and require_zero:
                # Enforce acc + c * t == 0 mod 3 directly
                for p in (0, 1, 2):
                    req = (-p * gf3_inv(c)) % 3
                    neg_acc = [-lit for lit in self._trit_lits(acc, p)]
                    self._force_trit_eq_clause(neg_acc, t, req)
                return None
            nxt = self.new_trit()
            for p in (0, 1, 2):
                neg_acc = [-lit for lit in self._trit_lits(acc, p)]
                for v in (0, 1, 2):
                    neg_t = [-lit for lit in self._trit_lits(t, v)]
                    s = (p + c * v) % 3
                    self._force_trit_eq_clause(neg_acc + neg_t, nxt, s)
            acc = nxt
        return acc

    def active_indicator(self, t: Tuple[int, int]) -> int:
        a, b = t
        u = self.new_var()
        self.clauses.append([-u, a, b])
        self.clauses.append([-a, u])
        self.clauses.append([-b, u])
        return u

    def active_pair_indicator(self, tx: Tuple[int, int], tz: Tuple[int, int]) -> int:
        ax, bx = tx
        az, bz = tz
        u = self.new_var()
        self.clauses.append([-u, ax, bx, az, bz])
        self.clauses.append([-ax, u])
        self.clauses.append([-bx, u])
        self.clauses.append([-az, u])
        self.clauses.append([-bz, u])
        return u


def _add_symmetry_breaking_trits(
    builder: _GF3SATBuilder,
    trits: List[Tuple[int, int]],
    u_vars: List[int],
    orbit_reps: Sequence[int],
) -> None:
    """Exact orbit-representative symmetry breaking for GF(3) CSS codes.

    Every nontrivial logical operator of weight w can be mapped by a code
    automorphism so at least one orbit representative is nonzero, and scaled
    by 2 mod 3 if needed so the FIRST active orbit representative has value 1.
    """
    reps = [int(r) for r in orbit_reps]
    if not reps:
        return
    builder.clauses.append([u_vars[r] for r in reps])
    for idx, r in enumerate(reps):
        # If u_vars[r] is True and all earlier reps are False -> trits[r] != 2 (i.e. value 1)
        prefix = [u_vars[prev] for prev in reps[:idx]] + [-u_vars[r]]
        builder.clauses.append(prefix + [-trits[r][1]])


def _add_symmetry_breaking_symplectic(
    builder: _GF3SATBuilder,
    x_trits: List[Tuple[int, int]],
    z_trits: List[Tuple[int, int]],
    u_vars: List[int],
    orbit_reps: Sequence[int],
) -> None:
    """Exact orbit-representative symmetry breaking for GF(3) symplectic codes.

    At least one orbit representative is active, and for the FIRST active
    representative r, the first nonzero entry among (x_r, z_r) is 1 (since
    scaling the whole Pauli by 2 mod 3 preserves weight, commutation, and nontriviality).
    """
    reps = [int(r) for r in orbit_reps]
    if not reps:
        return
    builder.clauses.append([u_vars[r] for r in reps])
    for idx, r in enumerate(reps):
        earlier = [u_vars[prev] for prev in reps[:idx]]
        # If r is first active: forbid x_r == 2, and forbid (x_r == 0 and z_r == 2)
        builder.clauses.append(earlier + [-u_vars[r], -x_trits[r][1]])
        builder.clauses.append(earlier + [-u_vars[r], x_trits[r][0], x_trits[r][1], -z_trits[r][1]])


def _build_css_sat_model(
    check_mat: np.ndarray,
    dual_logical_mat: np.ndarray,
    max_weight: int,
    orbit_reps: Optional[Sequence[int]] = None,
) -> Tuple[List[List[int]], List[Tuple[int, int]], int]:
    H = np.asarray(check_mat, dtype=np.int32) % 3
    L = np.asarray(dual_logical_mat, dtype=np.int32) % 3
    n = H.shape[1]
    b = _GF3SATBuilder()
    trits = [b.new_trit() for _ in range(n)]
    u_vars = [b.active_indicator(t) for t in trits]

    for row in H:
        nz = np.flatnonzero(row)
        terms = [(int(row[j]), trits[int(j)]) for j in nz]
        b.add_sum_constraint(terms, require_zero=True)

    if L.shape[0] == 0:
        # No logical qubits -> impossible
        b.clauses.append([])
        return b.clauses, trits, b.next_var

    diff_vars: List[int] = []
    for row in L:
        nz = np.flatnonzero(row)
        terms = [(int(row[j]), trits[int(j)]) for j in nz]
        s_trit = b.add_sum_constraint(terms, require_zero=False)
        assert s_trit is not None
        diff_vars.append(b.active_indicator(s_trit))
    b.clauses.append(diff_vars)

    if orbit_reps is not None:
        _add_symmetry_breaking_trits(b, trits, u_vars, orbit_reps)

    card = CardEnc.atmost(
        lits=u_vars, bound=max_weight, top_id=b.next_var - 1, encoding=EncType.seqcounter
    )
    b.clauses.extend(card.clauses)
    return b.clauses, trits, max(b.next_var, card.nv + 1)


def _build_symplectic_sat_model(
    stab_mat: np.ndarray,
    lx_sym: np.ndarray,
    lz_sym: np.ndarray,
    max_weight: int,
    orbit_reps: Optional[Sequence[int]] = None,
) -> Tuple[List[List[int]], List[Tuple[int, int]], List[Tuple[int, int]]]:
    H = np.asarray(stab_mat, dtype=np.int32) % 3
    two_n = H.shape[1]
    n = two_n // 2
    b = _GF3SATBuilder()
    x_trits = [b.new_trit() for _ in range(n)]
    z_trits = [b.new_trit() for _ in range(n)]
    u_vars = [b.active_pair_indicator(x_trits[j], z_trits[j]) for j in range(n)]

    def _symp_terms(row: np.ndarray) -> List[Tuple[int, Tuple[int, int]]]:
        terms: List[Tuple[int, Tuple[int, int]]] = []
        rx = row[:n]
        rz = row[n:]
        for j in range(n):
            # <row, (x, z)>_s = rx_j * z_j - rz_j * x_j mod 3
            cx = (-int(rz[j])) % 3
            cz = int(rx[j]) % 3
            if cx != 0:
                terms.append((cx, x_trits[j]))
            if cz != 0:
                terms.append((cz, z_trits[j]))
        return terms

    for row in H:
        b.add_sum_constraint(_symp_terms(row), require_zero=True)

    log_rows = np.vstack([lx_sym, lz_sym]) if lx_sym.shape[0] > 0 else np.zeros((0, two_n), dtype=np.uint8)
    if log_rows.shape[0] == 0:
        b.clauses.append([])
        return b.clauses, x_trits, z_trits

    diff_vars: List[int] = []
    for row in log_rows:
        s_trit = b.add_sum_constraint(_symp_terms(row), require_zero=False)
        assert s_trit is not None
        diff_vars.append(b.active_indicator(s_trit))
    b.clauses.append(diff_vars)

    if orbit_reps is not None:
        _add_symmetry_breaking_symplectic(b, x_trits, z_trits, u_vars, orbit_reps)

    card = CardEnc.atmost(
        lits=u_vars, bound=max_weight, top_id=b.next_var - 1, encoding=EncType.seqcounter
    )
    b.clauses.extend(card.clauses)
    return b.clauses, x_trits, z_trits


def _decode_trits(model: Sequence[int], trits: List[Tuple[int, int]]) -> np.ndarray:
    mset = {lit for lit in model if lit > 0}
    out = np.zeros(len(trits), dtype=np.uint8)
    for j, (a, b) in enumerate(trits):
        if a in mset:
            out[j] = 1
        elif b in mset:
            out[j] = 2
    return out


def _solve_css_side_exact(
    hx: np.ndarray,
    hz: np.ndarray,
    side: str,
    max_w: Optional[int] = None,
    orbit_reps: Optional[Sequence[int]] = None,
) -> Tuple[Optional[int], Optional[np.ndarray]]:
    lx, lz = logical_basis_css(hx, hz)
    if lx.shape[0] == 0:
        return None, None
    n = hx.shape[1]
    if side.upper() == "Z":
        check_mat = hx
        dual_log = lx
    elif side.upper() == "X":
        check_mat = hz
        dual_log = lz
    else:
        raise ValueError(f"side must be 'X' or 'Z', got {side!r}")

    upper = n if max_w is None else min(n, int(max_w))
    for w in range(1, upper + 1):
        clauses, trits, _ = _build_css_sat_model(check_mat, dual_log, w, orbit_reps=orbit_reps)
        with Cadical195(bootstrap_with=clauses) as solver:
            if solver.solve():
                model = solver.get_model()
                assert model is not None
                vec = _decode_trits(model, trits)
                actual_w = int(np.sum(vec != 0))
                # Verify exactness directly over GF(3)
                assert np.all((check_mat.astype(np.int32) @ vec.astype(np.int32)) % 3 == 0)
                assert np.any((dual_log.astype(np.int32) @ vec.astype(np.int32)) % 3 != 0)
                return actual_w, vec
    return None, None


def exact_distance_css_sat(
    hx: np.ndarray,
    hz: np.ndarray,
    side: str = "both",
    max_w: Optional[int] = None,
    orbit_reps: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """Certify exact minimum distance of a GF(3) CSS code via CaDiCaL195 SAT.

    Args:
        hx, hz: GF(3) parity-check matrices with H_X H_Z^T == 0 (mod 3).
        side: 'X', 'Z', or 'both'.
        max_w: Optional upper bound to search up to.
        orbit_reps: Optional exact automorphism orbit representatives (see module docs).

    Returns:
        Dictionary with keys 'd', 'dX', 'dZ', 'witness_X', 'witness_Z', 'certified'.
    """
    side_u = side.upper()
    dX = dZ = None
    wX = wZ = None
    if side_u in ("X", "BOTH"):
        dX, wX = _solve_css_side_exact(hx, hz, "X", max_w=max_w, orbit_reps=orbit_reps)
    if side_u in ("Z", "BOTH"):
        cap = max_w if dX is None else (dX if max_w is None else min(max_w, dX))
        dZ, wZ = _solve_css_side_exact(hx, hz, "Z", max_w=cap, orbit_reps=orbit_reps)
    if side_u == "X":
        return {"d": dX, "dX": dX, "dZ": None, "witness_X": wX, "witness_Z": None, "certified": dX is not None}
    if side_u == "Z":
        return {"d": dZ, "dX": None, "dZ": dZ, "witness_X": None, "witness_Z": wZ, "certified": dZ is not None}
    vals = [v for v in (dX, dZ) if v is not None]
    d = min(vals) if vals else None
    certified = (dX is not None) and (dZ is not None or (max_w is None))
    if dX is not None and dZ is None:
        # dZ was proven > dX (since we capped at dX)
        certified = True
    return {"d": d, "dX": dX, "dZ": dZ, "witness_X": wX, "witness_Z": wZ, "certified": certified}


def check_css_distance_gt_sat(
    hx: np.ndarray,
    hz: np.ndarray,
    bound: int,
    side: str = "both",
    orbit_reps: Optional[Sequence[int]] = None,
) -> Tuple[bool, Optional[np.ndarray]]:
    """Return (True, None) iff exact minimum distance is strictly greater than bound.

    Otherwise returns (False, witness_vec) for a nontrivial logical operator of weight <= bound.
    """
    lx, lz = logical_basis_css(hx, hz)
    if lx.shape[0] == 0:
        return True, None
    sides = ["X", "Z"] if side.upper() == "BOTH" else [side.upper()]
    for s in sides:
        check_mat, dual_log = (hz, lz) if s == "X" else (hx, lx)
        clauses, trits, _ = _build_css_sat_model(check_mat, dual_log, int(bound), orbit_reps=orbit_reps)
        with Cadical195(bootstrap_with=clauses) as solver:
            if solver.solve():
                model = solver.get_model()
                assert model is not None
                vec = _decode_trits(model, trits)
                assert np.all((check_mat.astype(np.int32) @ vec.astype(np.int32)) % 3 == 0)
                assert np.any((dual_log.astype(np.int32) @ vec.astype(np.int32)) % 3 != 0)
                return False, vec
    return True, None


def exact_distance_symplectic_sat(
    stab_mat: np.ndarray,
    max_w: Optional[int] = None,
    orbit_reps: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """Certify exact Pauli minimum distance of a general GF(3) symplectic stabilizer code."""
    H = np.asarray(stab_mat, dtype=np.int32) % 3
    n = H.shape[1] // 2
    lx, lz = logical_basis_symplectic(H)
    if lx.shape[0] == 0:
        return {"d": None, "witness": None, "certified": False}
    upper = n if max_w is None else min(n, int(max_w))
    for w in range(1, upper + 1):
        clauses, x_trits, z_trits = _build_symplectic_sat_model(H, lx, lz, w, orbit_reps=orbit_reps)
        with Cadical195(bootstrap_with=clauses) as solver:
            if solver.solve():
                model = solver.get_model()
                assert model is not None
                vx = _decode_trits(model, x_trits)
                vz = _decode_trits(model, z_trits)
                vec = np.concatenate([vx, vz])
                actual_w = int(np.sum((vx != 0) | (vz != 0)))
                assert np.all(symplectic_form(H, vec) == 0)
                log_rows = np.vstack([lx, lz])
                assert np.any(symplectic_form(log_rows, vec) != 0)
                return {"d": actual_w, "witness": vec, "certified": True}
    return {"d": None, "witness": None, "certified": False}


def check_symplectic_distance_gt_sat(
    stab_mat: np.ndarray,
    bound: int,
    orbit_reps: Optional[Sequence[int]] = None,
) -> Tuple[bool, Optional[np.ndarray]]:
    """Return (True, None) iff exact symplectic Pauli distance > bound."""
    H = np.asarray(stab_mat, dtype=np.int32) % 3
    lx, lz = logical_basis_symplectic(H)
    if lx.shape[0] == 0:
        return True, None
    clauses, x_trits, z_trits = _build_symplectic_sat_model(H, lx, lz, int(bound), orbit_reps=orbit_reps)
    with Cadical195(bootstrap_with=clauses) as solver:
        if solver.solve():
            model = solver.get_model()
            assert model is not None
            vx = _decode_trits(model, x_trits)
            vz = _decode_trits(model, z_trits)
            vec = np.concatenate([vx, vz])
            assert np.all(symplectic_form(H, vec) == 0)
            assert np.any(symplectic_form(np.vstack([lx, lz]), vec) != 0)
            return False, vec
    return True, None
