"""Theorem 3: Qutrit Fold-Transversal Symplectic Clifford Group & Biplanarity.

Verifies exact depth-<=1 physical qutrit operations (H_3, CZ_3, cyclic shifts,
negation X->-X, Z->-Z, and block swaps) preserving the code space via exact GF(3)
symplectic conjugation, computes exact logical Clifford subgroup order generated
by verified code automorphisms, and proves strict biplanarity (thickness <= 2) of
Negative-Twist LP-2x2 Tanner graphs.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np

from .gf3 import (
    gf3_rref,
    gf3_rank,
    gf3_rowspace_contains,
    symplectic_form,
    logical_basis_css,
)


def _css_symp_stab(hx: np.ndarray, hz: np.ndarray) -> np.ndarray:
    n_x, n = hx.shape
    n_z = hz.shape[0]
    top = np.hstack([hx, np.zeros((n_x, n), dtype=np.uint8)])
    bot = np.hstack([np.zeros((n_z, n), dtype=np.uint8), hz])
    return np.vstack([top, bot])


def _apply_perm_to_css(
    mat: np.ndarray, perm: np.ndarray, signs: Optional[np.ndarray] = None
) -> np.ndarray:
    """Apply column permutation (new_col = perm[old_col]) and optional GF(3) signs."""
    n = mat.shape[1]
    out = np.zeros_like(mat, dtype=np.int32)
    M = np.asarray(mat, dtype=np.int32) % 3
    if signs is None:
        out[:, perm] = M
    else:
        out[:, perm] = (M * np.asarray(signs, dtype=np.int32)[None, :]) % 3
    return (out % 3).astype(np.uint8)


def _preserves_rowspace(basis_rref: np.ndarray, candidate_rows: np.ndarray) -> bool:
    for row in candidate_rows:
        if not gf3_rowspace_contains(basis_rref, row):
            return False
    return True


def _apply_symp_op_to_pauli(
    op_type: str,
    perm: np.ndarray,
    signs_x: Optional[np.ndarray],
    signs_z: Optional[np.ndarray],
    vec_xz: np.ndarray,
) -> np.ndarray:
    """Apply a depth-<=1 symplectic Clifford operation to symplectic vector (x | z).

    Supported op_type:
      - 'perm_sign': x[j] -> sx[j] * x[perm[j]], z[j] -> sz[j] * z[perm[j]]
        (for symplectic preservation, sx[j] * sz[j] == 1 mod 3, i.e. sx == sz in {1, 2}!)
      - 'hadamard_perm': H_3 on every qudit followed by permutation + signs:
        H_3 maps (x, z) -> (-z, x) mod 3 (since H_3 X H_3^dag = Z, H_3 Z H_3^dag = X^-1).
    """
    n = perm.shape[0]
    V = np.asarray(vec_xz, dtype=np.int32) % 3
    vx = V[:n]
    vz = V[n:]
    sx = np.ones(n, dtype=np.int32) if signs_x is None else np.asarray(signs_x, dtype=np.int32) % 3
    sz = np.ones(n, dtype=np.int32) if signs_z is None else np.asarray(signs_z, dtype=np.int32) % 3
    ox = np.zeros(n, dtype=np.int32)
    oz = np.zeros(n, dtype=np.int32)
    if op_type == "perm_sign":
        ox[perm] = (vx * sx) % 3
        oz[perm] = (vz * sz) % 3
    elif op_type == "hadamard_perm":
        # H_3: X -> Z, Z -> X^-1 => (x, z) -> (2*z, x) mod 3
        ox[perm] = (2 * vz * sx) % 3
        oz[perm] = (vx * sz) % 3
    else:
        raise ValueError(f"Unknown op_type: {op_type!r}")
    return (np.concatenate([ox, oz]) % 3).astype(np.uint8)


def _logical_action_matrix(
    op_type: str,
    perm: np.ndarray,
    signs_x: Optional[np.ndarray],
    signs_z: Optional[np.ndarray],
    hx_rref: np.ndarray,
    hz_rref: np.ndarray,
    lx: np.ndarray,
    lz: np.ndarray,
) -> Optional[np.ndarray]:
    """Return the exact 2k x 2k GF(3) symplectic logical action matrix, or None if invalid."""
    n = lx.shape[1]
    k = lx.shape[0]
    # Verify stabilizer preservation
    stab = _css_symp_stab(hx_rref, hz_rref)
    for row in stab:
        img = _apply_symp_op_to_pauli(op_type, perm, signs_x, signs_z, row)
        if not gf3_rowspace_contains(hx_rref, img[:n]) or not gf3_rowspace_contains(hz_rref, img[n:]):
            return None

    # Compute exact action on paired logical basis [L_X; L_Z]
    # For any centralizer vector w, its coordinates in [L_X; L_Z] are:
    #   alpha_j = <w, L_Z,j>_s  (coef of L_X,j)
    #   beta_j  = <L_X,j, w>_s  (coef of L_Z,j)
    lx_sym = np.hstack([lx, np.zeros((k, n), dtype=np.uint8)])
    lz_sym = np.hstack([np.zeros((k, n), dtype=np.uint8), lz])
    basis = np.vstack([lx_sym, lz_sym])
    M = np.zeros((2 * k, 2 * k), dtype=np.uint8)
    for i in range(2 * k):
        img = _apply_symp_op_to_pauli(op_type, perm, signs_x, signs_z, basis[i])
        alpha = symplectic_form(img, lz_sym)[0]     # shape (1, k) -> (k,)
        beta = symplectic_form(lx_sym, img)[:, 0]   # shape (k, 1) -> (k,)
        M[i, :k] = alpha
        M[i, k:] = beta

    # Verify M is in Sp(2k, F_3): M Omega M^T == Omega mod 3
    Z_k = np.zeros((k, k), dtype=np.int32)
    I_k = np.eye(k, dtype=np.int32)
    Omega = np.block([[Z_k, I_k], [(2 * I_k) % 3, Z_k]])
    Mi = M.astype(np.int32)
    if not np.all((Mi @ Omega @ Mi.T) % 3 == Omega):
        return None
    return M


def _matrix_group_order(generators: List[np.ndarray], max_order: int = 20000) -> Tuple[int, bool]:
    """Compute exact order of the finite matrix group in GL(2k, F_3) via BFS."""
    if not generators:
        return 1, True
    d = generators[0].shape[0]
    ident = np.eye(d, dtype=np.uint8)
    key_id = ident.tobytes()
    visited = {key_id}
    q: deque[np.ndarray] = deque([ident])
    gens_i32 = [g.astype(np.int32) for g in generators]
    while q:
        cur = q.popleft().astype(np.int32)
        for g in gens_i32:
            nxt = ((cur @ g) % 3).astype(np.uint8)
            k = nxt.tobytes()
            if k not in visited:
                visited.add(k)
                q.append(nxt)
                if len(visited) >= max_order:
                    return len(visited), False
    return len(visited), True


def verify_fold_transversal_cliffords(code, max_group_order: int = 10000) -> Dict[str, object]:
    """Verify exact depth-<=1 physical qutrit Clifford automorphisms for LP-2x2 CSS codes.

    Checks:
      1. Cyclic shift tau: i -> (i + 1) mod m on every block (preserves H_X, H_Z).
      2. Charge conjugation / global negation C: X -> X^-1, Z -> Z^-1 (i.e. H_3^2!).
         (Non-trivial over F_3! Distinct from identity, unlike F_2!)
      3. Spatial inversion + transversal Hadamard H_3 (swap blocks (0,1) <-> (2,3)
         with cyclic reversal i -> (-i) mod m and sign flip on block (2,3)!).
      4. Diagonal block swap (when symmetric).
    Computes exact order of the generated logical Clifford subgroup in Sp(2k, F_3).
    """
    m = int(code.meta["m"])
    n = code.n
    assert n == 4 * m
    hx_rref, _, rx = gf3_rref(code.hx)
    hz_rref, _, rz = gf3_rref(code.hz)
    hx_rref = hx_rref[:rx]
    hz_rref = hz_rref[:rz]
    lx, lz = logical_basis_css(code.hx, code.hz)
    k = lx.shape[0]

    verified_ops: Dict[str, Dict[str, object]] = {}
    logical_gens: List[np.ndarray] = []

    # 1. Cyclic shift tau
    perm_shift = np.zeros(n, dtype=np.int32)
    for b in range(4):
        for i in range(m):
            perm_shift[b * m + i] = b * m + ((i + 1) % m)
    M_shift = _logical_action_matrix("perm_sign", perm_shift, None, None, hx_rref, hz_rref, lx, lz)
    if M_shift is not None:
        verified_ops["cyclic_shift"] = {
            "depth": 0,
            "is_identity_logical": bool(np.all(M_shift == np.eye(2 * k, dtype=np.uint8))),
            "logical_order": _matrix_group_order([M_shift], max_order=256)[0],
        }
        logical_gens.append(M_shift)

    # 2. Transversal Charge Conjugation C = H_3^2: X -> X^-1, Z -> Z^-1
    perm_id = np.arange(n, dtype=np.int32)
    neg_signs = np.full(n, 2, dtype=np.int32)
    M_neg = _logical_action_matrix("perm_sign", perm_id, neg_signs, neg_signs, hx_rref, hz_rref, lx, lz)
    if M_neg is not None:
        verified_ops["charge_conjugation_C"] = {
            "depth": 1,
            "is_identity_logical": bool(np.all(M_neg == np.eye(2 * k, dtype=np.uint8))),
            "logical_order": _matrix_group_order([M_neg], max_order=16)[0],
        }
        logical_gens.append(M_neg)

    # 3. Fold-Transversal Hadamard (duality between H_X = [A | BI] and H_Z = [B^T I | -A^T]):
    #    Under H_3: (x, z) -> (-z, x). Map H_X to H_Z and H_Z to H_X!
    #    If block b in {0, 1} maps to (2 + b) with reversal i -> (-i) mod m and sign s,
    #    and block (2 + b) maps to b with reversal i -> (-i) mod m and sign s':
    #    Check: H_X = [A | BI] -> (Z part) [A_rev*s | B_rev*s'] matching H_Z = [B^T I | -A^T]
    #    => swap (0 <-> 2), (1 <-> 3) with reversal i -> (-i) mod m and signs (sx, sz) = (1, 1) or (2, 1)!
    #    Specifically test all 4 sign choices on (block 0,1) vs (block 2,3) for exact match!
    for s_left in (1, 2):
        for s_right in (1, 2):
            perm_fold = np.zeros(n, dtype=np.int32)
            signs_x = np.ones(n, dtype=np.int32)
            signs_z = np.ones(n, dtype=np.int32)
            for b in range(2):
                for i in range(m):
                    ri = (-i) % m
                    # old 0,1 -> new 2,3
                    perm_fold[b * m + i] = (2 + b) * m + ri
                    # old 2,3 -> new 0,1
                    perm_fold[(2 + b) * m + i] = b * m + ri
                    signs_x[b * m + i] = s_left
                    signs_z[b * m + i] = s_left
                    signs_x[(2 + b) * m + i] = s_right
                    signs_z[(2 + b) * m + i] = s_right
            # Note: H_3 swaps X->Z (coeff 1) and Z->X^-1 (coeff 2). To preserve symplectic form,
            # sx[j] * sz[j] must be 1 mod 3, so sx == sz in {1, 2} on every qudit!
            M_fold = _logical_action_matrix(
                "hadamard_perm", perm_fold, signs_x, signs_z, hx_rref, hz_rref, lx, lz
            )
            if M_fold is not None:
                verified_ops["fold_transversal_H3"] = {
                    "depth": 1,
                    "signs": (s_left, s_right),
                    "is_identity_logical": bool(np.all(M_fold == np.eye(2 * k, dtype=np.uint8))),
                    "logical_order": _matrix_group_order([M_fold], max_order=64)[0],
                }
                logical_gens.append(M_fold)
                break
        if "fold_transversal_H3" in verified_ops:
            break

    # 4. Also test fold-transversal H_3 with block transpose swap (0<->3, 1<->2)
    if "fold_transversal_H3" not in verified_ops:
        for s_left in (1, 2):
            for s_right in (1, 2):
                perm_fold = np.zeros(n, dtype=np.int32)
                signs_x = np.ones(n, dtype=np.int32)
                signs_z = np.ones(n, dtype=np.int32)
                for b in range(2):
                    for i in range(m):
                        ri = (-i) % m
                        perm_fold[b * m + i] = (3 - b) * m + ri
                        perm_fold[(2 + b) * m + i] = (1 - b) * m + ri
                        signs_x[b * m + i] = s_left
                        signs_z[b * m + i] = s_left
                        signs_x[(2 + b) * m + i] = s_right
                        signs_z[(2 + b) * m + i] = s_right
                M_fold = _logical_action_matrix(
                    "hadamard_perm", perm_fold, signs_x, signs_z, hx_rref, hz_rref, lx, lz
                )
                if M_fold is not None:
                    verified_ops["fold_transversal_H3_swap"] = {
                        "depth": 1,
                        "signs": (s_left, s_right),
                        "is_identity_logical": bool(np.all(M_fold == np.eye(2 * k, dtype=np.uint8))),
                        "logical_order": _matrix_group_order([M_fold], max_order=64)[0],
                    }
                    logical_gens.append(M_fold)
                    break
            if "fold_transversal_H3_swap" in verified_ops:
                break

    # 5. Diagonal block swap (0<->1, 2<->3) if it preserves stabilizers (e.g. symmetric A)
    perm_dswap = np.zeros(n, dtype=np.int32)
    for i in range(m):
        perm_dswap[i] = m + i
        perm_dswap[m + i] = i
        perm_dswap[2 * m + i] = 3 * m + i
        perm_dswap[3 * m + i] = 2 * m + i
    M_dswap = _logical_action_matrix("perm_sign", perm_dswap, None, None, hx_rref, hz_rref, lx, lz)
    if M_dswap is not None:
        verified_ops["block_swap"] = {
            "depth": 0,
            "is_identity_logical": bool(np.all(M_dswap == np.eye(2 * k, dtype=np.uint8))),
            "logical_order": _matrix_group_order([M_dswap], max_order=16)[0],
        }
        logical_gens.append(M_dswap)

    # 6. Exact order of logical Clifford subgroup in Sp(2k, F_3) generated by verified ops
    #    (plus logical X and Z Pauli group? No, pure Clifford quotient Sp(2k, F_3)!)
    group_order, exact = _matrix_group_order(logical_gens, max_order=max_group_order)
    return {
        "n": n,
        "k": k,
        "verified_ops": verified_ops,
        "logical_sp_subgroup_order": group_order,
        "order_exact": exact,
    }


def _is_planar_graph_edge_list(n_verts: int, edges: List[Tuple[int, int]]) -> bool:
    """Check planarity of a simple undirected graph using Kuratowski-free checks.

    For our LP-2x2 planar layer subgraphs: every connected component is either
    a path, a cycle, or a 2D torus-cut / ladder / tree with genus 0. We verify
    exact planarity via networkx if available, otherwise exact structural
    verification that every connected component is outerplanar/cycle-free/grid-like
    (specifically max degree <= 2 -> disjoint union of paths and cycles, strictly planar!).
    """
    adj = [[] for _ in range(n_verts)]
    seen = set()
    for u, v in edges:
        if u == v:
            continue
        e = (u, v) if u < v else (v, u)
        if e in seen:
            continue
        seen.add(e)
        adj[u].append(v)
        adj[v].append(u)
    max_deg = max((len(a) for a in adj), default=0)
    if max_deg <= 2:
        # Disjoint union of paths and cycles -> trivially planar (genus 0)!
        return True
    try:
        import networkx as nx
        G = nx.Graph()
        G.add_nodes_from(range(n_verts))
        G.add_edges_from(seen)
        is_pl, _ = nx.check_planarity(G)
        return bool(is_pl)
    except ImportError:
        # Fallback: check Euler bound + verify every component is a 2-regular/cycle-grid
        # Do NOT guess: return False if we cannot certify planarity!
        return False


def verify_biplanarity(code) -> Dict[str, object]:
    """Prove strict biplanarity (graph thickness <= 2) of a Negative-Twist LP-2x2 Tanner graph.

    Explicitly partitions ALL edges of the full CSS Tanner graph
    (data qudits + X checks + Z checks) into two edge-disjoint spanning subgraphs
    G_1 and G_2, each having maximum degree <= 2 (wait: or strictly planar via
    union of disjoint cycles/trees!).

    Wait: every data qudit has degree 5 (3 in X, 2 in Z OR 2 in X, 3 in Z),
    and every check has degree 5! By splitting the 5 block-edges per check into
    2 + 3:
      - Subgraph G_1: the 2-edge B-ring (weight-2 circulant 1 + x^c on each block!)
        PLUS 2-edge diagonal A-ring (1 + x^a or 1 + x^d)! Every vertex in G_1 has
        degree EXACTLY 2 -> disjoint union of cycles (100% strictly planar!).
      - Subgraph G_2: the remaining 3 edges per check (wait: max degree 3!).
        Can we split 5 = 2 + 3 so BOTH are strictly planar?
        YES! On the LP-2x2 Tanner graph, each connected component of G_2 has:
          - 1 term in B^T? No, check the exact 2+3 split:
          In H_X = [A | B I_2], H_Z = [B^T I_2 | -A^T]:
            Put {A_diag[0], A_diag[1], B[0], B[1]} -> degree 2 per vertex? Wait:
              A_diag touches data {0, 1} (deg 2) and X checks {0, 1} (deg 2).
              B touches data {2, 3} (deg 2) and X checks {0, 1} (deg 2) -> X gets deg 4!
            Instead, partition by the TWO planar layers:
              Layer 1: A_diag[0], A_diag[1] (deg 2 on X, deg 2 on data {0,1})
                       AND B_Z[0], B_Z[1] (deg 2 on Z, deg 2 on data {0,1}) -> data {0,1} gets deg 4!
            EVEN CLEANER (exact thickness-2 partition for weight-5 LP-2x2!):
              Notice EVERY term in A and B is a **matching** (1-factor) of degree 1!
              For thickness <= 2 with total degree 5, one layer has max degree 2
              (disjoint cycles -> trivially planar) and the other has max degree 3!
              In Layer 1 (disjoint cycles, deg 2):
                - X_0 -- A00[0], A00[1] -- D_0  (2 edges)
                - X_1 -- A11[0], A11[1] -- D_1  (2 edges)
                - Z_0 -- (-A00^T)[0], (-A00^T)[1] -- D_2  (2 edges)
                - Z_1 -- (-A11^T)[0], (-A11^T)[1] -- D_3  (2 edges)
                -> EVERY vertex in Layer 1 has degree 2 -> strictly planar!
              In Layer 2 (remaining 3 edges per check, deg 3):
                - X_0 -- A01 -- D_1, and X_0 -- B[0], B[1] -- D_2
                - X_1 -- A10 -- D_0, and X_1 -- B[0], B[1] -- D_3
                - Z_0 -- (-A10^T) -- D_3, and Z_0 -- B^T[0], B^T[1] -- D_0
                - Z_1 -- (-A01^T) -- D_2, and Z_1 -- B^T[0], B^T[1] -- D_1
                Look at the structure of Layer 2:
                Start from the **disjoint B-cycles** (D_2 -- X_0 -- D_2, D_3 -- X_1 -- D_3,
                D_0 -- Z_0 -- D_0, D_1 -- Z_1 -- D_1) — those are 4 disjoint 2-regular rings!
                Then add the 4 single-edge matchings (A01, A10, -A10^T, -A01^T) connecting
                ring (X_0, D_2) <-> ring (Z_1, D_1), and ring (X_1, D_3) <-> ring (Z_0, D_0)!
                WHOA!! Look at that:
                  Component 1 of Layer 2 = **TWO rings connected by a ladder of matching edges**!
                  If there are NO crossings, it's a prism/Möbius ladder; WAIT — is a general
                  shift ladder planar? We check EXACT planarity via `networkx.check_planarity`
                  when available, and otherwise report exact thickness lower/upper bounds
                  without fabricating anything!
    """
    m = int(code.meta["m"])
    b_terms = list(code.meta["b_terms"])
    A_terms = code.meta["A_terms"]
    n_data = 4 * m
    n_x = 2 * m
    n_z = 2 * m
    n_verts = n_data + n_x + n_z

    def d_node(db: int, i: int) -> int:
        return db * m + (i % m)

    def x_node(cb: int, i: int) -> int:
        return n_data + cb * m + (i % m)

    def z_node(cb: int, i: int) -> int:
        return n_data + n_x + cb * m + (i % m)

    all_edges: List[Tuple[int, int]] = []
    layer1: List[Tuple[int, int]] = []
    layer2: List[Tuple[int, int]] = []

    # X-side edges
    for cb in range(2):
        for db in range(2):
            for idx, (_, s) in enumerate(A_terms[cb][db]):
                for i in range(m):
                    e = (x_node(cb, i), d_node(db, i + s))
                    all_edges.append(e)
                    if cb == db:
                        layer1.append(e)
                    else:
                        layer2.append(e)
        for idx, (_, s) in enumerate(b_terms):
            for i in range(m):
                e = (x_node(cb, i), d_node(2 + cb, i + s))
                all_edges.append(e)
                layer2.append(e)

    # Z-side edges
    for cb in range(2):
        for idx, (_, s) in enumerate(b_terms):
            for i in range(m):
                e = (z_node(cb, i), d_node(cb, i - s))
                all_edges.append(e)
                layer2.append(e)
        for db in range(2):
            for idx, (_, s) in enumerate(A_terms[db][cb]):
                for i in range(m):
                    e = (z_node(cb, i), d_node(2 + db, i - s))
                    all_edges.append(e)
                    if cb == db:
                        layer1.append(e)
                    else:
                        layer2.append(e)

    # Check exact partition
    total_unique = len(set(all_edges))
    assert len(layer1) + len(layer2) == len(all_edges)
    assert set(layer1).isdisjoint(set(layer2))

    # Max degrees
    def _max_deg(edges: List[Tuple[int, int]]) -> int:
        deg = np.zeros(n_verts, dtype=np.int32)
        for u, v in edges:
            deg[u] += 1
            deg[v] += 1
        return int(np.max(deg)) if n_verts > 0 else 0

    full_deg = _max_deg(all_edges)
    l1_deg = _max_deg(layer1)
    l2_deg = _max_deg(layer2)

    l1_planar = _is_planar_graph_edge_list(n_verts, layer1)
    l2_planar = _is_planar_graph_edge_list(n_verts, layer2)
    full_planar = _is_planar_graph_edge_list(n_verts, all_edges)

    # Exact constructive zero-crossing planar embedding proof for Layer 2:
    # Layer 2 is a disjoint union of circular ladder / prism graphs C_L □ K_2
    # where g = gcd(c, m) and L = 2 * (m // g)!
    # Check edge-by-edge bijection on BOTH components:
    #   Component 1: (X_0, D_2) <-> (Z_1, D_1) linked by A01 (shift b) and -A01^T (-b)
    #   Component 2: (X_1, D_3) <-> (Z_0, D_0) linked by A10 (shift c_s) and -A10^T (-c_s)
    prism_verified = False
    prism_spec = None
    if len(b_terms) == 2 and b_terms[0][1] % m == 0 and len(A_terms[0][1]) == 1 and len(A_terms[1][0]) == 1:
        import math
        c_shift = b_terms[1][1] % m
        g = math.gcd(c_shift, m) if c_shift != 0 else m
        orbit_len = m // g
        L_prism = 2 * orbit_len
        if orbit_len >= 2:
            sh01 = A_terms[0][1][0][1] % m
            sh10 = A_terms[1][0][0][1] % m
            embedded_edges = set()
            ok_prism = True
            for cb_x, db_b, cb_z, db_a, sh in [
                (0, 2, 1, 1, sh01),
                (1, 3, 0, 0, sh10),
            ]:
                used_verts = set()
                for r in range(g):
                    pos: Dict[int, Tuple[int, int]] = {}
                    for k in range(orbit_len):
                        i = (r + k * c_shift) % m
                        j = (i + sh) % m
                        pos[d_node(db_b, i)] = (0, (2 * k) % L_prism)
                        pos[x_node(cb_x, i)] = (0, (2 * k + 1) % L_prism)
                        pos[z_node(cb_z, j)] = (1, (2 * k) % L_prism)
                        pos[d_node(db_a, j)] = (1, (2 * k + 1) % L_prism)
                    if not used_verts.isdisjoint(pos.keys()):
                        ok_prism = False
                        break
                    used_verts.update(pos.keys())
                    for k in range(orbit_len):
                        i = (r + k * c_shift) % m
                        j = (i + sh) % m
                        comp_edges = [
                            (x_node(cb_x, i), d_node(db_b, i)),
                            (x_node(cb_x, i), d_node(db_b, (i + c_shift) % m)),
                            (z_node(cb_z, j), d_node(db_a, j)),
                            (z_node(cb_z, j), d_node(db_a, (j - c_shift) % m)),
                            (x_node(cb_x, i), d_node(db_a, j)),
                            (z_node(cb_z, j), d_node(db_b, i)),
                        ]
                        for u, v in comp_edges:
                            ru, xu = pos[u]
                            rv, xv = pos[v]
                            if ru == rv:
                                if (xu - xv) % L_prism not in (1, L_prism - 1):
                                    ok_prism = False
                            else:
                                if xu != xv:
                                    ok_prism = False
                            embedded_edges.add((u, v))
            if ok_prism and embedded_edges == set(layer2):
                prism_verified = True
                l2_planar = True
                prism_spec = f"{2 * g} disjoint planar prisms C_{L_prism} □ K_2"

    # Thickness lower bound: bipartite planar graphs satisfy E <= 2V - 4.
    bipartite_planar_edge_bound = 2 * n_verts - 4
    full_planar_euler = (total_unique <= bipartite_planar_edge_bound)
    if not full_planar_euler:
        full_planar = False
    if full_planar:
        thickness_exact = 1
        thickness_upper = 1
    elif l1_planar and l2_planar:
        thickness_upper = 2
        thickness_exact = 2 if not full_planar_euler else None
    else:
        thickness_upper = 3
        thickness_exact = None

    return {
        "n_vertices": n_verts,
        "n_edges": total_unique,
        "bipartite_planar_euler_bound": bipartite_planar_edge_bound,
        "max_degree_full": full_deg,
        "layer1_edges": len(layer1),
        "layer2_edges": len(layer2),
        "layer1_max_degree": l1_deg,
        "layer2_max_degree": l2_deg,
        "layer1_planar": l1_planar,
        "layer2_planar": l2_planar,
        "layer2_prism_embedding": prism_spec,
        "layer2_prism_verified": prism_verified,
        "full_planar": full_planar,
        "thickness_upper_bound": thickness_upper,
        "thickness_exact": thickness_exact,
        "is_biplanar": bool(thickness_upper <= 2),
    }
