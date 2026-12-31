"""
Implementation of "Deep Quantum Error Correction" (DQEC), AAAI24
@author: Yoni Choukroun, choukroun.yoni@gmail.com
"""
import numpy as np
import torch
from scipy.sparse import hstack, kron, eye, csr_matrix, block_diag
import itertools
import scipy.linalg


class ToricCode:
    '''
    From https://github.com/Krastanov/neural-decoder/
        Lattice:
        X00--Q00--X01--Q01--X02...
         |         |         |
        Q10  Z00  Q11  Z01  Q12
         |         |         |
        X10--Q20--X11--Q21--X12...
         .         .         .
    '''
    def __init__(self, L):
        '''Toric code of ``2 L**2`` physical qubits and distance ``L``.'''
        self.L = L
        self.Xflips = np.zeros((2*L,L), dtype=np.dtype('b')) # qubits where an X error occured
        self.Zflips = np.zeros((2*L,L), dtype=np.dtype('b')) # qubits where a  Z error occured
        self._Xstab = np.empty((L,L), dtype=np.dtype('b'))
        self._Zstab = np.empty((L,L), dtype=np.dtype('b'))

    @property
    def flatXflips2Zstab(self):
        L = self.L
        _flatXflips2Zstab = np.zeros((L**2, 2*L**2), dtype=np.dtype('b'))
        for i, j in itertools.product(range(L),range(L)):
            _flatXflips2Zstab[i*L+j, (2*i  )%(2*L)*L+(j  )%L] = 1
            _flatXflips2Zstab[i*L+j, (2*i+1)%(2*L)*L+(j  )%L] = 1
            _flatXflips2Zstab[i*L+j, (2*i+2)%(2*L)*L+(j  )%L] = 1
            _flatXflips2Zstab[i*L+j, (2*i+1)%(2*L)*L+(j+1)%L] = 1
        return _flatXflips2Zstab

    @property
    def flatZflips2Xstab(self):
        L = self.L
        _flatZflips2Xstab = np.zeros((L**2, 2*L**2), dtype=np.dtype('b'))
        for i, j in itertools.product(range(L),range(L)):
            _flatZflips2Xstab[(i+1)%L*L+(j+1)%L, (2*i+1)%(2*L)*L+(j+1)%L] = 1
            _flatZflips2Xstab[(i+1)%L*L+(j+1)%L, (2*i+2)%(2*L)*L+(j  )%L] = 1
            _flatZflips2Xstab[(i+1)%L*L+(j+1)%L, (2*i+3)%(2*L)*L+(j+1)%L] = 1
            _flatZflips2Xstab[(i+1)%L*L+(j+1)%L, (2*i+2)%(2*L)*L+(j+1)%L] = 1
        return _flatZflips2Xstab

    @property
    def flatXflips2Zerr(self):
        L = self.L
        _flatXflips2Zerr = np.zeros((2, 2*L**2), dtype=np.dtype('b'))
        for k in range(L):
            _flatXflips2Zerr[0, (2*k+1)%(2*L)*L+(0  )%L] = 1
            _flatXflips2Zerr[1, (2*0  )%(2*L)*L+(k  )%L] = 1
        return _flatXflips2Zerr

    @property
    def flatZflips2Xerr(self):
        L = self.L
        _flatZflips2Xerr = np.zeros((2, 2*L**2), dtype=np.dtype('b'))
        for k in range(L):
            _flatZflips2Xerr[0, (2*0+1)%(2*L)*L+(k  )%L] = 1
            _flatZflips2Xerr[1, (2*k  )%(2*L)*L+(0  )%L] = 1
        return _flatZflips2Xerr

    def H(self, Z=True, X=False):
        H = []
        if Z:
            H.append(self.flatXflips2Zstab)
        if X:
            H.append(self.flatZflips2Xstab)
        H = scipy.linalg.block_diag(*H)
        return H

    def E(self, Z=True, X=False):
        E = []
        if Z:
            E.append(self.flatXflips2Zerr)
        if X:
            E.append(self.flatZflips2Xerr)
        E = scipy.linalg.block_diag(*E)
        return E

##########################################################################################

def sign_to_bin(x):
    return 0.5 * (1 - x)

def bin_to_sign(x):
    return 1 - 2 * x

def EbN0_to_std(EbN0, rate):
    snr =  EbN0 + 10. * np.log10(2 * rate)
    return np.sqrt(1. / (10. ** (snr / 10.)))

def BER(x_pred, x_gt):
    return torch.mean((x_pred != x_gt).float()).item()

def FER(x_pred, x_gt):
    return torch.mean(torch.any(x_pred != x_gt, dim=1).float()).item()

#############################################
def Get_toric_Code(L,full_H=False):
    toric = ToricCode(L)
    Hx = toric.H(Z=full_H,X=True)
    logX = toric.E(Z=full_H,X=True)    
    return Hx, logX


##########################################################################################
# GF(2) linear algebra helpers for CSS stabilizer codes
##########################################################################################

def gf2_rref(matrix):
    """Reduced row echelon form over GF(2). Returns (rref_matrix, pivot_columns)."""
    A = (np.array(matrix, dtype=np.uint8) & 1).copy()
    if A.ndim != 2:
        raise ValueError("Ma trận GF(2) phải là mảng 2 chiều.")
    rows, cols = A.shape
    pivots = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
    return A, pivots


def gf2_rank(matrix):
    if matrix.size == 0:
        return 0
    return len(gf2_rref(matrix)[1])


def gf2_nullspace(matrix):
    """Return a basis of ker(matrix) over GF(2) as rows of a uint8 matrix."""
    R, pivots = gf2_rref(matrix)
    n = matrix.shape[1]
    pivot_set = set(pivots)
    free_cols = [c for c in range(n) if c not in pivot_set]
    if not free_cols:
        return np.zeros((0, n), dtype=np.uint8)
    basis = np.zeros((len(free_cols), n), dtype=np.uint8)
    for idx, f in enumerate(free_cols):
        basis[idx, f] = 1
        for row_idx, p in enumerate(pivots):
            if R[row_idx, f]:
                basis[idx, p] = 1
    return basis


def _quotient_basis(subspace_rows, ambient_rows):
    """Select rows from ambient_rows forming a basis of ambient / subspace over GF(2)."""
    n = ambient_rows.shape[1]
    base = (np.array(subspace_rows, dtype=np.uint8) & 1).copy() if len(subspace_rows) else np.zeros((0, n), dtype=np.uint8)
    _, pivots = gf2_rref(base)
    current = base.copy()
    current_rank = len(pivots)
    selected = []
    for vec in ambient_rows:
        candidate = np.vstack([current, vec[None, :]]) if len(current) else vec[None, :]
        new_rank = gf2_rank(candidate)
        if new_rank > current_rank:
            selected.append(vec.copy())
            current = candidate
            current_rank = new_rank
    return np.array(selected, dtype=np.uint8) if selected else np.zeros((0, n), dtype=np.uint8)


def css_logical_operators(Hx, Hz):
    """Compute canonical logical operator bases (Lx, Lz) for a CSS code (Hx, Hz).

    Guarantees over GF(2):
      - Hz @ Lx.T == 0  (Lx commutes with Z stabilizers)
      - Hx @ Lz.T == 0  (Lz commutes with X stabilizers)
      - Lx @ Lz.T == I_k (canonical symplectic pairing)
    """
    Hx = np.array(Hx, dtype=np.uint8) & 1
    Hz = np.array(Hz, dtype=np.uint8) & 1
    if ((Hx @ Hz.T) % 2).any():
        raise ValueError("Ma trận CSS không thỏa điều kiện giao hoán Hx @ Hz.T = 0 (mod 2).")
    ker_Hz = gf2_nullspace(Hz)
    ker_Hx = gf2_nullspace(Hx)
    Lx = _quotient_basis(Hx, ker_Hz)
    Lz = _quotient_basis(Hz, ker_Hx)
    k = Lx.shape[0]
    if Lz.shape[0] != k:
        raise ValueError(f"Số toán tử logic X ({k}) khác Z ({Lz.shape[0]}).")
    if k == 0:
        return Lx, Lz
    # Symplectic Gram-Schmidt over GF(2) so that Lx @ Lz.T == I_k
    Lx = Lx.copy()
    Lz = Lz.copy()
    for i in range(k):
        pivot = None
        for j in range(i, k):
            if int(np.dot(Lx[i], Lz[j]) % 2) == 1:
                pivot = j
                break
        if pivot is None:
            raise ValueError("Không ghép cặp symplectic được giữa Lx và Lz.")
        if pivot != i:
            Lz[[i, pivot]] = Lz[[pivot, i]]
        for j in range(k):
            if j != i and int(np.dot(Lx[j], Lz[i]) % 2) == 1:
                Lx[j] ^= Lx[i]
        for j in range(k):
            if j != i and int(np.dot(Lx[i], Lz[j]) % 2) == 1:
                Lz[j] ^= Lz[i]
    return Lx, Lz


def _pack_css(Hx, Hz, Lx, Lz, full_H=False):
    """Pack CSS matrices into (H, L) matching the Main.py / QECC_Dataset convention.

    - full_H=False (independent noise, single sector): H = Hx, L = Lx.
    - full_H=True  (depolarization noise, [e_X, e_Z]):
        H = block_diag(Hz, Hx), L = block_diag(Lz, Lx).
    """
    Hx = np.array(Hx, dtype=np.uint8) & 1
    Hz = np.array(Hz, dtype=np.uint8) & 1
    Lx = np.array(Lx, dtype=np.uint8) & 1
    Lz = np.array(Lz, dtype=np.uint8) & 1
    if not full_H:
        return Hx, Lx
    H = scipy.linalg.block_diag(Hz, Hx).astype(np.uint8)
    L = scipy.linalg.block_diag(Lz, Lx).astype(np.uint8)
    return H, L


##########################################################################################
# 2. Rotated Surface Code [[d^2, 1, d]] (open boundaries, weight-2 & weight-4 checks)
##########################################################################################

class RotatedSurfaceCode:
    """Standard rotated planar surface code [[d^2, 1, d]] for odd distance d >= 3."""

    def __init__(self, d):
        if d < 3 or d % 2 == 0:
            raise ValueError(f"Rotated Surface Code yêu cầu distance d lẻ >= 3, nhận d={d}.")
        self.d = int(d)
        self.n = self.d * self.d
        self.Hx, self.Hz, self.Lx, self.Lz = self._build()

    def _idx(self, r, c):
        return r * self.d + c

    def _build(self):
        d = self.d
        x_checks = []
        z_checks = []
        # Bulk weight-4 plaquettes (checkerboard coloring)
        for r in range(d - 1):
            for c in range(d - 1):
                qubits = [self._idx(r, c), self._idx(r, c + 1),
                          self._idx(r + 1, c), self._idx(r + 1, c + 1)]
                if (r + c) % 2 == 0:
                    z_checks.append(qubits)
                else:
                    x_checks.append(qubits)
        # Boundary weight-2 X-checks (top & bottom)
        for c in range(0, d - 1, 2):
            x_checks.append([self._idx(0, c), self._idx(0, c + 1)])
        for c in range(1, d - 1, 2):
            x_checks.append([self._idx(d - 1, c), self._idx(d - 1, c + 1)])
        # Boundary weight-2 Z-checks (left & right)
        for r in range(1, d - 1, 2):
            z_checks.append([self._idx(r, 0), self._idx(r + 1, 0)])
        for r in range(0, d - 1, 2):
            z_checks.append([self._idx(r, d - 1), self._idx(r + 1, d - 1)])

        Hx = np.zeros((len(x_checks), self.n), dtype=np.uint8)
        for i, qs in enumerate(x_checks):
            Hx[i, qs] = 1
        Hz = np.zeros((len(z_checks), self.n), dtype=np.uint8)
        for i, qs in enumerate(z_checks):
            Hz[i, qs] = 1

        # Logical X along left column (c=0), logical Z along top row (r=0)
        Lx = np.zeros((1, self.n), dtype=np.uint8)
        for r in range(d):
            Lx[0, self._idx(r, 0)] = 1
        Lz = np.zeros((1, self.n), dtype=np.uint8)
        for c in range(d):
            Lz[0, self._idx(0, c)] = 1
        return Hx, Hz, Lx, Lz


def Get_surface_Code(d, full_H=False):
    code = RotatedSurfaceCode(d)
    return _pack_css(code.Hx, code.Hz, code.Lx, code.Lz, full_H=full_H)


##########################################################################################
# 3. Triangular 6.6.6 Color Code [[(3d^2+1)/4, 1, d]] (self-dual CSS, weight-4 & weight-6)
##########################################################################################

class ColorCode666:
    """2D triangular 6.6.6 color code [[(3d^2+1)/4, 1, d]] for odd distance d >= 3.

    d=3 -> [[7, 1, 3]] (Steane code), d=5 -> [[19, 1, 5]], d=7 -> [[37, 1, 7]].
    Self-dual CSS: Hx = Hz, Lx = Lz. Each bulk qubit participates in 3 checks (hypergraph).
    """

    def __init__(self, d):
        if d < 3 or d % 2 == 0:
            raise ValueError(f"Triangular Color Code yêu cầu distance d lẻ >= 3, nhận d={d}.")
        self.d = int(d)
        self.Hx, self.Hz, self.Lx, self.Lz = self._build()
        self.n = self.Hx.shape[1]

    def _build(self):
        N = (3 * (self.d - 1)) // 2
        qubits = []
        faces = []
        for x in range(N + 1):
            for y in range(N + 1 - x):
                if (x - y) % 3 == 1:
                    faces.append((x, y))
                else:
                    qubits.append((x, y))
        q_idx = {pt: i for i, pt in enumerate(qubits)}
        neighbors = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
        H = np.zeros((len(faces), len(qubits)), dtype=np.uint8)
        for fi, (fx, fy) in enumerate(faces):
            for dx, dy in neighbors:
                pt = (fx + dx, fy + dy)
                if pt in q_idx:
                    H[fi, q_idx[pt]] = 1
        L = np.zeros((1, len(qubits)), dtype=np.uint8)
        for i, (_, y) in enumerate(qubits):
            if y == 0:
                L[0, i] = 1
        return H, H.copy(), L, L.copy()


def Get_color_Code(d, full_H=False):
    code = ColorCode666(d)
    return _pack_css(code.Hx, code.Hz, code.Lx, code.Lz, full_H=full_H)


##########################################################################################
# 4. Bivariate Bicycle (BB) qLDPC Codes (Bravyi et al., Nature 2024 + small presets)
##########################################################################################

BB_PRESETS = {
    # n: (l, m, a_terms, b_terms, k_expected, d_expected)
    18: (3, 3, (('x', 1), ('y', 0), ('y', 1)), (('y', 2), ('x', 0), ('x', 2)), 4, 4),
    36: (6, 3, (('x', 3), ('y', 1), ('y', 2)), (('y', 1), ('x', 1), ('x', 3)), 4, 4),
    72: (6, 6, (('x', 3), ('y', 1), ('y', 2)), (('y', 3), ('x', 1), ('x', 2)), 12, 6),
    90: (15, 3, (('x', 9), ('y', 1), ('y', 2)), (('x', 0), ('x', 2), ('x', 7)), 8, 10),
    108: (9, 6, (('x', 3), ('y', 1), ('y', 2)), (('y', 3), ('x', 1), ('x', 2)), 8, 10),
    144: (12, 6, (('x', 3), ('y', 1), ('y', 2)), (('y', 3), ('x', 1), ('x', 2)), 12, 12),
}


def _cyclic_shift(size):
    S = np.zeros((size, size), dtype=np.uint8)
    for i in range(size):
        S[i, (i + 1) % size] = 1
    return S


class BivariateBicycleCode:
    """Bivariate Bicycle qLDPC code [[n, k, d]] with weight-6 checks and degree-3 qubits."""

    def __init__(self, n):
        n = int(n)
        if n not in BB_PRESETS:
            supported = ', '.join(str(k) for k in sorted(BB_PRESETS))
            raise ValueError(f"BB qLDPC hiện hỗ trợ code_L (n) trong {{{supported}}}, nhận {n}.")
        self.n = n
        self.l, self.m, self.a_terms, self.b_terms, self.k, self.d = BB_PRESETS[n]
        self.Hx, self.Hz, self.Lx, self.Lz = self._build()

    def _build(self):
        l, m = self.l, self.m
        x = np.kron(_cyclic_shift(l), np.eye(m, dtype=np.uint8))
        y = np.kron(np.eye(l, dtype=np.uint8), _cyclic_shift(m))

        def eval_poly(terms):
            M = np.zeros((l * m, l * m), dtype=np.uint8)
            for var, power in terms:
                base = x if var == 'x' else y
                M ^= (np.linalg.matrix_power(base, power).astype(np.uint8) & 1)
            return M

        A = eval_poly(self.a_terms)
        B = eval_poly(self.b_terms)
        Hx = np.hstack([A, B]).astype(np.uint8) & 1
        Hz = np.hstack([B.T, A.T]).astype(np.uint8) & 1
        Lx, Lz = css_logical_operators(Hx, Hz)
        return Hx, Hz, Lx, Lz


def Get_bb_Code(n, full_H=False):
    code = BivariateBicycleCode(n)
    return _pack_css(code.Hx, code.Hz, code.Lx, code.Lz, full_H=full_H)


##########################################################################################
# Unified Stabilizer Code Registry
##########################################################################################

CODE_FAMILIES = ('toric', 'surface', 'color', 'bb')


def get_css_matrices(code_type, code_L):
    """Return (Hx, Hz, Lx, Lz) as uint8 arrays for any supported stabilizer code family."""
    if code_type == 'toric':
        toric = ToricCode(code_L)
        return (
            toric.flatZflips2Xstab.astype(np.uint8),
            toric.flatXflips2Zstab.astype(np.uint8),
            toric.flatZflips2Xerr.astype(np.uint8),
            toric.flatXflips2Zerr.astype(np.uint8),
        )
    if code_type == 'surface':
        c = RotatedSurfaceCode(code_L)
        return c.Hx, c.Hz, c.Lx, c.Lz
    if code_type == 'color':
        c = ColorCode666(code_L)
        return c.Hx, c.Hz, c.Lx, c.Lz
    if code_type == 'bb':
        c = BivariateBicycleCode(code_L)
        return c.Hx, c.Hz, c.Lx, c.Lz
    raise ValueError(f"Họ mã stabilizer chưa hỗ trợ: {code_type}. Chọn trong {CODE_FAMILIES}.")


def get_stabilizer_code(code_type, code_L, full_H=False):
    """Unified dispatcher returning (H, L) for Main.py and qec_benchmark.py."""
    if code_type == 'toric':
        return Get_toric_Code(code_L, full_H=full_H)
    if code_type == 'surface':
        return Get_surface_Code(code_L, full_H=full_H)
    if code_type == 'color':
        return Get_color_Code(code_L, full_H=full_H)
    if code_type == 'bb':
        return Get_bb_Code(code_L, full_H=full_H)
    raise ValueError(f"Họ mã stabilizer chưa hỗ trợ: {code_type}. Chọn trong {CODE_FAMILIES}.")


def supports_mwpm(H):
    """Standard PyMatching MWPM requires every error column to touch at most 2 checks."""
    H_bin = (np.asarray(H) > 0).astype(np.uint8)
    return int(H_bin.sum(axis=0).max()) <= 2


def describe_code(code_type, code_L, full_H=False):
    H, L = get_stabilizer_code(code_type, code_L, full_H=full_H)
    H_bin = (np.asarray(H) > 0).astype(np.uint8)
    return dict(
        code_type=code_type,
        code_L=int(code_L),
        full_H=bool(full_H),
        num_error_bits=int(H_bin.shape[1]),
        num_checks=int(H_bin.shape[0]),
        num_logicals=int(L.shape[0]),
        check_weights=sorted(int(x) for x in np.unique(H_bin.sum(axis=1))),
        qubit_degrees=sorted(int(x) for x in np.unique(H_bin.sum(axis=0))),
        mwpm_supported=supports_mwpm(H_bin),
    )


#############################################
if __name__ == "__main__":
    for family, sizes in [('toric', [4, 6]), ('surface', [3, 5, 7]), ('color', [3, 5, 7]), ('bb', [18, 36, 72])]:
        for s in sizes:
            info = describe_code(family, s, full_H=False)
            print(f"{family}({s}): {info}")
