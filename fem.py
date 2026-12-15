"""
Метод скінченних елементів для осесиметричної задачі лінійної теорії пружності
на прямокутній області {r_a < r < r_b, z_a < z < z_b} з рівномірною сіткою
білінійних чотирикутних елементів.

Вектор напружень:  [s_rr, s_zz, s_rz, s_phiphi]
Вектор деформацій: [e_rr, e_zz, g_rz, e_phiphi],  g_rz = du_r/dz + du_z/dr
Множник 2*pi в інтегралах скорочується.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# вузли білінійного елемента в локальних координатах (xi, eta)
NODES = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)


def shape(xi, eta):
    """Функції форми N та їх похідні dN/dxi, dN/deta у точках (xi, eta)."""
    xi = np.atleast_1d(np.asarray(xi, float))[:, None]
    eta = np.atleast_1d(np.asarray(eta, float))[:, None]
    a, b = NODES[:, 0][None], NODES[:, 1][None]
    N = (1 + a * xi) * (1 + b * eta) / 4
    dx = a * (1 + b * eta) / 4
    de = b * (1 + a * xi) / 4
    return N, dx, de


def D_matrix(E, nu):
    """Матриця пружності для осесиметричної задачі."""
    c = E / ((1 + nu) * (1 - 2 * nu))
    return c * np.array([[1 - nu, nu, 0, nu],
                         [nu, 1 - nu, 0, nu],
                         [0, 0, (1 - 2 * nu) / 2, 0],
                         [nu, nu, 0, 1 - nu]])


class Mesh:
    """Рівномірна сітка n_r x n_z білінійних елементів на прямокутнику."""

    def __init__(self, r_a, r_b, z_a, z_b, nr, nz):
        self.nr, self.nz = nr, nz
        self.r_a, self.r_b, self.z_a, self.z_b = r_a, r_b, z_a, z_b
        self.hr, self.hz = (r_b - r_a) / nr, (z_b - z_a) / nz
        I, J = np.meshgrid(np.arange(nr + 1), np.arange(nz + 1), indexing="ij")
        idx = np.arange((nr + 1) * (nz + 1)).reshape(nr + 1, nz + 1)
        self.coords = np.stack([r_a + I.ravel() * self.hr, z_a + J.ravel() * self.hz], 1)
        ei, ej = np.meshgrid(np.arange(nr), np.arange(nz), indexing="ij")
        ei, ej = ei.ravel(), ej.ravel()
        self.conn = np.stack([idx[ei, ej], idx[ei + 1, ej], idx[ei + 1, ej + 1], idx[ei, ej + 1]], 1)
        self.grid_idx = idx
        self.e_r0 = r_a + np.repeat(np.arange(nr), nz) * self.hr   # лівий нижній кут елемента
        self.e_z0 = z_a + np.tile(np.arange(nz), nr) * self.hz
        self.n_nodes = self.coords.shape[0]

    def boundary_nodes(self, side):
        g = self.grid_idx
        return {"left": g[0, :], "right": g[-1, :], "bottom": g[:, 0], "top": g[:, -1]}[side]

    def locate(self, r, z):
        """Номер елемента і локальні координати (xi, eta) для точок (r, z)."""
        i = np.clip(((r - self.r_a) / self.hr).astype(int), 0, self.nr - 1)
        j = np.clip(((z - self.z_a) / self.hz).astype(int), 0, self.nz - 1)
        e = i * self.nz + j
        xi = 2 * (r - self.e_r0[e]) / self.hr - 1
        eta = 2 * (z - self.e_z0[e]) / self.hz - 1
        return e, xi, eta


def B_matrices(mesh, xi, eta, elems):
    """Матриці B (n_e, n_pts, 4, 8) у точках (xi, eta) для заданих елементів."""
    N, dx, de = shape(xi, eta)
    dNr = dx * 2 / mesh.hr
    dNz = de * 2 / mesh.hz
    r = mesh.e_r0[elems][:, None] + (np.atleast_1d(xi)[None] + 1) * mesh.hr / 2
    B = np.zeros((len(elems), N.shape[0], 4, 8))
    B[:, :, 0, 0::2] = dNr[None]
    B[:, :, 1, 1::2] = dNz[None]
    B[:, :, 2, 0::2] = dNz[None]
    B[:, :, 2, 1::2] = dNr[None]
    B[:, :, 3, 0::2] = N[None] / r[:, :, None]
    return B, r


def solve(mesh, nu, loads, uz_fixed, E=2.1e5):
    """
    loads    – список (side, z_from, z_to, t_r, t_z): рівномірне поверхневе навантаження
               на частині лівої ('left') або правої ('right') межі;
    uz_fixed – сторони ('top'/'bottom'), на яких u_z = 0.
    Повертає вектор вузлових переміщень d (u_r, u_z почергово) і матрицю D.
    """
    D = D_matrix(E, nu)
    g, w = np.polynomial.legendre.leggauss(2)          # 2x2 точки Гаусса
    XI, ETA = np.meshgrid(g, g, indexing="ij")
    W = np.outer(w, w).ravel()
    elems = np.arange(mesh.conn.shape[0])
    B, r = B_matrices(mesh, XI.ravel(), ETA.ravel(), elems)
    detJ = mesh.hr * mesh.hz / 4
    Ke = np.einsum("epki,kl,eplj,ep,p->eij", B, D, B, r, W * detJ, optimize=True)
    dofs = np.empty((len(elems), 8), int)
    dofs[:, 0::2] = 2 * mesh.conn
    dofs[:, 1::2] = 2 * mesh.conn + 1
    rows = np.repeat(dofs, 8, axis=1).ravel()
    cols = np.tile(dofs, (1, 8)).ravel()
    ndof = 2 * mesh.n_nodes
    K = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsr()

    # вектор навантаження: квадратура з 3 точками на кожному навантаженому ребрі
    F = np.zeros(ndof)
    gx, gw = np.polynomial.legendre.leggauss(3)
    for side, za, zb, tr, tz in loads:
        rr = mesh.r_a if side == "left" else mesh.r_b
        ii = 0 if side == "left" else mesh.nr - 1
        xi_side = -1.0 if side == "left" else 1.0
        for j in range(mesh.nz):
            z0, z1 = mesh.z_a + j * mesh.hz, mesh.z_a + (j + 1) * mesh.hz
            lo, hi = max(z0, za), min(z1, zb)
            if hi <= lo + 1e-12:
                continue
            e = ii * mesh.nz + j
            zq = (lo + hi) / 2 + gx * (hi - lo) / 2
            wq = gw * (hi - lo) / 2
            eta = 2 * (zq - z0) / mesh.hz - 1
            N, _, _ = shape(np.full_like(eta, xi_side), eta)
            fe = (N * (wq * rr)[:, None]).sum(0)
            F[2 * mesh.conn[e]] += fe * tr
            F[2 * mesh.conn[e] + 1] += fe * tz

    fixed = np.unique(np.concatenate([2 * mesh.boundary_nodes(s) + 1 for s in uz_fixed]))
    free = np.setdiff1d(np.arange(ndof), fixed)
    d = np.zeros(ndof)
    d[free] = spla.spsolve(K[free][:, free].tocsc(), F[free])
    return d, D


def stress_direct(mesh, d, D, r, z):
    """Безпосередньо обчислені напруження в точках (r, z): масив (n, 4)."""
    r = np.asarray(r, float); z = np.asarray(z, float)
    e, xi, eta = mesh.locate(r, z)
    N, dx, de = shape(xi, eta)
    dNr, dNz = dx * 2 / mesh.hr, de * 2 / mesh.hz
    ur = d[2 * mesh.conn[e]]
    uz = d[2 * mesh.conn[e] + 1]
    eps = np.stack([(dNr * ur).sum(1), (dNz * uz).sum(1),
                    (dNz * ur).sum(1) + (dNr * uz).sum(1), (N * ur).sum(1) / r], 1)
    return eps @ D.T


def nodal_smoothed(mesh, d, D):
    """Вузлові напруження: обчислені у вузлах кожного елемента й усереднені за елементами вузла."""
    acc = np.zeros((mesh.n_nodes, 4)); cnt = np.zeros(mesh.n_nodes)
    ur, uz = d[2 * mesh.conn], d[2 * mesh.conn + 1]
    for a, (xa, ea) in enumerate(NODES):
        N, dx, de = shape(xa, ea)
        dNr, dNz = dx[0] * 2 / mesh.hr, de[0] * 2 / mesh.hz
        rr = mesh.e_r0 + (xa + 1) * mesh.hr / 2
        eps = np.stack([ur @ dNr, uz @ dNz, ur @ dNz + uz @ dNr, (ur @ N[0]) / rr], 1)
        np.add.at(acc, mesh.conn[:, a], eps @ D.T)
        np.add.at(cnt, mesh.conn[:, a], 1)
    return acc / cnt[:, None]


def stress_smoothed(mesh, nodal, r, z):
    """Згладжені напруження: інтерполяція вузлових значень функціями форми."""
    e, xi, eta = mesh.locate(np.asarray(r, float), np.asarray(z, float))
    N, _, _ = shape(xi, eta)
    return np.einsum("pa,pac->pc", N, nodal[mesh.conn[e]])
