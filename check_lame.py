"""
Перевірка МСЕ на задачі Ляме (плоска деформація, внутрішній тиск):
максимальна похибка напружень у 40x40 внутрішніх точках, віднесена до тиску.
Запуск: python check_lame.py
"""
import numpy as np
from fem import Mesh, solve, stress_direct, nodal_smoothed, stress_smoothed

ri, ro, p, nu = 1.0, 2.0, 0.01, 0.3


def exact(r):
    A = p * ri**2 / (ro**2 - ri**2)
    B = p * ri**2 * ro**2 / (ro**2 - ri**2)
    srr, spp = A - B / r**2, A + B / r**2
    return np.stack([srr, nu * (srr + spp), 0 * r, spp], 1)


k = np.arange(1, 41) / 41
R, Z = np.meshgrid(ri + k * (ro - ri), k, indexing="ij")
R, Z = R.ravel(), Z.ravel()
ex = exact(R)
print(" n x n   | пряме   | згладжене")
for n in [4, 16, 64, 128, 256]:
    m = Mesh(ri, ro, 0, 1, n, n)
    d, D = solve(m, nu, [("left", 0, 1, p, 0)], ["top", "bottom"])
    sc = stress_direct(m, d, D, R, Z)
    ss = stress_smoothed(m, nodal_smoothed(m, d, D), R, Z)
    print(f"{n:3d}x{n:<4d} | {np.abs(sc - ex).max() / p:.5f} | {np.abs(ss - ex).max() / p:.5f}")
