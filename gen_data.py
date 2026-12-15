"""
Формування набору даних: 100 задач типу Ляме + 100 задач з частковим навантаженням.
Кожну задачу розв'язано на грубій (4x4) і густій (256x256) сітці.
Напруження зберігаються в точках рівномірної сітки 42x42:
  C – безпосередньо обчислені на грубій сітці,
  S – згладжені на грубій сітці,
  F – згладжені на густій сітці (еталон).
Запуск: python gen_data.py   ->  data.npz, meta.json
"""
import json, time
import numpy as np
from fem import Mesh, solve, stress_direct, nodal_smoothed, stress_smoothed

N_COARSE, N_FINE = 4, 256
P = 0.01          # 10 кПа = 0.01 МПа
E = 2.1e5         # МПа
rng = np.random.default_rng(42)


def lame_tasks():
    T = []
    for ratio in [0.40, 0.50, 0.60, 0.65, 0.80]:
        for nu in [0.20, 0.25, 0.30, 0.375, 0.45]:
            for load in ["inner", "outer"]:
                for bc in ["both", "bottom"]:
                    ro = 2.0
                    loads = [("left", 0, 1, P, 0)] if load == "inner" else [("right", 0, 1, -P, 0)]
                    T.append(dict(type="lame", r_a=ratio * ro, r_b=ro, z_a=0.0, z_b=1.0, nu=nu,
                                  loads=loads, uz_fixed=["top", "bottom"] if bc == "both" else ["bottom"],
                                  info=dict(ratio=ratio, load=load, bc=bc)))
    return T


def balanced(values, n):
    """n значень, кожне трапляється однакову (±1) кількість разів, у випадковому порядку."""
    out = [values[i % len(values)] for i in range(n)]
    rng.shuffle(out)
    return out


def partial_tasks():
    z_nodes = np.linspace(0, 27, N_COARSE + 1)
    segs = [(z_nodes[i], z_nodes[j]) for i in range(N_COARSE + 1) for j in range(i + 1, N_COARSE + 1)]
    alphas = balanced(list(range(0, 360, 30)), 100)
    sides = balanced(["left", "right"], 100)
    seg = balanced(list(range(len(segs))), 100)
    nus = []
    for _ in range(2):                         # дві групи по 50 задач
        edges = np.linspace(0.2, 0.45, 11)
        for a, b in zip(edges[:-1], edges[1:]):
            w = b - a
            nus += list(rng.uniform(a + 0.15 * w, b - 0.15 * w, 5))
    T = []
    for k in range(100):
        a = np.deg2rad(alphas[k])
        za, zb = segs[seg[k]]
        T.append(dict(type="partial", r_a=22.0, r_b=33.5, z_a=0.0, z_b=27.0, nu=float(nus[k]),
                      loads=[(sides[k], za, zb, P * np.cos(a), P * np.sin(a))],
                      uz_fixed=["top", "bottom"],
                      info=dict(alpha=alphas[k], side=sides[k], z_from=za, z_to=zb)))
    return T


if __name__ == "__main__":
    tasks = lame_tasks() + partial_tasks()
    k = np.arange(42) / 41
    out = {"C": [], "S": [], "F": []}
    t_all = time.time()
    for i, t in enumerate(tasks):
        R, Z = np.meshgrid(t["r_a"] + k * (t["r_b"] - t["r_a"]),
                           t["z_a"] + k * (t["z_b"] - t["z_a"]), indexing="ij")
        r, z = R.ravel(), Z.ravel()
        res = {}
        for name, n in [("coarse", N_COARSE), ("fine", N_FINE)]:
            m = Mesh(t["r_a"], t["r_b"], t["z_a"], t["z_b"], n, n)
            d, D = solve(m, t["nu"], t["loads"], t["uz_fixed"], E=E)
            nod = nodal_smoothed(m, d, D)
            res[name] = (stress_direct(m, d, D, r, z), stress_smoothed(m, nod, r, z))
        out["C"].append(res["coarse"][0].reshape(42, 42, 4))
        out["S"].append(res["coarse"][1].reshape(42, 42, 4))
        out["F"].append(res["fine"][1].reshape(42, 42, 4))
        if i % 20 == 0:
            print(f"{i}/200, {time.time() - t_all:.0f} с", flush=True)

    meta = [dict(type=t["type"], nu=t["nu"], r_a=t["r_a"], r_b=t["r_b"], z_a=t["z_a"], z_b=t["z_b"],
                 uz_fixed=t["uz_fixed"], **t["info"]) for t in tasks]
    np.savez_compressed("data.npz", **{k_: np.array(v) for k_, v in out.items()},
                        S_sigma=np.full(len(tasks), P))
    json.dump(meta, open("meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0, default=float)
    print(f"готово за {time.time() - t_all:.0f} с")
