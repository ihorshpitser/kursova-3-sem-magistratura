"""
Рисунки: схеми задач, шаблон сусідів, напруження в перерізі для двох тестових задач.
Запуск (після run_experiments.py): python plots.py   ->  figs/*.png
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow
from matplotlib.ticker import FuncFormatter

COMMA = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−"))

os.makedirs("figs", exist_ok=True)
CN = [r"$\sigma_{rr}$", r"$\sigma_{zz}$", r"$\sigma_{rz}$", r"$\sigma_{\varphi\varphi}$"]
meta = json.load(open("meta.json", encoding="utf-8"))

# ---------- схеми задач ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
a = ax[0]
a.add_patch(Rectangle((0.8, 0), 1.2, 1, fill=False, lw=1.5))
for z in np.linspace(0.1, 0.9, 5):
    a.add_patch(FancyArrow(0.6, z, 0.17, 0, width=0.008, head_width=0.04, head_length=0.04, color="r"))
    a.add_patch(FancyArrow(2.22, z, -0.17, 0, width=0.008, head_width=0.04, head_length=0.04, color="b"))
a.text(0.35, 0.5, "$t_r=p$\n(внутр.)", color="r", ha="center", va="center", fontsize=9)
a.text(2.45, 0.5, "$t_r=-p$\n(зовн.)", color="b", ha="center", va="center", fontsize=9)
a.text(1.4, 1.06, "$u_z=0$, $t_r=0$ (або вільна)", ha="center", fontsize=9)
a.text(1.4, -0.12, "$u_z=0$, $t_r=0$", ha="center", fontsize=9)
a.text(1.4, 0.5, "$r_i \\leq r \\leq r_o=2$\n$0\\leq z\\leq 1$", ha="center", va="center", fontsize=9)
a.set_xlim(0, 2.7); a.set_ylim(-0.25, 1.2); a.set_aspect("equal"); a.axis("off")
a.set_title("а) задача типу Ляме", fontsize=10)
b = ax[1]
b.add_patch(Rectangle((22, 0), 11.5, 27, fill=False, lw=1.5))
for z in np.linspace(0, 27, 5):
    b.plot([33.3, 33.7], [z, z], "k-", lw=0.8); b.plot([21.8, 22.2], [z, z], "k-", lw=0.8)
for z in np.linspace(14.2, 19.6, 4):
    b.add_patch(FancyArrow(36.5, z, -2.6, 1.0, width=0.1, head_width=0.7, head_length=0.7, color="r"))
b.plot([33.5, 33.5], [13.5, 20.25], "r-", lw=4)
b.text(37.5, 17, "$|t|=p$,\nкут $\\alpha$", color="r", fontsize=9, va="center")
b.text(27.75, 28.3, "$u_z=0$, $t_r=0$", ha="center", fontsize=9)
b.text(27.75, -2.8, "$u_z=0$, $t_r=0$", ha="center", fontsize=9)
b.text(27.75, 13.5, "$22\\leq r\\leq 33.5$\n$0\\leq z\\leq 27$", ha="center", va="center", fontsize=9)
b.set_xlim(17, 42); b.set_ylim(-5, 31); b.set_aspect("equal"); b.axis("off")
b.set_title("б) задача з частковим навантаженням", fontsize=10)
plt.tight_layout(); plt.savefig("figs/schemes.png", dpi=170); plt.close()

# ---------- шаблон сусідів ----------
fig, a = plt.subplots(figsize=(3.2, 3))
for i, p in enumerate([(-1, 1), (1, 1), (-1, -1), (1, -1)]):
    a.plot([0, p[0]], [0, p[1]], "k-", lw=0.8); a.plot(*p, "bo", ms=9)
    a.text(p[0] + 0.12, p[1] + 0.12, f"$j_{i + 1}$", color="b")
a.plot(0, 0, "rs", ms=11); a.text(0.12, 0.12, "T", color="r")
a.set_xlim(-1.6, 1.6); a.set_ylim(-1.6, 1.6); a.set_aspect("equal")
a.set_xticks([]); a.set_yticks([]); a.set_xlabel("r"); a.set_ylabel("z")
plt.tight_layout(); plt.savefig("figs/stencil4.png", dpi=170); plt.close()

# ---------- напруження в перерізі ----------
P = np.load("results/pred_1.npz")
rho = {int(t): np.linalg.norm(P["sig"][P["task"] == t] - P["F"][P["task"] == t]) /
       np.linalg.norm(P["C"][P["task"] == t] - P["F"][P["task"] == t]) for t in np.unique(P["task"])}
I = np.repeat(np.arange(1, 41), 40); J = np.tile(np.arange(1, 41), 40)
for typ in ["lame", "partial"]:
    ts = sorted([t for t in rho if meta[t]["type"] == typ], key=rho.get)
    t = ts[len(ts) // 2]                                   # задача з медіанним rho
    mt = meta[t]; m = P["task"] == t
    if typ == "partial":
        zc = (mt["z_from"] + mt["z_to"]) / 2
        l = int(np.clip(np.argmin(np.abs(np.arange(42) / 41 * 27 - zc)), 1, 40))
    else:
        l = 20
    row = J == l
    r = mt["r_a"] + I[row] / 41 * (mt["r_b"] - mt["r_a"])
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    for c in range(4):
        a = ax.flat[c]
        a.plot(r, P["F"][m][row, c], "k-", lw=2, label="густа сітка")
        a.plot(r, P["C"][m][row, c], "r.--", lw=0.8, ms=4, label="груба: безпосередньо обчислені")
        a.plot(r, P["S"][m][row, c], "g^:", lw=0.8, ms=3, label="груба: згладжені")
        a.plot(r, P["sig"][m][row, c], "b.-", lw=0.8, ms=4, label="груба: скориговані НМ")
        a.set_title(CN[c] + r" $/S_\sigma$"); a.set_xlabel("$r$, см"); a.grid(alpha=0.3)
        a.xaxis.set_major_formatter(COMMA); a.yaxis.set_major_formatter(COMMA)
        a.legend(fontsize=7, loc="best")
    zz = mt["z_a"] + l / 41 * (mt["z_b"] - mt["z_a"])
    fig.suptitle(f"задача {t}, переріз $z$ = {zz:.3f} см, $\\rho$ = {rho[t]:.3f}".replace(".", ","), fontsize=10)
    plt.tight_layout(); plt.savefig(f"figs/profile_{typ}.png", dpi=150); plt.close()
print("рисунки збережено в figs/")
