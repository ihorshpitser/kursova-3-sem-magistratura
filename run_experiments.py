"""
Навчання та оцінювання чотирьох варіантів мережі (по 3 навчання кожен).
  варіант 1: різниці між сусідами й поправка – за безпосередньо обчисленими напруженнями
  варіант 2: різниці – за згладженими, поправка – до безпосередньо обчислених
  варіант 3: різниці – за безпосередньо обчисленими, поправка – до згладжених
  варіант 4: різниці й поправка – за згладженими
Запуск: python run_experiments.py   ->  results/results.json, results/pred_1.npz
"""
import os, json, time
import numpy as np
from train import load, split_tasks, features, train_model, metrics

VARIANTS = {"1": ("C", "C"), "2": ("S", "C"), "3": ("C", "S"), "4": ("S", "S")}
N_SEEDS = 3
os.makedirs("results", exist_ok=True)

D, meta = load()
tr, va, te = split_tasks(meta)
_, _, Cte, Fte, task = features(D, te, "C", "C")
_, _, Ste, _, _ = features(D, te, "C", "S")
ALL = {"smoothing": metrics(Ste, Fte, Cte, task, meta)}
print("згладжування: delta=%.2f w_points=%.2f" % (ALL["smoothing"]["delta"], ALL["smoothing"]["w_points"]))

for key, (diff, out) in VARIANTS.items():
    Xtr, Ytr, *_ = features(D, tr, diff, out)
    Xva, Yva, *_ = features(D, va, diff, out)
    Xte, Yte, Bte, Fte, task = features(D, te, diff, out)
    runs = []
    for seed in range(N_SEEDS):
        predict, info = train_model(Xtr, Ytr, Xva, Yva, seed=seed)
        sig = Bte + predict(Xte)
        m = metrics(sig, Fte, Cte, task, meta)
        m.update(epochs=info["epochs"], train_time=info["time"])
        runs.append(m)
        print(f"варіант {key}, навчання {seed}: delta={m['delta']:.2f} w_points={m['w_points']:.2f} "
              f"w_cases={m['w_cases']}/{m['n_cases']} епох={m['epochs']} {info['time']:.0f} с", flush=True)
        if key == "1" and seed == 0:
            np.savez_compressed("results/pred_1.npz", sig=sig, F=Fte, C=Cte, S=Ste, task=task)
    ALL[key] = runs
    json.dump(ALL, open("results/results.json", "w", encoding="utf-8"), ensure_ascii=False, default=float)

print("\nПідсумок (середнє ± ст. відхилення):")
for key in VARIANTS:
    d = [r["delta"] for r in ALL[key]]; w = [r["w_points"] for r in ALL[key]]
    print(f"варіант {key}: delta = {np.mean(d):.2f} ± {np.std(d):.2f}, w_points = {np.mean(w):.2f} ± {np.std(w):.2f}")
