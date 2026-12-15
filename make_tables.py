"""
Таблиці результатів (виводяться в консоль).
Запуск (після run_experiments.py): python make_tables.py
"""
import json
import numpy as np

R = json.load(open("results/results.json", encoding="utf-8"))


def ms(key, f, nd=2):
    v = [r[f] for r in R[key]]
    return f"{np.mean(v):.{nd}f} ± {np.std(v):.{nd}f}"


s = R["smoothing"]
print("Загальні результати (варіант 1 і згладжування)")
print(f"  НМ:           delta = {ms('1', 'delta')}, w_points = {ms('1', 'w_points')}, "
      f"w_cases = {[r['w_cases'] for r in R['1']]}, rho_max = {ms('1', 'rho_max', 4)}")
print(f"  згладжування: delta = {s['delta']:6.2f}, w_points = {s['w_points']:6.2f}, "
      f"w_cases = {s['w_cases']}, rho_max = {s['rho_max']:.4f}")
print("\nЗа типами задач (delta, w_points)")
for typ, name in [("lame", "Ляме"), ("partial", "часткове навантаження")]:
    print(f"  {name}: НМ {ms('1', 'delta_' + typ)} / {ms('1', 'w_points_' + typ)};  "
          f"згладжування {s['delta_' + typ]:.2f} / {s['w_points_' + typ]:.2f}")
print("\nПорівняння варіантів")
print("  варіант | delta          | w_points       | delta Ляме     | delta часткове")
for k in ["1", "2", "3", "4"]:
    print(f"  {k}       | {ms(k, 'delta')} | {ms(k, 'w_points')} | {ms(k, 'delta_lame')} | {ms(k, 'delta_partial')}")
