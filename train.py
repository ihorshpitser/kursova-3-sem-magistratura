"""
Ознаки, багатошаровий перцептрон, навчання та метрики.
"""
import json, time
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(2)
NEIGHBORS = [(-1, 1), (1, 1), (-1, -1), (1, -1)]   # чотири діагональні сусіди (dr, dz)


def load():
    Z = np.load("data.npz")
    D = {k: Z[k] for k in Z.files}
    meta = json.load(open("meta.json", encoding="utf-8"))
    return D, meta


def split_tasks(meta, seed=0):
    """Поділ за задачами 70/15/15 окремо для кожного типу задач."""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for typ in ["lame", "partial"]:
        ids = np.array([i for i, m in enumerate(meta) if m["type"] == typ])
        rng.shuffle(ids)
        n = len(ids)
        tr += list(ids[:int(0.7 * n)]); va += list(ids[int(0.7 * n):int(0.85 * n)]); te += list(ids[int(0.85 * n):])
    return np.array(tr), np.array(va), np.array(te)


def features(D, ids, diff_src="C", out_src="C"):
    """
    Вхід:  e_i = (S_i - C_i)/S_sigma для цільової точки та 4 сусідів;
           d_j = (X_j - X_T)/S_sigma, де X = C (безпосередньо обчислені) або S (згладжені).
    Вихід: y = (F_T - B_T)/S_sigma, де B = C або S – напруження, до яких додається поправка.
    Цільові точки – внутрішні точки сітки 42x42.
    """
    X, Y, base, F, task = [], [], [], [], []
    I, J = np.meshgrid(np.arange(1, 41), np.arange(1, 41), indexing="ij")
    I, J = I.ravel(), J.ravel()
    for t in ids:
        C, S, Fi, s = D["C"][t], D["S"][t], D["F"][t], D["S_sigma"][t]
        Xs = {"C": C, "S": S}[diff_src]
        e = [(S[I, J] - C[I, J]) / s] + [(S[I + a, J + b] - C[I + a, J + b]) / s for a, b in NEIGHBORS]
        d = [(Xs[I + a, J + b] - Xs[I, J]) / s for a, b in NEIGHBORS]
        X.append(np.hstack(e + d))
        B = {"C": C, "S": S}[out_src][I, J]
        Y.append((Fi[I, J] - B) / s)
        base.append(B / s); F.append(Fi[I, J] / s); task.append(np.full(len(I), t))
    return (np.vstack(X).astype(np.float32), np.vstack(Y).astype(np.float32),
            np.vstack(base), np.vstack(F), np.concatenate(task))


class MLP(nn.Module):
    def __init__(self, n_in, hidden=(256, 256, 128), n_out=4):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.Tanh()]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_model(Xtr, Ytr, Xva, Yva, seed=0, lr=1e-3, batch=4096, max_epochs=300,
                patience=25, weight_decay=1e-6):
    torch.manual_seed(seed); np.random.seed(seed)
    mx, sx = Xtr.mean(0), Xtr.std(0) + 1e-12
    my, sy = Ytr.mean(0), Ytr.std(0) + 1e-12
    xt = torch.from_numpy((Xtr - mx) / sx); yt = torch.from_numpy((Ytr - my) / sy)
    xv = torch.from_numpy((Xva - mx) / sx); yv = torch.from_numpy((Yva - my) / sy)
    model = MLP(Xtr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, wait, hist = np.inf, None, 0, []
    n = len(xt)
    t0 = time.time()
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n)
        tot = 0.0
        for k in range(0, n, batch):
            idx = perm[k:k + batch]
            opt.zero_grad()
            loss = ((model(xt[idx]) - yt[idx]) ** 2).mean()
            loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vl = ((model(xv) - yv) ** 2).mean().item()
        hist.append((tot / n, vl))
        if vl < best - 1e-7:
            best, wait = vl, 0
            best_state = {k_: v.clone() for k_, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()

    def predict(X):
        with torch.no_grad():
            out = model(torch.from_numpy(((X - mx) / sx).astype(np.float32))).numpy()
        return out * sy + my
    return predict, dict(epochs=len(hist), time=time.time() - t0, hist=hist)


def metrics(sig, F, C, task, meta):
    """Метрики відносно напружень густої сітки F; початкова різниця – для C."""
    before, after = C - F, sig - F
    nb, na = np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1)
    res = dict(delta=(1 - np.linalg.norm(after) / np.linalg.norm(before)) * 100,
               w_points=np.mean(na > nb + 1e-14) * 100)
    rho = [np.linalg.norm(after[task == t]) / np.linalg.norm(before[task == t]) for t in np.unique(task)]
    res["w_cases"] = int(np.sum(np.array(rho) > 1)); res["n_cases"] = len(rho); res["rho_max"] = float(max(rho))
    for typ in ["lame", "partial"]:
        m = np.array([meta[t]["type"] == typ for t in task])
        res[f"delta_{typ}"] = (1 - np.linalg.norm(after[m]) / np.linalg.norm(before[m])) * 100
        res[f"w_points_{typ}"] = np.mean(na[m] > nb[m] + 1e-14) * 100
    return res
