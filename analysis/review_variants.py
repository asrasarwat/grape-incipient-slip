import os, sys, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
BASE = dict(N_REF=24, CM=0.10, BETA=0.3, GATE=0.5, CONF=0.25)
VARS = [("default", {}), ("c_M 0.067", dict(CM=0.067)), ("c_M 0.133", dict(CM=0.133)),
        ("beta 0.2", dict(BETA=0.2)), ("beta 0.4", dict(BETA=0.4)), ("u_min 0.25", dict(GATE=0.25)),
        ("u_min 0.10", dict(GATE=0.10)), ("T_c 0.10", dict(CONF=0.10)), ("T_c 0.50", dict(CONF=0.50)),
        ("N_ref 12", dict(N_REF=12)), ("N_ref 48", dict(N_REF=48))]
KS = [5.0, 4.0, 3.0, 2.5, 2.0, 1.5]
FZ_MIN, MIN_TAX, BASE_S, MIN_DROP, K_SD, SMOOTH = 1e-3, 8, 5.0, 0.05, 4.0, 5

def to_grid(a, H, W):
    h, w = a.shape[:2]
    return a[np.ix_(np.clip((np.arange(H) * h / H).astype(int), 0, h - 1), np.clip((np.arange(W) * w / W).astype(int), 0, w - 1))]

def finger(z, k, ki, P, hold_name="hold"):
    t, ph = z["t"], z["phase"]
    new, fnew = z["new"][:, ki].astype(bool), z["force_new"][:, ki].astype(bool)
    idx = np.where(new & (ph == hold_name))[0][:P["N_REF"]]
    if len(idx) < 3: return None
    te = t[idx[-1]]
    rf = (ph == hold_name) & fnew & (t <= te)
    if rf.sum() < 1: rf = (ph == hold_name) & (t <= te)
    fl = z[f"{k}_flow"].astype(np.float64); H, W = fl.shape[1:3]
    fz = np.abs(z[k][rf][:, :, :, 2]).mean(0); fmax = fz.max()
    if fmax <= FZ_MIN: return None
    mask = (fz > P["CM"] * fmax) & (fz > FZ_MIN)
    if mask.sum() < MIN_TAX: return None
    fm = to_grid(mask, H, W)
    D0 = fl[idx].mean(0); dDs = fl[idx] - D0
    us = np.median(dDs[:, fm, :], axis=1)
    rows = np.where(new & (t > te))[0]
    dD = fl[rows][:, fm, :] - D0[fm]; u = np.median(dD, axis=1)
    return dict(t=t[rows], umag=np.hypot(u[:, 0], u[:, 1]), dev=np.hypot(dD[:, :, 0] - u[:, None, 0], dD[:, :, 1] - u[:, None, 1]),
                sig_u=float(np.sqrt((us ** 2).sum(1).mean())), sig_tax=float(np.median(np.sqrt((dDs[:, fm, :] ** 2).sum(2).mean(0)))), te=te)

def smin(fgs, k, P):
    vals = []
    for f in fgs:
        tol = np.maximum(P["BETA"] * f["umag"], k * f["sig_tax"]); s = (f["dev"] < tol[:, None]).mean(1)
        s[f["umag"] < max(P["GATE"], k * f["sig_u"])] = 1.0; vals.append(s)
    T = np.unique(np.concatenate([f["t"] for f in fgs])); out = []
    for f, s in zip(fgs, vals):
        i = np.searchsorted(f["t"], T, side="right") - 1; out.append(np.where(i >= 0, s[np.clip(i, 0, None)], np.nan))
    return T, np.nanmin(np.vstack(out), 0)

def alarm(T, s, b0, b1, t0, t1, conf):
    b = s[(T >= b0) & (T < b1)]; b = b[b == b]
    if len(b) < 10: return None
    lim = np.median(b) - max(MIN_DROP, K_SD * np.std(b)); m = (T >= t0) & (T < t1)
    st = pd.Series(s[m]).rolling(SMOOTH, min_periods=SMOOTH).median().values; run = None
    for ti, v in zip(T[m], st):
        if v == v and v < lim:
            run = ti if run is None else run
            if ti - run >= conf: return ti
        else: run = None
    return None

R = pd.read_csv("results.csv")[["trial", "root", "t_loosen", "t_drop"]]
out = []
for n, (_, tr) in enumerate(R.iterrows()):
    try: z = np.load(os.path.join(tr["root"], tr["trial"], "taxels.npz"))
    except Exception as e: print("skip", tr["trial"], e); continue
    tl, td = tr["t_loosen"], tr["t_drop"]; tend = float(z["t"][-1]); t1 = td if td == td else tend
    for vname, ch in VARS:
        P = dict(BASE, **ch)
        fgs = [f for f in (finger(z, "index", 0, P), finger(z, "thumb", 1, P)) if f is not None]
        if not fgs: continue
        tref = max(f["te"] for f in fgs); hd = tl - tref
        for k in (KS if vname == "default" else [5.0, 3.0]):
            T, s = smin(fgs, k, P)
            ta = alarm(T, s, tl - BASE_S, tl, tl, t1, P["CONF"])
            fa = alarm(T, s, tref, tref + hd / 2, tref + hd / 2, tl, P["CONF"]) if hd >= 4 else None
            out.append(dict(trial=tr["trial"], var=vname, k=k, ta=ta, dropped=td == td, t_drop=td, t_loosen=tl,
                            hold_tested=hd >= 4, hold_fa=fa is not None))
    print(f"\r{n + 1}/{len(R)}", end="", flush=True)
print()
V = pd.DataFrame(out); V.to_csv("review_variants.csv", index=False)
lines = []
for (vname, k), g in V.groupby(["var", "k"], sort=False):
    d = g[g.dropped]; lead = d.t_drop - d.ta; w = lead >= 1
    lines.append(f"{vname:11s} k={k:<4} warned {int(w.sum()):3d}/{len(d)}  median warning {lead[w].median():5.1f} s  no-drop alarms {int(g[~g.dropped].ta.notna().sum())}  holding FA {int(g[g.hold_tested].hold_fa.sum())}/{int(g.hold_tested.sum())}")
print("\n".join(lines)); open("review_variants.txt", "w").write("\n".join(lines) + "\n")
try:
    tr0 = sorted(glob.glob("/media/dataset_storage/toy/grape_rg/trial_*"))
    print("regrasp trials found:", len(tr0))
    z = np.load(os.path.join(tr0[0], "taxels.npz")); print("phases:", sorted(set(z["phase"].tolist())), "keys:", list(z.keys()))
except Exception as e:
    print("regrasp check skipped:", e)
print("Wrote review_variants.csv and review_variants.txt")
