import os, numpy as np, pandas as pd
exec(open("review_variants.py").read().split('R = pd.read_csv')[0])
RG = pd.read_csv("regrasp_summary.csv"); ROOT = "/media/dataset_storage/toy/grape_rg"
rows = []
for _, r in RG.iterrows():
    try: z = np.load(os.path.join(ROOT, r["trial"], "taxels.npz"))
    except Exception as e: print("skip", r["trial"], e); continue
    t, ph = z["t"], z["phase"]
    tl = float(t[np.argmax(ph == "loosen")]); trg = float(t[np.argmax(ph == "regrasp")]) if (ph == "regrasp").any() else float(t[-1])
    rec = dict(trial=r["trial"], t_online=r["t_alarm"], t_loosen=tl, t_regrasp=trg)
    for nref in (24, 12, 48):
        P = dict(BASE, N_REF=nref)
        fgs = [f for f in (finger(z, "index", 0, P), finger(z, "thumb", 1, P)) if f is not None]
        for k in (5.0, 3.0):
            ta = None
            if fgs:
                T, s = smin(fgs, k, P); ta = alarm(T, s, tl - BASE_S, tl, tl, trg + 0.5, P["CONF"])
            rec[f"ta{int(k)}_n{nref}"] = ta
    rows.append(rec)
X = pd.DataFrame(rows); X.to_csv("rg_check.csv", index=False)
print("trials", len(X), "| online alarm vs regrasp start: median", round((X.t_regrasp - X.t_online).median(), 3), "s")
for c in [c for c in X.columns if c.startswith("ta")]:
    d = (X[c] - X.t_online); fired = X[c].notna(); before = fired & (X[c] <= X.t_regrasp)
    print(f"{c:9s} fired before regrasp {int(before.sum())}/{len(X)}; |diff to online| <=0.1 s {int((d.abs() <= .1).sum())}, <=0.5 s {int((d.abs() <= .5).sum())}; median diff {d.median():+.2f} s")
