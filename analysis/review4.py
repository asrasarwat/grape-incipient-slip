import os, sys, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
exec(open("review_variants.py").read().split('R = pd.read_csv')[0])
P = dict(BASE); XS = np.round(np.arange(0.30, 0.951, 0.01), 2)
say_lines = []
def say(s): print(s, flush=True); say_lines.append(s)
def first_run(T, below, t0, t1, conf=0.25):
    m = (T >= t0) & (T < t1); idx = np.where(m)[0]
    if not len(idx): return None
    b = below[idx]; tt = T[idx]; start = None
    for j in range(len(b)):
        if b[j]:
            start = tt[j] if start is None else start
            if tt[j] - start >= conf: return float(tt[j])
        else: start = None
    return None
def alarm_up(T, s, b0, b1, t0, t1, K, conf=0.25):
    b = s[(T >= b0) & (T < b1)]; b = b[b == b]
    if len(b) < 10: return None
    lim = np.median(b) + K * np.std(b)
    st = pd.Series(s).rolling(SMOOTH, min_periods=SMOOTH).median().values
    return first_run(T, st > lim, t0, t1, conf)
R = pd.read_csv("results.csv")[["trial", "root", "t_loosen", "t_drop"]]
rows = []
for n, (_, tr) in enumerate(R.iterrows()):
    try: z = np.load(os.path.join(tr["root"], tr["trial"], "taxels.npz"))
    except Exception as e: print("skip", tr["trial"], e); continue
    t, ph = z["t"], z["phase"]; tl, td = tr["t_loosen"], tr["t_drop"]; t1 = td if td == td else float(t[-1])
    fr = z["force_new"].astype(bool).any(1)
    Fz = [np.abs(z[k][:, :, :, 2]).sum((1, 2)) for k in ("index", "thumb")]
    T = t[fr]; fsum = (Fz[0] + Fz[1])[fr]
    new0 = np.where(z["new"][:, 0].astype(bool) & (ph == "hold"))[0][:P["N_REF"]]
    hs = float(t[new0[-1]]) if len(new0) else float("nan"); tested = (tl - hs) >= 4.0
    f0 = np.median(fsum[(T >= tl - 2) & (T < tl)])
    r = pd.Series(fsum / f0).rolling(SMOOTH, min_periods=SMOOTH).median().values
    rec = dict(trial=tr["trial"], dropped=td == td, t_loosen=tl, t_drop=td, hold_tested=tested)
    if tested:
        mid = (hs + tl) / 2; fh = np.median(fsum[(T >= hs) & (T < mid)])
        rh = pd.Series(fsum / fh).rolling(SMOOTH, min_periods=SMOOTH).median().values
    for X in XS:
        rec[f"tF{int(round(X * 100))}"] = first_run(T, r < X, tl, t1)
        if tested: rec[f"faF{int(round(X * 100))}"] = first_run(T, rh < X, mid, tl) is not None
    win = max(3, int(round(0.33 / np.median(np.diff(T)))))
    rate = np.gradient(pd.Series(fsum).rolling(win, min_periods=1).mean().values, T)
    sns = []
    for ki, k in enumerate(("index", "thumb")):
        fk = z["force_new"][:, ki].astype(bool); Fk = z[k][fk]
        sns.append((t[fk], np.hypot(Fk[..., 0].sum((1, 2)), Fk[..., 1].sum((1, 2))) / np.maximum(np.abs(Fk[..., 2]).sum((1, 2)), 1e-6)))
    for K in (3.0, 4.0):
        a = [alarm_up(tk, sk, tl - BASE_S, tl, tl, t1, K) for tk, sk in sns]; a = [x for x in a if x is not None]
        rec[f"ta_sn{int(K)}"] = min(a) if a else None
        rec[f"ta_fr{int(K)}"] = alarm_up(T, -rate, tl - BASE_S, tl, tl, t1, K)
        if tested:
            a = [alarm_up(tk, sk, hs, mid, mid, tl, K) for tk, sk in sns]
            rec[f"fa_sn{int(K)}"] = any(x is not None for x in a)
            rec[f"fa_fr{int(K)}"] = alarm_up(T, -rate, hs, mid, mid, tl, K) is not None
    rows.append(rec); print(f"{n + 1}/{len(R)}", end="\r", flush=True)
A = pd.DataFrame(rows); A.to_csv("review4_force_rule.csv", index=False)
dr = A[A.dropped]; h = A[A.hold_tested]
say(f"\nForce-fraction rule ({len(A)} trials, {len(dr)} drops, {len(h)} holding tests): X, warned>=1 s, holding FA, no-drop alarms")
for X in (0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.5):
    c = f"tF{int(round(X * 100))}"; w = (dr.t_drop - dr[c]) >= 1
    say(f"  X={X:.2f}: warned {int(w.sum())}/{len(dr)}  holding FA {int(h[c.replace('tF', 'faF')].sum())}/{len(h)}  no-drop alarms {int(A[~A.dropped][c].notna().sum())}")
for key, lab in (("sn", "shear/normal"), ("fr", "force rate")):
    for K in (3, 4):
        c = f"ta_{key}{K}"; w = (dr.t_drop - dr[c]) >= 1
        say(f"  {lab} K={K}: warned {int(w.sum())}/{len(dr)}  holding FA {int(h[f'fa_{key}{K}'].sum())}/{len(h)}")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    TR = "trial_20261128_180853"; r_ = R.set_index("trial").loc[TR]; z = np.load(os.path.join(r_["root"], TR, "taxels.npz"))
    tl, td = r_["t_loosen"], r_["t_drop"]; fgs = [f for f in (finger(z, "index", 0, P), finger(z, "thumb", 1, P)) if f is not None]
    T, s = smin(fgs, 3.0, P); ta = alarm(T, s, tl - BASE_S, tl, tl, td, P["CONF"])
    b = s[(T >= tl - BASE_S) & (T < tl)]; lim = np.median(b) - max(MIN_DROP, K_SD * np.std(b))
    tt = z["t"]; fs = np.abs(z["index"][:, :, :, 2]).sum((1, 2)) + np.abs(z["thumb"][:, :, :, 2]).sum((1, 2))
    fn = pd.Series(fs / np.median(fs[(tt >= tl - 2) & (tt < tl)])).rolling(9, center=True, min_periods=1).median().values
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 600})
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 2.9), sharex=True, gridspec_kw={"hspace": 0.12})
    w = (tt >= tl - 6) & (tt <= td + 2); wT = (T >= tl - 6) & (T <= td + 2)
    ax[0].plot(tt[w] - tl, fn[w], color="#222222", lw=0.8); ax[0].set_ylabel("Grip force\n(norm.)"); ax[0].set_ylim(0, 1.25)
    ax[1].plot(T[wT] - tl, s[wT], color="#2a6fdb", lw=0.9); ax[1].axhline(lim, color="#8a8a8a", lw=0.7, ls="--")
    ax[1].set_ylabel("Stick fraction\n$S_{\\min}$"); ax[1].set_ylim(-0.03, 1.1); ax[1].set_xlabel("Time from release onset (s)")
    for a in ax:
        a.axvline(0, color="#8a8a8a", lw=0.7, ls=":"); a.axvline(ta - tl, color="#2a6fdb", lw=0.8, ls="--"); a.axvline(td - tl, color="#b8322a", lw=0.9)
        a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e6e6e6", lw=0.5); a.set_axisbelow(True)
    for x, lab, c in ((0, "release", "#8a8a8a"), (ta - tl, "alarm", "#2a6fdb"), (td - tl, "drop", "#b8322a")):
        ax[0].text(x, 1.27, lab, ha="center", va="bottom", fontsize=6.5, color=c)
    ax[1].annotate("", xy=(ta - tl, 0.06), xytext=(td - tl, 0.06), arrowprops=dict(arrowstyle="<->", lw=0.7))
    ax[1].text((ta + td) / 2 - tl, 0.09, f"{td - ta:.1f} s warning", ha="center", fontsize=6.5)
    for e in ("pdf", "png"): fig.savefig(f"fig_example_trial.{e}", bbox_inches="tight")
    i0 = np.searchsorted(tt, ta); say(f"\nFig. 4: alarm {ta - tl:.2f} s, force at alarm {fn[i0]:.2f} of holding level; force first below 0.95 at {tt[np.argmax((tt > tl) & (fn < 0.95))] - tl:.2f} s")
except Exception as e: say(f"Fig. 4 skipped: {e}")
open("review4_summary.txt", "w").write("\n".join(say_lines) + "\n"); print("wrote review4_summary.txt")
