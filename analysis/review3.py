import os, sys, json, glob, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
exec(open("review_variants.py").read().split('R = pd.read_csv')[0])
P = dict(BASE); KC = [3.0, 4.0]; NB = 30
say_lines = []
def say(s): print(s, flush=True); say_lines.append(s)
def grid_fz(z, k, rows, H, W):
    a = np.abs(z[k][rows][:, :, :, 2]); h, w = a.shape[1:3]
    return a[:, np.clip((np.arange(H) * h / H).astype(int), 0, h - 1)][:, :, np.clip((np.arange(W) * w / W).astype(int), 0, w - 1)]
def comp_signals(z, k, ki):
    t, ph = z["t"], z["phase"]; new, fnew = z["new"][:, ki].astype(bool), z["force_new"][:, ki].astype(bool)
    idx = np.where(new & (ph == "hold"))[0][:P["N_REF"]]
    if len(idx) < 3: return None
    te = t[idx[-1]]; rf = (ph == "hold") & fnew & (t <= te)
    if rf.sum() < 1: rf = (ph == "hold") & (t <= te)
    fl = z[f"{k}_flow"].astype(np.float64); H, W = fl.shape[1:3]
    fz = np.abs(z[k][rf][:, :, :, 2]).mean(0); fmax = fz.max()
    if fmax <= FZ_MIN: return None
    mask = (fz > P["CM"] * fmax) & (fz > FZ_MIN)
    if mask.sum() < MIN_TAX: return None
    fm = to_grid(mask, H, W); D0 = fl[idx].mean(0)
    rows = np.where(new & (t > te))[0]
    U = fl[rows][:, fm, :] - D0[fm]
    inc = grid_fz(z, k, rows, H, W)[:, fm] > P["CM"] * fmax
    yy, xx = np.where(fm); xx = xx.astype(float); yy = yy.astype(float)
    mag = np.hypot(U[..., 0], U[..., 1]); b = np.clip((mag / 3.0 * NB).astype(int), 0, NB - 1)
    out = {}
    for tag, Wt in (("", np.ones_like(inc, float)), ("C", inc.astype(float))):
        n = Wt.sum(1); ok = n >= 5
        cnt = np.zeros((len(rows), NB)); np.add.at(cnt, (np.repeat(np.arange(len(rows)), b.shape[1]), b.ravel()), Wt.ravel())
        p = cnt / np.maximum(n[:, None], 1); Hs = -(np.where(p > 0, p * np.log2(np.where(p > 0, p, 1)), 0)).sum(1)
        sw = np.maximum(n, 1)
        tx, ty = (Wt * U[..., 0]).sum(1) / sw, (Wt * U[..., 1]).sum(1) / sw
        cx, cy = (Wt * xx).sum(1) / sw, (Wt * yy).sum(1) / sw
        dx, dy = xx[None] - cx[:, None], yy[None] - cy[:, None]
        om = (Wt * ((U[..., 1] - ty[:, None]) * dx - (U[..., 0] - tx[:, None]) * dy)).sum(1) / np.maximum((Wt * (dx ** 2 + dy ** 2)).sum(1), 1e-9)
        rx = U[..., 0] - tx[:, None] + om[:, None] * dy; ry = U[..., 1] - ty[:, None] - om[:, None] * dx
        res = np.sqrt((Wt * (rx ** 2 + ry ** 2)).sum(1) / sw)
        out["ent" + tag] = np.where(ok, Hs, np.nan); out["res" + tag] = np.where(ok, res, np.nan)
    return dict(t=t[rows], te=te, **out)
def alarm_up(T, s, b0, b1, t0, t1, K, conf=0.25):
    b = s[(T >= b0) & (T < b1)]; b = b[b == b]
    if len(b) < 10: return None
    lim = np.median(b) + K * np.std(b); m = (T >= t0) & (T < t1)
    st = pd.Series(s[m]).rolling(SMOOTH, min_periods=SMOOTH).median().values; run = None
    for ti, v in zip(T[m], st):
        if v == v and v > lim:
            run = ti if run is None else run
            if ti - run >= conf: return ti
        else: run = None
    return None
R = pd.read_csv("results.csv")[["trial", "root", "t_loosen", "t_drop"]]
rows = []
for n, (_, tr) in enumerate(R.iterrows()):
    try: z = np.load(os.path.join(tr["root"], tr["trial"], "taxels.npz"))
    except Exception as e: print("skip", tr["trial"], e); continue
    sg = [s for s in (comp_signals(z, "index", 0), comp_signals(z, "thumb", 1)) if s is not None]
    if not sg: print("skip", tr["trial"], "no ref"); continue
    tl, td = tr["t_loosen"], tr["t_drop"]; tt = z["t"]; t1 = td if td == td else float(tt[-1])
    fsum = np.abs(z["index"][:, :, :, 2]).sum((1, 2)) + np.abs(z["thumb"][:, :, :, 2]).sum((1, 2))
    f0 = np.median(fsum[(tt >= tl - 2) & (tt < tl)])
    hs = max(s["te"] for s in sg); rec = dict(trial=tr["trial"], dropped=td == td, t_loosen=tl, t_drop=td, hold_tested=(tl - hs) >= 4.0)
    for key in ("ent", "res", "entC", "resC"):
        for K in KC:
            al = [alarm_up(s["t"], s[key], tl - BASE_S, tl, tl, t1, K) for s in sg]; al = [a for a in al if a is not None]
            ta = min(al) if al else None
            rec[f"ta_{key}{int(K)}"] = ta; rec[f"frem_{key}{int(K)}"] = float(np.interp(ta, tt, fsum) / f0) if ta is not None else np.nan
            if rec["hold_tested"]:
                mid = (hs + tl) / 2; fa = [alarm_up(s["t"], s[key], hs, mid, mid, tl, K) for s in sg]
                rec[f"fa_{key}{int(K)}"] = any(a is not None for a in fa)
    rows.append(rec); print(f"{n + 1}/{len(R)}", end="\r", flush=True)
A = pd.DataFrame(rows); A.to_csv("review3_trials.csv", index=False)
S = pd.read_csv("review_trials.csv")[["trial", "ta3", "ta5", "frem3", "frem5"]]
A = A.merge(S, on="trial", how="left"); dr = A[A.dropped]
say(f"\nA) comparison detectors, same reference/frames/alarm rule as S ({len(A)} trials, {len(dr)} drops)")
for c, lab in [("ta3", "stick k=3"), ("ta5", "stick k=5")] + [(f"ta_{k}{int(K)}", f"{k} K={int(K)}") for k in ("ent", "res", "entC", "resC") for K in KC]:
    lead = dr.t_drop - dr[c]; w = lead >= 1; fc = c.replace("ta", "frem")
    fa = A[A.hold_tested][c.replace("ta_", "fa_")].sum() if c.startswith("ta_") else float("nan")
    say(f"  {lab:12s} alarms {int(A[c].notna().sum()):3d}/{len(A)}  warned {int(w.sum()):3d}/{len(dr)}  median warning {lead[w].median():5.1f} s  "
        f"force left {dr.loc[w, fc].median():.2f}  no-drop alarms {int(A[~A.dropped][c].notna().sum())}  holding FA {fa}/{int(A.hold_tested.sum())}")
for k in ("ent", "res"):
    for K in KC:
        a, b_ = f"ta_{k}{int(K)}", f"ta_{k}C{int(K)}"; f = A[a].notna()
        say(f"  contact-loss test {k} K={int(K)}: of {int(f.sum())} trials with an alarm, the in-contact-only signal fired in {int((f & A[b_].notna()).sum())}")
try:
    E = pd.read_csv("rot_events.csv"); nd = A[~A.dropped][["trial", "t_loosen", "ta3", "ta5"]].merge(E, on="trial", how="left")
    cols = [c for c in ("rel_0.15", "rel_0.3", "rel_1.0") if c in E]
    say("\nB) trials without a drop: fingertip-relative slip (s after release onset) and alarms")
    for _, r in nd.iterrows():
        say(f"  {r.trial}: " + ", ".join(f"{c} {r[c] - r.t_loosen:.1f}" if r[c] == r[c] else f"{c} none" for c in cols)
            + f" | alarm k=3 {r.ta3 - r.t_loosen:.1f}, k=5 {r.ta5 - r.t_loosen:.1f}")
except Exception as e: say(f"B) skipped: {e}")
try:
    ROOT = "/media/dataset_storage/toy/grape_rg"; agree = []
    for p in sorted(glob.glob(ROOT + "/trial_*")):
        if not os.path.exists(p + "/regrasp_stick.csv"): continue
        d = json.load(open(p + "/trial_info.json")); r = d.get("regrasp", {})
        if "command_elapsed_s" not in r: continue
        z = np.load(p + "/taxels.npz"); zz = {k: z[k] for k in z.files}; zz["t"] = z["t"] - (d["t0"] if z["t"][0] > 1e8 else 0.0)
        fgs = [f for f in (finger(zz, "index", 0, P), finger(zz, "thumb", 1, P)) if f is not None]
        if not fgs: continue
        T, s = smin(fgs, 5.0, P); on = pd.read_csv(p + "/regrasp_stick.csv")
        tl, tc = d["loosen_start_elapsed_s"], r["command_elapsed_s"]
        w = (on.elapsed_s >= tl - BASE_S) & (on.elapsed_s <= tc)
        i = np.clip(np.searchsorted(T, on.elapsed_s[w].values, side="right") - 1, 0, len(T) - 1)
        dif = np.abs(s[i] - on.min_stick_frac[w].values)
        agree.append(dict(trial=os.path.basename(p), n=int(w.sum()), f001=float((dif <= 0.01).mean()), f005=float((dif <= 0.05).mean()), med=float(np.median(dif))))
    G = pd.DataFrame(agree); G.to_csv("review3_online_agreement.csv", index=False)
    say(f"\nC) closed loop, online vs stored-data stick fraction (k=5, N_ref=24), {len(G)} trials: "
        f"samples within 0.01: median {G.f001.median():.3f} (min {G.f001.min():.3f}); within 0.05: median {G.f005.median():.3f} (min {G.f005.min():.3f}); "
        f"pooled within 0.01 {np.average(G.f001, weights=G.n):.3f}")
except Exception as e: say(f"C) skipped: {e}")
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    TR = "trial_20261128_180853"; r = R.set_index("trial").loc[TR]; z = np.load(os.path.join(r["root"], TR, "taxels.npz"))
    tl, td = r["t_loosen"], r["t_drop"]; fgs = [f for f in (finger(z, "index", 0, P), finger(z, "thumb", 1, P)) if f is not None]
    T, s = smin(fgs, 3.0, P); ta = alarm(T, s, tl - BASE_S, tl, tl, td, P["CONF"])
    b = s[(T >= tl - BASE_S) & (T < tl)]; lim = np.median(b) - max(MIN_DROP, K_SD * np.std(b))
    tt = z["t"]; fsum = np.abs(z["index"][:, :, :, 2]).sum((1, 2)) + np.abs(z["thumb"][:, :, :, 2]).sum((1, 2))
    fn = pd.Series(fsum / np.median(fsum[(tt >= tl - 2) & (tt < tl)])).rolling(9, center=True, min_periods=1).median().values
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
    ax[1].annotate("", xy=(ta - tl, 0.3), xytext=(td - tl, 0.3), arrowprops=dict(arrowstyle="<->", lw=0.7))
    ax[1].text((ta + td) / 2 - tl, 0.33, f"{td - ta:.1f} s warning", ha="center", fontsize=6.5)
    for e in ("pdf", "png"): fig.savefig(f"fig_example_trial.{e}", bbox_inches="tight")
    say(f"\nD) Fig. 4 at k=3: alarm {ta - tl:.2f} s after onset, warning {td - ta:.2f} s, S at drop {s[np.searchsorted(T, td) - 1]:.2f} -> fig_example_trial.pdf")
except Exception as e: say(f"D) skipped: {e}")
open("review3_summary.txt", "w").write("\n".join(say_lines) + "\n"); print("wrote review3_summary.txt")
