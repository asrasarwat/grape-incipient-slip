#!/usr/bin/env python3
"""Constant-grip-pose press trials (grape_press, --mode pull): same offline pipeline as the release paper.
Stick fraction: fixed reference (first 24 fresh marker frames of the hold), contact mask c_M = 0.10,
alarm = 5-s baseline before the cue, limit = median - max(0.05, 4 SD), 5-sample median, T_c = 0.25 s, causal end time.
Drop: first time after the cue that either fingertip's normal force stays below 25 % of its pre-cue level for 0.25 s.
Also: grip-force rule (summed force below X of pre-cue level), press onset, data gaps, split-hold false-alarm test.
Read-only on the data. Writes press_trials.csv and press_summary.txt in the current folder."""
import os, sys, glob, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
P = dict(N_REF=24, CM=0.10, BETA=0.3, GATE=0.5, CONF=0.25)
FZ_MIN, MIN_TAX, BASE_S, MIN_DROP, K_SD, SMOOTH = 1e-3, 8, 5.0, 0.05, 4.0, 5
ROOTS = sys.argv[1:] or ["/media/dataset_storage/toy/grape_press", os.path.expanduser("~/press_data/grape_press")]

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
                sig_u=float(np.sqrt((us ** 2).sum(1).mean())), sig_tax=float(np.median(np.sqrt((dDs[:, fm, :] ** 2).sum(2).mean(0)))),
                te=te, nM=int(fm.sum()))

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

def first_run(T, below, t0, t1, conf=0.25):
    m = (T >= t0) & (T < t1); idx = np.where(m)[0]; start = None
    for j in idx:
        if below[j]:
            start = T[j] if start is None else start
            if T[j] - start >= conf: return float(T[j])
        else: start = None
    return None

def info(tr):
    try: return json.load(open(os.path.join(tr, "trial_info.json")))
    except Exception: return {}

def qc_text(d):
    q = d.get("qc", {})
    if not isinstance(q, dict): return str(q)[:150]
    for key in ("verdict", "pass", "ok", "status"):
        if key in q: v = q[key]; break
    else: v = "?"
    why = q.get("reasons") or q.get("fail_reasons") or q.get("why") or ""
    return f"{v} {why}".strip()[:150]

trials = sorted(t for r in ROOTS for t in glob.glob(os.path.join(r, "trial_*")))
rows = []
for tr in trials:
    d = info(tr); bid = str(d.get("berry_id", "")); fz = os.path.join(tr, "taxels.npz")
    rec = dict(trial=os.path.basename(tr), root=os.path.dirname(tr), berry=bid, diam=d.get("diameter_mm"),
               mode=d.get("mode"), qc=qc_text(d))
    if not os.path.exists(fz) or d.get("mode") not in (None, "pull", "nopull"):
        rec["note"] = "no taxels.npz (aborted or test)"; rows.append(rec); continue
    z = np.load(fz); t, ph = z["t"], z["phase"]
    cue_i = np.where(ph == "load_window")[0]
    if not len(cue_i): rec["note"] = "no load window"; rows.append(rec); continue
    cue = float(t[cue_i[0]])
    post_i = np.where(ph == "post")[0]; t_enter = float(t[post_i[0]]) if len(post_i) else float(t[-1])
    rec.update(t_cue=cue, enter_after_cue=t_enter - cue)
    Fk, Tk = [], []
    for ki, k in enumerate(("index", "thumb")):
        fr = z["force_new"][:, ki].astype(bool)
        Tk.append(t[fr]); Fk.append(np.abs(z[k][fr][:, :, :, 2]).sum((1, 2)))
    frs = z["force_new"].astype(bool).any(1); TF = t[frs]
    fsum = np.abs(z["index"][frs][:, :, :, 2]).sum((1, 2)) + np.abs(z["thumb"][frs][:, :, :, 2]).sum((1, 2))
    f0 = np.median(fsum[(TF >= cue - 2) & (TF < cue)])
    r = pd.Series(fsum / f0).rolling(SMOOTH, min_periods=SMOOTH).median().values
    tds = []
    for tk, fk in zip(Tk, Fk):
        fk0 = np.median(fk[(tk >= cue - 2) & (tk < cue)])
        rk = pd.Series(fk / fk0).rolling(SMOOTH, min_periods=SMOOTH).median().values
        x = first_run(tk, rk < 0.25, cue, t[-1]); tds.append(x if x is not None else np.inf)
    td = min(tds); td = None if not np.isfinite(td) else td
    if d.get("mode") == "nopull": td = None
    rec.update(dropped=td is not None, t_drop_after_cue=(td - cue) if td else None)
    t1 = td if td else (t_enter if d.get("mode") == "nopull" else float(t[-1]))
    tp = first_run(TF, r > 1.10, cue, t1); rec["press_after_cue"] = (tp - cue) if tp else None
    for X in (0.95, 0.9, 0.75, 0.5):
        x = first_run(TF, r < X, cue, t1); rec[f"forcerule{int(X * 100)}_lead"] = (td - x) if (x and td) else None
    rec["max_force_ratio_before_drop"] = float(np.nanmax(r[(TF >= cue) & (TF < t1)])) if np.any((TF >= cue) & (TF < t1)) else None
    for ki, k in enumerate(("index", "thumb")):
        tn = t[z["new"][:, ki].astype(bool)]; w = tn[(tn >= cue - BASE_S) & (tn <= t1 + 0.5)]
        g = np.diff(w) if len(w) > 1 else np.array([0.0])
        j = int(np.argmax(g)); rec[f"{k}_maxgap_s"] = float(g[j]); rec[f"{k}_gap_at_after_cue"] = float(w[j] - cue) if len(w) > 1 else None
        tn_all = t[z["new"][:, ki].astype(bool)]; ga = np.diff(tn_all); ja = int(np.argmax(ga)) if len(ga) else 0
        rec[f"{k}_maxgap_trial_s"] = float(ga[ja]) if len(ga) else None
        rec[f"{k}_maxgap_trial_at_after_cue"] = float(tn_all[ja] - cue) if len(ga) else None
    fgs = [f for f in (finger(z, "index", 0, P), finger(z, "thumb", 1, P)) if f is not None]
    rec["patch_cells"] = "/".join(str(f["nM"]) for f in fgs); rec["fingers"] = len(fgs)
    if not fgs: rec["note"] = "no contact patch"; rows.append(rec); continue
    tref = max(f["te"] for f in fgs); hd = cue - tref
    for k in (3.0, 5.0):
        T, s = smin(fgs, k, P)
        ta = alarm(T, s, cue - BASE_S, cue, cue, t1, P["CONF"]); kk = int(k)
        rec[f"alarm_k{kk}_after_cue"] = (ta - cue) if ta else None
        rec[f"lead_k{kk}"] = (td - ta) if (ta and td) else None
        rec[f"alarm_k{kk}_after_press"] = (ta - tp) if (ta and tp) else None
        if ta:
            i = np.searchsorted(TF, ta); rec[f"force_ratio_at_alarm_k{kk}"] = float(r[min(i, len(r) - 1)])
        rec[f"holdFA_k{kk}"] = (alarm(T, s, tref, tref + hd / 2, tref + hd / 2, cue, P["CONF"]) is not None) if hd >= 4 else None
        hb = s[(T >= cue - BASE_S) & (T < cue)]; rec[f"S_sd_hold_k{kk}"] = float(np.nanstd(hb)) if len(hb) else None
        rec[f"S_min_before_drop_k{kk}"] = float(np.nanmin(s[(T >= cue) & (T < t1)])) if np.any((T >= cue) & (T < t1)) else None
    rows.append(rec); print(rec["berry"], rec["trial"], "done", flush=True)

A = pd.DataFrame(rows); A.to_csv("press_trials.csv", index=False)
cols = ["berry", "mode", "diam", "qc", "dropped", "t_drop_after_cue", "press_after_cue", "alarm_k3_after_cue", "lead_k3", "lead_k5",
        "force_ratio_at_alarm_k3", "max_force_ratio_before_drop", "forcerule75_lead", "forcerule50_lead",
        "index_maxgap_s", "index_gap_at_after_cue", "holdFA_k3", "patch_cells", "note"]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 40)
out = ["Per trial (times in s from the cue; lead = drop - alarm; force ratio = summed force / pre-cue level):",
       A[[c for c in cols if c in A.columns]].round(2).to_string(index=False)]
v = A[A.get("dropped", pd.Series(False, index=A.index)) == True]
if len(v):
    for kk in (3, 5):
        c = f"lead_k{kk}"; w = v[c] >= 1
        out.append(f"k={kk}: warned >=1 s in {int(w.sum())} of {len(v)} drops; median lead {v.loc[w, c].median():.1f} s")
    for X in (95, 90, 75, 50):
        c = f"forcerule{X}_lead"; out.append(f"force rule X={X/100:.2f}: warned >=1 s in {int((v[c] >= 1).sum())} of {len(v)} drops")
    out.append(f"holding false alarms (k=3): {int((A['holdFA_k3'] == True).sum())} of {int(A['holdFA_k3'].notna().sum())} tests")
c = A[A["mode"] == "nopull"]
if len(c):
    for kk in (3, 5):
        out.append(f"no-press controls, alarms in the control window (k={kk}): {int(c[f'alarm_k{kk}_after_cue'].notna().sum())} of {len(c)}")
txt = "\n".join(out); print(txt); open("press_summary.txt", "w").write(txt + "\n")
print("\nWrote press_trials.csv and press_summary.txt")
