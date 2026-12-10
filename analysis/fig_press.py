#!/usr/bin/env python3
"""Fig. S1: press trials at a fixed grip pose and a no-press control. Top: summed normal force / its level before the cue.
Bottom: stick fraction S_min (k = 3) and its alarm limit. Same pipeline as press_analysis.py.
Usage: python3 fig_press.py <trial folder> [...]. Writes fig_press.pdf/.png."""
import sys, os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "press_analysis.py")).read().split("trials = sorted")[0])
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 600})
C_S, C_F, C_D, C_G = "#2a6fdb", "#222222", "#b8322a", "#8a8a8a"
folders = sys.argv[1:]
fig, ax = plt.subplots(2, len(folders), figsize=(7.16, 2.9), sharey="row", sharex="col", squeeze=False,
                       gridspec_kw={"hspace": 0.12, "wspace": 0.08})
for j, tr in enumerate(folders):
    d = json.load(open(os.path.join(tr, "trial_info.json"))); z = np.load(os.path.join(tr, "taxels.npz"))
    t, ph = z["t"], z["phase"]; cue = float(t[np.where(ph == "load_window")[0][0]])
    frs = z["force_new"].astype(bool).any(1); TF = t[frs]
    fsum = np.abs(z["index"][frs][:, :, :, 2]).sum((1, 2)) + np.abs(z["thumb"][frs][:, :, :, 2]).sum((1, 2))
    f0 = np.median(fsum[(TF >= cue - 2) & (TF < cue)]); r = pd.Series(fsum / f0).rolling(SMOOTH, min_periods=SMOOTH).median().values
    tds = []
    for ki, k in enumerate(("index", "thumb")):
        fr = z["force_new"][:, ki].astype(bool); tk = t[fr]; fk = np.abs(z[k][fr][:, :, :, 2]).sum((1, 2))
        rk = pd.Series(fk / np.median(fk[(tk >= cue - 2) & (tk < cue)])).rolling(SMOOTH, min_periods=SMOOTH).median().values
        x = first_run(tk, rk < 0.25, cue, t[-1]); tds.append(x if x is not None else np.inf)
    ctrl = d.get("mode") == "nopull"
    fgs = [f for f in (finger(z, "index", 0, P), finger(z, "thumb", 1, P)) if f is not None]
    T, s = smin(fgs, 3.0, P)
    if ctrl:
        post = np.where(ph == "post")[0]; tend = float(t[post[0]]) if len(post) else float(t[-1])
        tp, td = cue, None; ta = alarm(T, s, cue - BASE_S, cue, cue, tend, P["CONF"]); x1 = tend - tp + 2.0
    else:
        td = min(tds); tp = first_run(TF, r > 1.10, cue, td)
        ta = alarm(T, s, cue - BASE_S, cue, cue, td, P["CONF"]); x1 = td - tp + 2.0
    b = s[(T >= cue - BASE_S) & (T < cue)]; b = b[b == b]; lim = np.median(b) - max(MIN_DROP, K_SD * np.std(b))
    x0 = -5.0
    wF = (TF - tp >= x0) & (TF - tp <= x1); wS = (T - tp >= x0) & (T - tp <= x1)
    a0, a1 = ax[0, j], ax[1, j]
    a0.plot(TF[wF] - tp, r[wF], color=C_F, lw=0.8); a0.axhline(1, color=C_G, lw=0.5, ls=":")
    a1.plot(T[wS] - tp, s[wS], color=C_S, lw=0.9); a1.axhline(lim, color=C_G, lw=0.7, ls="--")
    for a in (a0, a1):
        a.axvline(0, color=C_G, lw=0.7, ls=":")
        if ta is not None: a.axvline(ta - tp, color=C_S, lw=0.8, ls="--")
        if td is not None: a.axvline(td - tp, color=C_D, lw=0.9)
        a.set_xlim(x0, x1); a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", color="#e6e6e6", lw=0.5); a.set_axisbelow(True)
    a0.set_title(f"{d.get('berry_id', '')}, {d.get('diameter_mm', 0):.0f} mm" + (" (no press)" if ctrl else ""), fontsize=7.5, pad=4)
    a1.set_xlabel("Time from cue (s)" if ctrl else "Time from press (s)"); a1.set_ylim(-0.03, 1.1)
    if ctrl:
        print(f"{d.get('berry_id')}: control, alarm {'none' if ta is None else f'{ta - cue:.2f} s after cue'}, "
              f"min S in window {np.nanmin(s[(T >= cue) & (T < tend)]):.3f}")
    else:
        print(f"{d.get('berry_id')}: press {tp - cue:.2f} s after cue, alarm {ta - tp:.2f} s after press, drop {td - tp:.2f} s after press, "
              f"force at alarm {r[min(np.searchsorted(TF, ta), len(r) - 1)]:.2f}")
ax[0, 0].set_ylabel("Grip force\n(\u00d7 before press)"); ax[1, 0].set_ylabel("Stick fraction\n$S_{\\min}$")
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=C_G, lw=0.7, ls=":"), Line2D([], [], color=C_S, lw=0.8, ls="--"), Line2D([], [], color=C_D, lw=0.9),
            Line2D([], [], color=C_G, lw=0.7, ls="--")],
           ["press onset (grip force +10%) / cue", "alarm ($k=3$)", "drop", "alarm limit"],
           loc="lower center", bbox_to_anchor=(0.5, 0.985), ncol=4, frameon=False, fontsize=7, handlelength=2.2, columnspacing=1.6)
for e in ("pdf", "png"): fig.savefig(f"fig_press.{e}", bbox_inches="tight")
print("Wrote fig_press.pdf and fig_press.png")
