import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.ndimage import zoom
TRIAL = sys.argv[1] if len(sys.argv) > 1 else "trial_20261128_180853"
K = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
N_REF, CF, FZ_MIN, BETA, GATE = 24, 0.10, 1e-3, 0.3, 0.5
BASE_S, MIN_DROP, K_SD, SMOOTH, CONF = 5.0, 0.05, 4.0, 5, 0.25
R = pd.read_csv("results.csv").set_index("trial").loc[TRIAL]
z = np.load(os.path.join(R["root"], TRIAL, "taxels.npz")); tl, td = float(R["t_loosen"]), float(R["t_drop"])
def to_grid(a, H, W):
    h, w = a.shape[:2]
    return a[np.ix_(np.clip((np.arange(H) * h / H).astype(int), 0, h - 1), np.clip((np.arange(W) * w / W).astype(int), 0, w - 1))]
def finger(name, ki):
    t, ph = z["t"], z["phase"]; new = z["new"][:, ki].astype(bool); fnew = z["force_new"][:, ki].astype(bool)
    idx = np.where(new & (ph == "hold"))[0][:N_REF]
    if len(idx) < 3: return None
    t_ref = t[idx[-1]]
    rf = (ph == "hold") & fnew & (t <= t_ref)
    if rf.sum() < 1: rf = (ph == "hold") & (t <= t_ref)
    fl = z[f"{name}_flow"].astype(np.float64); H, W = fl.shape[1:3]
    fz = np.abs(z[name][rf][:, :, :, 2]).mean(0); fmax = fz.max()
    fm = to_grid((fz > CF * fmax) & (fz > FZ_MIN), H, W)
    D0 = fl[idx].mean(0); dDs = fl[idx] - D0
    us = np.median(dDs[:, fm, :], axis=1)
    sig_u = float(np.sqrt((us ** 2).sum(1).mean())); sig_tax = float(np.median(np.sqrt((dDs[:, fm, :] ** 2).sum(2).mean(0))))
    rows = np.where(new & (t > t_ref))[0]
    dD = fl[rows] - D0
    u = np.median(dD[:, fm, :], axis=1); um = np.hypot(u[:, 0], u[:, 1])
    rel = dD - u[:, None, None, :]
    dev = np.hypot(rel[..., 0], rel[..., 1])
    tol = np.maximum(BETA * um, K * sig_tax); uthr = max(GATE, K * sig_u)
    st = dev[:, fm] < tol[:, None]; st[um < uthr, :] = True
    return dict(name=name, t=t[rows], fm=fm, rel=rel, ratio=dev / tol[:, None, None], gated=um < uthr, um=um, S=st.mean(1))
fg = [f for f in (finger("index", 0), finger("thumb", 1)) if f is not None]
T = np.unique(np.concatenate([f["t"] for f in fg]))
Sall = np.vstack([f["S"][np.clip(np.searchsorted(f["t"], T, side="right") - 1, 0, None)] for f in fg]); Smin = Sall.min(0)
b = Smin[(T >= tl - BASE_S) & (T < tl)]; lim = np.median(b) - max(MIN_DROP, K_SD * np.std(b))
m = (T >= tl) & (T < td); sm = pd.Series(Smin[m]).rolling(SMOOTH, min_periods=SMOOTH).median().values; ta, run = None, None
for ti, v in zip(T[m], sm):
    if v == v and v < lim:
        run = ti if run is None else run
        if ti - run >= CONF: ta = ti; break
    else: run = None
if ta is None: sys.exit(f"no alarm at k={K} in {TRIAL}")
j = int(np.argmin(Sall[:, np.searchsorted(T, ta)])); f = fg[j]
snaps = [("Holding", tl - 2.0), ("Alarm", ta), ("Before drop", td - 0.5)]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.dpi": 600})
INK, GRAY = "#222222", "#8a8a8a"
fig = plt.figure(figsize=(7.1, 2.55))
gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 0.07, 0.62, 2.3], wspace=0.10, left=0.01, right=0.985, top=0.86, bottom=0.17)
cmap = plt.get_cmap("RdBu_r"); norm = TwoSlopeNorm(vmin=0, vcenter=1, vmax=3)
UP = 8; fm = f["fm"]; H, W = fm.shape
mk = zoom(fm.astype(float), UP, order=1) > 0.5
yy, xx = np.mgrid[0:H, 0:W]; sel = fm & (yy % 2 == 0) & (xx % 2 == 0)
i_snaps = [max(np.searchsorted(f["t"], ts, side="right") - 1, 0) for _, ts in snaps]
qscale = max(np.percentile(np.hypot(*np.moveaxis(f["rel"][i][fm], -1, 0)), 95) for i in i_snaps) * 2.2
gx, gy = np.linspace(-0.5, W - 0.5, W * UP), np.linspace(-0.5, H - 0.5, H * UP)
for c, ((lab, ts), i) in enumerate(zip(snaps, i_snaps)):
    ax = fig.add_subplot(gs[0, c])
    r = np.where(fm, np.clip(f["ratio"][i], 0, 3), 0.0)
    if f["gated"][i]: r = np.where(fm, np.minimum(r, 0.99), 0.0)
    rz = np.clip(zoom(r, UP, order=3), 0, 3)
    if f["gated"][i] or f["S"][i] >= 0.999: rz = np.minimum(rz, 0.99)
    rz = np.where(mk, rz, np.nan)
    im = ax.imshow(rz, cmap=cmap, norm=norm, extent=(-0.5, W - 0.5, H - 0.5, -0.5), interpolation="bilinear")
    ax.contour(gx, gy, np.where(mk, rz, 0), levels=[1.0], colors=INK, linewidths=0.8)
    ax.contour(gx, gy, mk.astype(float), levels=[0.5], colors=INK, linewidths=1.0)
    rel = f["rel"][i]
    ax.quiver(xx[sel], yy[sel], rel[..., 0][sel], -rel[..., 1][sel], angles="xy", scale_units="xy", scale=qscale / 7.0,
              width=0.010, headwidth=3, headlength=3.5, color=INK, alpha=0.85)
    ax.set_xlim(-1, W); ax.set_ylim(H, -1); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"({'abc'[c]}) {lab}\n$S$ = {f['S'][i]:.2f}", fontsize=7.5, pad=3)
cax = fig.add_subplot(gs[0, 3]); cb = fig.colorbar(im, cax=cax, ticks=[0, 1, 2, 3])
cb.set_label("$\\|\\mathbf{u}_i-\\hat{\\mathbf{u}}\\|\\,/\\,\\tau$", fontsize=7, labelpad=2); cb.ax.tick_params(labelsize=6.5)
cb.ax.text(-0.6, 0.17, "stick", rotation=90, ha="right", va="center", transform=cb.ax.transAxes, fontsize=6.5, color=GRAY)
cb.ax.text(-0.6, 0.67, "slip", rotation=90, ha="right", va="center", transform=cb.ax.transAxes, fontsize=6.5, color=GRAY)
ax = fig.add_subplot(gs[0, 5]); x0 = T - tl; w = (x0 >= -6) & (x0 <= td - tl + 1)
for s_, f_ in sorted(zip(Sall, fg), key=lambda p: p[1] is f):
    ax.plot(x0[w], s_[w], lw=0.8, color="#9dbcf0" if f_ is not f else "#2a6fdb", label=f_["name"] + (" (shown)" if f_ is f else ""))
ax.axhline(lim, color=GRAY, lw=0.7, ls="--"); ax.text(-5.8, lim - 0.035, "alarm limit", fontsize=6.5, color=GRAY, va="top")
for c, (lab, ts) in enumerate(snaps):
    ax.axvline(ts - tl, color=INK, lw=0.6, ls=":"); ax.text(ts - tl, 1.06, "abc"[c], ha="center", fontsize=7.5, fontweight="bold")
ax.axvline(td - tl, color=INK, lw=0.9); ax.text(td - tl, -0.07, "drop", ha="center", va="top", fontsize=6.5)
ax.set_ylim(-0.02, 1.12); ax.set_xlim(-6, td - tl + 1.5); ax.set_xlabel("Time from release onset (s)"); ax.set_ylabel("Stick fraction $S$")
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.5, loc="lower left"); ax.set_title("(d)", loc="left", fontsize=7.5, fontweight="bold")
for e in ("pdf", "png"): fig.savefig(f"fig_stick_map.{e}", bbox_inches="tight")
print(f"{TRIAL}: k={K}, fingertip {f['name']}, |M|={int(fm.sum())}, alarm {ta - tl:.2f} s after onset, drop {td - tl:.2f} s, S at snapshots " + ", ".join(f"{f['S'][i]:.2f}" for i in i_snaps))
