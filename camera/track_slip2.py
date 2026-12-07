#!/usr/bin/env python3
"""v2 camera ground truth: rotation + translation of the red cross marks (ECC, Euclidean).
usage: python3 track_slip2.py TRIAL_DIR [--cam cam2] [--step 1]"""
import os, sys, csv, json, argparse
import numpy as np, cv2, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('trial'); ap.add_argument('--cam', default='cam2')
ap.add_argument('--step', type=int, default=1); ap.add_argument('--pre', type=float, default=5.0)
ap.add_argument('--scale', type=float, default=0.5)
ap.add_argument('--trans_mm', type=float, default=0.15); ap.add_argument('--rot_deg', type=float, default=1.0)
a = ap.parse_args()
T = a.trial.rstrip('/'); name = os.path.basename(T); S = a.scale
OUT = os.path.expanduser(f'~/grape_analysis/track/{name}'); os.makedirs(OUT, exist_ok=True)

info = json.load(open(f'{T}/trial_info.json')); D = float(info.get('diameter_mm') or 0)
ev = {r['event']: float(r['elapsed_s']) for r in csv.DictReader(open(f'{T}/events.csv'))}
tL, tP = ev.get('loosen'), ev.get('post')
if tL is None: sys.exit('no loosen event')
fr = []
for r in csv.DictReader(open(f'{T}/camera_{a.cam}_timestamps.csv')):
    if r['saved'] != '1': continue
    t = float(r['elapsed_s'])
    if t < tL - a.pre or (tP is not None and t > tP + 1): continue
    p = f"{T}/camera_{a.cam}/frame_{int(r['frame']):06d}.png"
    if os.path.exists(p): fr.append((t, p))
fr = fr[::a.step]; pre_fr = [f for f in fr if f[0] < tL]
if len(pre_fr) < 3: sys.exit(f'only {len(pre_fr)} frames before loosen')
print(f'{name} {info.get("berry_id")} {a.cam}: {len(fr)} frames, D={D} mm')

def load(p):
    im = cv2.imread(p)
    if im is None: return None
    return cv2.resize(im, None, fx=S, fy=S, interpolation=cv2.INTER_AREA) if S != 1 else im
def redmap(im):
    f = cv2.GaussianBlur(im, (5, 5), 0).astype(np.float32)
    B, G, R = f[..., 0], f[..., 1], f[..., 2]
    r = (R - G) / (R + G + 1.0)
    r[((R + G + B) < 45) | (f.max(2) > 235)] = 0     # background / LED glare
    return np.clip(r, 0, None) * 100.0
KBH = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
def bhmap(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, KBH).astype(np.float32)
    bh[cv2.dilate((g > 200).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0] = 0
    return cv2.GaussianBlur(bh, (5, 5), 0)
NORM = [1.0, 1.0]
def inkmap(im):
    return np.minimum(np.maximum(redmap(im) / NORM[0], bhmap(im) / NORM[1]), 1.5)

ref = next((x for x in (load(f[1]) for f in reversed(pre_fr)) if x is not None), None)
if ref is None: sys.exit('no readable reference frame')
H, W = ref.shape[:2]
PXMM = {'cam1': 17.69, 'cam2': 25.75}          # full-res px/mm, cameras fixed (measured on G32b)
mm = 1.0 / (PXMM[a.cam] * S)

g0 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
low = 0.6 * float(np.median(g0[int(.3*H):int(.7*H), int(.3*W):int(.7*W)]))
gm = ((g0 > low) & (g0 < 200)).astype(np.uint8)
gm = cv2.morphologyEx(gm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
gm = cv2.morphologyEx(gm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
n, lab, st, _ = cv2.connectedComponentsWithStats(gm)
if n < 2: sys.exit('grape not found')
k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
dist = cv2.distanceTransform((lab == k).astype(np.uint8), cv2.DIST_L2, 5)
_, rmax, _, (gcx, gcy) = cv2.minMaxLoc(dist)
yy, xx = np.mgrid[0:H, 0:W]
disc = (xx - gcx) ** 2 + (yy - gcy) ** 2 < (0.85 * rmax) ** 2
NORM[0] = max(3.0, float(np.percentile(redmap(ref)[disc], 99.5)))
NORM[1] = max(5.0, float(np.percentile(bhmap(ref)[disc], 99.5)))
R0 = inkmap(ref); thr = 0.5; cy0 = cx0 = 0
bw = cv2.morphologyEx(((R0 > thr) & disc).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
n2, lab2, st2, _ = cv2.connectedComponentsWithStats(bw)
keep = [i for i in range(1, n2) if st2[i, cv2.CC_STAT_AREA] >= 30]
if not keep: sys.exit('cross marks not found')
ys, xs = np.nonzero(np.isin(lab2, keep))
if len(xs) < 60: sys.exit('cross marks not found')
M = 60
X0, Y0 = max(0, cx0 + xs.min() - M), max(0, cy0 + ys.min() - M)
X1, Y1 = min(W, cx0 + xs.max() + M), min(H, cy0 + ys.max() + M)
print(f'ink: norm red {NORM[0]:.1f} dark {NORM[1]:.1f}, {len(xs)} px, grape centre ({gcx},{gcy}) r={rmax:.0f}')
dbg = ref.copy(); cv2.circle(dbg, (int(gcx), int(gcy)), int(0.85 * rmax), (255, 0, 0), 2)
cv2.rectangle(dbg, (int(X0), int(Y0)), (int(X1), int(Y1)), (0, 255, 0), 2)
cv2.imwrite(f'{OUT}/debug2_{a.cam}.jpg', np.hstack([dbg, cv2.cvtColor((np.clip(R0, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)]))
T0 = R0[Y0:Y1, X0:X1].copy()
inkbin = np.isin(lab2, keep)[Y0:Y1, X0:X1].astype(np.uint8)
mask = cv2.dilate(inkbin, np.ones((15, 15), np.uint8))
iy, ix = np.nonzero(inkbin); icx, icy = ix.mean(), iy.mean()
my, mx = iy.min(), ix.min(); Tin = T0[my:iy.max() + 1, mx:ix.max() + 1].copy()
crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
warp = np.eye(2, 3, dtype=np.float32); rows = []
for t, p in fr:
    im_ = load(p)
    if im_ is None: continue
    Rc = inkmap(im_)[Y0:Y1, X0:X1]
    cand = [warp.copy()]
    _, _, _, loc = cv2.minMaxLoc(cv2.matchTemplate(Rc, Tin, cv2.TM_CCOEFF_NORMED))
    gx_, gy_ = loc[0] - mx, loc[1] - my
    if abs(gx_ - warp[0, 2]) > 2 or abs(gy_ - warp[1, 2]) > 2:
        wi = warp.copy(); wi[0, 2], wi[1, 2] = gx_, gy_; cand.append(wi)
    best_c, w2 = -1.0, None
    for w0 in cand:
        try:
            c_, w_ = cv2.findTransformECC(T0, Rc, w0, cv2.MOTION_EUCLIDEAN, crit, mask, 5)
            if c_ > best_c: best_c, w2 = c_, w_
        except cv2.error:
            pass
    if w2 is None:
        rows.append((t, np.nan, np.nan, np.nan, 0.0)); continue
    cc = best_c
    if cc > 0.5: warp = w2
    q = w2 @ np.array([icx, icy, 1.0])
    rows.append((t, q[0] - icx, q[1] - icy, np.degrees(np.arctan2(w2[1, 0], w2[0, 0])), cc))

A = np.array(rows, float); t, dx, dy, rot, cc = A.T
tr = np.hypot(dx, dy) * mm; pre = t < tL
thr_t = max(a.trans_mm, 6 * float(np.nanstd(tr[pre])))
thr_r = max(a.rot_deg, 6 * float(np.nanstd(rot[pre])))
def onset(sig, th, K=5):
    for j in np.where(~pre)[0]:
        s = sig[j:j+K]
        if len(s) == K and np.all(np.abs(s) > th): return float(t[j])
    return None
t_tr, t_rot = onset(tr, thr_t), onset(rot, thr_r)
t_slip = min([x for x in (t_tr, t_rot) if x is not None], default=None)
post_i = np.where(~pre)[0]
t_3mm = next((float(t[j]) for j in post_i if tr[j] > 3.0), None)
bad = np.isnan(tr) | (cc < 0.4)
t_drop = next((float(t[j]) for j in post_i if j + 5 <= len(t) and np.all(bad[j:j+5])), None)
trm = np.array([np.nanmedian(tr[max(0, i - 4):i + 5]) for i in range(len(tr))])
t_slip_first = t_slip
jend = int(np.searchsorted(t, t_3mm or t_drop or t[-1])) - 1
if jend > 0 and trm[jend] > thr_t:
    j = jend
    while j > 0 and t[j - 1] >= tL and trm[j - 1] > thr_t: j -= 1
    t_slip = float(t[j])
ev_t = []
for j in post_i[3:]:
    if t_drop and t[j] >= t_drop: break
    if tr[j] - tr[j-3] > 0.1 and (not ev_t or t[j] - ev_t[-1] > 0.3): ev_t.append(float(t[j]))
def at(sig, tt):
    if tt is None: return None
    j = max(0, int(np.searchsorted(t, tt)) - 3); v = sig[j]
    return None if np.isnan(v) else round(float(v), 3)

with open(f'{OUT}/track2_{a.cam}.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['elapsed_s', 'dx_mm', 'dy_mm', 'trans_mm', 'rot_deg', 'ecc'])
    for i in range(len(t)): w.writerow([f'{t[i]:.4f}', f'{dx[i]*mm:.4f}', f'{dy[i]*mm:.4f}', f'{tr[i]:.4f}', f'{rot[i]:.3f}', f'{cc[i]:.3f}'])
summ = dict(trial=name, berry_id=info.get('berry_id'), diameter_mm=D, cam=a.cam, frames=len(t),
            px_per_mm_full=PXMM[a.cam],
            thr_trans_mm=round(thr_t, 3), thr_rot_deg=round(thr_r, 3), t_loosen=tL,
            t_slip_trans=t_tr, t_slip_rot=t_rot, t_slip=t_slip, t_slip_first=t_slip_first, t_drop=t_drop,
            first='rotation' if (t_rot and (not t_tr or t_rot < t_tr)) else ('translation' if t_tr else None),
            t_3mm=t_3mm, n_stick_slip=len(ev_t), stick_slip_t=[round(x, 3) for x in ev_t], rot_at_drop_deg=at(rot, t_drop), trans_at_drop_mm=at(tr, t_drop),
            slip_after_loosen_s=round(t_slip - tL, 3) if t_slip else None,
            drop_after_slip_s=round(t_drop - t_slip, 3) if (t_slip and t_drop) else None)
json.dump(summ, open(f'{OUT}/summary2_{a.cam}.json', 'w'), indent=2); print(json.dumps(summ, indent=2))

tac = {k: [] for k in ('t', 'fi', 'ft', 'tzi', 'tzt')}
try:
    for r in csv.DictReader(open(f'{T}/tactile_data.csv')):
        tac['t'].append(float(r['elapsed_s'])); tac['fi'].append(float(r['index_force_N'])); tac['ft'].append(float(r['thumb_force_N']))
        tac['tzi'].append(float(r['index_Tz'])); tac['tzt'].append(float(r['thumb_Tz']))
except Exception as e: print('tactile read:', e)
sm = lambda v: np.convolve(v, np.ones(25) / 25, 'same') if len(v) > 25 else v
fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
ax[0].plot(t, tr, 'k', label='translation'); ax[0].plot(t, dx*mm, label='dx'); ax[0].plot(t, dy*mm, label='dy')
ax[0].axhline(thr_t, ls=':', c='gray'); ax[0].set_ylabel('mm'); ax[0].set_ylim(-1.5, 8); ax[0].legend(loc='upper left')
ax[1].plot(t, rot, 'purple', label='rotation'); ax[1].axhline(thr_r, ls=':', c='gray'); ax[1].axhline(-thr_r, ls=':', c='gray')
ax[1].set_ylabel('deg'); ax[1].legend(loc='upper left'); b = ax[1].twinx(); b.plot(t, cc, 'g', alpha=.5); b.set_ylabel('ECC', color='g')
ax[2].plot(tac['t'], sm(tac['fi']), label='index F'); ax[2].plot(tac['t'], sm(tac['ft']), label='thumb F'); ax[2].set_ylabel('N'); ax[2].legend(loc='upper left')
ax[3].plot(tac['t'], sm(tac['tzi']), label='index Tz'); ax[3].plot(tac['t'], sm(tac['tzt']), label='thumb Tz'); ax[3].set_ylabel('Tz'); ax[3].legend(loc='upper left')
for x_, c_, l_ in ((tL, 'b', 'loosen'), (t_slip, 'orange', 'cam slip'), (t_drop, 'r', 'cam drop')):
    if x_:
        for ax_ in ax: ax_.axvline(x_, c=c_, ls='--')
        ax[0].text(x_, 3.1, l_, color=c_, fontsize=8)
for e in ev_t: ax[0].axvline(e, c='gray', lw=0.6)
ax[3].set_xlim(tL - a.pre, (t_drop or t[-1]) + 3); ax[3].set_xlabel('elapsed s')
fig.suptitle(f'{name} {info.get("berry_id")} {D} mm ({a.cam}) - first: {summ["first"]}'); fig.tight_layout()
fig.savefig(f'{OUT}/plot2_{a.cam}.png', dpi=105); print('saved ->', OUT)
