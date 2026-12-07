#!/usr/bin/env python3
"""Rotation-corrected fingertip tracking (camera 2).
The bottom fingertip is tracked as a rigid body (rotation + translation, ECC Euclidean) over a masked plate region,
initialised each frame by template matching on its fixings. Its motion is then evaluated AT THE CONTACT POINT
(top surface of the fingertip, under the berry), so the berry's slip relative to the fingertip is corrected for the
fingertip's rotation. Gravity = -x in camera 2.
Usage: python3 track_rot.py [N_TRIALS]  -> track/<trial>/hand_rot_cam2.csv, rot_events.csv, rot_checks.txt, rot_debug/*.jpg"""
import os, sys, numpy as np, pandas as pd, cv2, warnings
from multiprocessing import Pool
from scipy import stats
warnings.filterwarnings('ignore')
A = os.path.expanduser('~/grape_analysis')
PX_MM = 25.75; MM_PER_HPX = 2.0 / PX_MM
TW, TH, SEARCH = 100, 60, 70
ROWS, COLS = (380, 500), (0, 260)
DT = 0.05
THR = (0.15, 0.3, 1.0)
CLAHE = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
CRIT = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)

def rd(p):
    im = cv2.imread(p, cv2.IMREAD_REDUCED_GRAYSCALE_2)
    return None if im is None else CLAHE.apply(im)

def pick_template(ref):
    g = cv2.magnitude(cv2.Sobel(ref.astype(np.float32), cv2.CV_32F, 1, 0), cv2.Sobel(ref.astype(np.float32), cv2.CV_32F, 0, 1))
    best, bxy = -1, None
    for y in range(ROWS[0], min(ROWS[1], ref.shape[0]) - TH, 8):
        for x in range(COLS[0], COLS[1] - TW, 8):
            w = ref[y:y+TH, x:x+TW]
            if (w > 245).mean() > 0.01: continue
            e = float(g[y:y+TH, x:x+TW].std())
            if e > best: best, bxy = e, (x, y)
    return bxy

def plate_top(ref, x0, y0):
    """row of the fingertip's top surface: strongest bright-above / dark-below edge above the fixings"""
    g = cv2.GaussianBlur(ref.astype(np.float32), (5, 5), 1.5)
    lo, hi = max(0, y0 - 110), max(1, y0 - 5)
    rows = []
    for x in range(x0 + TW, min(ref.shape[1] - 1, x0 + TW + 220), 4):
        col = g[lo:hi, x]
        if len(col) < 8: continue
        d = col[:-4] - col[4:]                       # bright above, dark below -> positive
        i = int(np.argmax(d))
        if d[i] > 15: rows.append(lo + i + 2)
    return float(np.median(rows)) if len(rows) >= 5 else float(y0 - 38)

def tmatch(im, tpl, kx, ky):
    sx0, sy0 = max(0, kx - SEARCH), max(0, ky - SEARCH)
    win = im[sy0:min(im.shape[0], ky+TH+SEARCH), sx0:min(im.shape[1], kx+TW+SEARCH)]
    r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    _, sc, _, (j, i) = cv2.minMaxLoc(r)
    return (sx0 + j, sy0 + i), sc

def to3(W):
    M = np.eye(3); M[:2] = W; return M

def track_trial(args):
    trial, root, tl, td = args
    T = os.path.join(root, trial); out = f'{A}/track/{trial}'
    try:
        ts = pd.read_csv(f'{T}/camera_cam2_timestamps.csv'); ts = ts[ts.saved == 1]
        t_end = td if td == td else ts.elapsed_s.max()
        ts = ts[(ts.elapsed_s >= tl - 5) & (ts.elapsed_s <= t_end + 0.05)]
        keep, last = [], -1e9
        for _, r in ts.iterrows():
            p = f"{T}/camera_cam2/frame_{int(r.frame):06d}.png"
            if r.elapsed_s - last >= DT and os.path.exists(p): keep.append((r.elapsed_s, p)); last = r.elapsed_s
        pre = [k for k in keep if k[0] < tl]
        ref = next((x for x in (rd(p) for _, p in reversed(pre)) if x is not None), None)
        if ref is None: return trial, 'no reference frame'
        x0, y0 = pick_template(ref)
        yc = plate_top(ref, x0, y0)
        # rigid region: fingertip body from just below its top surface down, left part of the image, LEDs masked
        ry0, ry1, rx0, rx1 = int(yc + 4), ref.shape[0], 0, min(ref.shape[1], x0 + TW + 260)
        crop = lambda im: im[ry0:ry1, rx0:rx1]
        pc = np.array([x0 + TW + 110 - rx0, yc - ry0, 1.0])             # contact point (crop coords)
        ps = np.array([x0 + TW/2 - rx0, y0 + TH/2 - ry0, 1.0])          # fixings centre (crop coords)
        key = crop(ref).astype(np.float32); kmask = ((crop(ref) < 235)).astype(np.uint8)
        Mkey = np.eye(3)                                                  # ref crop -> key crop
        tpl = ref[y0:y0+TH, x0:x0+TW]; kx, ky = x0, y0
        prev, Mprev, rows, rekeys, fails = ref, np.eye(3), [], 0, 0
        for t, p in keep:
            im = rd(p)
            if im is None: continue
            (mx, my), sc = tmatch(im, tpl, kx, ky)                       # translation guess from the fixings
            Mg = np.linalg.inv(Mkey) @ Mprev                              # previous motion relative to the key frame
            W = Mg[:2].astype(np.float32).copy()
            psk = (Mkey @ ps)[:2]                                         # fixings centre in key-crop coords
            W[:, 2] += (psk + np.array([mx - kx, my - ky])) - (W[:, :2] @ psk + W[:, 2])   # match the fixings guess
            try:
                cc, W = cv2.findTransformECC(key, crop(im).astype(np.float32), W, cv2.MOTION_EUCLIDEAN, CRIT, kmask, 5)
            except cv2.error:
                cc = 0.0; fails += 1
            if cc < 0.85:                                                 # re-key on the previous frame
                key = crop(prev).astype(np.float32); kmask = (crop(prev) < 235).astype(np.uint8); Mkey = Mprev.copy()
                tpl_y = int(np.clip(round((Mprev @ ps)[1] + ry0 - TH/2), 0, im.shape[0]-TH))
                tpl_x = int(np.clip(round((Mprev @ ps)[0] + rx0 - TW/2), 0, im.shape[1]-TW))
                tpl, kx, ky = prev[tpl_y:tpl_y+TH, tpl_x:tpl_x+TW], tpl_x, tpl_y; rekeys += 1
                W = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
                try:
                    cc, W = cv2.findTransformECC(key, crop(im).astype(np.float32), W, cv2.MOTION_EUCLIDEAN, CRIT, kmask, 5)
                except cv2.error:
                    cc = 0.0; fails += 1
            M = to3(W) @ Mkey                                              # ref crop -> current crop
            dc, ds = (M @ pc - pc)[:2], (M @ ps - ps)[:2]
            th = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
            rows.append((t, dc[0]*MM_PER_HPX, dc[1]*MM_PER_HPX, ds[0]*MM_PER_HPX, ds[1]*MM_PER_HPX, th, cc))
            prev, Mprev = im, M
        H = pd.DataFrame(rows, columns=['elapsed_s', 'contact_dx_mm', 'contact_dy_mm', 'fix_dx_mm', 'fix_dy_mm', 'rot_deg', 'cc'])
        H.to_csv(f'{out}/hand_rot_cam2.csv', index=False)
        os.makedirs(f'{A}/rot_debug', exist_ok=True)
        last_im = rd(keep[-1][1])
        if last_im is not None and len(H):
            a = cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR); b = cv2.cvtColor(last_im, cv2.COLOR_GRAY2BGR)
            P0 = (int(pc[0] + rx0), int(pc[1] + ry0)); M = Mprev; P1 = M @ pc
            for img, pt, col in ((a, P0, (0, 255, 0)), (b, (int(P1[0] + rx0), int(P1[1] + ry0)), (0, 0, 255))):
                cv2.circle(img, pt, 6, col, 2); cv2.line(img, (0, int(yc)), (img.shape[1], int(yc)), (255, 200, 0), 1)
            cv2.rectangle(a, (rx0, ry0), (rx1, ry1 - 1), (0, 255, 0), 1)
            cv2.imwrite(f'{A}/rot_debug/{trial}.jpg', np.hstack([a, b]), [cv2.IMWRITE_JPEG_QUALITY, 75])
        return trial, dict(n=len(H), rekeys=rekeys, fails=fails, cc_p5=round(float(H.cc.quantile(.05)), 3),
                           rot_end_deg=round(float(H.rot_deg.iloc[-1]), 2), lever_mm=round((ps[1] - pc[1]) * MM_PER_HPX, 2))
    except Exception as e:
        return trial, f'error {e}'

def onset(t, g, th, t_end, conf=0.25):
    m = t <= t_end; t, g = t[m], g[m]; run = None
    for ti, a in zip(t, g >= th):
        if a:
            run = ti if run is None else run
            if ti - run >= conf: return run
        else: run = None
    return np.nan

if __name__ == '__main__':
    R = pd.read_csv(f'{A}/results.csv')
    if len(sys.argv) > 1: R = R[R.t_drop.notna()].head(int(sys.argv[1]))
    jobs = [(r.trial, r.root, r.t_loosen, r.t_drop) for _, r in R.iterrows()]
    with Pool(6) as pool:
        for k, (trial, info) in enumerate(pool.imap_unordered(track_trial, jobs)):
            print(f'  [{k+1}/{len(jobs)}] {trial}: {info}', flush=True)
    OUT = open(f'{A}/rot_checks.txt', 'w')
    def say(s=''):
        print(s); OUT.write(s + '\n')
    X = pd.read_csv(f'{A}/extra_alarms.csv'); X = X[(X.cf == 0.10) & (X.fing == 'min') & (X.conf == 0.25)].set_index('trial')
    L = pd.read_csv(f'{A}/tactile_lead.csv').set_index('trial')
    sm = lambda v: pd.Series(v).rolling(9, center=True, min_periods=1).median().to_numpy(copy=True)
    ev = []
    for _, r in R.iterrows():
        gp, hp = f'{A}/track/{r.trial}/track2_cam2.csv', f'{A}/track/{r.trial}/hand_rot_cam2.csv'
        if not (os.path.exists(gp) and os.path.exists(hp)): continue
        G, H = pd.read_csv(gp), pd.read_csv(hp)
        H = H[H.cc >= 0.7]
        if len(H) < 10: continue
        t = G.elapsed_s.values; tl, td = r.t_loosen, r.t_drop
        hc = np.interp(t, H.elapsed_s.values, H.contact_dx_mm.values)
        hf = np.interp(t, H.elapsed_s.values, H.fix_dx_mm.values)
        rot = np.interp(t, H.elapsed_s.values, H.rot_deg.values)
        g_rel = sm(-(G.dx_mm.values - hc)); g_fix = sm(-(G.dx_mm.values - hf))
        b = (t >= tl - 1) & (t < tl)
        if b.sum() < 3: continue
        g_rel -= np.nanmedian(g_rel[b]); g_fix -= np.nanmedian(g_fix[b])
        t_end = (td - 0.05) if td == td else t[-1]
        hold = (t >= tl - 5) & (t < tl)
        e = dict(trial=r.trial, d=r.diameter_mm, dropped=td == td, t_loosen=tl, t_drop=td,
                 rot_at_end_deg=float(np.interp(t_end, t, rot)), rel_sd_hold_um=1e3*float(np.nanstd(g_rel[hold])),
                 t_alarm=X.t_alarm.get(r.trial, np.nan), t_alarm_k5=L.min_stick_frac_t.get(r.trial, np.nan))
        for th in THR:
            e[f'rel_{th}'] = onset(t, g_rel, th, t_end); e[f'fix_{th}'] = onset(t, g_fix, th, t_end)
        for key in ('t_alarm', 't_alarm_k5'):
            ta = e[key]
            e[f'rel_at_{key}'] = float(np.interp(ta, t, g_rel)) if (ta == ta and ta < t_end) else np.nan
        ev.append(e)
    E = pd.DataFrame(ev); E.to_csv(f'{A}/rot_events.csv', index=False); dr = E[E.dropped]
    say(f'Trials: {len(E)} (dropped {len(dr)})')
    say(f'Fingertip rotation by the end of loosening (deg): median {dr.rot_at_end_deg.median():.2f}, IQR {dr.rot_at_end_deg.quantile(.25):.2f} to {dr.rot_at_end_deg.quantile(.75):.2f}')
    say(f'Contact-point relative trace noise during hold (um): median {E.rel_sd_hold_um.median():.1f}, 95th {E.rel_sd_hold_um.quantile(.95):.1f}')
    say('\nFingertip-relative slip onsets (dropped trials):   contact point (rotation-corrected)  |  fixings point (old)')
    for th in THR:
        say(f'  {th} mm: {dr[f"rel_{th}"].notna().sum()}/{len(dr)}, median {(dr.t_drop - dr[f"rel_{th}"]).median():.2f} s before drop'
            f'   |  {dr[f"fix_{th}"].notna().sum()}/{len(dr)}, median {(dr.t_drop - dr[f"fix_{th}"]).median():.2f} s')
    for key, lab in (('t_alarm_k5', 'paper alarm (k=5, causal, online-logged)'), ('t_alarm', 'offline recompute (k=5, causal)')):
        say(f'\nAlarm vs rotation-corrected slip -- {lab}:')
        for th in THR:
            s = dr.dropna(subset=[key, f'rel_{th}']); s = s[s[key] < s.t_drop]
            k = int((s[key] < s[f'rel_{th}']).sum()); n = len(s)
            p = stats.binomtest(k, n, 0.5, alternative='greater').pvalue if n else np.nan
            say(f'  {th} mm: alarm first in {k}/{n} (one-sided sign p={p:.3g}); median lead {(s[f"rel_{th}"] - s[key]).median():+.2f} s')
        s = dr[f'rel_at_{key}'].dropna()
        say(f'  slip already present at the alarm (mm): median {s.median():.3f}, IQR {s.quantile(.25):.3f} to {s.quantile(.75):.3f}; '
            f'<0.15 mm in {(s < .15).sum()}/{len(s)}, <0.3 mm in {(s < .3).sum()}/{len(s)}, <1.0 mm in {(s < 1).sum()}/{len(s)}')
    say('\nWrote rot_events.csv, rot_checks.txt, track/<trial>/hand_rot_cam2.csv, rot_debug/<trial>.jpg')
