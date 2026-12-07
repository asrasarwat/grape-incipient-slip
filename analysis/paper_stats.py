"""Every number reported in Sections V-A to V-H of the paper, from the files in results/.
Usage: python3 paper_stats.py [results_dir]
Needs: paper_table.csv (make_table.py), review3_trials.csv (review3.py), review4_force_rule.csv (review4.py),
       rot_events.csv (track_rot.py; optional, for the fingertip-relative slip comparison)."""
import os, sys, numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
D0 = sys.argv[1] if len(sys.argv) > 1 else "results"
X = pd.read_csv(os.path.join(D0, "paper_table.csv")); dr = X[X.dd].copy(); nd = X[~X.dd]
rng = np.random.default_rng(0)
def lead(d, c): return d.t_drop - d[c]
def rk(v): return stats.rankdata(v)
def pcor(x, y, Z):
    Zr = np.column_stack([np.ones(len(x))] + [rk(z) for z in Z.T])
    rx = rk(x) - Zr @ np.linalg.lstsq(Zr, rk(x), rcond=None)[0]; ry = rk(y) - Zr @ np.linalg.lstsq(Zr, rk(y), rcond=None)[0]
    return np.corrcoef(rx, ry)[0, 1]
def boot(f, n, B=5000):
    v = [f(rng.integers(0, n, n)) for _ in range(B)]; return np.nanpercentile(v, [2.5, 97.5]).round(2)

print("== Detection and warning (Sections V-B, V-C)")
for k in ("3", "5"):
    l = lead(dr, "ta" + k); w = l >= 1; y = X["ta" + k].notna().astype(int)
    m = sm.Logit(y, sm.add_constant(X[["F"]])).fit(disp=0); b0, b1 = m.params
    print(f" k={k}: alarms {y.sum()}/{len(X)}, warned >=1 s {w.sum()}/{len(dr)}, median warning {l[w].median():.1f} s "
          f"(IQR {l[w].quantile(.25):.1f}-{l[w].quantile(.75):.1f}), force left {dr.loc[w, 'frem' + k].median():.2f}, "
          f"opening {(dr.rate * l)[w].median():.2f} rad; logistic p={m.pvalues['F']:.2g}, F50/80/90 = "
          + ", ".join(f"{(np.log(p / (1 - p)) - b0) / b1:.2f}" for p in (.5, .8, .9)) + " N")
    print("   per target: " + ", ".join(f"{t:g} N {g['ta' + k].notna().sum()}/{len(g)}" for t, g in X.groupby("target"))
          + f"; non-drop alarms {nd['ta' + k].notna().sum()}/{len(nd)}; holding FA {int(X['hold_fa' + k].sum())}")
    m2 = sm.Logit(y, sm.add_constant(X[["F", "diameter_mm"]])).fit(disp=0)
    g = [x for x in (l[w & (dr.diameter_mm == d)].values for d in sorted(dr.diameter_mm.unique())) if len(x)]
    print(f"   diameter coef {m2.params['diameter_mm']:.2f} +/- {m2.bse['diameter_mm']:.2f} (p={m2.pvalues['diameter_mm']:.2f}); "
          f"Kruskal-Wallis on warnings H={stats.kruskal(*g)[0]:.2f}, p={stats.kruskal(*g)[1]:.2f}")
    cam = dr.t_loosen + dr["on_0.3"].fillna(dr.t_drop - dr.t_loosen); d = (cam - dr["ta" + k]).dropna()
    print(f"   before camera 0.3 mm onset: {(d > 0).sum()}/{len(d)}, median lead {d.median():.1f} s")

print("== Table III (per diameter): d, n, mean F, drops, warned k=3, k=5, median warning k=3, k=5")
for d, g in X.groupby("diameter_mm"):
    gd = g[g.dd]; l3, l5 = lead(gd, "ta3"), lead(gd, "ta5")
    print(f"  {d:g} {len(g)} {g.F.mean():.2f} {len(gd)} {(l3 >= 1).sum()} {(l5 >= 1).sum()} {l3[l3 >= 1].median():.1f} {l5[l5 >= 1].median():.1f}")

print("== Contact loss and metrology (Sections V-A, V-F)")
for k in ("3", "5"):
    a = dr[dr["ta" + k].notna()]; f = X["ta" + k].notna()
    print(f" k={k}: slip cells out of contact {a['slip_lost' + k].median():.2f}, stuck {a['stuck_lost' + k].median():.2f} "
          f"(Wilcoxon p={stats.wilcoxon(a['slip_lost' + k], a['stuck_lost' + k]).pvalue:.2g}); in-contact S kept {(f & X['tac' + k].notna()).sum()}/{f.sum()}; "
          f"slip cells in outer half {a['slip_edge' + k].median():.2f}; holding SD of S: median {X['S_hold_sd' + k].median():.3f}, 95th pct {X['S_hold_sd' + k].quantile(.95):.3f}")
print(f" |M| median index {X.nM_index.median():.0f}, thumb {X.nM_thumb.median():.0f}")

print("== Held-out choice of k (Section III-C): warned drops per k in each half")
for name, sel in (("24-28 mm", dr.diameter_mm <= 28), ("29-33 mm", dr.diameter_mm >= 29), ("odd", dr.diameter_mm.astype(int) % 2 == 1), ("even", dr.diameter_mm.astype(int) % 2 == 0)):
    print(f"  {name}: " + ", ".join(f"k={kv} {int((lead(dr[sel], 'ta' + kc) >= 1).sum())}" for kc, kv in (("5", 5), ("4", 4), ("3", 3), ("2", 2), ("1", 1.5))))

print("== Comparison detectors, same alarm rule (Section V-G, Table IV)")
A = pd.read_csv(os.path.join(D0, "review3_trials.csv")).drop(columns=["dropped", "t_loosen", "t_drop"])
C = dr.merge(A, on="trial"); XA = X.merge(A, on="trial")
cols = {"stick k=3": ("ta3", "frem3"), "stick k=5": ("ta5", "frem5"), "entropy 4s": ("ta_ent4", "frem_ent4"), "residual 4s": ("ta_res4", "frem_res4")}
for lab, (c, fc) in cols.items():
    w = (lead(C, c) >= 1).values; S = C[w]; xa = (S.t_drop - S.t_loosen).values; ya = (S[c] - S.t_loosen).values; Z = S[["rate", "target"]].values
    print(f"  {lab}: warned {w.sum()}, median warning {lead(S, c).median():.1f} s, force left {S[fc].median():.2f}, alarm at {((S[c] - S.t_loosen) / (S.t_drop - S.t_loosen)).median():.2f} of time, "
          f"rho {stats.spearmanr(xa, ya)[0]:.2f} {boot(lambda i: stats.spearmanr(xa[i], ya[i])[0], len(xa))}, partial {pcor(xa, ya, Z):.2f} {boot(lambda i: pcor(xa[i], ya[i], Z[i]), len(xa))}")
for b_ in ("ta_ent4", "ta_res4"):
    w = (lead(C, "ta3") >= 1) & (lead(C, b_) >= 1); S = C[w]; xa = (S.t_drop - S.t_loosen).values; A_ = (S.ta3 - S.t_loosen).values; B_ = (S[b_] - S.t_loosen).values; Z = S[["rate", "target"]].values
    g = lambda i: stats.spearmanr(xa[i], A_[i])[0] - stats.spearmanr(xa[i], B_[i])[0]; f = lambda i: pcor(xa[i], A_[i], Z[i]) - pcor(xa[i], B_[i], Z[i])
    print(f"  stick k=3 minus {b_}: n {w.sum()}, raw {g(np.arange(len(xa))):.2f} {boot(g, len(xa))}, partial {f(np.arange(len(xa))):.2f} {boot(f, len(xa))}")
w = (lead(C, "ta3") >= 1) & (lead(C, "ta_ent4") >= 1)
print(f"  matched force left: stick {C[w].frem3.median():.2f} vs entropy {C[w].frem_ent4.median():.2f} (Wilcoxon p={stats.wilcoxon(C[w].frem3, C[w].frem_ent4).pvalue:.2g})")
kept = {a: ((XA[a].notna() & XA[b].notna()).sum(), XA[a].notna().sum()) for a, b in (("ta3", "tac3"), ("ta5", "tac5"), ("ta_ent4", "ta_entC4"), ("ta_res4", "ta_resC4"))}
print("  alarms kept on in-contact cells: " + ", ".join(f"{a} {k_}/{n_}" for a, (k_, n_) in kept.items())
      + f"; Fisher stick vs entropy p={stats.fisher_exact([[kept['ta3'][0], kept['ta3'][1] - kept['ta3'][0]], [kept['ta_ent4'][0], kept['ta_ent4'][1] - kept['ta_ent4'][0]]])[1]:.3f}")

print("== Angle rule and force rule calibrated at 2.5 N (Section V-H)")
dr["ang_m1"] = dr.rate * (dr.t_drop - 1 - dr.t_loosen); tac = lead(dr, "ta3") >= 1; low = dr.target < 2.5
def compare(name, warned):
    ot, of = int((tac & ~warned & low).sum()), int((warned & ~tac & low).sum())
    print(f"  {name}: per target " + ", ".join(f"{t:g} N {int(warned[dr.target == t].sum())}/{int((dr.target == t).sum())} (S {int(tac[dr.target == t].sum())})" for t in sorted(dr.target.unique()))
          + f"; at 1.0-2.0 N stick-only {ot}, rule-only {of}, sign test p={stats.binomtest(ot, ot + of, .5).pvalue:.2g}" if ot + of else "")
g25 = dr[dr.target == 2.5]; n25 = int(tac[dr.target == 2.5].sum())
th_all = g25.ang_m1.min(); th_match = np.sort(g25.ang_m1.values)[len(g25) - n25]
for th in (0.27, th_all, th_match): compare(f"angle {th:.2f} rad", dr.ang_m1 >= th)
F = pd.read_csv(os.path.join(D0, "review4_force_rule.csv")).drop(columns=["dropped", "t_loosen", "t_drop"]); DF = dr.merge(F, on="trial")
Xs = [round(x, 2) for x in np.arange(.30, .951, .01)]; wf = lambda x: (DF.t_drop - DF[f"tF{int(round(x * 100))}"]) >= 1
g25f = DF.target == 2.5; x_all = min(x for x in Xs if wf(x)[g25f].all()); x_match = min(x for x in Xs if wf(x)[g25f].sum() == n25)
for x in (x_all, x_match):
    compare(f"force fraction X={x:.2f}", wf(x).values & np.ones(len(dr), bool))
    h = F[F.hold_tested]; print(f"    holding FA {int(h[f'faF{int(round(x * 100))}'].sum())}/{len(h)}, warned overall {int(wf(x).sum())}/{len(DF)}")

try:
    E = pd.read_csv(os.path.join(D0, "rot_events.csv"))[["trial", "rel_0.15", "rel_0.3", "rel_1.0"]]
    R = dr.merge(E, on="trial")
    print("== Fingertip-relative slip (Section V-C)")
    for th in ("0.3", "1.0"):
        c = "rel_" + th; v = R[c].notna(); print(f"  {th} mm present in {v.sum()}/{len(R)} drops, median {(R.t_drop - R[c])[v].median():.1f} s before the drop")
    for k in ("ta3", "ta5"):
        for th in ("0.15", "0.3", "1.0"):
            c = "rel_" + th; s = R.dropna(subset=[k, c]); s = s[s[k] < s.t_drop]; first = int((s[k] < s[c]).sum())
            print(f"  {k} before {th} mm: {first}/{len(s)} (p={stats.binomtest(first, len(s), .5, alternative='greater').pvalue:.2g}), median lead {(s[c] - s[k]).median():.1f} s")
except FileNotFoundError:
    print("(rot_events.csv not found: relative-slip comparison skipped)")
