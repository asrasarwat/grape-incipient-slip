import json, glob, os, numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT = '/media/dataset_storage/toy/grape_rg'
OUT = os.path.expanduser('~/grape_analysis')
rows = []
for f in sorted(glob.glob(ROOT + '/trial_*/trial_info.json')):
    d = json.load(open(f)); q = d.get('qc', {})
    if not (isinstance(q, dict) and q.get('pass')): continue
    r = d.get('regrasp', {}) or {}; fire = r.get('fire', {}) or {}
    t_ls = d.get('loosen_start_elapsed_s', np.nan)
    mv = d.get('hand_move_after_loosen_s'); mv = mv if isinstance(mv, (int, float)) else np.nan
    Ff = r.get('Fz_at_fire_N') or [np.nan, np.nan]; F0 = r.get('loosen_start_Fz_sum_N') or np.nan
    rows.append(dict(
        trial=os.path.basename(os.path.dirname(f)), berry=d.get('berry_id'),
        diam=d.get('diameter_mm'), rate=d.get('loosen_rate_rad_s'), hold=d.get('hold_s'),
        result=r.get('result'), stick_at_fire=fire.get('stick_frac'),
        t_alarm=fire.get('fired_elapsed_s', np.nan) - t_ls,
        t_alarm_from_move=fire.get('fired_elapsed_s', np.nan) - t_ls - mv,
        rad_alarm=r.get('loosen_rad_at_fire'),
        F_frac=np.nansum(Ff) / F0,
        lat_cmd=r.get('latency_fire_to_command_s'), restore=r.get('grip_restored_s'),
        Fmax=np.nanmax(r.get('max_Fz_N') or [np.nan]), Flim=d.get('max_force_N'),
        backoffs=r.get('backoffs'), Fend=np.nanmean(r.get('Fz_end_N') or [np.nan])))
df = pd.DataFrame(rows).sort_values(['diam', 'trial'])
df.to_csv(f'{OUT}/regrasp_summary.csv', index=False)
n = len(df); k = (df.result == 'caught').sum()
z = 1.96; p = k / n; c = (p + z*z/(2*n)) / (1 + z*z/n); h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
print(f'Trials {n} | caught {k}/{n} = {100*p:.0f}%  Wilson 95% CI [{100*(c-h):.1f}, {100*min(1,c+h):.1f}]%')
def mi(x): x = x.dropna(); return f'{x.median():.3f} [{x.quantile(.25):.3f}-{x.quantile(.75):.3f}]'
cols = ['t_alarm', 't_alarm_from_move', 'rad_alarm', 'F_frac', 'stick_at_fire', 'lat_cmd', 'restore', 'Fmax', 'Fend', 'backoffs']
for g, s in list(df.groupby('diam')) + [('ALL', df)]:
    print(f'\n== {g} mm  n={len(s)}  caught {(s.result=="caught").sum()}')
    for c_ in cols: print(f'  {c_:18s} {mi(s[c_])}')
print('\nTrials with backoffs > 0 or Fmax > Flim:'); print(df[(df.backoffs > 0) | (df.Fmax > df.Flim)][['trial', 'berry', 'backoffs', 'Fmax', 'Flim']].to_string(index=False))
print('\nLoosen rate counts:'); print(df.groupby(['diam', 'rate']).size().unstack(fill_value=0))

plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.2))
sizes = sorted(df.diam.unique()); rng = np.random.default_rng(0)
panels = [('F_frac', 'Grip force remaining at alarm\n(fraction of loosening start)', None),
          ('restore', 'Time to restore 80% grip (s)', None),
          ('Fmax', 'Peak normal force after regrasp (N)', 'Flim')]
for a, (col, lab, lim) in zip(ax, panels):
    for i, s in enumerate(sizes):
        y = df[df.diam == s][col].values
        a.scatter(i + rng.uniform(-.12, .12, len(y)), y, s=14, color='#3b6ea5', edgecolor='white', linewidth=.5, zorder=3)
        a.hlines(np.nanmedian(y), i - .25, i + .25, color='black', linewidth=1.5, zorder=4)
    if lim: a.axhline(df[lim].iloc[0], color='#b03a2e', linestyle='--', linewidth=1); a.text(len(sizes) - .5, df[lim].iloc[0], ' safety limit', color='#b03a2e', va='bottom', ha='right', fontsize=7)
    a.set_xticks(range(len(sizes))); a.set_xticklabels([f'{s:.0f}' for s in sizes]); a.set_xlabel('Grape diameter (mm)'); a.set_ylabel(lab)
    a.grid(axis='y', color='#e5e5e5', linewidth=.5); a.set_axisbelow(True)
ax[0].set_ylim(0, 1.05)
for a, t in zip(ax, 'abc'): a.set_title(f'({t})', loc='left', fontsize=8)
fig.tight_layout()
for e in ('pdf', 'png'): fig.savefig(f'{OUT}/fig_regrasp.{e}', dpi=300)
print(f'\nSaved {OUT}/fig_regrasp.pdf/.png and regrasp_summary.csv')
