import os, sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OK, OUT = '/media/dataset_storage/toy/grape_rg', os.path.expanduser('~/grape_analysis')
S = pd.read_csv(f'{OUT}/regrasp_summary.csv')
if len(sys.argv) > 1: EX = sys.argv[1]
else:
    z = lambda c: (S[c] - S[c].median()).abs() / (S[c].quantile(.75) - S[c].quantile(.25))
    EX = S.loc[(z('F_frac') + z('rad_alarm')).idxmin(), 'trial']
p = f'{OK}/{EX}'; d = json.load(open(p + '/trial_info.json')); r = d['regrasp']
t_l, t_f = d['loosen_start_elapsed_s'], r['fire']['fired_elapsed_s']
st, td, jl = pd.read_csv(p + '/regrasp_stick.csv'), pd.read_csv(p + '/tactile_data.csv'), pd.read_csv(p + '/joint_log.csv')
w0, w1 = t_l - 5, t_f + 4
BL, OR, RD, GR = '#3b6ea5', '#d08c2b', '#b03a2e', '#888888'
plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(3, 1, figsize=(3.5, 3.9), sharex=True)
m = (st.elapsed_s >= w0) & (st.elapsed_s <= w1)
ax[0].plot(st.elapsed_s[m]-t_l, st.min_stick_frac[m], color='#c8c8c8', lw=.6, label='raw')
ax[0].plot(st.elapsed_s[m]-t_l, st.median_n[m], color=BL, lw=1.2, label='5-sample median')
ax[0].axhline(r['detector']['stick_alarm']['limit'], color=RD, ls='--', lw=.8)
ax[0].set_ylabel('$S_{\\min}$'); ax[0].set_ylim(min(0.85, st.median_n[m].min() - .02), 1.05)
ax[0].legend(frameon=False, fontsize=6, loc='lower left')
m = (td.elapsed_s >= w0) & (td.elapsed_s <= w1); sm = lambda x: pd.Series(x.values).rolling(15, center=True, min_periods=1).median()
ax[1].plot(td.elapsed_s[m]-t_l, sm(td.index_force_N[m].abs()), color=BL, lw=1, label='index')
ax[1].plot(td.elapsed_s[m]-t_l, sm(td.thumb_force_N[m].abs()), color=OR, lw=1, label='thumb')
ax[1].set_ylabel('Normal force (N)'); ax[1].set_ylim(bottom=0); ax[1].legend(frameon=False, fontsize=6, loc='lower left', ncol=2)
m = (jl.elapsed_s >= w0) & (jl.elapsed_s <= w1); x = jl.elapsed_s[m]-t_l
ax[2].plot(x, jl['cmd_3'][m] - jl['cmd_3'][m].iloc[0], color='#333333', lw=1.1)
ax[2].set_ylabel('Commanded DIP\nchange (rad)'); ax[2].set_xlabel('Time from loosening onset (s)')
for a in ax:
    a.axvspan(t_f-t_l, w1-t_l, color='#f0f0f0', lw=0, zorder=0)
    a.axvline(0, color=GR, lw=.7, ls=':'); a.axvline(t_f-t_l, color=RD, lw=.7, ls=':')
ax[0].text(0, 0.97, ' loosening', va='top', color=GR, fontsize=6, transform=ax[0].get_xaxis_transform())
ax[0].text(t_f-t_l, 0.97, 'alarm → regrasp ', va='top', color=RD, fontsize=6, ha='right', transform=ax[0].get_xaxis_transform())
for a, t in zip(ax, 'abc'): a.set_title(f'({t})', loc='left', fontsize=8, pad=9 if t == 'a' else 2)
fig.tight_layout()
for e in ('pdf', 'png'): fig.savefig(f'{OUT}/fig_regrasp_example.{e}', dpi=300)
s = S[S.trial == EX].iloc[0]
print(f'{EX}: {d["diameter_mm"]} mm, {d["loosen_rate_rad_s"]} rad/s | alarm {t_f-t_l:.2f} s, {s.rad_alarm:.3f} rad, force left {100*s.F_frac:.0f}%, restore {s.restore:.3f} s')
