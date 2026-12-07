"""Merge the per-trial outputs into one table (paper_table.csv) used by paper_stats.py and paper_figures.py.
Inputs (in results/): review_trials.csv (review_analysis.py), results.csv (camera tracking), thresholds_g.csv (thresholds_g.py)."""
import os, sys, pandas as pd
D = sys.argv[1] if len(sys.argv) > 1 else "results"
X = pd.read_csv(os.path.join(D, "review_trials.csv"))
X = X.merge(pd.read_csv(os.path.join(D, "results.csv"))[["trial", "diameter_mm"]], on="trial", how="left")
X = X.merge(pd.read_csv(os.path.join(D, "thresholds_g.csv"))[["trial", "rate", "on_0.15", "on_0.3", "on_1.0"]], on="trial", how="left")
X["dd"] = X.t_drop.notna()
X.to_csv(os.path.join(D, "paper_table.csv"), index=False)
print(f"paper_table.csv: {len(X)} trials, {int(X.dd.sum())} drops")
