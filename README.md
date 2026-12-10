# Stick-Fraction Measurement of Incipient Slip in Soft Grape Grasping

Code and processed results for the paper:

> A. Sarwat and W. Lu, "Stick-Fraction Measurement from Vision-Based Tactile Sensing for Early Warning of Incipient Slip in Soft Grape Grasping," submitted to *IEEE Transactions on Instrumentation and Measurement*, 2026.

The **stick fraction** is the share of the force-segmented tactile contact patch whose markers still move rigidly with the patch. It needs no training: both thresholds are set for every grasp from the sensor's own noise, measured during the first 24 fresh marker frames of a stable hold. A sustained drop below the holding baseline (5-sample median, 0.25 s persistence) raises an incipient-slip alarm. The paper reports two settings of the noise multiplier: *k* = 3 (main) and *k* = 5 (conservative).

## Hardware
- LEAP Hand (16 DoF), two-finger pinch (index and thumb)
- Two Xense vision-based tactile fingertips
- Two Hikrobot colour cameras with LED ring lights, 6 cm from the grape (ground truth only)
- Mintasca GLUON-6L3 arm in a 4-DoF configuration (pick-and-place)
- Ubuntu 20.04, ROS Noetic, Xense SDK 1.7.0

## Repository layout
```
robot/      trial recording, closed-loop regrasp, pick-and-place
camera/     camera ground truth: drop time, berry displacement, fingertip-relative slip
analysis/   stick fraction, alarm, comparison detectors, statistics and figures
results/    per-trial processed results; every number in the paper is computed from these
docs/       setup figures
```

## Reproducing the paper from `results/` (no raw data needed)
```bash
pip install -r requirements.txt
cd analysis
python3 make_table.py ../results            # merges the per-trial results into results/paper_table.csv
python3 paper_stats.py ../results           # prints every number in Sections V-A to V-H
python3 paper_figures.py ../results ../figures   # Figs. 5-8
```

## Recomputing the results from the raw recordings
These scripts read the raw trials (`taxels.npz` per trial). The data path of each trial is the `root` column of `results/results.csv`; the closed-loop scripts use `ROOT` at the top of the file. Change these to your data location.

| Script | Produces | Paper |
|---|---|---|
| `camera/thresholds_g.py` | `thresholds_g.csv`: camera events (0.15 / 0.3 / 1.0 mm, drop) | V-C |
| `camera/track_slip2.py`, `camera/track_rot.py` | berry tracking; rotation-corrected fingertip-relative slip (`rot_events.csv`) | V-C |
| `analysis/review_analysis.py` | `review_trials.csv`: stick fraction and alarm for every trial and *k*, contact-loss test, holding noise and false alarms | V-A to V-F |
| `analysis/review_variants.py` | `review_variants.csv/.txt`: one-parameter variations | V-F, Table S3 |
| `analysis/review3.py` | `review3_trials.csv`: entropy and rigid-fit residual under the same alarm rule; online/offline agreement; Fig. 4 | V-G, V-H |
| `analysis/review4.py` | `review4_force_rule.csv`: grip-force rule, shear-to-normal ratio, force rate | V-G, V-H |
| `analysis/rg_check.py` | `rg_check.csv`: closed-loop alarm recomputed from the stored marker fields | V-H |
| `analysis/regrasp.py`, `regrasp_offline.py`, `fig_regrasp_example.py` | closed-loop results, Figs. 9-10 | V-H |
| `analysis/fig_stick_map_v2.py` | Fig. 3 | V-A |
| `analysis/press_analysis.py` | `press_trials.csv`, `press_summary.txt`: press trials at a fixed grip pose and no-press controls | VI-D, Supp. S-VII, Table S8 |
| `analysis/fig_press.py` | Fig. S1 (force and stick fraction in three press trials and one control) | Supp. S-VII |

The scripts read and write their CSV files in the working directory, and `review_variants.py` holds the core functions (`finger`, `smin`, `alarm`) that the others load. Run them from one folder that holds both:
```bash
mkdir work && cp analysis/*.py camera/*.py results/*.csv work/ && cd work
python3 review_analysis.py   # then review_variants.py, review3.py, review4.py, rg_check.py
```

## Press test at a fixed grip pose (supplementary Section S-VII)
After the grasp, the finger joints are held at a fixed pose; at the cue an operator presses the top of the grape downwards by hand with a cotton-tipped stick until it falls (`--mode pull`, trials P00-P10). In no-press controls nobody touches the grape (`--mode nopull`, N01-N03). `results/press_trials.csv` holds the per-trial results; to recompute them from the raw trials, pass the trial folders' parent directories:
```bash
cd analysis
python3 press_analysis.py /path/to/grape_press [/another/path/grape_press]
python3 fig_press.py <P01 folder> <P02 folder> <P06 folder> <N02 folder>
```
Trial `20261209_143305` was recorded with berry ID P01 but is the pilot trial P00 in the paper.

`press_analysis.py` uses the same stick fraction and alarm rule as the release analysis (fixed 24-frame reference, *k* = 3 and 5, 5-s baseline before the cue, 0.25 s persistence) and reports, per trial, press onset, alarm, drop (from the fingertip force), force at the alarm, the grip-force rule, data gaps and holding false alarms.

## Running trials
Xense scripts run with the Python bundled with the Xense GUI (`/usr/share/bin/xensegui/bin/python3`).
```bash
robot/launch_leap.sh                      # LEAP Hand driver
python3 robot/grape_pose_hold.py          # pinch test: p = pinch, o = open, q = quit
robot/grape_trial.sh G25c 25              # controlled-release trial (grape ID, diameter in mm)
robot/rg_loop.sh 2.5 G28 28 10            # closed-loop regrasp: force (N), grape ID, diameter (mm), trials
robot/pp_trial.sh S G28 28 medium         # arm pick-and-place
robot/run_press_trial.sh P11 28.0 pull   /data/root   # press trial (operator presses at the cue)
robot/run_press_trial.sh N04 28.0 nopull /data/root   # no-press control
```
`run_press_trial.sh` checks free disk space and waits for pending disk writes (`sync`) before each trial; waiting for the writes removed the tactile data gaps seen in early press trials.
Release and press trials are recorded by `unified_grasp_capture_v6_32.py`, regrasp and pick-and-place trials by `unified_grasp_capture_v6_33.py`; `check_trial.py` checks each recorded trial.

## Data
The raw recordings (about 155 GB of tactile and camera data for the release trials, 0.8 GB for the closed-loop trials and about 40 GB for the press trials and controls) are not in this repository. They are available from the authors on request and will be deposited in a public archive after publication.

## Citation
```bibtex
@article{sarwat2026stick,
  author  = {Sarwat, Asra and Lu, Wenjie},
  title   = {Stick-Fraction Measurement from Vision-Based Tactile Sensing for Early Warning of Incipient Slip in Soft Grape Grasping},
  journal = {IEEE Transactions on Instrumentation and Measurement},
  note    = {submitted},
  year    = {2026}
}
```

## License
MIT. See `LICENSE`.
