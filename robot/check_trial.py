#!/usr/bin/env python3
"""Quick check of one grape trial (.raw or .png frames).
Usage: python3 ~/check_trial.py [trial_dir]   (default: latest in /media/dataset_storage/toy/grape)"""
import csv, glob, json, os, sys
import numpy as np
import cv2

ROOT = "/media/dataset_storage/toy/grape"
W, H = 1280, 1024


def latest_trial():
    ds = sorted(glob.glob(os.path.join(ROOT, "trial_*")), key=os.path.getmtime)
    if not ds:
        sys.exit("no trials found")
    return ds[-1]


def find_keys(d, words, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            p = f"{prefix}{k}"
            if any(w in k.lower() for w in words) and not isinstance(v, (dict, list)):
                out[p] = v
            out.update(find_keys(v, words, p + "."))
    return out


def read_events(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        r = csv.reader(f)
        head = next(r, [])
        for row in r:
            rows.append(dict(zip(head, row)))
    return rows


def event_time(rows, word):
    for row in rows:
        txt = " ".join(str(v) for v in row.values()).lower()
        if word in txt:
            for k, v in row.items():
                if k and ("t" == k.lower() or "elapsed" in k.lower() or k.lower().startswith("t_")):
                    try:
                        return float(v)
                    except ValueError:
                        pass
            for v in row.values():
                try:
                    return float(v)
                except (ValueError, TypeError):
                    continue
    return None


def cam_times(path):
    if not os.path.exists(path):
        return None, None
    with open(path) as f:
        r = csv.reader(f)
        head = next(r)
        rows = [row for row in r if row]
    lower = [h.lower() for h in head]
    ci = next((i for i, h in enumerate(lower) if "elapsed" in h or h in ("t", "t_s", "time_s")), len(head) - 1)
    fi = next((i for i, h in enumerate(lower) if "frame" in h), 0)
    fr = np.array([int(float(row[fi])) for row in rows])
    tt = np.array([float(row[ci]) for row in rows])
    return fr, tt


def load_frame(cam_dir, idx):
    for ext in ("png", "raw"):
        hits = glob.glob(os.path.join(cam_dir, f"*{idx:06d}.{ext}"))
        if not hits:
            continue
        p = hits[0]
        if ext == "png":
            return cv2.imread(p)
        buf = np.fromfile(p, dtype=np.uint8)
        if buf.size == W * H:
            return cv2.cvtColor(buf.reshape(H, W), cv2.COLOR_BayerGR2BGR)
        if buf.size == W * H * 3:
            return buf.reshape(H, W, 3)
        return None
    return None


def nearest_saved(cam_dir, frames, times, t):
    saved = set()
    for p in os.listdir(cam_dir):
        try:
            saved.add(int(os.path.splitext(p)[0].split("_")[-1]))
        except ValueError:
            pass
    if not saved:
        return None
    for i in np.argsort(np.abs(times - t))[:5000]:
        if frames[i] in saved:
            return int(frames[i])
    return None


def main():
    T = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else latest_trial()
    name = os.path.basename(T)
    print("=" * 60)
    print(f"TRIAL {name}")
    ip = os.path.join(T, "trial_info.json")
    if os.path.exists(ip):
        info = json.load(open(ip))
        for k in ("berry_id", "diameter_mm", "note", "mode", "status"):
            if k in info:
                print(f"  {k}: {info[k]}")
        qc = info.get("qc", {})
        print(f"  QC: {qc.get('verdict', qc) if isinstance(qc, dict) else qc}")
        for k, v in find_keys(info, ["drop", "slip", "released", "patch", "settled"]).items():
            print(f"  {k}: {v}")
    else:
        print("  trial_info.json MISSING")

    ev = read_events(os.path.join(T, "events.csv"))
    t_loosen, t_drop, t_post = event_time(ev, "loosen"), event_time(ev, "drop"), event_time(ev, "post")
    print(f"  t_loosen={t_loosen}  t_drop={t_drop}  t_post={t_post}")
    if t_drop is None:
        print("  -> NO automatic drop detected: look at the snapshots")

    for cam in ("cam1", "cam2"):
        d = os.path.join(T, f"camera_{cam}")
        if os.path.isdir(d):
            exts = [os.path.splitext(p)[1] for p in os.listdir(d)]
            print(f"  {cam}: {exts.count('.png')} png, {exts.count('.raw')} raw")

    marks = []
    if t_loosen is not None:
        marks.append(("loosen", t_loosen))
    if t_drop is not None:
        marks += [("drop-1s", t_drop - 1), ("drop", t_drop), ("drop+1s", t_drop + 1)]
    if t_post is not None:
        marks.append(("end", t_post - 0.5))
    if not marks:
        print("  no event times -> cannot pick frames")
        return
    tiles = []
    for cam in ("cam1", "cam2"):
        d = os.path.join(T, f"camera_{cam}")
        fr, tt = cam_times(os.path.join(T, f"camera_{cam}_timestamps.csv"))
        row = []
        for label, t in marks:
            img = None
            if fr is not None and os.path.isdir(d):
                idx = nearest_saved(d, fr, tt, t)
                if idx is not None:
                    img = load_frame(d, idx)
            if img is None:
                img = np.zeros((H, W, 3), np.uint8)
            img = cv2.resize(img, (320, 256))
            cv2.putText(img, f"{cam} {label}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            row.append(img)
        tiles.append(np.hstack(row))
    out = f"/tmp/check_{name}.jpg"
    cv2.imwrite(out, np.vstack(tiles))
    print(f"  snapshots -> {out}")
    print("=" * 60)


if __name__ == "__main__":
    main()
