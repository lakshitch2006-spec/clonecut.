"""analyze_clips.py - score every frame of the raw clips (sharpness, exposure, motion)."""
import os

import numpy as np

from ffutil import ANALYSIS_FPS, detect_cuts, frame_stats, probe, stream_frames

MAX_CLIP_SECONDS = float(os.environ.get("MAX_CLIP_SECONDS", "180"))


def analyze_clip(path, name, log=print):
    info = probe(path)
    if not info["has_video"] or info["duration"] <= 0:
        raise RuntimeError(f"Clip '{name}' could not be read.")
    limit = min(info["duration"], MAX_CLIP_SECONDS)

    sharp, motion, hdiff, luma, luma_std, sat, rgb = [], [], [], [], [], [], []
    prev_gray = prev_hist = None
    for fr in stream_frames(path, duration=limit):
        s = frame_stats(fr)
        if prev_gray is None:
            motion.append(0.0)
            hdiff.append(0.0)
        else:
            motion.append(float(np.abs(s["gray"] - prev_gray).mean()))
            hdiff.append(float(0.5 * np.abs(s["hist"] - prev_hist).sum()))
        prev_gray, prev_hist = s["gray"], s["hist"]
        sharp.append(s["sharp"])
        luma.append(s["luma"])
        luma_std.append(s["luma_std"])
        sat.append(s["sat"])
        rgb.append(s["rgb"])

    n = len(sharp)
    if n < 2:
        raise RuntimeError(f"Clip '{name}' is too short.")

    cut_idx = detect_cuts(motion, hdiff, min_shot=0.0)
    cut_flags = np.zeros(n, dtype=np.float32)
    for i in cut_idx:
        cut_flags[i] = 1.0

    log(f"Clip '{name}': {n / ANALYSIS_FPS:.1f}s analysed.")
    return {
        "path": path,
        "name": name,
        "duration": info["duration"],
        "frames": n,
        "sharp": np.array(sharp, dtype=np.float32),
        "motion": np.array(motion, dtype=np.float32),
        "luma_arr": np.array(luma, dtype=np.float32),
        "cuts": cut_flags,
        "stats": {
            "luma": float(np.mean(luma)),
            "luma_std": float(np.mean(luma_std)),
            "sat": float(np.mean(sat)),
            "rgb": [float(x) for x in np.mean(np.array(rgb), axis=0)],
        },
    }
