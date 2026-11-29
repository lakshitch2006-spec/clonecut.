"""analyze_reference.py - learn the editing style of the reference video."""
import os

import numpy as np

from ffutil import (ANALYSIS_FPS, detect_cuts, first_frame_size, frame_stats,
                    probe, stream_frames)

MAX_REF_SECONDS = float(os.environ.get("MAX_REF_SECONDS", "90"))
MIN_SHOT = 0.30  # seconds; shorter shots are merged into the previous one


def analyze_reference(path, sensitivity=1.0, log=print):
    info = probe(path)
    if not info["has_video"] or info["duration"] <= 0:
        raise RuntimeError("Reference video could not be read (no video stream or duration).")
    limit = min(info["duration"], MAX_REF_SECONDS)

    fw, fh = first_frame_size(path)
    if fh > fw * 1.15:
        orientation = "portrait"
    elif fw > fh * 1.15:
        orientation = "landscape"
    else:
        orientation = "square"

    diffs, hdiffs = [], []
    luma, luma_std, sat, rgb = [], [], [], []
    prev_gray = prev_hist = None

    log("Analysing reference video...")
    for fr in stream_frames(path, duration=limit):
        s = frame_stats(fr)
        if prev_gray is None:
            diffs.append(0.0)
            hdiffs.append(0.0)
        else:
            diffs.append(float(np.abs(s["gray"] - prev_gray).mean()))
            hdiffs.append(float(0.5 * np.abs(s["hist"] - prev_hist).sum()))
        prev_gray, prev_hist = s["gray"], s["hist"]
        luma.append(s["luma"])
        luma_std.append(s["luma_std"])
        sat.append(s["sat"])
        rgb.append(s["rgb"])

    n = len(diffs)
    if n < 5:
        raise RuntimeError("Reference video is too short to analyse.")
    total = n / ANALYSIS_FPS

    cuts = detect_cuts(diffs, hdiffs, sensitivity=sensitivity, min_shot=MIN_SHOT)
    bounds = [0] + cuts + [n]

    shots = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        motion_vals = diffs[a + 1:b]
        shots.append({
            "start": a / ANALYSIS_FPS,
            "end": b / ANALYSIS_FPS,
            "dur": (b - a) / ANALYSIS_FPS,
            "motion": float(np.mean(motion_vals)) if motion_vals else 0.0,
            "luma": float(np.mean(luma[a:b])),
        })

    # Merge a tiny last shot into the one before it.
    while len(shots) > 1 and shots[-1]["dur"] < MIN_SHOT:
        last = shots.pop()
        shots[-1]["end"] = last["end"]
        shots[-1]["dur"] = shots[-1]["end"] - shots[-1]["start"]

    # No cuts found (single long shot): fall back to even 2.5 s shots.
    if len(shots) == 1 and total > 5:
        log("No hard cuts detected in the reference - using even 2.5s shots.")
        count = max(2, int(round(total / 2.5)))
        step = total / count
        shots = [{"start": i * step, "end": (i + 1) * step, "dur": step,
                  "motion": shots[0]["motion"], "luma": shots[0]["luma"]}
                 for i in range(count)]

    rgb_mean = np.mean(np.array(rgb), axis=0)
    avg_shot = float(np.mean([s["dur"] for s in shots]))
    style = {
        "luma": float(np.mean(luma)),
        "luma_std": float(np.mean(luma_std)),
        "sat": float(np.mean(sat)),
        "rgb": [float(x) for x in rgb_mean],
        "avg_shot": avg_shot,
        "pace": "fast" if avg_shot <= 1.6 else ("medium" if avg_shot <= 3.5 else "slow"),
    }
    log(f"Reference: {len(shots)} shots, average {avg_shot:.2f}s, {orientation}, pace {style['pace']}.")

    return {
        "duration": total,
        "fps": info["fps"],
        "orientation": orientation,
        "has_audio": info["has_audio"],
        "shots": shots,
        "style": style,
    }
