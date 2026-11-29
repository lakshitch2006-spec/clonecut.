"""planner.py - decide which part of which raw clip fills each reference shot,
plus optional B-roll cutaways."""
import numpy as np

from ffutil import ANALYSIS_FPS

MARGIN = int(0.4 * ANALYSIS_FPS)  # avoid the first/last 0.4s of a clip (shaky start/stop)
BROLL_MIN_SHOT = 1.3   # seconds; only shots at least this long get a cutaway
BROLL_LEN = 0.5        # seconds; length of the inserted cutaway


def _prepare(clips):
    all_sharp = np.sort(np.concatenate([c["sharp"] for c in clips]))
    for c in clips:
        n = c["frames"]
        global_rank = np.searchsorted(all_sharp, c["sharp"], side="right") / float(len(all_sharp))
        own_sorted = np.sort(c["sharp"])
        own_rank = np.searchsorted(own_sorted, c["sharp"], side="right") / float(n)
        exposure = 1.0 - np.minimum(1.0, np.abs(c["luma_arr"] - 0.5) / 0.5) ** 2
        q = 0.40 * own_rank + 0.25 * global_rank + 0.35 * exposure
        c["qcs"] = np.concatenate(([0.0], np.cumsum(q)))
        c["mcs"] = np.concatenate(([0.0], np.cumsum(c["motion"])))
        c["ccs"] = np.concatenate(([0.0], np.cumsum(c["cuts"])))
        c["used"] = np.zeros(n, dtype=bool)


def _find_best(clips, L, prev_clip, prev_s, prev_L, gap, exclude_clip=None, target_motion=None):
    best = None
    for ci, c in enumerate(clips):
        if exclude_clip is not None and ci == exclude_clip:
            continue
        n = c["frames"]
        if n < L:
            continue
        lo, hi = 0, n - L
        if hi >= 2 * MARGIN:
            lo, hi = MARGIN, hi - MARGIN
        s = np.arange(lo, hi + 1)
        q = (c["qcs"][s + L] - c["qcs"][s]) / L
        m = (c["mcs"][s + L] - c["mcs"][s + 1]) / max(1, L - 1)
        if target_motion is not None:
            sim = 1.0 - np.minimum(1.0, np.abs(target_motion - m) / (target_motion + m + 1.0))
        else:
            sim = 0.0
        cuts_in = c["ccs"][s + L] - c["ccs"][s + 1]
        ucs = np.concatenate(([0], np.cumsum(c["used"])))
        used_frac = (ucs[s + L] - ucs[s]) / float(L)
        score = (0.55 * q + 0.35 * sim - 1.5 * used_frac
                 - 1.0 * np.minimum(cuts_in, 1.0) - (0.08 if ci == prev_clip else 0.0))
        if ci == prev_clip:
            # A neighbouring moment of the same clip would look like no cut at all.
            near = (s > prev_s - L - gap) & (s < prev_s + prev_L + gap)
            score = score - 0.9 * near
        k = int(np.argmax(score))
        cand = (float(score[k]), ci, int(s[k]))
        if best is None or cand[0] > best[0]:
            best = cand
    return best


def _add_broll(ref, clips, plan, log):
    if len(clips) < 2:
        return plan
    fps = ANALYSIS_FPS
    cutaway = max(int(BROLL_LEN * fps), 1)
    new_plan = []
    for seg, shot in zip(plan, ref["shots"]):
        L = max(1, int(round(shot["dur"] * fps)))
        if shot["dur"] < BROLL_MIN_SHOT or L - cutaway < int(0.5 * fps):
            new_plan.append(seg)
            continue
        main_len = L - cutaway
        best = _find_best(clips, cutaway, -1, 0, 0, int(1.5 * fps),
                           exclude_clip=seg["clip"], target_motion=shot["motion"])
        if best is None:
            new_plan.append(seg)
            continue
        _, ci2, s2 = best
        clips[ci2]["used"][s2:s2 + cutaway] = True
        main_seg = dict(seg)
        main_seg["dur"] = main_len / fps
        new_plan.append(main_seg)
        new_plan.append({"shot": seg["shot"], "clip": ci2, "start": s2 / fps,
                          "dur": cutaway / fps, "src_dur": cutaway / fps, "speed": 1.0,
                          "zoom": 1.0, "broll": True})
        log(f"Shot {seg['shot'] + 1}: added a {cutaway / fps:.1f}s B-roll cutaway.")
    return new_plan


def build_plan(ref, clips, options, log=print):
    fps = ANALYSIS_FPS
    _prepare(clips)

    punch_opt = options.get("punch", "auto")
    punch = (punch_opt == "on") or (punch_opt == "auto" and ref["style"]["pace"] == "fast")

    plan = []
    prev_clip = -1
    prev_s = prev_L = 0
    gap = int(1.5 * fps)  # keep consecutive shots from the same clip at least 1.5s apart
    for si, shot in enumerate(ref["shots"]):
        L = max(1, int(round(shot["dur"] * fps)))
        best = _find_best(clips, L, prev_clip, prev_s, prev_L, gap, target_motion=shot["motion"])

        if best is not None:
            _, ci, s0 = best
            clips[ci]["used"][s0:s0 + L] = True
            prev_s, prev_L = s0, L
            seg = {"shot": si, "clip": ci, "start": s0 / fps, "dur": shot["dur"],
                   "src_dur": shot["dur"], "speed": 1.0}
        else:
            # Every clip is shorter than this shot: slow the longest one down to fill it.
            ci = int(np.argmax([c["frames"] for c in clips]))
            src = clips[ci]["frames"] / fps
            prev_s, prev_L = 0, clips[ci]["frames"]
            seg = {"shot": si, "clip": ci, "start": 0.0, "dur": shot["dur"],
                   "src_dur": src, "speed": max(0.4, min(1.0, src / shot["dur"]))}
            log(f"Shot {si + 1}: no clip long enough, using slow motion.")

        seg["zoom"] = 1.08 if (punch and si % 2 == 1) else 1.0
        plan.append(seg)
        prev_clip = ci

    if options.get("broll") == "on":
        plan = _add_broll(ref, clips, plan, log)

    return plan
