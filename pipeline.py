"""pipeline.py - the whole job: analyse reference -> analyse clips -> plan -> render."""
import os

from analyze_clips import analyze_clip
from analyze_reference import analyze_reference
from planner import build_plan
from renderer import pick_audio, render


def run_pipeline(job_dir, options, status):
    """`status(percent, message)` reports progress. Returns a result dict."""
    ref_path = _find(job_dir, "reference")
    clip_dir = os.path.join(job_dir, "clips")
    clip_files = sorted(os.path.join(clip_dir, f) for f in os.listdir(clip_dir)) if os.path.isdir(clip_dir) else []
    music_path = _find(job_dir, "music")

    if not ref_path:
        raise RuntimeError("Upload a reference video first.")
    if not clip_files:
        raise RuntimeError("Upload at least one raw clip.")

    status(3, "Studying the reference video")
    sens = {"more": 1.4, "fewer": 0.7}.get(options.get("cuts", "normal"), 1.0)
    ref = analyze_reference(ref_path, sensitivity=sens, log=lambda m: status(None, m))

    clips = []
    for i, p in enumerate(clip_files):
        status(10 + int(30 * i / len(clip_files)), f"Scoring clip {i + 1} of {len(clip_files)}")
        clips.append(analyze_clip(p, os.path.basename(p).split("_", 1)[-1], log=lambda m: None))

    status(42, "Matching clips to the reference shots")
    plan = build_plan(ref, clips, options, log=lambda m: status(None, m))

    work = os.path.join(job_dir, "work")
    os.makedirs(work, exist_ok=True)
    audio = pick_audio(ref_path, ref["has_audio"], music_path, options.get("audio", "reference"))

    def prog(p, msg):
        status(45 + int(p * 0.5), msg)

    out_path, meta = render(ref, clips, plan, options, work, audio, progress=prog)
    final = os.path.join(job_dir, "result.mp4")
    os.replace(out_path, final)

    return {
        "file": final,
        "meta": meta,
        "pace": ref["style"]["pace"],
        "orientation": ref["orientation"],
        "clip_names": [c["name"] for c in clips],
        "shots": [{"dur": round(s["dur"], 2), "clip": p["clip"], "start": round(p["start"], 2)}
                  for s, p in zip(ref["shots"], plan)],
        "audio": "none" if not audio else ("music" if audio == music_path else "reference"),
    }


def _find(job_dir, stem):
    if not os.path.isdir(job_dir):
        return None
    for f in os.listdir(job_dir):
        if f.startswith(stem + ".") or f == stem:
            return os.path.join(job_dir, f)
    return None
