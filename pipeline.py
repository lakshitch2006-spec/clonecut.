"""pipeline.py - the whole job: analyse -> plan -> render -> caption."""
import os

from analyze_clips import analyze_clip
from analyze_reference import analyze_reference
from planner import build_plan
from renderer import output_geometry, pick_audio, render_hardcut, render_transitions
import captions as captions_mod


def run_pipeline(job_dir, options, status):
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
        status(10 + int(25 * i / len(clip_files)), f"Scoring clip {i + 1} of {len(clip_files)}")
        clips.append(analyze_clip(p, os.path.basename(p).split("_", 1)[-1], log=lambda m: None))

    status(38, "Matching clips to the reference shots")
    plan = build_plan(ref, clips, options, log=lambda m: status(None, m))

    work = os.path.join(job_dir, "work")
    os.makedirs(work, exist_ok=True)
    audio = pick_audio(ref_path, ref["has_audio"], music_path, options.get("audio", "reference"))

    ofps = int(min(30, max(24, round(ref["fps"]))))
    W, H = output_geometry(ref["orientation"], options.get("quality", "720"))
    strength = float(options.get("look_strength", 0.8))

    ass_path = None
    want_captions = options.get("captions", "off") in ("on", "auto") and audio == ref_path
    if want_captions:
        status(40, "Listening for speech to caption")
        try:
            words = captions_mod.transcribe_words(audio, work, log=lambda m: status(None, m))
        except Exception as e:
            words = []
            status(None, f"Captions skipped: {e}")
        if words:
            ass_path = captions_mod.build_ass(words, os.path.join(work, "captions.ass"), W, H)
        elif options.get("captions") == "on":
            status(None, "No clear speech found to caption.")

    def prog(p, msg):
        status(45 + int(p * 0.5), msg)

    transitions = options.get("transitions", "off")
    if transitions in ("subtle", "full"):
        opts2 = dict(options, _ass_path=ass_path)
        out_path, total = render_transitions(ref, clips, plan, opts2, work, audio, ofps, W, H, strength, prog)
    else:
        out_path, total = render_hardcut(ref, clips, plan, options, work, audio, ofps, W, H, strength, prog)
        if ass_path:
            status(97, "Burning in captions")
            out_path = _burn_captions(out_path, ass_path, work)

    final = os.path.join(job_dir, "result.mp4")
    os.replace(out_path, final)

    return {
        "file": final,
        "meta": {"width": W, "height": H, "fps": ofps, "duration": total},
        "pace": ref["style"]["pace"],
        "orientation": ref["orientation"],
        "clip_names": [c["name"] for c in clips],
        "shots": [{"dur": round(s["dur"], 2), "clip": s["clip"], "start": round(s["start"], 2),
                   "broll": bool(s.get("broll"))} for s in plan],
        "audio": "none" if not audio else ("music" if audio == music_path else "reference"),
        "captions": bool(ass_path),
    }


def _burn_captions(src, ass_path, workdir):
    from ffutil import run_ffmpeg
    out = os.path.join(workdir, "captioned.mp4")
    run_ffmpeg(["-i", src, "-vf", f"subtitles={ass_path}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-c:a", "copy", "-movflags", "+faststart", out])
    return out


def _find(job_dir, stem):
    if not os.path.isdir(job_dir):
        return None
    for f in os.listdir(job_dir):
        if f.startswith(stem + ".") or f == stem:
            return os.path.join(job_dir, f)
    return None
