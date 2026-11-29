"""renderer.py - cut, crop, colour-match, animate and join the planned segments.

Two render paths:
- hard-cut (transitions == "off"): fast per-segment encode + stream-copy
  concat, exactly like the original CloneCut renderer.
- crossfade (transitions in ("subtle", "full")): segments are joined inside
  one filter_complex graph with xfade, so a short whoosh can be layered at
  each cut and the whole thing becomes a single continuous encode.

Both paths share the same per-segment filter chain (crop, colour grade, zoom,
face-aware crop) and an optional caption burn-in.
"""
import os
import random

from ffutil import probe, run_ffmpeg, synth_whoosh
import face_analyze

PRESET = os.environ.get("X264_PRESET", "veryfast")
CRF = os.environ.get("X264_CRF", "23")
TRANSITION_STYLES = ["fade", "fadeblack", "wiperight", "slideleft", "circleopen"]


def _clamp(x, lo, hi):
    return max(lo, min(hi, x))


def output_geometry(orientation, quality):
    short = 1080 if str(quality) == "1080" else 720
    long_side = 1920 if short == 1080 else 1280
    if orientation == "portrait":
        return short, long_side
    if orientation == "landscape":
        return long_side, short
    return short, short


def grade_filter(ref_style, clip_style, strength):
    """ffmpeg filters that nudge a clip's contrast/brightness/saturation/tint toward the reference."""
    if strength <= 0:
        return ""

    def blend(v):
        return 1.0 + (v - 1.0) * strength

    contrast = blend(_clamp(ref_style["luma_std"] / max(clip_style["luma_std"], 0.02), 0.8, 1.35))
    sat = blend(_clamp(ref_style["sat"] / max(clip_style["sat"], 0.03), 0.75, 1.4))
    new_mean = (clip_style["luma"] - 0.5) * contrast + 0.5
    bright = _clamp((ref_style["luma"] - new_mean) * strength, -0.12, 0.12)

    def norm(rgb):
        m = max(sum(rgb) / 3.0, 1.0)
        return [c / m for c in rgb]

    rn, cn = norm(ref_style["rgb"]), norm(clip_style["rgb"])
    g = [blend(_clamp(r / max(c, 0.05), 0.92, 1.08)) for r, c in zip(rn, cn)]
    return (f"eq=contrast={contrast:.3f}:brightness={bright:.3f}:saturation={sat:.3f},"
            f"colorchannelmixer=rr={g[0]:.3f}:gg={g[1]:.3f}:bb={g[2]:.3f}")


def _crop_xy(tw, th, W, H, bias):
    if bias is None:
        return (tw - W) // 2, (th - H) // 2
    fx, fy = bias
    x = int(round(fx * tw - W / 2))
    y = int(round(fy * th - H / 2))
    return max(0, min(tw - W, x)), max(0, min(th - H, y))


def _segment_chain(seg, clip, ref, W, H, strength, ofps, smart_crop):
    z = seg.get("zoom", 1.0)
    tw = int(round(W * z / 2.0)) * 2
    th = int(round(H * z / 2.0)) * 2

    bias = None
    if smart_crop:
        try:
            bias = face_analyze.subject_center(clip["path"], seg["start"], seg["dur"])
        except Exception:
            bias = None
    x, y = _crop_xy(tw, th, W, H, bias)

    chain = []
    if abs(seg["speed"] - 1.0) > 0.01:
        chain.append(f"setpts=(PTS-STARTPTS)/{seg['speed']:.4f}")
    chain.append(f"scale={tw}:{th}:force_original_aspect_ratio=increase")
    chain.append(f"crop={W}:{H}:{x}:{y}")
    chain.append("setsar=1")
    grade = grade_filter(ref["style"], clip["stats"], strength)
    if grade:
        chain.append(grade)
    chain.append(f"fps={ofps}")
    chain.append("tpad=stop_mode=clone:stop_duration=3")
    chain.append("format=yuv420p")
    return ",".join(chain)


def render_hardcut(ref, clips, plan, options, workdir, audio_path, ofps, W, H, strength, progress):
    smart_crop = options.get("smart_crop", True)
    seg_files, seg_frames = [], []
    cum = 0.0
    prev_end = 0
    count = len(plan)
    for i, seg in enumerate(plan):
        cum += seg["dur"]
        end_frame = max(prev_end + 1, int(round(cum * ofps)))
        nframes = end_frame - prev_end
        prev_end = end_frame
        clip = clips[seg["clip"]]
        vf = _segment_chain(seg, clip, ref, W, H, strength, ofps, smart_crop)
        out = os.path.join(workdir, f"seg_{i:03d}.ts")
        run_ffmpeg(["-ss", f"{seg['start']:.3f}", "-i", clip["path"], "-an",
                    "-vf", vf, "-frames:v", str(nframes),
                    "-c:v", "libx264", "-preset", PRESET, "-crf", CRF,
                    "-profile:v", "high", "-pix_fmt", "yuv420p", "-g", str(ofps * 2),
                    "-threads", "2", "-f", "mpegts", out])
        seg_files.append(out)
        seg_frames.append(nframes)
        progress(int(100 * (i + 1) / count), f"Rendered shot {i + 1} of {count}")

    list_path = os.path.join(workdir, "list.txt")
    with open(list_path, "w") as f:
        for path, nf in zip(seg_files, seg_frames):
            f.write(f"file '{path}'\n")
            f.write(f"duration {nf / float(ofps):.6f}\n")

    total = prev_end / float(ofps)
    joined = os.path.join(workdir, "joined.mp4")
    args = ["-f", "concat", "-safe", "0", "-i", list_path]
    if audio_path:
        args += ["-i", audio_path, "-map", "0:v:0", "-map", "1:a:0",
                 "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                 "-af", f"afade=t=out:st={max(0.0, total - 0.5):.3f}:d=0.5"]
    else:
        args += ["-map", "0:v:0", "-c:v", "copy"]
    args += ["-t", f"{total:.3f}", "-movflags", "+faststart", joined]
    run_ffmpeg(args)

    for p in seg_files:
        try:
            os.remove(p)
        except OSError:
            pass
    return joined, total


def render_transitions(ref, clips, plan, options, workdir, audio_path, ofps, W, H, strength, progress):
    mode = options.get("transitions", "off")
    smart_crop = options.get("smart_crop", True)
    O = 0.30 if mode == "full" else 0.15
    n = len(plan)

    # How much extra footage is actually available at each internal cut.
    trans_dur = []
    for i in range(n - 1):
        seg_a, seg_b = plan[i], plan[i + 1]
        clip_a = clips[seg_a["clip"]]
        speed_a = seg_a.get("speed", 1.0)
        tail_avail = clip_a["duration"] - (seg_a["start"] + seg_a["dur"] * speed_a)
        head_avail = seg_b["start"]
        d = max(0.0, min(O, tail_avail, head_avail))
        trans_dur.append(d if d >= 0.05 else 0.0)

    inputs, filters, labels = [], [], []
    for i, seg in enumerate(plan):
        head_ext = trans_dur[i - 1] if i > 0 else 0.0
        tail_ext = trans_dur[i] if i < n - 1 else 0.0
        speed = seg.get("speed", 1.0)
        base_dur = seg["dur"] * speed          # seconds to actually READ from source
        start = max(0.0, seg["start"] - head_ext)
        read_dur = base_dur + head_ext + tail_ext
        out_dur = seg["dur"] + head_ext + tail_ext   # seconds this segment occupies in OUTPUT

        inputs += ["-ss", f"{start:.3f}", "-t", f"{read_dur:.3f}", "-i", clips[seg["clip"]]["path"]]
        seg_for_crop = dict(seg, start=start, dur=out_dur)
        chain = _segment_chain(seg_for_crop, clips[seg["clip"]], ref, W, H, strength, ofps, smart_crop)
        filters.append(f"[{i}:v]{chain}[v{i}]")
        labels.append((f"v{i}", out_dur))
        progress(int(60 * (i + 1) / n), f"Preparing shot {i + 1} of {n}")

    cur_label, cur_len = labels[0]
    offsets = []
    rnd = random.Random(7)
    for i in range(1, n):
        d = trans_dur[i - 1]
        nxt_label, nxt_len = labels[i]
        out_label = f"x{i}"
        if d <= 0.0:
            filters.append(f"[{cur_label}][{nxt_label}]concat=n=2:v=1:a=0[{out_label}]")
            offsets.append(None)
            cur_len = cur_len + nxt_len
        else:
            style = rnd.choice(TRANSITION_STYLES) if mode == "full" else "fade"
            offset = max(0.0, cur_len - d)
            filters.append(f"[{cur_label}][{nxt_label}]xfade=transition={style}:duration={d:.3f}:offset={offset:.3f}[{out_label}]")
            offsets.append(offset)
            cur_len = cur_len + nxt_len - d
        cur_label = out_label
        progress(60 + int(30 * i / n), f"Blending cut {i} of {n - 1}")

    final_video_label = cur_label
    total = cur_len

    ass_path = options.get("_ass_path")
    if ass_path:
        filters.append(f"[{final_video_label}]subtitles={ass_path}[vcap]")
        final_video_label = "vcap"

    cmd = inputs[:]
    whoosh_path = None
    if mode == "full" and any(o is not None for o in offsets):
        whoosh_path = os.path.join(workdir, "whoosh.wav")
        synth_whoosh(whoosh_path, duration=0.35)
        cmd += ["-i", whoosh_path]

    audio_filters = []
    final_audio_label = None
    if audio_path:
        cmd += ["-i", audio_path]
        audio_idx = n + (1 if whoosh_path else 0)
        audio_filters.append(f"[{audio_idx}:a]afade=t=out:st={max(0.0, total - 0.5):.3f}:d=0.5[amain]")
        mix_inputs = ["amain"]
        if whoosh_path:
            whoosh_idx = n
            for k, off in enumerate(offsets):
                if off is None:
                    continue
                ms = int(off * 1000)
                lbl = f"sfx{k}"
                audio_filters.append(f"[{whoosh_idx}:a]adelay={ms}|{ms}[{lbl}]")
                mix_inputs.append(lbl)
        if len(mix_inputs) > 1:
            joined_labels = "][".join(mix_inputs)
            audio_filters.append(f"[{joined_labels}]amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0[aout]")
            final_audio_label = "aout"
        else:
            final_audio_label = "amain"

    filter_complex = ";".join(filters + audio_filters)
    out_path = os.path.join(workdir, "joined.mp4")
    args = cmd + ["-filter_complex", filter_complex, "-map", f"[{final_video_label}]"]
    if final_audio_label:
        args += ["-map", f"[{final_audio_label}]", "-c:a", "aac", "-b:a", "160k"]
    args += ["-c:v", "libx264", "-preset", PRESET, "-crf", CRF, "-pix_fmt", "yuv420p",
             "-r", str(ofps), "-t", f"{total:.3f}", "-movflags", "+faststart", out_path]
    run_ffmpeg(args, timeout=1800)
    progress(99, "Finishing up")
    return out_path, total


def pick_audio(ref_path, ref_info_has_audio, music_path, mode):
    """Return the file whose audio should be used, or None for a silent video."""
    if mode == "none":
        return None
    if music_path and probe(music_path)["has_audio"]:
        return music_path
    if mode in ("reference", "auto") and ref_info_has_audio:
        return ref_path
    return None
