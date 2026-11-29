
"""renderer.py - cut, crop, colour-match and join the planned segments."""
import os

from ffutil import probe, run_ffmpeg

PRESET = os.environ.get("X264_PRESET", "veryfast")
CRF = os.environ.get("X264_CRF", "23")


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


def render(ref, clips, plan, options, workdir, audio_path, progress=lambda p, m: None):
    ofps = int(min(30, max(24, round(ref["fps"]))))
    W, H = output_geometry(ref["orientation"], options.get("quality", "720"))
    strength = float(options.get("look_strength", 0.8))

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
        z = seg.get("zoom", 1.0)
        tw = int(round(W * z / 2.0)) * 2
        th = int(round(H * z / 2.0)) * 2

        chain = []
        if abs(seg["speed"] - 1.0) > 0.01:
            chain.append(f"setpts=(PTS-STARTPTS)/{seg['speed']:.4f}")
        chain.append(f"scale={tw}:{th}:force_original_aspect_ratio=increase")
        chain.append(f"crop={W}:{H}")
        chain.append("setsar=1")
        grade = grade_filter(ref["style"], clip["stats"], strength)
        if grade:
            chain.append(grade)
        chain.append(f"fps={ofps}")
        chain.append("tpad=stop_mode=clone:stop_duration=3")
        chain.append("format=yuv420p")

        out = os.path.join(workdir, f"seg_{i:03d}.ts")
        run_ffmpeg(["-ss", f"{seg['start']:.3f}", "-i", clip["path"], "-an",
                    "-vf", ",".join(chain), "-frames:v", str(nframes),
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
    out_path = os.path.join(workdir, "result.mp4")
    args = ["-f", "concat", "-safe", "0", "-i", list_path]
    if audio_path:
        args += ["-i", audio_path, "-map", "0:v:0", "-map", "1:a:0",
                 "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                 "-af", f"afade=t=out:st={max(0.0, total - 0.5):.3f}:d=0.5"]
    else:
        args += ["-map", "0:v:0", "-c:v", "copy"]
    args += ["-t", f"{total:.3f}", "-movflags", "+faststart", out_path]
    run_ffmpeg(args)

    for p in seg_files:
        try:
            os.remove(p)
        except OSError:
            pass
    return out_path, {"width": W, "height": H, "fps": ofps, "duration": total}


def pick_audio(ref_path, ref_info_has_audio, music_path, mode):
    """Return the file whose audio should be used, or None for a silent video."""
    if mode == "none":
        return None
    if music_path and probe(music_path)["has_audio"]:
        return music_path
    if mode in ("reference", "auto") and ref_info_has_audio:
        return ref_path
    return None
