"""ffutil.py - ffmpeg helpers shared by every module."""
import re
import shutil
import subprocess
import threading

import numpy as np

# Every analysis pass decodes video at this size/rate (aspect ratio ignored).
ANALYSIS_FPS = 15
AW, AH = 160, 96

_FFMPEG = None

# Set by app.py when a newer edit should take over from a stuck older one.
# Cleared at the start of every new job.
CANCEL = threading.Event()


def ffmpeg_exe():
    """Use system ffmpeg if present, otherwise the one bundled by imageio-ffmpeg."""
    global _FFMPEG
    if _FFMPEG:
        return _FFMPEG
    exe = shutil.which("ffmpeg")
    if not exe:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    _FFMPEG = exe
    return exe


def kill_all():
    """Kill any ffmpeg processes left over from a previous job, so a new edit
    starts with a clean slate.

    Matches the exact process name "ffmpeg" (no -f / full-command-line
    matching). Matching the full command line would also match this very
    pkill call - its own argument list contains the word "ffmpeg" - and kill
    itself before it finishes, which is why this uses -x instead.
    """
    try:
        subprocess.run(["pkill", "-9", "-x", "ffmpeg"], capture_output=True, timeout=5)
    except Exception:
        pass


def run_ffmpeg(args, timeout=1200):
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y"] + list(args)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + (p.stderr or "")[-1200:])


def probe(path):
    """Read duration / fps / stream info by parsing `ffmpeg -i` output."""
    p = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", path],
                       capture_output=True, text=True, timeout=60)
    text = p.stderr or ""
    duration = 0.0
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
    if m:
        duration = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    fps = 30.0
    m = re.search(r"(\d+(?:\.\d+)?)\s*fps", text)
    if m:
        fps = float(m.group(1))
    return {
        "duration": duration,
        "fps": fps,
        "has_video": "Video:" in text,
        "has_audio": "Audio:" in text,
    }


def first_frame_size(path, width=160):
    """(w, h) of the first frame AFTER auto-rotation, scaled to the given width."""
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", path,
           "-frames:v", "1", "-vf", f"scale={width}:-2",
           "-f", "image2pipe", "-vcodec", "ppm", "-"]
    p = subprocess.run(cmd, capture_output=True, timeout=60)
    parts = p.stdout.split(b"\n", 3)
    if len(parts) < 3 or parts[0] != b"P6":
        raise RuntimeError("could not decode a frame from the video")
    w, h = [int(x) for x in parts[1].split()]
    return w, h


def stream_frames(path, fps=ANALYSIS_FPS, w=AW, h=AH, start=0.0, duration=None):
    """Yield RGB frames (h, w, 3) uint8, sampled at `fps`, without loading the video."""
    args = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error"]
    if start and start > 0:
        args += ["-ss", f"{start:.3f}"]
    args += ["-i", path]
    if duration:
        args += ["-t", f"{duration:.3f}"]
    args += ["-an", "-vf", f"fps={fps},scale={w}:{h}:flags=bilinear",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        proc.kill()
        proc.wait()


def frame_stats(fr):
    """Per-frame numbers used by both the reference and the clip analysers."""
    f = fr.astype(np.float32)
    gray = f[..., 0] * 0.299 + f[..., 1] * 0.587 + f[..., 2] * 0.114
    hist = np.histogram(gray, bins=32, range=(0, 255))[0].astype(np.float32)
    hist /= max(1.0, float(hist.sum()))
    mx = f.max(axis=2)
    mn = f.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    lap = (4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1]
           - gray[1:-1, :-2] - gray[1:-1, 2:])
    return {
        "gray": gray,
        "hist": hist,
        "luma": float(gray.mean()) / 255.0,
        "luma_std": float(gray.std()) / 255.0,
        "sat": float(sat.mean()),
        "rgb": [float(f[..., 0].mean()), float(f[..., 1].mean()), float(f[..., 2].mean())],
        "sharp": float(lap.var()),
    }


def detect_cuts(diffs, hdiffs, fps=ANALYSIS_FPS, min_shot=0.30, sensitivity=1.0):
    """Return frame indices where a new shot starts (hard cuts only).

    A cut = big pixel change AND big histogram change, relative to recent motion.
    sensitivity > 1 finds more cuts, < 1 finds fewer.
    """
    abs_min = 22.0 / sensitivity
    hist_min = 0.25 / sensitivity
    cuts = []
    last = 0
    for i in range(1, len(diffs)):
        prev = diffs[max(1, i - 8):i]
        local = float(np.mean(prev)) if len(prev) else 0.0
        threshold = max(abs_min, 2.6 * local + 6.0)
        if diffs[i] > threshold and hdiffs[i] > hist_min:
            if (i - last) / fps >= min_shot:
                cuts.append(i)
                last = i
    return cuts


def extract_audio_wav(path, out_path, sr=16000):
    """Mono 16-bit PCM wav at `sr` Hz - the format the caption recognizer wants."""
    run_ffmpeg(["-i", path, "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", out_path])


def synth_whoosh(out_path, duration=0.35):
    """A short transition whoosh, synthesised from scratch (no sound file needed):
    filtered pink noise with a fade in/out envelope.
    """
    af = (f"highpass=f=300,lowpass=f=5000,"
          f"afade=t=in:d=0.04,afade=t=out:st={max(0.0, duration - 0.08):.3f}:d=0.08,"
          f"volume=0.55")
    run_ffmpeg(["-f", "lavfi", "-i", f"anoisesrc=d={duration}:c=pink:a=0.9",
                "-af", af, "-ar", "44100", "-ac", "1", out_path])
