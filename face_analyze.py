"""face_analyze.py - lightweight on-device face detection used to bias cropping
toward the subject instead of a plain centre crop.

This is a classic OpenCV Haar-cascade detector running locally, not a cloud
AI model - it costs no extra memory or network calls, which matters on a
small Render instance, but it's also less accurate than a modern deep-learning
detector. Treat it as "better than dead-centre", not "perfect tracking".
"""
import subprocess

import cv2
import numpy as np

from ffutil import ffmpeg_exe

_CASCADE = None


def _cascade():
    global _CASCADE
    if _CASCADE is None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _CASCADE = cv2.CascadeClassifier(path)
    return _CASCADE


def _grab_frame(path, t):
    cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
           "-ss", f"{max(0.0, t):.3f}", "-i", path,
           "-frames:v", "1", "-f", "image2pipe", "-vcodec", "bmp", "-"]
    p = subprocess.run(cmd, capture_output=True, timeout=20)
    if not p.stdout:
        return None
    arr = np.frombuffer(p.stdout, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def subject_center(path, start, dur, samples=4):
    """Average normalised (cx, cy) of detected faces across a few sampled
    frames. Returns None if no face was found anywhere in the window, so the
    caller falls back to a plain centre crop.
    """
    cas = _cascade()
    pts = []
    for i in range(samples):
        t = start + dur * (i + 0.5) / samples
        frame = _grab_frame(path, t)
        if frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        min_size = max(24, gray.shape[1] // 8)
        faces = cas.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5,
                                      minSize=(min_size, min_size))
        if len(faces) == 0:
            continue
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])  # largest = the subject
        h_img, w_img = gray.shape
        pts.append(((x + w / 2) / w_img, (y + h / 2) / h_img))
    if not pts:
        return None
    arr = np.array(pts)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())
