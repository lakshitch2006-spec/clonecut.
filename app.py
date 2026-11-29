"""app.py - web server: upload files, start an edit, poll progress, download the result."""
import hmac
import os
import re
import shutil
import threading
import time
import traceback
import uuid

from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

from ffutil import CANCEL, kill_all
from pipeline import run_pipeline

app = Flask(__name__, static_folder="static")

DATA_DIR = os.environ.get("DATA_DIR", "/tmp/clonecut")
ACCESS_KEY = os.environ.get("ACCESS_KEY", "")
MAX_CLIPS = int(os.environ.get("MAX_CLIPS", "12"))
JOB_TTL = int(os.environ.get("JOB_TTL_HOURS", "3")) * 3600
app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", "300")) * 1024 * 1024

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".3gp", ".avi"}
AUDIO_EXT = {".mp3", ".m4a", ".aac", ".wav", ".ogg", ".opus"}
ID_RE = re.compile(r"^[a-f0-9]{32}$")

JOBS = {}
LOCK = threading.Lock()
RENDER_SLOT = threading.Semaphore(1)  # one edit at a time keeps memory low

shutil.rmtree(DATA_DIR, ignore_errors=True)  # forget leftovers from a previous run
os.makedirs(DATA_DIR, exist_ok=True)


# ---------------------------------------------------------------- helpers
def job_dir(job_id):
    return os.path.join(DATA_DIR, job_id)


def get_job(job_id):
    if not ID_RE.match(job_id):
        return None
    return JOBS.get(job_id)


def cleanup_old():
    now = time.time()
    for jid, job in list(JOBS.items()):
        if job["state"] in ("queued", "running"):
            continue
        if now - job["touched"] > JOB_TTL:
            shutil.rmtree(job_dir(jid), ignore_errors=True)
            JOBS.pop(jid, None)


def clean_options(o):
    o = o or {}
    try:
        strength = max(0.0, min(1.0, float(o.get("look_strength", 0.8))))
    except (TypeError, ValueError):
        strength = 0.8
    return {
        "quality": "1080" if str(o.get("quality")) == "1080" else "720",
        "look_strength": strength,
        "audio": o.get("audio") if o.get("audio") in ("reference", "none") else "reference",
        "punch": o.get("punch") if o.get("punch") in ("auto", "on", "off") else "auto",
        "cuts": o.get("cuts") if o.get("cuts") in ("normal", "more", "fewer") else "normal",
        "transitions": o.get("transitions") if o.get("transitions") in ("off", "subtle", "full") else "off",
        "broll": o.get("broll") if o.get("broll") in ("on", "off") else "off",
        "captions": o.get("captions") if o.get("captions") in ("off", "auto", "on") else "off",
        "smart_crop": o.get("smart_crop") != "off",
    }


def public(job):
    out = {k: job[k] for k in ("state", "percent", "message", "log", "error")}
    out["clips"] = job["clips"]
    out["has_reference"] = job["has_reference"]
    out["has_music"] = job["has_music"]
    if job.get("result"):
        r = dict(job["result"])
        r.pop("file", None)
        out["result"] = r
    return out


@app.before_request
def check_key():
    if ACCESS_KEY and request.path.startswith("/api/"):
        given = request.headers.get("X-Access-Key") or request.args.get("key") or ""
        if not hmac.compare_digest(given.encode(), ACCESS_KEY.encode()):
            return jsonify({"error": "access key required"}), 401


@app.errorhandler(413)
def too_big(_e):
    return jsonify({"error": "That file is too large for one upload."}), 413


# ---------------------------------------------------------------- pages
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/healthz")
def healthz():
    return "ok", 200


# ---------------------------------------------------------------- api
@app.route("/api/jobs", methods=["POST"])
def create_job():
    with LOCK:
        cleanup_old()
        jid = uuid.uuid4().hex
        os.makedirs(os.path.join(job_dir(jid), "clips"), exist_ok=True)
        JOBS[jid] = {"state": "uploading", "percent": 0, "message": "Waiting for files",
                     "log": [], "error": "", "result": None, "touched": time.time(),
                     "clips": 0, "has_reference": False, "has_music": False, "next_clip": 0,
                     "cancelled": False}
    return jsonify({"id": jid})


@app.route("/api/jobs/<jid>/files", methods=["POST"])
def upload(jid):
    job = get_job(jid)
    if not job:
        return jsonify({"error": "unknown job"}), 404
    if job["state"] in ("queued", "running"):
        return jsonify({"error": "job is busy"}), 409
    kind = request.args.get("kind", "")
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "no file received"}), 400

    name = secure_filename(f.filename) or "video.mp4"
    ext = os.path.splitext(name)[1].lower() or ".mp4"
    d = job_dir(jid)
    job["touched"] = time.time()

    if kind == "reference":
        if ext not in VIDEO_EXT:
            return jsonify({"error": "Reference must be a video file."}), 400
        for old in os.listdir(d):
            if old.startswith("reference."):
                os.remove(os.path.join(d, old))
        f.save(os.path.join(d, "reference" + ext))
        job["has_reference"] = True
    elif kind == "music":
        if ext not in AUDIO_EXT and ext not in VIDEO_EXT:
            return jsonify({"error": "Music must be an audio file."}), 400
        for old in os.listdir(d):
            if old.startswith("music."):
                os.remove(os.path.join(d, old))
        f.save(os.path.join(d, "music" + ext))
        job["has_music"] = True
    elif kind == "clip":
        if ext not in VIDEO_EXT:
            return jsonify({"error": "Clips must be video files."}), 400
        if job["clips"] >= MAX_CLIPS:
            return jsonify({"error": f"At most {MAX_CLIPS} clips per edit."}), 400
        idx = job["next_clip"]
        job["next_clip"] += 1
        f.save(os.path.join(d, "clips", f"{idx:03d}_{name}"))
        job["clips"] += 1
    else:
        return jsonify({"error": "kind must be reference, clip or music"}), 400
    return jsonify({"ok": True, "clips": job["clips"]})


def _worker(jid, options):
    job = JOBS[jid]

    def status(pct, msg):
        with LOCK:
            if pct is not None:
                job["percent"] = max(job["percent"], min(99, int(pct)))
            if msg:
                job["message"] = msg
                job["log"] = (job["log"] + [msg])[-40:]

    with RENDER_SLOT:
        if job.get("cancelled"):
            with LOCK:
                job.update(state="error", message="Cancelled", error="Cancelled by a newer edit.")
            return
        CANCEL.clear()
        with LOCK:
            job.update(state="running", percent=1, message="Starting", error="", result=None)
        try:
            result = run_pipeline(job_dir(jid), options, status)
            with LOCK:
                job.update(state="done", percent=100, message="Your edit is ready", result=result)
        except Exception as e:  # report any failure to the UI
            traceback.print_exc()
            with LOCK:
                job.update(state="error", message="Something went wrong", error=str(e)[:700])
        finally:
            shutil.rmtree(os.path.join(job_dir(jid), "work"), ignore_errors=True)
            job["touched"] = time.time()


@app.route("/api/jobs/<jid>/start", methods=["POST"])
def start(jid):
    job = get_job(jid)
    if not job:
        return jsonify({"error": "unknown job"}), 404
    if job["state"] in ("queued", "running"):
        return jsonify({"error": "already running"}), 409
    if not job["has_reference"]:
        return jsonify({"error": "Upload the reference video first."}), 400
    if job["clips"] < 1:
        return jsonify({"error": "Upload at least one raw clip."}), 400
    options = clean_options(request.get_json(silent=True))
    with LOCK:
        # A new edit cancels any older queued or stuck edit.
        for other_id, other in JOBS.items():
            if other_id != jid and other["state"] in ("queued", "running"):
                other["cancelled"] = True
        job.update(state="queued", percent=0, message="Waiting for a free slot",
                   log=[], error="", result=None, cancelled=False)
    kill_all()
    threading.Thread(target=_worker, args=(jid, options), daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/jobs/<jid>", methods=["GET"])
def status_route(jid):
    job = get_job(jid)
    if not job:
        return jsonify({"error": "unknown job"}), 404
    job["touched"] = time.time()
    with LOCK:
        return jsonify(public(job))


@app.route("/api/jobs/<jid>/download", methods=["GET"])
def download(jid):
    job = get_job(jid)
    if not job or job["state"] != "done" or not job.get("result"):
        return jsonify({"error": "not ready"}), 404
    path = job["result"]["file"]
    if not os.path.exists(path):
        return jsonify({"error": "file expired"}), 410
    return send_file(path, mimetype="video/mp4", conditional=True,
                     as_attachment=request.args.get("dl") == "1", download_name="clonecut-edit.mp4")


@app.route("/api/jobs/<jid>", methods=["DELETE"])
def delete(jid):
    job = get_job(jid)
    if not job:
        return jsonify({"ok": True})
    if job["state"] in ("queued", "running"):
        return jsonify({"error": "job is busy"}), 409
    shutil.rmtree(job_dir(jid), ignore_errors=True)
    JOBS.pop(jid, None)
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))
