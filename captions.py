"""captions.py - speech-to-text captions burned into the final video.

Uses Vosk, a small offline speech recognizer (~40MB model), so this runs
entirely on the Render instance with no per-video API cost. Accuracy is
decent on clear, single-speaker audio and noticeably worse on noisy or
multi-speaker clips - treat it as a solid first draft, not final subtitles.
"""
import json
import os
import wave

from ffutil import extract_audio_wav

MODEL_PATH = os.environ.get("VOSK_MODEL_PATH", "/app/vosk-model")
MAX_CHUNK_WORDS = 4
MAX_CHUNK_SECONDS = 2.2

_MODEL = None


def available():
    return os.path.isdir(MODEL_PATH)


def _model():
    global _MODEL
    if _MODEL is None:
        from vosk import Model
        _MODEL = Model(MODEL_PATH)
    return _MODEL


def transcribe_words(audio_path, workdir, log=print):
    """Return a list of {word, start, end} dicts, or [] if nothing was heard."""
    if not available():
        log("No caption model bundled - skipping captions.")
        return []
    from vosk import KaldiRecognizer

    wav_path = os.path.join(workdir, "caption_audio.wav")
    extract_audio_wav(audio_path, wav_path, sr=16000)

    wf = wave.open(wav_path, "rb")
    rec = KaldiRecognizer(_model(), wf.getframerate())
    rec.SetWords(True)
    words = []
    while True:
        data = wf.readframes(4000)
        if not data:
            break
        if rec.AcceptWaveform(data):
            words += json.loads(rec.Result()).get("result", [])
    words += json.loads(rec.FinalResult()).get("result", [])
    wf.close()
    try:
        os.remove(wav_path)
    except OSError:
        pass
    return words


def _chunks(words):
    out, cur = [], []
    for w in words:
        if cur and (len(cur) >= MAX_CHUNK_WORDS or w["end"] - cur[0]["start"] > MAX_CHUNK_SECONDS):
            out.append(cur)
            cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return out


def _ass_time(t):
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:01d}:{m:02d}:{s:05.2f}"


def build_ass(words, out_path, video_w, video_h):
    """Write a simple, bold, bottom-centred caption track as an .ass file."""
    font_size = max(22, int(video_h * 0.045))
    margin_v = int(video_h * 0.12)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {video_w}
PlayResY: {video_h}
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, OutlineColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV
Style: Caption,DejaVu Sans,{font_size},&H00FFFFFF,&H00000000,1,1,3,0,2,60,60,{margin_v}

[Events]
Format: Layer, Start, End, Style, Text
"""
    lines = [header]
    for chunk in _chunks(words):
        start, end = chunk[0]["start"], chunk[-1]["end"]
        if end - start < 0.25:
            end = start + 0.25
        text = " ".join(w["word"] for w in chunk).upper()
        lines.append(f"Dialogue: 0,{_ass_time(start)},{_ass_time(end)},Caption,{text}\n")
    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    return out_path
