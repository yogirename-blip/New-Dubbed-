"""
scene_bgm.py  -  காட்சிக்கு ஏத்த BGM (Silent video-க்கு)
=========================================================
Silent video-வை காட்சி காட்சியா பிரிச்சு (love / horror / suspense / action / sad / happy / calm / epic)
ஒவ்வொரு காட்சிக்கும் அதுக்கு தகுந்த BGM-ஐ தானா போட்டு, காட்சி மாறும்போது மெல்ல crossfade பண்ணும்.

BGM எங்கிருந்து வரும்?
  1. bgm/<mood>/ folder-ல உங்க சொந்த பாட்டு இருந்தா (உதா: bgm/romantic/love1.mp3, bgm/horror/scary.mp3) அதை எடுக்கும்
  2. இல்லன்னா numpy-ல அந்த mood-க்கு தானா உருவாக்கும் (copyright பிரச்சனை இல்ல; ஆனா சாதாரண quality)
  -> நல்ல quality வேணும்னா royalty-free பாட்டுகளை bgm/<mood>/ folder-ல போடுங்க.

Folder பெயர்கள்: romantic, horror, suspense, action, sad, happy, calm, epic
"""
import os
import glob
import subprocess

import numpy as np

SR_DEFAULT = 44100
MOODS = ("romantic", "horror", "suspense", "action", "sad", "happy", "calm", "epic")
MOOD_TA = {"romantic": "காதல்", "horror": "திகில்", "suspense": "சஸ்பென்ஸ்", "action": "ஆக்ஷன்",
           "sad": "சோகம்", "happy": "மகிழ்ச்சி", "calm": "அமைதி", "epic": "மாஸ்"}
ALIAS = {
    "love": "romantic", "romance": "romantic", "romantic": "romantic", "lovely": "romantic", "kiss": "romantic",
    "horror": "horror", "scary": "horror", "ghost": "horror", "fear": "horror", "creepy": "horror", "dark": "horror",
    "suspense": "suspense", "thriller": "suspense", "tense": "suspense", "tension": "suspense", "mystery": "suspense",
    "investigation": "suspense", "crime": "suspense",
    "action": "action", "fight": "action", "chase": "action", "angry": "action", "anger": "action", "intense": "action",
    "sad": "sad", "sorrow": "sad", "emotional": "sad", "cry": "sad", "crying": "sad", "melancholy": "sad", "loss": "sad",
    "happy": "happy", "comedy": "happy", "funny": "happy", "fun": "happy", "joy": "happy", "celebration": "happy",
    "cheerful": "happy", "light": "happy",
    "calm": "calm", "neutral": "calm", "peaceful": "calm", "normal": "calm", "daily": "calm", "soft": "calm",
    "epic": "epic", "mass": "epic", "hero": "epic", "heroic": "epic", "triumph": "epic", "powerful": "epic",
}


def norm_mood(m):
    return ALIAS.get(str(m or "").strip().lower(), "calm")


# ------------------------------- plan helpers --------------------------------
_EMO_MOOD = {"angry": "action", "shout": "action", "sad": "sad", "scared": "suspense", "happy": "happy",
             "calm": "calm", "neutral": "calm", "whisper": "calm"}
_KW = {
    "romantic": ("காதல்", "முத்தம்", "அன்பே", "செல்லம்", "லவ்", "love", "கல்யாணம்", "கண்ணே"),
    "horror": ("பேய்", "ஆவி", "ரத்தம்", "இருட்டு", "பிணம்", "ghost", "blood"),
    "suspense": ("கொலை", "போலீஸ்", "திருடன்", "பயம்", "ஆபத்து", "ஓடு", "காப்பாத்து", "danger", "police"),
    "action": ("அடி", "சண்டை", "கொல்லுவேன்", "விட மாட்டேன்", "fight"),
    "sad": ("அழாத", "மன்னிச்சிடு", "இழந்து", "பிரிவு", "இறந்து", "அம்மா", "sorry"),
}


def plan_from_lines(lines, total, win=15.0):
    """Gemini இல்லாதப்போ: வசனத்தோட emotion / சில வார்த்தைகளை வச்சு mood போடும்."""
    scenes = []
    t = 0.0
    while t < total - 0.01:
        e = min(total, t + win)
        votes = {}
        for ln in lines:
            if ln["end"] <= t or ln["start"] >= e:
                continue
            m = _EMO_MOOD.get(str(ln.get("emotion", "neutral")).lower(), "calm")
            votes[m] = votes.get(m, 0) + (0.5 if m == "calm" else 1.0)
            txt = str(ln.get("tamil", "")) + " " + str(ln.get("english", ""))
            for mood, words in _KW.items():
                if any(w in txt for w in words):
                    votes[mood] = votes.get(mood, 0) + 1.5
        mood = max(votes, key=votes.get) if votes else "calm"
        scenes.append({"start": t, "end": e, "mood": mood})
        t = e
    return scenes


def clean_plan(scenes, total, min_sec=8.0):
    """Gap / overlap சரி பண்ணி, ஒரே mood-ஐ இணைச்சு, குட்டி காட்சிகளை பக்கத்துல சேர்க்கும்."""
    sc = []
    for s in sorted(scenes, key=lambda x: (x["start"], x["end"])):
        a, b = max(0.0, float(s["start"])), min(float(total), float(s["end"]))
        if b - a > 0.2:
            sc.append({"start": a, "end": b, "mood": norm_mood(s.get("mood"))})
    if not sc:
        return [{"start": 0.0, "end": float(total), "mood": "calm"}]
    out = []
    cur = 0.0
    for s in sc:
        a = max(s["start"], cur)
        b = s["end"]
        if b <= a:
            continue
        if out and a > cur + 0.01:
            out[-1]["end"] = a                   # gap -> முந்தின காட்சியே நீளும்
        elif not out:
            a = 0.0                              # முதல் காட்சி 0-ல இருந்து
        out.append({"start": a, "end": b, "mood": s["mood"]})
        cur = b
    out[-1]["end"] = float(total)
    for i in range(1, len(out)):                 # gap இல்லாம தொடர்ச்சியா
        out[i]["start"] = out[i - 1]["end"]

    def merge_same(p):
        m = []
        for s in p:
            if m and m[-1]["mood"] == s["mood"]:
                m[-1]["end"] = s["end"]
            else:
                m.append(dict(s))
        return m
    out = merge_same(out)
    changed = True
    while changed and len(out) > 1:
        changed = False
        for i, s in enumerate(out):
            if s["end"] - s["start"] < min_sec:
                if i > 0:
                    out[i - 1]["end"] = s["end"]
                else:
                    out[1]["start"] = s["start"]
                del out[i]
                out = merge_same(out)
                changed = True
                break
    return out


# ------------------------------- synth primitives ----------------------------
def _hz(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def _tt(sec, sr):
    return np.arange(int(sec * sr), dtype=np.float32) / sr


def _put(out, start, w, gl=1.0, gr=1.0):
    sr = _put.sr
    s = int(start * sr)
    if s >= len(out) or s < 0:
        return
    e = min(len(out), s + len(w))
    out[s:e, 0] += w[: e - s] * gl
    out[s:e, 1] += w[: e - s] * gr


def _pluck(f, sec, sr, decay, harm=(1.0, 0.35, 0.12)):
    t = _tt(sec, sr)
    w = np.zeros_like(t)
    for k, a in enumerate(harm):
        if a:
            w += a * np.sin(2 * np.pi * f * (k + 1) * t)
    att = np.minimum(t / 0.006, 1.0)
    return (w * np.exp(-t * decay) * att).astype(np.float32)


def _pad(freqs, sec, sr, attack=0.6, release=0.8, det=0.003, saw=False):
    t = _tt(sec, sr)
    w = np.zeros_like(t)
    for f in freqs:
        for d in (1 - det, 1 + det):
            if saw:
                for h in range(1, 6):
                    w += np.sin(2 * np.pi * f * d * h * t) / h
            else:
                w += np.sin(2 * np.pi * f * d * t)
    w /= max(1, len(freqs)) * 2
    n = len(t)
    idx = np.arange(n, dtype=np.float32)
    env = np.minimum(idx / max(1, attack * sr), 1.0) * np.clip((n - 1 - idx) / max(1, release * sr), 0, 1)
    return (w * env).astype(np.float32)


def _kick(sr, f0=50.0, boost=80.0, decay=20.0, sec=0.3):
    t = _tt(sec, sr)
    return (np.sin(2 * np.pi * (f0 * t + boost * (1 - np.exp(-t * 30)) / 30)) * np.exp(-t * decay)).astype(np.float32)


def _snare(sr, rng):
    t = _tt(0.22, sr)
    nz = rng.standard_normal(len(t)).astype(np.float32)
    return (nz * np.exp(-t * 26) * 0.5 + np.sin(2 * np.pi * 185 * t) * np.exp(-t * 28) * 0.5).astype(np.float32)


def _hat(sr, rng, sec=0.05):
    n = int(sec * sr)
    nz = np.diff(rng.standard_normal(n + 1)).astype(np.float32)
    return nz * np.exp(-np.arange(n, dtype=np.float32) / (0.012 * sr))


def _clap(sr, rng):
    n = int(0.09 * sr)
    nz = rng.standard_normal(n).astype(np.float32)
    return nz * np.exp(-np.arange(n, dtype=np.float32) / (0.02 * sr))


def _echo(x, sr, taps=((0.29, 0.35), (0.43, 0.25), (0.61, 0.18)), amt=1.0):
    y = x.copy()
    for d, g in taps:
        k = int(d * sr)
        if 0 < k < len(x):
            y[k:] += x[:-k] * g * amt
    return y


def _bars(dur, bpm, beats=4):
    beat = 60.0 / bpm
    bar = beats * beat
    return beat, bar, int(np.ceil(dur / bar)) + 1


def _chord_cache(prog, bar, sr, **kw):
    cache = {}
    for i, (root, tones) in enumerate(prog):
        cache[i] = _pad([_hz(root + 12 + t) for t in tones], bar + 0.7, sr, **kw)
    return cache


# ------------------------------- mood generators -----------------------------
def _romantic(out, dur, rng, sr):
    beat, bar, nb = _bars(dur, 66)
    prog = [(48, (0, 4, 7, 11)), (45, (0, 3, 7, 10)), (41, (0, 4, 7, 11)), (43, (0, 4, 7, 9))]
    pads = _chord_cache(prog, bar, sr, attack=0.9, release=1.0)
    pl = {}
    for b in range(nb):
        root, tones = prog[b % 4]
        t0 = b * bar
        _put(out, t0, pads[b % 4] * 0.05)
        key = ("b", root)
        pl.setdefault(key, _pluck(_hz(root - 12), 1.6, sr, 2.2, (1.0, 0.25)))
        _put(out, t0, pl[key] * 0.16)
        pat = (0, 1, 2, 3, 2, 1, 2, 1)
        for k, pi in enumerate(pat):
            f = _hz(root + 24 + tones[pi % len(tones)])
            pl.setdefault(f, _pluck(f, 1.5, sr, 2.8, (1.0, 0.4, 0.15)))
            pan = 0.7 + 0.3 * (k % 2)
            _put(out, t0 + k * beat / 2, pl[f] * 0.06, pan, 1.7 - pan)
    return _echo(out, sr, amt=0.9)


def _sad(out, dur, rng, sr):
    beat, bar, nb = _bars(dur, 58)
    prog = [(45, (0, 3, 7)), (41, (0, 4, 7)), (38, (0, 3, 7)), (40, (0, 4, 7))]
    pads = _chord_cache(prog, bar, sr, attack=1.2, release=1.2)
    pl = {}
    for b in range(nb):
        root, tones = prog[b % 4]
        t0 = b * bar
        _put(out, t0, pads[b % 4] * 0.055)
        for k, pi in enumerate((0, 1, 2, 1)):
            f = _hz(root + 24 + tones[pi])
            pl.setdefault(f, _pluck(f, 2.4, sr, 1.6, (1.0, 0.5, 0.2)))
            _put(out, t0 + k * beat, pl[f] * 0.11, 0.85, 0.85)
        key = ("b", root)
        pl.setdefault(key, _pluck(_hz(root - 12), 3.0, sr, 1.0, (1.0, 0.3)))
        _put(out, t0, pl[key] * 0.18)
    return _echo(out, sr, amt=1.0)


def _happy(out, dur, rng, sr):
    beat, bar, nb = _bars(dur, 112)
    prog = [(48, (0, 4, 7)), (43, (0, 4, 7)), (45, (0, 3, 7)), (41, (0, 4, 7))]
    pads = _chord_cache(prog, bar, sr, attack=0.2, release=0.3)
    pl = {}
    hat, clap = _hat(sr, rng), _clap(sr, rng)
    for b in range(nb):
        root, tones = prog[b % 4]
        t0 = b * bar
        _put(out, t0, pads[b % 4] * 0.025)
        pat = (0, 1, 2, 1, 2, 1, 0, 1)
        for k, pi in enumerate(pat):
            f = _hz(root + 24 + tones[pi])
            pl.setdefault(f, _pluck(f, 0.35, sr, 9.0, (1.0, 0.0, 0.3)))
            pan = 0.65 + 0.35 * (k % 2)
            _put(out, t0 + k * beat / 2, pl[f] * 0.10, pan, 1.65 - pan)
        key = ("b", root)
        pl.setdefault(key, _pluck(_hz(root - 12), 0.4, sr, 6.0, (1.0, 0.4)))
        for kb in (0, 2):
            _put(out, t0 + kb * beat, pl[key] * 0.22)
        for kc in (1, 3):
            _put(out, t0 + kc * beat, clap * 0.025)
        for kh in range(4):
            _put(out, t0 + (kh + 0.5) * beat, hat * 0.014)
    return out


def _calm(out, dur, rng, sr):
    beat, bar, nb = _bars(dur, 70)
    prog = [(48, (0, 4, 7, 14)), (45, (0, 3, 7, 10)), (41, (0, 4, 7, 14)), (43, (0, 4, 7, 11))]
    pads = _chord_cache(prog, bar, sr, attack=1.4, release=1.4)
    pl = {}
    for b in range(nb):
        root, tones = prog[b % 4]
        t0 = b * bar
        _put(out, t0, pads[b % 4] * 0.07)
        for k in range(2):
            f = _hz(root + 24 + tones[int(rng.integers(0, len(tones)))])
            pl.setdefault(f, _pluck(f, 2.0, sr, 2.4, (1.0, 0.3)))
            _put(out, t0 + (k * 2 + 0.5) * beat, pl[f] * 0.05, 0.8, 0.8)
    return _echo(out, sr, amt=0.8)


def _action(out, dur, rng, sr):
    beat, bar, nb = _bars(dur, 132)
    prog = [(38, (0, 3, 7)), (34, (0, 4, 7)), (41, (0, 4, 7)), (36, (0, 4, 7))]
    kick, snare, hat = _kick(sr, 52, 90, 16), _snare(sr, rng), _hat(sr, rng, 0.035)
    pl = {}
    for b in range(nb):
        root, tones = prog[b % 4]
        t0 = b * bar
        key = ("b", root)
        pl.setdefault(key, _pluck(_hz(root), 0.23, sr, 7.0, (1.0, 0.55, 0.35)))
        for k in range(8):
            _put(out, t0 + k * beat / 2, pl[key] * (0.2 if k % 2 == 0 else 0.13))
        for kb in range(4):
            _put(out, t0 + kb * beat, kick * 0.30)
        for ks in (1, 3):
            _put(out, t0 + ks * beat, snare * 0.12)
        for kh in range(8):
            _put(out, t0 + (kh + 0.5) * beat / 2, hat * 0.015)
        skey = ("s", b % 4)
        pl.setdefault(skey, _pad([_hz(root + 24 + tn) for tn in tones], 0.3, sr, attack=0.01, release=0.12, saw=True))
        for st in (0.0, 1.5, 3.0):
            _put(out, t0 + st * beat, pl[skey] * 0.05)
    return out


def _epic(out, dur, rng, sr):
    beat, bar, nb = _bars(dur, 84)
    prog = [(50, (0, 3, 7)), (46, (0, 4, 7)), (43, (0, 3, 7)), (45, (0, 4, 7))]
    pads = {}
    for i, (root, tones) in enumerate(prog):
        fr = [_hz(root + t) for t in tones] + [_hz(root + 12 + t) for t in tones]
        pads[i] = _pad(fr, bar + 1.0, sr, attack=0.7, release=1.0, saw=True)
    timp = _kick(sr, 45, 60, 6.0, 0.9)
    tom = _kick(sr, 75, 40, 12.0, 0.4)
    pl = {}
    for b in range(nb):
        root, tones = prog[b % 4]
        t0 = b * bar
        _put(out, t0, pads[b % 4] * 0.07)
        for kb in (0, 2):
            _put(out, t0 + kb * beat, timp * 0.30)
        for kt in (3.0, 3.5):
            _put(out, t0 + kt * beat, tom * 0.16)
        key = ("b", root)
        pl.setdefault(key, _pluck(_hz(root - 12), 0.3, sr, 5.0, (1.0, 0.5, 0.3)))
        for k in range(8):
            _put(out, t0 + k * beat / 2, pl[key] * 0.11)
    return _echo(out, sr, taps=((0.37, 0.3), (0.71, 0.2)), amt=0.8)


def _suspense(out, dur, rng, sr):
    n = len(out)
    t = _tt(n / sr, sr)[:n]
    drone = (np.sin(2 * np.pi * 55.0 * t) * 0.5 + np.sin(2 * np.pi * 55.6 * t) * 0.35 + np.sin(2 * np.pi * 82.4 * t) * 0.2)
    drone *= (0.7 + 0.3 * np.sin(2 * np.pi * 0.09 * t))
    out[:, 0] += drone * 0.22
    out[:, 1] += drone * 0.22
    beat = 1.5
    lub, dub = _kick(sr, 48, 25, 14, 0.25), _kick(sr, 55, 20, 16, 0.2)
    tick = (rng.standard_normal(int(0.006 * sr)) * np.hanning(int(0.006 * sr))).astype(np.float32)
    for k in range(int(dur / beat) + 2):
        _put(out, k * beat, lub * 0.34)
        _put(out, k * beat + 0.24, dub * 0.22)
    for k in range(int(dur / 0.5) + 2):
        _put(out, k * 0.5, tick * 0.05, 0.4, 1.2)
    notes = [220.0, 233.08, 329.63, 349.23, 311.13]
    tm = 2.0
    while tm < dur:
        f = float(rng.choice(notes))
        w = _pluck(f, 3.0, sr, 1.4, (1.0, 0.2))
        pan = float(rng.uniform(0.3, 1.4))
        _put(out, tm, w * 0.12, pan, 1.7 - pan)
        tm += float(rng.uniform(4.0, 8.0))
    return _echo(out, sr, amt=0.9)


def _horror(out, dur, rng, sr):
    from scipy.signal import butter, sosfilt
    n = len(out)
    t = _tt(n / sr, sr)[:n]
    drone = (np.sin(2 * np.pi * 41.2 * t) * 0.5 + np.sin(2 * np.pi * 43.3 * t) * 0.4 + np.sin(2 * np.pi * 61.7 * t) * 0.15)
    drone *= (0.55 + 0.45 * np.sin(2 * np.pi * 0.11 * t))
    out[:, 0] += drone * 0.28
    out[:, 1] += drone * 0.28
    swell = 0.5 + 0.5 * np.sin(2 * np.pi * 0.06 * t + 1.0)
    cl = sum(np.sin(2 * np.pi * f * t + p) for f, p in ((220.0, 0.0), (233.08, 1.1), (311.13, 2.0), (329.63, 0.6)))
    out[:, 0] += cl * swell * 0.022
    out[:, 1] += cl * swell[::-1] * 0.022
    sos = butter(2, [1800, 5200], btype="band", fs=sr, output="sos")
    nz = sosfilt(sos, rng.standard_normal(n)).astype(np.float32)
    wh = (0.5 + 0.5 * np.sin(2 * np.pi * 0.13 * t + 2.5)) ** 3
    out[:, 0] += nz * wh * 0.045
    out[:, 1] += nz * wh[::-1] * 0.045
    tm = 4.0
    while tm < dur:
        w = _tt(2.8, sr)
        boom = np.sin(2 * np.pi * 36.0 * w * (1.0 + 0.4 * np.exp(-w * 3))) * np.exp(-w * 1.5)
        _put(out, tm, boom.astype(np.float32) * 0.55)
        tm += float(rng.uniform(7.0, 13.0))
    tm = 3.0
    while tm < dur:
        T = 1.8
        w = _tt(T, sr)
        f0, f1 = float(rng.uniform(1500, 2100)), float(rng.uniform(2300, 3400))
        f = f0 + (f1 - f0) * (w / T) ** 2 + 18 * np.sin(2 * np.pi * 6 * w)
        s = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-w * 1.3) * np.minimum(w / 0.15, 1.0)
        pan = float(rng.uniform(0.2, 1.5))
        _put(out, tm, s.astype(np.float32) * 0.07, pan, 1.7 - pan)
        tm += float(rng.uniform(6.0, 15.0))
    return _echo(out, sr, taps=((0.47, 0.4), (0.83, 0.3), (1.3, 0.2)), amt=1.0)


_GEN = {"romantic": _romantic, "sad": _sad, "happy": _happy, "calm": _calm, "action": _action,
        "epic": _epic, "suspense": _suspense, "horror": _horror}


def _rms_norm(x, target=0.12):
    act = x[np.abs(x) > 1e-4]
    if len(act) == 0:
        return x
    r = float(np.sqrt((act ** 2).mean()))
    return x * (target / r) if r > 1e-6 else x


def synth_mood(dur, mood, sr=SR_DEFAULT, seed=0):
    """dur நொடி stereo float32 BGM (அந்த mood-க்கு)."""
    mood = norm_mood(mood)
    _put.sr = sr
    rng = np.random.default_rng(1000 + seed)
    n = int((dur + 2.5) * sr)
    out = np.zeros((n, 2), dtype=np.float32)
    out = _GEN[mood](out, dur + 2.0, rng, sr)
    out = out[: int(dur * sr)]
    out = _rms_norm(out)
    return np.tanh(out).astype(np.float32)


# ------------------------------- files / loop / render -----------------------
def mood_files(bgm_dir, mood):
    d = os.path.join(bgm_dir, mood)
    out = []
    for ext in ("mp3", "wav", "m4a", "ogg", "flac", "aac", "opus"):
        out += glob.glob(os.path.join(d, f"*.{ext}")) + glob.glob(os.path.join(d, f"*.{ext.upper()}"))
    return sorted(set(out))


def _probe_dur(path):
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                           capture_output=True, text=True)
        return float(r.stdout.strip())
    except Exception:  # noqa
        return 0.0


def load_file_segment(path, dur, sr, rng):
    d = _probe_dur(path)
    ss = float(rng.uniform(0, max(0.0, d - dur - 1))) if d > dur + 2 else 0.0
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{ss:.2f}", "-stream_loop", "-1", "-i", path, "-t", f"{dur:.2f}",
                        "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True)
    x = np.frombuffer(r.stdout, dtype=np.float32)
    x = x[: len(x) // 2 * 2].reshape(-1, 2).copy()
    if len(x) < sr:
        raise RuntimeError("BGM file படிக்க முடியல: " + os.path.basename(path))
    return x


def _loop_to(base, n, sr, xf=2.0):
    """base-ஐ n sample வரை crossfade-ஓட loop பண்ணும்."""
    if len(base) >= n:
        return base[:n]
    k = min(int(xf * sr), len(base) // 3)
    fi = np.sin(np.linspace(0, np.pi / 2, k, dtype=np.float32))[:, None]
    fo = np.cos(np.linspace(0, np.pi / 2, k, dtype=np.float32))[:, None]
    out = base.copy()
    while len(out) < n:
        nxt = base.copy()
        out[-k:] = out[-k:] * fo + nxt[:k] * fi
        out = np.concatenate([out, nxt[k:]], axis=0)
    return out[:n]


def make_segment(mood, dur, bgm_dir, sr, idx=0, loop_sec=40.0):
    """(array, source_name). bgm/<mood>/ file இருந்தா அது; இல்லன்னா synth."""
    rng = np.random.default_rng(77 + idx)
    files = mood_files(bgm_dir, mood) if bgm_dir else []
    if files:
        pick = files[int(rng.integers(0, len(files)))]
        try:
            return load_file_segment(pick, dur, sr, rng), os.path.basename(pick)
        except Exception as e:  # noqa
            print("  mood file fail ->", str(e)[:100], "-> synth")
    base = synth_mood(min(dur, loop_sec), mood, sr, seed=idx)
    return _loop_to(base, int(dur * sr), sr), "synth"


def render_scene_bgm(plan, total, bgm_dir, sr=SR_DEFAULT, xfade=2.0, log=print):
    """plan = [{start,end,mood}] -> (stereo float32 array [(total+1)*sr], summary text)."""
    n = int((total + 1) * sr)
    out = np.zeros((n, 2), dtype=np.float32)
    h = xfade / 2.0
    secs = {}
    for i, sc in enumerate(plan):
        first, last = i == 0, i == len(plan) - 1
        a = max(0.0, sc["start"] - (0.0 if first else h))
        b = min(total + 1.0, sc["end"] + (1.0 if last else h))
        if b - a < 0.5:
            continue
        seg, src = make_segment(sc["mood"], b - a, bgm_dir, sr, idx=i)
        seg = _rms_norm(seg)
        nfi = min(len(seg) // 2, int((1.5 if first else xfade) * sr))
        nfo = min(len(seg) // 2, int((3.0 if last else xfade) * sr))
        if nfi > 0:
            seg[:nfi] *= (np.sin(np.linspace(0, np.pi / 2, nfi, dtype=np.float32)) if not first
                          else np.linspace(0, 1, nfi, dtype=np.float32))[:, None]
        if nfo > 0:
            seg[-nfo:] *= (np.cos(np.linspace(0, np.pi / 2, nfo, dtype=np.float32)) if not last
                           else np.linspace(1, 0, nfo, dtype=np.float32))[:, None]
        s = int(a * sr)
        e = min(n, s + len(seg))
        out[s:e] += seg[: e - s]
        secs[sc["mood"]] = secs.get(sc["mood"], 0.0) + (sc["end"] - sc["start"])
        log(f"  🎵 {sc['start']:.0f}s-{sc['end']:.0f}s  {sc['mood']}  ({src})")
    pk = float(np.abs(out).max())
    if pk > 0.95:
        out *= 0.95 / pk
    parts = [f"{MOOD_TA.get(m, m)} {int(s // 60)}:{int(s % 60):02d}" for m, s in sorted(secs.items(), key=lambda kv: -kv[1])]
    return out, "காட்சி BGM (" + ", ".join(parts) + ")"
