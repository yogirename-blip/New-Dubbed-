"""SUPER DUB: ஒவ்வொரு வரிக்கும் 2 engine (OmniVoice + Maya 2 Native), அசல் நடிப்புக்கு நெருக்கமான take-ஐ தேர்வு.

1. Reference = அந்த வரியை அசல் நடிகர் பேசின audio-வே (கோபம்/அழுகை/சிரிப்பு தொனி அப்படியே போக).
2. Takes: OmniVoice(acting ref), OmniVoice(base ref), Maya2(acting ref).
3. Score = குரல் ஒற்றுமை + தொனி (pitch/சத்த ஏற்ற இறக்கம்) + நேரப் பொருத்தம். ASR check fail ஆன take-க்கு penalty.
"""
import atexit, json, os, queue, subprocess, sys, tempfile, threading
import numpy as np

ENABLED = os.environ.get("SUPER_DUB", "1") != "0"
MAYA_PY = os.environ.get("MAYA_PYTHON", "/kaggle/working/maya_env/bin/python")
MAYA_REF_LANG = os.environ.get("MAYA_REF_LANG", "en")          # அசல் வீடியோ மொழி (en/hi/ta/te/ml/kn...). ja மாதிரி இல்லாத மொழிக்கு Maya skip
MAYA_LANGS = {"as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"}
ASR_NAME = {"en": "english", "hi": "hindi", "ta": "tamil", "te": "telugu", "ml": "malayalam", "kn": "kannada",
            "ja": "japanese", "ko": "korean", "zh": "chinese"}
INDIC_ENABLED = os.environ.get("INDIC_F5", "1") != "0"
INDIC_PY = os.environ.get("INDIC_PYTHON", "/kaggle/working/indic_env/bin/python")
INDIC_REF_LANG = os.environ.get("INDIC_REF_LANG", os.environ.get("SOURCE_LANG", "en"))   # அசல் வீடியோ மொழி (reference text எடுக்க)
INDIC_LANGS = {"ta", "te", "ml", "kn", "hi", "bn", "gu", "mr", "or", "pa", "as"}
_indic = {"p": None, "q": None, "dead": (not os.path.exists(INDIC_PY)) or (not INDIC_ENABLED), "ref_txt": {}, "err": None}
MIN_REF, MAX_REF = 3.0, 9.0
_TMP = tempfile.mkdtemp(prefix="superdub_")
_lock = threading.Lock()
_maya = {"p": None, "q": None, "dead": not os.path.exists(MAYA_PY)}


# ---------------- acting reference ----------------
def acting_ref(td, ln, lines):
    """அந்த வரியின் அசல் பேச்சு. 3s-க்கு குறைவா இருந்தா அதே ஆளோட பக்கத்து வரி (அதே உணர்ச்சி) சேர்க்கும்."""
    voc = os.path.join(td.WORK, "vocals.wav")
    if not os.path.exists(voc) or ln["end"] - ln["start"] < 0.7:
        return None

    def clean(x):
        return not any(o.get("speaker") != ln["speaker"] and o["start"] < x["end"] and o["end"] > x["start"] for o in lines)

    if not clean(ln):
        return None
    picked, total = [ln], ln["end"] - ln["start"]
    near = sorted((x for x in lines if x is not ln and x.get("speaker") == ln["speaker"]
                   and x.get("emotion") == ln.get("emotion") and abs(x["start"] - ln["start"]) < 30 and clean(x)),
                  key=lambda x: abs(x["start"] - ln["start"]))
    for x in near:
        d = x["end"] - x["start"]
        if total >= MIN_REF:
            break
        if total + d <= MAX_REF:
            picked.append(x)
            total += d
    if total < 1.5:
        return None
    gap = np.zeros(int(0.15 * td.SR), dtype=np.float32)
    parts = []
    for x in sorted(picked, key=lambda x: x["start"]):
        parts += [td._cut_voc(voc, x["start"], min(x["end"], x["start"] + MAX_REF)), gap]
    a = np.concatenate(parts[:-1])
    if len(a) < td.SR or float(np.sqrt(np.mean(a ** 2))) < 0.005:
        return None
    path = os.path.join(_TMP, f"ref_{int(ln['start'] * 1000)}_{ln['speaker']}.wav")
    td.write_wav(path, a)
    own = td._cut_voc(voc, ln["start"], ln["end"])           # தொனி ஒப்பிட: இந்த வரி மட்டும்
    return path, own


# ---------------- prosody score ----------------
def prosody(a, sr):
    """(pitch நடு - semitone, pitch ஏற்ற இறக்கம், சத்த ஏற்ற இறக்கம் dB)"""
    n, hop = int(0.04 * sr), int(0.02 * sr)
    if len(a) < n * 5:
        return None
    fr = np.stack([a[i:i + n] for i in range(0, len(a) - n, hop)]).astype(np.float64)
    rms = np.sqrt((fr ** 2).mean(1))
    voiced = rms > max(rms.max() * 0.08, 1e-4)
    lo, hi = int(sr / 500), int(sr / 70)
    f0 = []
    for x in fr[voiced]:
        x = x - x.mean()
        s = np.fft.rfft(x, 2 * n)
        ac = np.fft.irfft(s * np.conj(s))[:hi + 1]
        if ac[0] <= 0:
            continue
        peak = ac[lo:].max()
        if peak > 0.35 * ac[0]:
            lag = lo + int(np.argmax(ac[lo:] > 0.9 * peak))    # முதல் வலுவான peak (octave தவறு குறைய)
            while lag < hi and ac[lag + 1] > ac[lag]:
                lag += 1
            f0.append(12 * np.log2(sr / lag / 100.0))
    if len(f0) < 5:
        return None
    f0 = np.array(f0)
    q1, q9 = np.percentile(f0, [10, 90])
    return float(np.median(f0)), float(q9 - q1), float(np.std(20 * np.log10(rms[voiced] + 1e-8)))


def tone_score(take, orig, sr):
    p, o = prosody(take, sr), prosody(orig, sr)
    if not p or not o:
        return 0.5
    d = abs(p[0] - o[0]) / 5.0 + abs(p[1] - o[1]) / 5.0 + abs(p[2] - o[2]) / 5.0
    return float(np.exp(-d / 1.5))


# ---------------- Maya 2 worker ----------------
def _maya_start():
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ)
    try:
        import torch
        env["CUDA_VISIBLE_DEVICES"] = env.get("MAYA_GPU", "1" if torch.cuda.device_count() > 1 else "0")
    except Exception:  # noqa
        pass
    p = subprocess.Popen([MAYA_PY, os.path.join(here, "maya_worker.py")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, env=env, bufsize=1)
    q = queue.Queue()

    def read():
        for line in p.stdout:
            if line.startswith("@@"):
                q.put(json.loads(line[2:]))
        q.put({"ok": False, "err": "worker நின்றது"})

    threading.Thread(target=read, daemon=True).start()
    atexit.register(p.kill)
    ready = q.get(timeout=900)
    if not ready.get("ok"):
        raise RuntimeError(ready.get("err"))
    _maya.update(p=p, q=q)
    print("  Maya 2 ready")


def maya_take(td, text, ref_path, lang):
    code = td.LANGS[lang]["code"]
    if _maya["dead"] or MAYA_REF_LANG not in MAYA_LANGS or code not in MAYA_LANGS:
        return None
    try:
        rt = (td._asr_run(td._to16k(td.read_wav(ref_path)), ASR_NAME.get(MAYA_REF_LANG, "english")) or {}).get("text", "").strip()
        if not rt:
            return None
        out = os.path.join(_TMP, f"maya_{threading.get_ident()}.wav")
        with _lock:
            if _maya["p"] is None:
                _maya_start()
            _maya["p"].stdin.write(json.dumps({"text": text, "lang": code, "ref": ref_path, "ref_text": rt,
                                               "ref_lang": MAYA_REF_LANG, "out": out,
                                               "seed": 7 + getattr(td._TL, "bump", 0)}) + "\n")
            r = _maya["q"].get(timeout=300)
            if not r.get("ok"):
                print("  Maya fail:", r.get("err"))
                return None
            return td.squeeze_pauses(td.trim_silence(td.read_wav(out)))
    except Exception as e:  # noqa
        print("  Maya off:", str(e)[:200])
        _maya["dead"] = True
        return None



# ---------------- IndicF5 worker ----------------
def _indic_start():
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ)
    try:
        import torch
        env["CUDA_VISIBLE_DEVICES"] = env.get("INDIC_GPU", "1" if torch.cuda.device_count() > 1 else "0")
    except Exception:  # noqa
        pass
    p = subprocess.Popen([INDIC_PY, os.path.join(here, "indic_worker.py")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, env=env, bufsize=1)
    q = queue.Queue()

    def read():
        for line in p.stdout:
            if line.startswith("@@"):
                q.put(json.loads(line[2:]))
        q.put({"ok": False, "err": "worker நின்றது"})

    threading.Thread(target=read, daemon=True).start()
    atexit.register(p.kill)
    ready = q.get(timeout=1200)
    if not ready.get("ok"):
        raise RuntimeError(ready.get("err"))
    _indic.update(p=p, q=q)
    print("  IndicF5 ready")


def _indic_ref(td, ref_path):
    """(<=10s reference wav path, அதன் text) - IndicF5-க்கு 3-10s clip + transcript வேணும். Text ASR மூலம்."""
    key = ref_path
    if key in _indic["ref_txt"]:
        return _indic["ref_txt"][key]
    x = td.read_wav(ref_path)
    path = ref_path
    if len(x) > 10 * td.SR:
        path = os.path.join(_TMP, f"indic_ref_{abs(hash(ref_path))}.wav")
        td.write_wav(path, x[: 10 * td.SR])
        x = x[: 10 * td.SR]
    out = td._asr_run(td._to16k(x), ASR_NAME.get(INDIC_REF_LANG, "english")) or {}
    txt = (out.get("text") or "").strip()
    res = (path, txt) if txt else None
    _indic["ref_txt"][key] = res
    return res


def indic_take(td, text, ref_path, lang):
    """IndicF5-ல அந்த reference குரல்ல தமிழ் text பேசிய audio (illaina None)."""
    code = td.LANGS[lang]["code"]
    if _indic["dead"] or code not in INDIC_LANGS:
        return None
    try:
        rr = _indic_ref(td, ref_path)
        if not rr:
            return None
        out = os.path.join(_TMP, f"indic_{threading.get_ident()}.wav")
        with _lock:
            if _indic["p"] is None:
                _indic_start()
            _indic["p"].stdin.write(json.dumps({"text": text, "ref": rr[0], "ref_text": rr[1], "out": out,
                                                "seed": 7 + getattr(td._TL, "bump", 0)}) + "\n")
            r = _indic["q"].get(timeout=300)
            if not r.get("ok"):
                _indic["err"] = r.get("err")
                print("  IndicF5 fail:", r.get("err"))
                return None
            return td.squeeze_pauses(td.trim_silence(td.read_wav(out)))
    except Exception as e:  # noqa
        _indic["err"] = str(e)[:200]
        print("  IndicF5 off:", str(e)[:200])
        _indic["dead"] = True
        return None


# ---------------- Indic Parler-TTS worker (Gemini-ku badhil) ----------------
PARLER_ENABLED = os.environ.get("PARLER_TTS", "1") != "0"
PARLER_PY = os.environ.get("PARLER_PYTHON", "/kaggle/working/parler_env/bin/python")
_parler = {"p": None, "q": None, "dead": (not os.path.exists(PARLER_PY)) or (not PARLER_ENABLED), "err": None}
# மொழி -> (ஆண் குரல், பெண் குரல்)  [ai4bharat/indic-parler-tts பரிந்துரைத்த speakers]
PARLER_SPK = {"ta": ("Jagadish", "Jaya"), "te": ("Prakash", "Lalitha"), "ml": ("Harish", "Anjali"),
              "kn": ("Suresh", "Anu"), "hi": ("Rohit", "Divya"), "bn": ("Sagar", "Aditi")}
PARLER_EMO = {"angry": "Anger", "shout": "Anger", "sad": "Sad", "cry": "Sad", "happy": "Happy", "laugh": "Happy",
              "scared": "Fear", "fear": "Fear", "surprise": "Surprise", "whisper": "Neutral", "neutral": "Conversation"}


def parler_ready():
    return not _parler["dead"]


def _parler_start():
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ)
    try:
        import torch
        env["CUDA_VISIBLE_DEVICES"] = env.get("PARLER_GPU", "1" if torch.cuda.device_count() > 1 else "0")
    except Exception:  # noqa
        pass
    p = subprocess.Popen([PARLER_PY, os.path.join(here, "parler_worker.py")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, env=env, bufsize=1)
    q = queue.Queue()

    def read():
        for line in p.stdout:
            if line.startswith("@@"):
                q.put(json.loads(line[2:]))
        q.put({"ok": False, "err": "worker நின்றது"})

    threading.Thread(target=read, daemon=True).start()
    atexit.register(p.kill)
    ready = q.get(timeout=1200)
    if not ready.get("ok"):
        raise RuntimeError(ready.get("err"))
    _parler.update(p=p, q=q)
    print("  Indic Parler-TTS ready")


def parler_take(td, text, gender, emotion, lang):
    """Indic Parler-TTS-ல thamizh pechu (generic nalla kural, Gemini-ai vida iyalbu). Illaina None."""
    code = td.LANGS[lang]["code"]
    if _parler["dead"] or code not in PARLER_SPK:
        return None
    try:
        m, f = PARLER_SPK[code]
        spk = f if gender == "female" else m
        emo = PARLER_EMO.get(str(emotion or "neutral").lower(), "Conversation")
        desc = (f"{spk} speaks in a {emo} tone with a natural, expressive delivery at a moderate speed and pitch. "
                f"The recording is very clear, with no background noise, and sounds close up.")
        out = os.path.join(_TMP, f"parler_{threading.get_ident()}.wav")
        with _lock:
            if _parler["p"] is None:
                _parler_start()
            _parler["p"].stdin.write(json.dumps({"text": text, "desc": desc, "out": out,
                                                 "seed": 7 + getattr(td._TL, "bump", 0)}) + "\n")
            r = _parler["q"].get(timeout=300)
        if not r.get("ok"):
            print("  Parler fail:", r.get("err"))
            return None
        import soundfile as sf
        from math import gcd
        from scipy.signal import resample_poly
        x, sr = sf.read(out, dtype="float32")     # Parler 44.1kHz -> namma SR
        if x.ndim > 1:
            x = x.mean(axis=1)
        if int(sr) != td.SR:
            g = gcd(int(sr), td.SR)
            x = resample_poly(x, td.SR // g, int(sr) // g).astype(np.float32)
        return td.squeeze_pauses(td.trim_silence(x.astype(np.float32)))
    except Exception as e:  # noqa
        _parler["err"] = str(e)[:200]
        print("  Parler off:", str(e)[:200])
        _parler["dead"] = True
        return None


# ---------------- best take ----------------
def best_take(td, text, cid, ev, emotion, lang):
    """td = tamil_dub module. நல்ல take (audio) அல்லது None (பழைய வழி)."""
    ln, lines = getattr(td._TL, "line", (None, None))
    if ln is None or td.OMNI["model"] is None:
        return None
    ref = acting_ref(td, ln, lines)
    if ref is None:
        return None
    path, orig = ref
    takes = []

    def omni(name, override):
        td._TL.ref = override
        try:
            a = td.omni_speak(text, cid, ev, emotion, lang)
            if a is not None:
                takes.append((name, a))
        except Exception as e:  # noqa
            print(f"  {name} fail: {str(e)[:100]}")
        finally:
            td._TL.ref = None

    omni("omni-act", (path, None))
    omni("omni-base", None)
    m = maya_take(td, text, path, lang)
    if m is not None and len(m) > int(0.2 * td.SR):
        takes.append(("maya", m))
    ind = indic_take(td, text, path, lang)
    if ind is not None and len(ind) > int(0.2 * td.SR):
        takes.append(("indic", ind))
    if not takes:
        return None

    base = td.OMNI["refs"].get(cid)                 # character-ஓட அடையாளம் = base reference (எல்லா வரியிலும் ஒரே ஆள்)
    emb = td.spk_embed(td.read_wav(base[0])) if base else None
    target = max(ln["end"] - ln["start"], 0.3)
    scored = []
    for name, a in takes:
        e = td.spk_embed(a) if emb is not None else None
        sim = float(np.dot(e, emb)) if e is not None else 0.4
        fit = max(0.0, 1.0 - abs(len(a) / td.SR - target) / target)
        s = 0.45 * min(1.0, max(0.0, sim / 0.7)) + 0.40 * tone_score(a, orig, td.SR) + 0.15 * fit
        if not (td.tts_sane(a, text) and td.asr_ok(a, text, lang)):
            s -= 1.0                                 # வார்த்தை தப்பு / உளறல்
        scored.append((s, name, a))
    s, name, a = max(scored, key=lambda t: t[0])
    wins = td.STATS.setdefault("super", {})
    wins[name] = wins.get(name, 0) + 1
    return a
