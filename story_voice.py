#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
story_voice.py - "இரவுக் கதைகள்" மாதிரி கதை வீடியோவுக்கு குரல் (பாட்டி + பேத்தி) உருவாக்கும் தனி tool.
tamil_bot.py / tamil_dub.py-ஐ தொடாது; அதே OmniVoice + edge-tts தான் பயன்படுத்தும்.

படிகள்
  1) (விருப்பம்) குரல் மாதிரி எடு :  python story_voice.py ref --video x.mp4 --start 2 --end 9 --out paati.wav
  2) script எழுது (story.txt - கீழே format)
  3) உருவாக்கு :  python story_voice.py make story.txt --out night1 [--bgm bgm.mp3] [--sfx-dir sfx] [--video silent.mp4]

story.txt format
  @char PAATI ref=paati.wav edge=ta-IN-PallaviNeural pitch=-25 rate=-6     # ref இல்லன்னா edge-tts மட்டும்
  @char MEENA ref=meena.wav edge=ta-IN-PallaviNeural pitch=+20 rate=+4
  MEENA | excited | பாட்டி, ஒரு பேய்க் கதை சொல்லுங்க!
  PAATI | spooky  | நடுராத்திரிக்கு அப்புறம் அந்த வழியா யாருமே போக மாட்டாங்க.
  [PAUSE 0.6]
  [SFX anklet 0.0 0.8]        # sfx-dir/anklet.(wav|mp3)  , இப்போதைய நேரத்திலிருந்து offset(வினாடி), gain
  PAATI | scared | திடீர்னு... கொலுசு சத்தம் கேட்டுச்சு.
  emotion: neutral excited scared whisper spooky sad angry happy (எழுதாட்டி neutral)

எளிய format-உம் ஓகே (character / emotion கூட தானா):   PAATI: நடுராத்திரி ஆச்சு   |   PAATI (scared): ...
--natural : Gemini வசனத்தை "படிக்கிற" நடையிலிருந்து பேச்சு நடைக்கு மாத்தும் (சுருக்கமான வரி, டா/ல/தான், ...),
            emotion + இடைவெளி தானா போடும். (GEMINI_API_KEY வேணும்)
"""
import argparse
import asyncio
import json
import os
import re
import subprocess
import sys

import numpy as np
from scipy.io import wavfile

SR = 24000

# emotion -> (edge rate %, edge pitch Hz, edge volume %, OmniVoice speed, final gain)
EMO = {
    "neutral": (0, 0, 0, 1.00, 1.00),
    "happy":   (6, 12, 0, 1.06, 1.00),
    "excited": (12, 20, 5, 1.12, 1.05),
    "scared":  (8, 15, 0, 1.08, 0.95),
    "whisper": (-15, -10, -35, 0.90, 0.55),
    "spooky":  (-18, -22, -10, 0.86, 0.85),
    "sad":     (-12, -15, -10, 0.88, 0.90),
    "angry":   (10, 5, 15, 1.08, 1.10),
}


def die(msg):
    raise ValueError(msg)


def sh(cmd):
    return subprocess.run(cmd, check=True, capture_output=True)


def load_audio(path, sr=SR):
    p = sh(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"])
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def save_wav(path, x, sr=SR):
    wavfile.write(path, sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def trim_silence(x, thr=0.006, pad=0.05):
    idx = np.where(np.abs(x) > thr)[0]
    if len(idx) == 0:
        return x
    a, b = max(0, idx[0] - int(pad * SR)), min(len(x), idx[-1] + int(pad * SR))
    y = x[a:b].copy()
    f = int(0.01 * SR)
    if len(y) > 2 * f:                       # click வராம சின்ன fade
        y[:f] *= np.linspace(0, 1, f)
        y[-f:] *= np.linspace(1, 0, f)
    return y


# ----------------------------- script parsing -----------------------------
_ELDER_F = ("paati", "patti", "பாட்டி", "ammachi", "aaya")
_ELDER_M = ("thatha", "tata", "தாத்தா", "ajja")
_KID = ("meena", "மீனா", "kid", "kutty", "குட்டி", "paapa", "பாப்பா", "pasanga", "பேரன்", "பேத்தி")
_MALE = ("appa", "அப்பா", "anna", "அண்ணா", "muthu", "முத்து", "man", "boy", "he")


ALIAS = {"பாட்டி": "PAATI", "PATTI": "PAATI", "மீனா": "MEENA", "தாத்தா": "THATHA", "TATA": "THATHA",
         "அம்மா": "AMMA", "அப்பா": "APPA", "முத்து": "MUTHU"}


def norm_name(n):
    n = n.strip().upper()
    return ALIAS.get(n, n)


def auto_char(name, n_existing, refs_dir=None):
    """@char இல்லாத character-க்கு பேர் வச்சு ஒரு நியாயமான default குரல்."""
    low = name.lower()
    ch = dict(ref=None, ref_text=None, edge="ta-IN-PallaviNeural", pitch=0, rate=0)
    if any(k in low for k in _ELDER_F):
        ch.update(pitch=-25, rate=-6)
    elif any(k in low for k in _ELDER_M):
        ch.update(edge="ta-IN-ValluvarNeural", pitch=-20, rate=-8)
    elif any(k in low for k in _KID):
        ch.update(pitch=20, rate=4)
    elif any(k in low for k in _MALE) or n_existing % 2 == 1:
        ch.update(edge="ta-IN-ValluvarNeural")
    if refs_dir and os.path.isdir(refs_dir):
        for f in os.listdir(refs_dir):
            if os.path.splitext(f)[0].upper() == name.upper():
                ch["ref"] = os.path.join(refs_dir, f)
    return ch


def parse_script(path, refs_dir=None):
    chars, items = {}, []
    base = os.path.dirname(os.path.abspath(path))
    raw_text = open(path, encoding="utf-8-sig").read()
    for n, raw in enumerate(raw_text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@char"):
            line = re.sub(r"\s+#.*$", "", line)
            parts = line.split()
            kv = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
            ref = kv.get("ref")
            if ref and not os.path.isabs(ref):
                ref = os.path.join(base, ref)
            chars[norm_name(parts[1])] = dict(
                ref=ref, ref_text=kv.get("ref_text"),
                edge=kv.get("edge", "ta-IN-PallaviNeural"),
                pitch=int(kv.get("pitch", 0)), rate=int(kv.get("rate", 0)))
            continue
        m = re.match(r"\[(PAUSE|SFX)\s+(.*)\]$", line, re.I)
        if m:
            a = m.group(2).split()
            if m.group(1).upper() == "PAUSE":
                items.append(dict(kind="pause", sec=float(a[0])))
            else:
                items.append(dict(kind="sfx", name=a[0],
                                  off=float(a[1]) if len(a) > 1 else 0.0,
                                  gain=float(a[2]) if len(a) > 2 else 0.8))
            continue
        spk = emo = None
        if "|" in line:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) == 2:
                spk, emo, text = parts[0], "neutral", parts[1]
            else:
                spk, emo, text = parts[0], parts[1], "|".join(parts[2:]).strip()
        else:
            mm = re.match(r"^([^\s:(：]{1,30})\s*(?:\(\s*([A-Za-z]+)\s*\))?\s*[:：]\s*(.+)$", line)
            if not mm:
                die(f"script வரி {n} புரியல: {line}\n(format:  PAATI: வசனம்   அல்லது   PAATI | scared | வசனம்)")
            spk, emo, text = mm.group(1), (mm.group(2) or "neutral"), mm.group(3).strip()
        spk, emo = norm_name(spk), (emo or "neutral").lower()
        if spk not in chars:
            chars[spk] = auto_char(spk, len(chars), refs_dir)
        if emo not in EMO:
            print(f"⚠️ வரி {n}: emotion '{emo}' தெரியாது -> neutral")
            emo = "neutral"
        items.append(dict(kind="line", spk=spk, emo=emo, text=text))
    for name, ch in chars.items():                        # @char-ல் ref குடுக்காட்டி refs_dir-ல் தேடு
        if not ch.get("ref") and refs_dir and os.path.isdir(refs_dir):
            ch["ref"] = auto_char(name, 0, refs_dir)["ref"]
    return chars, items


# ----------------------------- natural (பேச்சு நடை) -----------------------------
NATURAL_PROMPT = """You are a Tamil story-narration script doctor. Below is a script for a spoken audio story
(characters talking, e.g. a grandmother telling a ghost story to her granddaughter).
Rewrite EVERY line so it sounds like a real person TALKING (village/colloquial Tamil, சென்னை/கிராம பேச்சு நடை),
NOT like someone reading a book.

Rules:
- Keep the meaning, speaker and order. Do not add new plot.
- Spoken Tamil: use "பண்ணுறான்/வந்தான்டா/இருக்கு/போவாங்க", drop formal endings (-கிறார்கள், -ஆகும்), use particles
  (டா, டி, ல, தான், ஏ, அப்பறம், சரி) only where natural for that character. Grandma: warm, slow, storyteller. Kid: short, curious.
- Short breath-groups: max ~10 words per sentence. Use "..." for suspense/hesitation, "!" and "?" naturally.
  Commas only where a person would pause. No quotes, no brackets, no stage directions inside "text".
- Add an "emotion" for each line, one of: neutral, happy, excited, scared, whisper, spooky, sad, angry.
- Optionally "pause_after" seconds (0-1.5) when a dramatic pause fits (after a scary reveal etc.). Usually 0.
- Output ONLY a JSON array: [{"speaker":"NAME","emotion":"scared","text":"...","pause_after":0.4}, ...]
- Use the same speaker names as the input (UPPERCASE).

SCRIPT:
"""


def _json_array(txt):
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    i, j = txt.find("["), txt.rfind("]")
    return json.loads(txt[i:j + 1])


def naturalize(items, llm, chunk=25):
    """items (parse_script) -> பேச்சு நடை items. llm(prompt)->text. fail ஆனா அசல் வரிகளே."""
    out, buf = [], []

    def flush():
        if not buf:
            return
        payload = "\n".join(f"{x['spk']} ({x['emo']}): {x['text']}" for x in buf)
        try:
            arr = _json_array(llm(NATURAL_PROMPT + payload))
            got = []
            for r in arr:
                spk = norm_name(str(r["speaker"]))
                emo = str(r.get("emotion", "neutral")).lower()
                txt = str(r["text"]).strip()
                if not txt:
                    continue
                got.append(dict(kind="line", spk=spk, emo=emo if emo in EMO else "neutral", text=txt))
                pa = float(r.get("pause_after", 0) or 0)
                if pa > 0.05:
                    got.append(dict(kind="pause", sec=min(pa, 1.5)))
            known = {x["spk"] for x in buf}
            if not got or any(g["spk"] not in known for g in got if g["kind"] == "line"):
                raise ValueError("speaker பொருந்தல")
            out.extend(got)
        except Exception as e:  # noqa
            print(f"⚠️ natural pass fail ({str(e)[:100]}) -> அசல் வரிகள்")
            out.extend(buf)
        buf.clear()

    for it in items:
        if it["kind"] == "line":
            buf.append(it)
            if len(buf) >= chunk:
                flush()
        else:
            flush()
            out.append(it)
    flush()
    return out


def gemini_llm():
    """CLI-க்கு: GEMINI_API_KEY வச்சு தனியா call (bot-ல tamil_dub.gen பயன்படும்)."""
    from google import genai
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY_1")
    if not key:
        die("--natural-க்கு GEMINI_API_KEY வேணும்")
    cl = genai.Client(api_key=key)
    model = os.environ.get("GEMINI_TEXT_MODEL", "gemini-2.5-flash")
    return lambda p: cl.models.generate_content(model=model, contents=p).text


# ----------------------------- line -> chunks (படிக்கிற மாதிரி வராம) -----------------------------
def split_chunks(text, max_chars=70):
    """வரியை மூச்சு விடும் இடங்களில் துண்டு போடு: [(chunk, pause_after_sec)]."""
    parts = re.findall(r".+?(?:\.{2,}|…|[.!?]+|$)", text.strip(), flags=re.S)
    parts = [p.strip() for p in parts if p.strip()]
    chunks = []
    for p in parts:
        if len(p) > max_chars:                         # நீளமான வாக்கியம் -> கமா இடத்தில்
            sub = [x.strip() for x in re.split(r"(?<=,)\s+", p) if x.strip()]
            cur = ""
            for x in sub:
                if cur and len(cur) + len(x) > max_chars:
                    chunks.append(cur)
                    cur = x
                else:
                    cur = (cur + " " + x).strip()
            if cur:
                chunks.append(cur)
        else:
            chunks.append(p)
    merged = []                                        # ரொம்ப குட்டி துண்டு தனியா பேசாம முந்தையதோட சேர்
    for c in chunks:
        if merged and len(c) < 12:
            merged[-1] = merged[-1] + " " + c
        else:
            merged.append(c)
    res = []
    for c in merged:
        if re.search(r"(\.{2,}|…)$", c):
            pa = 0.45                                  # suspense
        elif c.endswith(("?", "!")):
            pa = 0.25
        elif c.endswith("."):
            pa = 0.32
        else:
            pa = 0.15
        res.append((c, pa))
    if res:
        res[-1] = (res[-1][0], 0.0)                    # வரி கடைசி இடைவெளி --gap தான் பார்க்கும்
    return res


# ----------------------------- engines -----------------------------
class Engines:
    def __init__(self, chars, force=None, omni_model=None):
        self.chars, self.force, self.omni, self.omni_err = chars, force, None, None
        self.used = {}
        if omni_model is not None:                       # bot ஏற்கனவே load பண்ணின model-ஐ மறுபடி load பண்ணாம பயன்படுத்து
            import torch
            self.omni, self._torch = omni_model, torch
            return
        need_omni = force in (None, "omni") and any(c["ref"] for c in chars.values())
        if need_omni:
            self._load_omni()

    def _load_omni(self):
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("GPU இல்ல")
            from omnivoice import OmniVoice
            self.omni = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0",
                                                  dtype=torch.float16)
            self._torch = torch
            print("OmniVoice ready")
        except Exception as e:  # noqa
            self.omni_err = str(e)[:200]
            print(f"⚠️ OmniVoice load ஆகல ({self.omni_err}) -> edge-tts பயன்படுத்தப்படும்")

    def _omni(self, text, ch, emo, seed):
        self._torch.manual_seed(seed)
        kw = dict(language="ta", speed=EMO[emo][3])
        if ch.get("ref_text"):
            kw["ref_text"] = ch["ref_text"]          # இல்லன்னா OmniVoice தானே கேட்டு எடுக்கும்
        out = self.omni.generate(text=text, ref_audio=ch["ref"], **kw)
        a = np.asarray(out[0] if isinstance(out, (list, tuple)) else out, dtype=np.float32).reshape(-1)
        return a

    def _edge(self, text, ch, emo):
        import edge_tts
        rate = EMO[emo][0] + ch["rate"]
        hz = EMO[emo][1] + ch["pitch"]
        vol = EMO[emo][2]
        tmp = f"_tmp_{os.getpid()}.mp3"

        async def go():
            await asyncio.wait_for(edge_tts.Communicate(
                text, ch["edge"], rate=f"{rate:+d}%", pitch=f"{hz:+d}Hz",
                volume=f"{vol:+d}%").save(tmp), timeout=60)
        try:
            asyncio.run(go())
            return load_audio(tmp)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    def _dummy(self, text, ch, emo):               # test மட்டும் (குரல் இல்ல, tone)
        t = np.arange(int(max(0.6, 0.06 * len(text)) * SR)) / SR
        f = 220 if ch["pitch"] <= 0 else 330
        return (0.2 * np.sin(2 * np.pi * f * t)).astype(np.float32)

    def speak(self, text, cid, emo, idx):
        ch = self.chars[cid]
        for attempt in range(3):
            try:
                if self.force == "dummy":
                    eng, a = "dummy", self._dummy(text, ch, emo)
                elif self.omni is not None and ch["ref"] and self.force in (None, "omni"):
                    eng, a = "OmniVoice", self._omni(text, ch, emo, (sum(map(ord, cid)) * 7919 + attempt * 104729) % 2**31)
                else:
                    eng, a = "edge-tts", self._edge(text, ch, emo)
                a = trim_silence(a)
                if len(a) < 0.25 * SR:
                    raise RuntimeError("ஆடியோ ரொம்ப குறுகிடுச்சு")
                self.used[eng] = self.used.get(eng, 0) + 1
                return a * EMO[emo][4]
            except Exception as e:  # noqa
                print(f"  வரி {idx} முயற்சி {attempt + 1} fail: {str(e)[:120]}")
                if attempt == 1 and self.omni is not None and self.force is None:
                    self.omni = None                  # OmniVoice சரியில்ல -> edge
        raise RuntimeError(f"வரி {idx} உருவாக்க முடியல: {text[:40]}")


# ----------------------------- mixing -----------------------------
def find_sfx(sfx_dir, name):
    for ext in (".wav", ".mp3", ".ogg", ".m4a", ".flac"):
        p = os.path.join(sfx_dir or ".", name + ext)
        if os.path.exists(p):
            return p
    return None


def envelope(mask, win=0.15):
    k = int(win * SR)
    ker = np.hanning(2 * k + 1)
    ker /= ker.sum()
    return np.clip(np.convolve(mask.astype(np.float32), ker, mode="same"), 0, 1)


def run(script, out, bgm=None, bgm_gain=0.35, duck=0.6, sfx_dir="sfx", video=None, gap=0.35, tail=1.0,
        engine=None, natural=False, llm=None, refs_dir=None, omni_model=None, progress=None):
    """script வாசிச்சு குரல் + mix உருவாக்கு. வெளியீடு: {'wav','mp3','srt','json','mp4'?,'used','seconds','script_used'}"""
    P = progress or (lambda pct, msg: None)
    chars, items = parse_script(script, refs_dir)
    if natural:
        P(3, "✍️ வசனத்தை பேச்சு நடைக்கு மாத்துறேன்...")
        items = naturalize(items, llm or gemini_llm())
        with open(out + "_script_used.txt", "w", encoding="utf-8") as f:     # என்ன மாத்தினோம்னு பார்க்க
            for n, c in chars.items():
                f.write(f"@char {n} edge={c['edge']} pitch={c['pitch']} rate={c['rate']}\n")
            for it in items:
                if it["kind"] == "line":
                    f.write(f"{it['spk']} | {it['emo']} | {it['text']}\n")
                elif it["kind"] == "pause":
                    f.write(f"[PAUSE {it['sec']}]\n")
                else:
                    f.write(f"[SFX {it['name']} {it['off']} {it['gain']}]\n")
    P(8, "🧠 குரல் engine தயார் பண்றேன்...")
    eng = Engines(chars, force=engine, omni_model=omni_model)
    voice_parts, sfx_events, timeline = [], [], []
    rng = np.random.RandomState(7)
    t, n = 0.0, 0
    total_lines = max(1, sum(1 for i in items if i["kind"] == "line"))
    for it in items:
        if it["kind"] == "pause":
            t += it["sec"]
        elif it["kind"] == "sfx":
            p = find_sfx(sfx_dir, it["name"])
            if p is None:
                print(f"⚠️ SFX '{it['name']}' கிடைக்கல ({sfx_dir}) - தவிர்க்கிறேன்")
            else:
                sfx_events.append((max(0.0, t + it["off"]), p, it["gain"]))
        else:
            n += 1
            P(10 + 80 * n / total_lines, f"🎙️ வரி {n}/{total_lines} - {it['spk']} ({it['emo']})")
            print(f"[{n}] {it['spk']} ({it['emo']}): {it['text'][:50]}")
            start = t
            chunks = split_chunks(it["text"])
            for ci, (ctext, cpause) in enumerate(chunks):
                a = eng.speak(ctext, it["spk"], it["emo"], n * 100 + ci)
                voice_parts.append((t, a))
                t += len(a) / SR + cpause * float(rng.uniform(0.8, 1.25))
            timeline.append(dict(n=n, speaker=it["spk"], emotion=it["emo"], text=it["text"],
                                 start=round(start, 2), end=round(t, 2)))
            t += gap
    P(92, "🎚️ mix பண்றேன்...")
    total = max([t] + [s + 0.1 for s, _, _ in sfx_events]) + tail
    N = int(total * SR)
    voice = np.zeros(N, np.float32)
    for s_, a in voice_parts:
        i = int(s_ * SR)
        voice[i:i + len(a)] += a[:max(0, N - i)]
    mix = voice.copy()
    mask = (np.abs(voice) > 0.01).astype(np.float32)
    dk = 1.0 - duck * envelope(mask)
    if bgm:
        b = load_audio(bgm)
        if len(b) == 0:
            die("BGM படிக்க முடியல")
        b = np.tile(b, int(np.ceil(N / len(b))))[:N]
        f = int(1.5 * SR)
        b[:f] *= np.linspace(0, 1, f)
        b[-f:] *= np.linspace(1, 0, f)
        mix += b * bgm_gain * dk
    for s_, p, g in sfx_events:
        x = load_audio(p)
        i = int(s_ * SR)
        mix[i:i + len(x)] += x[:max(0, N - i)] * g
    peak = np.abs(mix).max()
    if peak > 0.97:                                    # clipping வராம
        mix *= 0.97 / peak
    res = dict(wav=out + ".wav", mp3=out + ".mp3", srt=out + ".srt", json=out + "_timeline.json")
    save_wav(res["wav"], mix)
    sh(["ffmpeg", "-v", "error", "-y", "-i", res["wav"], "-b:a", "192k", res["mp3"]])
    json.dump(timeline, open(res["json"], "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def ts(x):
        h, r = divmod(x, 3600)
        m, s2 = divmod(r, 60)
        return f"{int(h):02}:{int(m):02}:{s2:06.3f}".replace(".", ",")
    with open(res["srt"], "w", encoding="utf-8") as f:
        for e in timeline:
            f.write(f"{e['n']}\n{ts(e['start'])} --> {ts(e['end'])}\n{e['speaker']}: {e['text']}\n\n")
    if natural:
        res["script_used"] = out + "_script_used.txt"
    if video:
        vd = float(sh(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                       video]).stdout.decode().strip())
        print(f"வீடியோ {vd:.1f}s | ஆடியோ {total:.1f}s")
        res["mp4"] = out + ".mp4"
        sh(["ffmpeg", "-v", "error", "-y", "-i", video, "-i", res["wav"], "-map", "0:v:0",
            "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-af", "apad", "-t",
            f"{max(vd, total):.2f}", res["mp4"]])
    res.update(used=eng.used, seconds=round(total, 1), lines=n, omni_err=eng.omni_err)
    P(100, "✅ முடிஞ்சது")
    return res


def make(args):
    res = run(args.script, args.out, bgm=args.bgm, bgm_gain=args.bgm_gain, duck=args.duck,
              sfx_dir=args.sfx_dir, video=args.video, gap=args.gap, tail=args.tail, engine=args.engine,
              natural=args.natural, refs_dir=args.refs_dir)
    print(f"\n✅ முடிஞ்சது -> {args.out}.wav / .mp3 / .srt / _timeline.json" + (" / .mp4" if args.video else ""))
    print("பயன்படுத்தியது:", res["used"], "| நீளம்:", f"{res['seconds']}s")


def ref(args):
    d = args.end - args.start
    if d < 3 or d > 12:
        print("⚠️ reference clip 3-10 வினாடி இருந்தா நல்லது (இப்போ %.1fs)" % d)
    sh(["ffmpeg", "-v", "error", "-y", "-ss", str(args.start), "-t", str(d), "-i", args.video,
        "-vn", "-ac", "1", "-ar", str(SR), "-af", "highpass=f=70,loudnorm=I=-20", args.out])
    print("✅", args.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    m.add_argument("script")
    m.add_argument("--out", default="story_out")
    m.add_argument("--bgm")
    m.add_argument("--bgm-gain", type=float, default=0.35)
    m.add_argument("--duck", type=float, default=0.6, help="பேசும்போது BGM எவ்வளவு குறையணும் (0-1)")
    m.add_argument("--sfx-dir", default="sfx")
    m.add_argument("--video", help="இதில் ஆடியோ சேர்த்து mp4 தரும்")
    m.add_argument("--gap", type=float, default=0.35, help="வரிகளுக்கு இடையே இடைவெளி (வினாடி)")
    m.add_argument("--tail", type=float, default=1.0)
    m.add_argument("--engine", choices=["omni", "edge", "dummy"], help="கட்டாயப்படுத்த (default: auto)")
    m.add_argument("--natural", action="store_true", help="Gemini மூலம் பேச்சு நடைக்கு மாற்று")
    m.add_argument("--refs-dir", help="PAATI.wav, MEENA.wav மாதிரி குரல் இருக்கும் folder")
    m.set_defaults(fn=make)
    r = sp.add_parser("ref")
    r.add_argument("--video", required=True)
    r.add_argument("--start", type=float, required=True)
    r.add_argument("--end", type=float, required=True)
    r.add_argument("--out", required=True)
    r.set_defaults(fn=ref)
    a = ap.parse_args()
    try:
        a.fn(a)
    except ValueError as e:
        sys.exit(f"❌ {e}")
