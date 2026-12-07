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
def parse_script(path):
    chars, items = {}, []
    base = os.path.dirname(os.path.abspath(path))
    for n, raw in enumerate(open(path, encoding="utf-8"), 1):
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
            chars[parts[1].upper()] = dict(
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
        parts = [p.strip() for p in line.split("|")]
        if len(parts) == 2:
            spk, emo, text = parts[0], "neutral", parts[1]
        elif len(parts) == 3:
            spk, emo, text = parts
        else:
            sys.exit(f"script வரி {n} புரியல: {line}")
        spk, emo = spk.upper(), emo.lower()
        if spk not in chars:
            sys.exit(f"வரி {n}: '{spk}' என்ற character @char-ல் இல்ல")
        if emo not in EMO:
            sys.exit(f"வரி {n}: emotion '{emo}' இல்ல. இருப்பவை: {', '.join(EMO)}")
        items.append(dict(kind="line", spk=spk, emo=emo, text=text))
    return chars, items


# ----------------------------- engines -----------------------------
class Engines:
    def __init__(self, chars, force=None):
        self.chars, self.force, self.omni, self.omni_err = chars, force, None, None
        self.used = {}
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
                    eng, a = "OmniVoice", self._omni(text, ch, emo, 1000 + idx * 7 + attempt * 31 + sum(map(ord, cid)))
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


def make(args):
    chars, items = parse_script(args.script)
    eng = Engines(chars, force=args.engine)
    gap = args.gap
    voice_parts, sfx_events, timeline = [], [], []
    t, n = 0.0, 0
    for it in items:
        if it["kind"] == "pause":
            t += it["sec"]
        elif it["kind"] == "sfx":
            p = find_sfx(args.sfx_dir, it["name"])
            if p is None:
                print(f"⚠️ SFX '{it['name']}' கிடைக்கல ({args.sfx_dir}) - தவிர்க்கிறேன்")
            else:
                sfx_events.append((max(0.0, t + it["off"]), p, it["gain"]))
        else:
            n += 1
            print(f"[{n}] {it['spk']} ({it['emo']}): {it['text'][:50]}")
            a = eng.speak(it["text"], it["spk"], it["emo"], n)
            voice_parts.append((t, a))
            timeline.append(dict(n=n, speaker=it["spk"], emotion=it["emo"], text=it["text"],
                                 start=round(t, 2), end=round(t + len(a) / SR, 2)))
            t += len(a) / SR + gap
    total = max([t] + [s + 0.1 for s, _, _ in sfx_events]) + args.tail
    N = int(total * SR)
    voice = np.zeros(N, np.float32)
    for s, a in voice_parts:
        i = int(s * SR)
        voice[i:i + len(a)] += a[:N - i]
    mix = voice.copy()
    mask = (np.abs(voice) > 0.01).astype(np.float32)
    duck = 1.0 - args.duck * envelope(mask)
    if args.bgm:
        b = load_audio(args.bgm)
        if len(b) == 0:
            sys.exit("BGM படிக்க முடியல")
        b = np.tile(b, int(np.ceil(N / len(b))))[:N]
        f = int(1.5 * SR)
        b[:f] *= np.linspace(0, 1, f)
        b[-f:] *= np.linspace(1, 0, f)
        mix += b * args.bgm_gain * duck
    sfx = np.zeros(N, np.float32)
    for s, p, g in sfx_events:
        x = load_audio(p)
        i = int(s * SR)
        sfx[i:i + len(x)] += x[:N - i] * g
    mix += sfx
    peak = np.abs(mix).max()
    if peak > 0.97:                                    # clipping வராம
        mix *= 0.97 / peak
    out = args.out
    save_wav(out + ".wav", mix)
    sh(["ffmpeg", "-v", "error", "-y", "-i", out + ".wav", "-b:a", "192k", out + ".mp3"])
    json.dump(timeline, open(out + "_timeline.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def ts(x):
        h, r = divmod(x, 3600)
        m, s = divmod(r, 60)
        return f"{int(h):02}:{int(m):02}:{s:06.3f}".replace(".", ",")
    with open(out + ".srt", "w", encoding="utf-8") as f:
        for e in timeline:
            f.write(f"{e['n']}\n{ts(e['start'])} --> {ts(e['end'])}\n{e['speaker']}: {e['text']}\n\n")
    if args.video:
        vd = float(sh(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                       args.video]).stdout.decode().strip())
        print(f"வீடியோ {vd:.1f}s | ஆடியோ {total:.1f}s")
        sh(["ffmpeg", "-v", "error", "-y", "-i", args.video, "-i", out + ".wav", "-map", "0:v:0",
            "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-af", "apad", "-t",
            f"{max(vd, total):.2f}", out + ".mp4"])
    print(f"\n✅ முடிஞ்சது -> {out}.wav / .mp3 / .srt / _timeline.json" + (" / .mp4" if args.video else ""))
    print("பயன்படுத்தியது:", eng.used, "| நீளம்:", f"{total:.1f}s")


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
    m.set_defaults(fn=make)
    r = sp.add_parser("ref")
    r.add_argument("--video", required=True)
    r.add_argument("--start", type=float, required=True)
    r.add_argument("--end", type=float, required=True)
    r.add_argument("--out", required=True)
    r.set_defaults(fn=ref)
    a = ap.parse_args()
    a.fn(a)
