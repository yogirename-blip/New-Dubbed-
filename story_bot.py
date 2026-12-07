# -*- coding: utf-8 -*-
"""
story_bot.py - tamil_bot.py-க்குள்ள சேரும் "கதை குரல்" mode (story_voice.py-ஐ Telegram-ல் இருந்து இயக்கும்).

Telegram-ல்:
  /story                 -> கதை mode ON (30 நிமிடம் அசையாட்டி தானா OFF)
  (voice/audio/video அனுப்பி caption = பாத்திரப் பேர்)   -> அந்த பாத்திரத்தோட குரல் மாதிரி (5-10 வினாடி). உதா: caption  PAATI
  (audio அனுப்பி caption = bgm)                    -> பின்னணி இசை
  (audio அனுப்பி caption = sfx anklet)             -> sound effect (script-ல [SFX anklet 0 0.8])
  (video அனுப்பி caption = video)                  -> இந்த வீடியோவுக்கு குரல் சேர்த்து mp4 தரும்
  script: .txt file அனுப்பு  அல்லது  text-ஆ paste பண்ணு (பல message-ஆ இருக்கலாம்)
  /go                    -> உருவாக்கு (பேச்சு நடைக்கு தானா மாத்தும்).   /go raw -> வசனம் அப்படியே
  /refs                  -> சேமிச்ச குரல்கள் / bgm / sfx பட்டியல்
  /clear                 -> script + bgm + video அழி (குரல் மாதிரிகள் இருக்கும்)
  /story off             -> mode OFF (வீடியோ டப்பிங்குக்கு திரும்ப)
"""
import asyncio
import os
import re
import subprocess
import time

from telethon import events

import story_voice as sv

TTL = 30 * 60
STORY = {}          # uid -> dict(ts, pieces[], bgm, video)
_busy = {"on": False}


def _udir(base, uid):
    d = os.path.join(base, "story_refs", str(uid))
    os.makedirs(os.path.join(d, "sfx"), exist_ok=True)
    return d


def is_story(event):
    """tamil_bot-ன் மற்ற handlers இதை பார்த்து ஒதுங்கிக்கணும்."""
    st = STORY.get(event.sender_id)
    if not st:
        return False
    if time.time() - st["ts"] > TTL:
        STORY.pop(event.sender_id, None)
        return False
    return True


def _safe(name):
    return re.sub(r"[^\w\u0B80-\u0BFF-]", "", name.strip())[:20]


def _to_ref_wav(src, dst, seconds=10):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vn", "-t", str(seconds), "-ac", "1",
                    "-ar", str(sv.SR), "-af", "highpass=f=70,loudnorm=I=-20", dst], check=True,
                   capture_output=True)
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                 "csv=p=0", dst], capture_output=True).stdout.decode().strip() or 0)


def setup(client, BASE, ALLOWED, tamil_dub, busy=lambda: False):
    def allowed(e):
        return not ALLOWED or e.sender_id in ALLOWED

    @client.on(events.NewMessage(pattern=r"^/story"))
    async def cmd_story(event):
        if not allowed(event):
            return
        if "off" in (event.raw_text or "").lower():
            STORY.pop(event.sender_id, None)
            await event.reply("🎬 கதை mode OFF. இனி வீடியோ அனுப்பினா டப்பிங் நடக்கும்.")
            return
        STORY.setdefault(event.sender_id, dict(pieces=[], bgm=None, video=None))["ts"] = time.time()
        await event.reply(
            "📖 கதை குரல் mode ON\n\n"
            "1️⃣ ஒவ்வொரு பாத்திரத்துக்கும் குரல் மாதிரி (5-10 வினாடி voice/audio) அனுப்பி caption-ல் பாத்திரப் பேர் எழுதுங்க (உதா: PAATI, MEENA). "
            "இல்லன்னா பொது குரல் வரும்.\n"
            "2️⃣ Script அனுப்புங்க (.txt file அல்லது paste):\n"
            "PAATI: நடுராத்திரி ஆச்சு...\nMEENA (scared): பாட்டி, பயமா இருக்கு\n"
            "[PAUSE 0.5]  [SFX anklet 0 0.8]\n"
            "3️⃣ /go அனுப்புங்க.\n\n"
            "விருப்பம்: BGM → audio + caption bgm | SFX → audio + caption sfx anklet | வீடியோ → video + caption video\n"
            "/refs  /clear  /story off")

    @client.on(events.NewMessage(pattern=r"^/refs"))
    async def cmd_refs(event):
        if not allowed(event) or not is_story(event):
            return
        d = _udir(BASE, event.sender_id)
        voices = sorted(os.path.splitext(f)[0] for f in os.listdir(d) if f.endswith(".wav"))
        sfx = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(d, "sfx")))
        st = STORY[event.sender_id]
        await event.reply("🎙️ குரல்கள்: " + (", ".join(voices) or "இல்ல") + "\n🔊 SFX: " + (", ".join(sfx) or "இல்ல") +
                          "\n🎵 BGM: " + ("உண்டு" if st.get("bgm") and os.path.exists(st["bgm"]) else "இல்ல") +
                          "\n🎞️ வீடியோ: " + ("உண்டு" if st.get("video") and os.path.exists(st["video"]) else "இல்ல") +
                          f"\n📝 script: {sum(len(p) for p in st['pieces'])} எழுத்துகள்")

    @client.on(events.NewMessage(pattern=r"^/clear"))
    async def cmd_clear(event):
        if not allowed(event) or not is_story(event):
            return
        st = STORY[event.sender_id]
        st.update(pieces=[], bgm=None, video=None, ts=time.time())
        await event.reply("🧹 script / bgm / வீடியோ அழிச்சாச்சு (குரல் மாதிரிகள் அப்படியே இருக்கு).")

    def _story_msg(e):
        if e.sender_id is None or not is_story(e):
            return False
        t = (e.raw_text or "").strip()
        return not t.startswith("/")

    @client.on(events.NewMessage(func=_story_msg))
    async def on_story_msg(event):
        if not allowed(event):
            return
        uid = event.sender_id
        st = STORY[uid]
        st["ts"] = time.time()
        d = _udir(BASE, uid)
        txt = (event.raw_text or "").strip()
        fname = (getattr(event.file, "name", None) or "").lower() if event.file else ""

        # ---- script file ----
        if event.file and fname.endswith((".txt", ".md")):
            p = os.path.join(d, "_in.txt")
            await event.download_media(file=p)
            st["pieces"] = [open(p, encoding="utf-8-sig", errors="ignore").read()]
            await event.reply(f"📝 Script வாங்கியாச்சு ({len(st['pieces'][0])} எழுத்து). /go அனுப்புங்க.")
            return
        # ---- script text ----
        if not event.file:
            first = not st["pieces"]
            st["pieces"].append(txt + "\n")
            if first:
                await event.reply("📝 Script வாங்கிக்கிட்டேன். இன்னும் இருந்தா தொடர்ந்து அனுப்புங்க; முடிஞ்சா /go.")
            return
        # ---- media (voice / audio / video) with caption ----
        cap = txt
        is_vid = bool(event.video or (event.document and (event.document.mime_type or "").startswith("video/")))
        low = cap.lower()
        try:
            if is_vid and low == "video":
                p = os.path.join(d, "story_video.mp4")
                await event.download_media(file=p)
                st["video"] = p
                await event.reply("🎞️ வீடியோ சேமிச்சாச்சு. /go-ல் இதுக்கு குரல் சேர்ப்பேன்.")
                return
            if low == "bgm":
                raw = os.path.join(d, "_bgm_raw")
                await event.download_media(file=raw)
                dst = os.path.join(d, "bgm.wav")
                await asyncio.to_thread(subprocess.run, ["ffmpeg", "-v", "error", "-y", "-i", raw, "-vn", "-ac", "1",
                                                         "-ar", str(sv.SR), dst], check=True, capture_output=True)
                st["bgm"] = dst
                await event.reply("🎵 BGM சேமிச்சாச்சு.")
                return
            m = re.match(r"^sfx\s+(\S+)$", low)
            if m:
                name = _safe(m.group(1))
                raw = os.path.join(d, "_sfx_raw")
                await event.download_media(file=raw)
                dst = os.path.join(d, "sfx", name + ".wav")
                await asyncio.to_thread(subprocess.run, ["ffmpeg", "-v", "error", "-y", "-i", raw, "-vn", "-ac", "1",
                                                         "-ar", str(sv.SR), dst], check=True, capture_output=True)
                await event.reply(f"🔊 SFX '{name}' சேமிச்சாச்சு. Script-ல்  [SFX {name} 0 0.8]")
                return
            name = sv.norm_name(_safe(cap)) if cap else ""
            if not name:
                await event.reply("⚠️ Caption-ல் பாத்திரப் பேர் எழுதுங்க (PAATI / MEENA), அல்லது bgm / sfx பேர் / video.")
                return
            raw = os.path.join(d, "_ref_raw")
            await event.download_media(file=raw)
            dur = await asyncio.to_thread(_to_ref_wav, raw, os.path.join(d, name + ".wav"))
            warn = "\n⚠️ 3 வினாடிக்கு குறைவு - 5-10 வினாடி நல்லது." if dur < 3 else ""
            await event.reply(f"🎙️ {name} குரல் சேமிச்சாச்சு ({dur:.1f}s). அந்தப் பாத்திரம் பேசும்போது இந்தக் குரல் வரும்.{warn}")
        except Exception as e:  # noqa
            await event.reply(f"❌ File எடுக்க முடியல: {str(e)[:150]}")

    @client.on(events.NewMessage(pattern=r"^/go"))
    async def cmd_go(event):
        if not allowed(event):
            return
        if not is_story(event):
            await event.reply("முதல்ல /story அனுப்புங்க.")
            return
        uid = event.sender_id
        st = STORY[uid]
        st["ts"] = time.time()
        if not "".join(st["pieces"]).strip():
            await event.reply("Script எதுவும் வரல. .txt அனுப்புங்க அல்லது paste பண்ணுங்க.")
            return
        if _busy["on"] or busy():
            await event.reply("⏳ இன்னொரு வேலை ஓடுது. முடிஞ்சதும் /go மறுபடி அனுப்புங்க.")
            return
        _busy["on"] = True
        natural = "raw" not in (event.raw_text or "").lower()
        d = _udir(BASE, uid)
        out_dir = os.path.join(BASE, f"story_{uid}_{int(time.time())}")
        os.makedirs(out_dir, exist_ok=True)
        script = os.path.join(out_dir, "story.txt")
        with open(script, "w", encoding="utf-8") as f:
            f.write("".join(st["pieces"]))
        msg = await event.reply("🎙️ தொடங்குறேன்...")
        loop = asyncio.get_running_loop()
        last = {"t": 0, "m": ""}

        def progress(pct, m):
            now = time.time()
            if m == last["m"] or now - last["t"] < 3:
                return
            last.update(t=now, m=m)
            asyncio.run_coroutine_threadsafe(msg.edit(f"{m}\n{int(pct)}%"), loop)

        def work():
            chars, _ = sv.parse_script(script, d)
            model = None
            if any(c.get("ref") for c in chars.values()):
                try:
                    model = tamil_dub.omni_load()
                except Exception as e:  # noqa
                    print("OmniVoice load fail:", e)
            bgm = st.get("bgm") if st.get("bgm") and os.path.exists(st["bgm"]) else None
            vid = st.get("video") if st.get("video") and os.path.exists(st["video"]) else None
            llm = (lambda p: tamil_dub.gen(p, what="story").text) if natural else None
            return sv.run(script, os.path.join(out_dir, "story_out"), bgm=bgm, sfx_dir=os.path.join(d, "sfx"),
                          video=vid, natural=natural, llm=llm, refs_dir=d, omni_model=model, progress=progress)

        try:
            res = await asyncio.to_thread(work)
            used = ", ".join(f"{k}: {v}" for k, v in res["used"].items())
            note = ""
            if res.get("omni_err"):
                note = f"\n⚠️ OmniVoice வேலை செய்யல ({res['omni_err'][:80]}) -> பொது குரல்"
            elif "OmniVoice" not in res["used"]:
                note = "\n💡 குரல் மாதிரி கொடுத்தா (voice + caption PAATI) அந்தக் குரலிலேயே பேசும்."
            await msg.edit(f"✅ முடிஞ்சது: {res['lines']} வரிகள், {res['seconds']}s\nengine → {used}{note}")
            files = [res["mp4"]] if res.get("mp4") else [res["mp3"]]
            files += [res["srt"]]
            if res.get("script_used"):
                files.append(res["script_used"])
            await client.send_file(event.chat_id, files, reply_to=event.id,
                                   caption="🎧 கதை குரல் தயார்! (script_used = பேச்சு நடைக்கு மாத்தின வசனம்)")
        except Exception as e:  # noqa
            import traceback
            traceback.print_exc()
            await msg.edit(f"❌ பிழை: {str(e)[:300]}")
        finally:
            _busy["on"] = False
