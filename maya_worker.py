"""Maya 2 Native worker - தனி venv-ல ஓடும் (bot-ஓட torch/transformers-ஐ கெடுக்காம). stdin JSON -> wav."""
import json, sys


def say(d):
    print("@@" + json.dumps(d), flush=True)


try:
    import soundfile as sf
    from maya3 import Maya3TTS
    tts = Maya3TTS.from_pretrained("maya-research/maya2-native", max_seats=1)
    say({"ok": True})
except Exception as e:  # noqa
    say({"ok": False, "err": str(e)[:300]})
    sys.exit(1)

voices = {}
for line in sys.stdin:
    try:
        r = json.loads(line)
        if r["ref"] not in voices:
            name = f"v{len(voices)}"
            tts.register_voice(name, ref_audio=r["ref"], ref_text=r["ref_text"], lang=r["ref_lang"])
            voices[r["ref"]] = name
        audio = tts.generate(r["text"], lang=r["lang"], voice=voices[r["ref"]], normalize=True, seed=r["seed"])
        sf.write(r["out"], audio, 24000)
        say({"ok": True})
    except Exception as e:  # noqa
        say({"ok": False, "err": str(e)[:300]})
