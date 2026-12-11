"""IndicF5 (AI4Bharat) worker - தனி venv-ல ஓடும் (bot-ஓட torch/transformers-ஐ கெடுக்காம). stdin JSON -> wav.
Reference audio + அதன் text கொடுத்தா அந்த குரல்லயே தமிழ் பேசும். HF_TOKEN env வேணும் (model gated)."""
import json, os, sys


def say(d):
    print("@@" + json.dumps(d), flush=True)


try:
    import numpy as np
    import soundfile as sf
    from transformers import AutoModel
    tok = os.environ.get("HF_TOKEN") or None
    try:
        model = AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True, token=tok)
    except TypeError:                                   # பழைய transformers
        model = AutoModel.from_pretrained("ai4bharat/IndicF5", trust_remote_code=True, use_auth_token=tok)
    try:
        import torch
        if torch.cuda.is_available():
            model = model.to("cuda")
    except Exception:  # noqa
        pass
    say({"ok": True})
except Exception as e:  # noqa
    say({"ok": False, "err": str(e)[:300]})
    sys.exit(1)

for line in sys.stdin:
    try:
        r = json.loads(line)
        try:
            import torch
            torch.manual_seed(int(r.get("seed", 7)))
        except Exception:  # noqa
            pass
        audio = model(r["text"], ref_audio_path=r["ref"], ref_text=r["ref_text"])
        audio = np.asarray(audio)
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        sf.write(r["out"], np.asarray(audio, dtype=np.float32), 24000)
        say({"ok": True})
    except Exception as e:  # noqa
        say({"ok": False, "err": str(e)[:300]})
