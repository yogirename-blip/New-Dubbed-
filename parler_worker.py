"""Indic Parler-TTS (AI4Bharat) worker - தனி venv-ல ஓடும் (bot-ஓட torch/transformers-ஐ கெடுக்காம). stdin JSON -> wav.
Gemini-க்கு பதிலா: இலவசம், API key வேண்டாம், தமிழ் natively (Jaya / Jagadish குரல், உணர்ச்சி description-ல)."""
import json, sys


def say(d):
    print("@@" + json.dumps(d), flush=True)


try:
    import numpy as np
    import soundfile as sf
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    NAME = "ai4bharat/indic-parler-tts"
    model = ParlerTTSForConditionalGeneration.from_pretrained(NAME).to(dev)
    tok = AutoTokenizer.from_pretrained(NAME)
    dtok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
    say({"ok": True})
except Exception as e:  # noqa
    say({"ok": False, "err": str(e)[:300]})
    sys.exit(1)

for line in sys.stdin:
    try:
        r = json.loads(line)
        try:
            torch.manual_seed(int(r.get("seed", 7)))
        except Exception:  # noqa
            pass
        d = dtok(r["desc"], return_tensors="pt").to(dev)
        p = tok(r["text"], return_tensors="pt").to(dev)
        with torch.no_grad():
            g = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                               prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
        audio = g.cpu().numpy().squeeze().astype(np.float32)
        sf.write(r["out"], audio, model.config.sampling_rate)
        say({"ok": True, "sr": int(model.config.sampling_rate)})
    except Exception as e:  # noqa
        say({"ok": False, "err": str(e)[:300]})
