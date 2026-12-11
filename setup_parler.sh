#!/bin/bash
# Kaggle-ல ஒரு தடவை: !bash setup_parler.sh   (Internet ON)
# Gemini TTS-க்கு பதிலா Indic Parler-TTS (AI4Bharat) - தனி venv, API key வேண்டாம்.
set -e
ENV=${PARLER_ENV:-/kaggle/working/parler_env}
pip install -q virtualenv
python -m virtualenv "$ENV"
"$ENV/bin/pip" install -q "git+https://github.com/huggingface/parler-tts.git" soundfile numpy \
  --extra-index-url https://download.pytorch.org/whl/cu128
"$ENV/bin/python" -c "from parler_tts import ParlerTTSForConditionalGeneration; print('Parler OK')"
