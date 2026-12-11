#!/bin/bash
# Kaggle-ல ஒரு தடவை: !bash setup_indic.sh   (Internet ON; Secrets-ல HF_TOKEN இருக்கணும்)
set -e
ENV=${INDIC_ENV:-/kaggle/working/indic_env}
pip install -q virtualenv
python -m virtualenv "$ENV"
"$ENV/bin/pip" install -q "git+https://github.com/ai4bharat/IndicF5.git" "transformers==4.49.0" "accelerate==0.33.0" \
  "numpy>=2.0,<2.1" soundfile --extra-index-url https://download.pytorch.org/whl/cu128
"$ENV/bin/python" -c "from transformers import AutoModel; print('IndicF5 env OK')"
echo "அடுத்து: huggingface.co/ai4bharat/IndicF5 பக்கத்துல 'Agree and access repository' அழுத்தியிருக்கணும்"
