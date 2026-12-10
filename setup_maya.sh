#!/bin/bash
# Kaggle-ல ஒரு தடவை: !bash setup_maya.sh
set -e
ENV=${MAYA_ENV:-/kaggle/working/maya_env}
pip install -q virtualenv
python -m virtualenv "$ENV"
"$ENV/bin/pip" install -q "maya3[server] @ git+https://github.com/MayaResearch/maya2-native" soundfile \
  --extra-index-url https://download.pytorch.org/whl/cu128
"$ENV/bin/python" -c "from maya3 import Maya3TTS; print('Maya OK')"
