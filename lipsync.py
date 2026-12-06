#!/usr/bin/env python3
"""
OPTIONAL lip-sync (Wav2Lip) - oru KURUKKIYA video thundukku mattum (close-up pechu scene).
Main dubbing pipeline-a ithu paadhikkaadhu; thaniyaa ooduradhu. Face theriyaadha frame irundhaa Wav2Lip fail aagum,
adhanaala face-um pesara kural-um irukkura time range mattum kudunga. Fail aanaa asal video appadiyae irukkum.

Use (Kaggle notebook, internet ON, GPU ON):
  !python lipsync.py --setup                                   # mudhal thadavai mattum (~5-10 min)
  !python lipsync.py --video "/path/original.mkv" --audio "/path/jobs/xxx/work/mix_ta.mka" \
        --start 00:03:10 --end 00:03:50 --out /kaggle/working/lipsync_clip.mp4

Kurippu: Wav2Lip face-a 96x96-la kanakkida-vaikkum -> chinna blur varum. Muzhu episode-ku (30-60 min) pothaadhu/vendaam.
"""
import argparse, os, subprocess, sys

ENV = "/kaggle/working/w2l_env"
REPO = "/kaggle/working/Wav2Lip"
CKPT = os.path.join(REPO, "checkpoints", "wav2lip_gan.pth")
S3FD = os.path.join(REPO, "face_detection", "detection", "sfd", "s3fd.pth")
CKPT_URL = "https://huggingface.co/spaces/fffiloni/wav2lip/resolve/main/wav2lip_gan.pth"
S3FD_URL = "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth"


def run(cmd, check=True):
    print("$", cmd)
    r = subprocess.run(cmd, shell=True)
    if check and r.returncode != 0:
        raise SystemExit(f"fail: {cmd}")
    return r.returncode


def setup():
    run(f"{sys.executable} -m pip install -q uv")
    if not os.path.exists(f"{ENV}/bin/python"):
        run(f"uv venv --python 3.10 {ENV}")          # Wav2Lip pazhaya libs-ku Python 3.10 vendum (Kaggle 3.13 vendaam)
    if not os.path.isdir(REPO):
        run(f"git clone -q https://github.com/Rudrabha/Wav2Lip {REPO}")
    run(f"uv pip install -q --python {ENV}/bin/python torch==2.1.2 torchvision==0.16.2 numpy==1.23.5 "
        f"librosa==0.9.2 numba==0.56.4 llvmlite==0.39.1 scipy==1.10.1 opencv-python-headless==4.8.1.78 tqdm soundfile")
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    os.makedirs(os.path.dirname(S3FD), exist_ok=True)
    if not os.path.exists(CKPT):
        run(f'wget -q "{CKPT_URL}" -O "{CKPT}"')
    if not os.path.exists(S3FD):
        run(f'wget -q "{S3FD_URL}" -O "{S3FD}"')
    print("setup mudinjadhu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--audio", help="dub audio (work/mix_ta.mka alladhu eppadi-patta audio-um)")
    ap.add_argument("--start", default="0")
    ap.add_argument("--end", required=False)
    ap.add_argument("--out", default="/kaggle/working/lipsync_clip.mp4")
    ap.add_argument("--resize", type=int, default=1, help="Wav2Lip --resize_factor (1 = asal size)")
    a = ap.parse_args()
    if a.setup:
        return setup()
    if not (a.video and a.audio and a.end):
        raise SystemExit("--video --audio --start --end vendum (alladhu --setup)")
    if not os.path.exists(CKPT):
        raise SystemExit("mudhal `python lipsync.py --setup` odunga")
    tmp = "/kaggle/working/_w2l"
    os.makedirs(tmp, exist_ok=True)
    seg_v, seg_a, seg_a_copy, res = (f"{tmp}/v.mp4", f"{tmp}/a.wav", f"{tmp}/a_dub.mka", f"{tmp}/res.mp4")
    run(f'ffmpeg -y -v error -ss {a.start} -to {a.end} -i "{a.video}" -an -c:v libx264 -crf 12 -preset fast "{seg_v}"')
    run(f'ffmpeg -y -v error -ss {a.start} -to {a.end} -i "{a.audio}" -ac 1 -ar 16000 "{seg_a}"')
    run(f'ffmpeg -y -v error -ss {a.start} -to {a.end} -i "{a.audio}" -c copy "{seg_a_copy}"')
    rc = run(f'cd {REPO} && {ENV}/bin/python inference.py --checkpoint_path "{CKPT}" --face "{seg_v}" '
             f'--audio "{seg_a}" --outfile "{res}" --resize_factor {a.resize}', check=False)
    if rc != 0 or not os.path.exists(res):
        raise SystemExit("Wav2Lip fail (face theriyaadha frame irukkalaam). Asal video-ku onnum aagala.")
    # lip-synced video + dub audio-vin asal tharam (Wav2Lip-in 16k mono audio alla)
    run(f'ffmpeg -y -v error -i "{res}" -i "{seg_a_copy}" -map 0:v:0 -map 1:a:0 -c:v copy -c:a copy -shortest "{a.out}"')
    print("mudinjadhu ->", a.out)


if __name__ == "__main__":
    main()
