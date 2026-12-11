"""
Multi-language Auto-Dubbing Pipeline (Tamil / Telugu / Malayalam / Kannada / Hindi)
(Kaggle notebook-ku)
================================================
Video -> BGM pirippu (demucs) -> Gemini: yaar enna pesuranga + pechu Tamil
-> Gemini TTS (character-ku oru nilaiyana kural) -> BGM + Tamil kural + video

SETUP (Kaggle):
 1. Notebook Settings -> Internet = ON  (phone verify pannanum)
 2. Add-ons -> Secrets -> Label: GEMINI_API_KEY, Value: unga key
 3. Video-va Kaggle Dataset-aa add pannunga (or /kaggle/working-la upload)
 4. Idha oru cell-la paste panni run pannunga.

Intermediate files /kaggle/working/work-la save aagum. Mid-la nindrutha
marubadiyum run pannunga - mudincha steps skip aagum.
Tamil text-la tappu irundha work/script.json-la edit pannitu marubadi run
pannunga (dubbed TTS cache-a work/tts folder-a delete pannunga).
"""

import os, sys, re, json, time, glob, shutil, subprocess, wave, uuid, threading
from concurrent.futures import ThreadPoolExecutor

# ----------------------------- CONFIG ---------------------------------------
VIDEO_PATH   = ""        # kaali na /kaggle/input-la irukkura mudhal video edukkum
OUT_DIR      = "/kaggle/working" if os.path.exists("/kaggle/working") else "."
WORK         = os.path.join(OUT_DIR, "work")
OUTPUT_VIDEO = os.path.join(OUT_DIR, "dubbed_tamil.mp4")

TEXT_MODEL   = "gemini-3.8-flash"            # video puriyum + Tamil mozhipeyarpu
TTS_MODEL    = "gemini-3.8-flash-tts"        # nalla quality; fail na lite-ku maarum
TTS_FALLBACK = "gemini-3.8-flash-lite-tts"

CHUNK_MIN    = 3         # video-va ivlo nimisham thundaa pirichu anuppum
PROXY_HEIGHT = 480       # Gemini-ku anuppa chinna video (upload vegam)
MAX_SPEEDUP  = 1.3       # Tamil vari neelamaa irundha max vegappaduthal
TTS_WORKERS  = 3         # ore neraththil TTS call (429 vandha 1-aa kuraikkavum)
BGM_VOLUME   = 0.9
VOICE_VOLUME = 1.0
# ---- Pazhaya (asal) kural-a muzhusaa edukka: pudhu settings ----
KEEP_ORIGINAL = os.environ.get("KEEP_ORIGINAL", "0") == "1"   # 1 -> dub illaadha idathula asal kural serkkum (default 0 = asal kural VARAADHU)
KEEP_SONGS    = os.environ.get("KEEP_SONGS", "1") != "0"      # 1 -> paattu idangalil asal paadal kural irukkum; 0 -> paattum dub
ORIG_TRACK    = os.environ.get("ORIG_TRACK", "0") == "1"      # 1 -> MKV-la 'Original' audio track-um serkkum (default 0)
BGM_MODEL     = os.environ.get("BGM_MODEL", "htdemucs")       # htdemucs_ft = innum suththam, aana ~4x neram
BGM_PASSES    = max(1, int(os.environ.get("BGM_PASSES", "2")))  # 2 -> BGM-ai marubadi demucs-la odi meedhi kural kasivai neekkum
BGM_DUCK_DB   = float(os.environ.get("BGM_DUCK_DB", "3"))     # pesura idathula BGM-a ivlo dB kuraikkum (0 = off)
BGM_CHUNK_MIN = float(os.environ.get("BGM_CHUNK_MIN", "10"))  # neelamaana video-va ivlo nimisha thundaa pirichu demucs (RAM migum)
ALLOW_BGM_FALLBACK = os.environ.get("ALLOW_BGM_FALLBACK", "0") == "1"  # 0 -> demucs fail na asal audio-va BGM-aa use pannaadhu, error kaattum
SR           = 24000     # Gemini TTS output sample rate
# ---- VOICE MODE: clone = asal nadigar kural clone (OmniVoice, GPU vendum) | fixed = clone illa; ovvoru character-kum ORE nilaiyaana kural (edge-tts, GPU thevai illa) ----
VOICE_MODE   = os.environ.get("VOICE_MODE", "clone").strip().lower()
VOICE_MODE   = "fixed" if VOICE_MODE in ("fixed", "edge", "random", "noclone") else "clone"
VOICE_SEED   = int(os.environ.get("VOICE_SEED", "7"))              # fixed mode: kural thervu 'random' aana ORE seed-na ORE kural (marubadi ottinaalum maaraadhu). Vera kural vendaa seed maathunga
VOICE_MAP    = os.environ.get("VOICE_MAP", "")                    # fixed mode: kai-yaala kural: "C1=ta-IN-ValluvarNeural,C2=ta-IN-PallaviNeural,C3=ta-LK-KumarNeural"
_OMNI_ENSURED = VOICE_MODE == "clone"                              # fixed mode-la start-la OmniVoice install pannaadhu (laptop-la vegam)
# ---- SUBTITLE MODE: off | soft (on/off panna mudiyum track) | burn (video-la ottiya Tamil subtitle) | both ----
SUB_MODE     = os.environ.get("SUB_MODE", "").strip().lower()      # kaali = SUBTITLES=1 irundhaa soft, illaina off
SUB_FONT     = os.environ.get("SUB_FONT", "Nirmala UI" if os.name == "nt" else "Noto Sans Tamil")
SUB_SIZE     = int(os.environ.get("SUB_SIZE", "12"))                # burn subtitle size (libass 288-line alavu: 12 = ~4% uyaram, periya venumna 14-16)
SUB_FONTS_DIR = os.environ.get("SUB_FONTS_DIR", "")                # font folder (venumna): Linux-la Noto Sans Tamil .ttf irukkura idam
# ----------------------------------------------------------------------------


# ----------------------------- LANGUAGES ------------------------------------
# code: name, native name, ISO-639-2 tag (video track language), Unicode range of its script,
#       edge-tts voices, reference sentence (OmniVoice), spoken-style note for the translator
TA_SLANG = os.environ.get("TA_SLANG", "mix").strip().lower()      # mix = Chennai + Coimbatore | chennai | coimbatore | off
_SLANG_COMMON = (
    "Keep spellings simple so a TTS reads them right; at most ONE regional word per line and many lines need none; never heavy dialect that "
    "hurts understanding; keep the meaning, emotion and length of the original. Do not give every woman or every elder the same sweet tone.")
_SLANG_TXT = {
    "mix": ("REGIONAL FLAVOUR (VERY IMPORTANT): speak like a real Tamil friend from Tamil Nadu who mixes Chennai street talk with a light "
            "Coimbatore (Kongu) touch, exactly like casual voice messages. "
            "Chennai touch (friends, fights, shouts, jokes): மச்சி, மச்சான், டேய், செம, வேற லெவல், கலக்கல், பங்காளி, ஒண்ணும் இல்ல டா, சொல்லு டா, விடு மச்சி. "
            "Coimbatore/Kongu touch (polite, friendly, family, elders, light moments): ஏனுங்க, என்னுங்க, சொல்லுங்க, ஆமாங்க, இல்லீங்க, "
            "நல்லாருக்குங்க, பாத்துக்கலாம், என்னப்பா, ஏண்டா, அப்பிடியா, தெரியுங்க, வந்துட்டு, கொஞ்சம் பொறுங்க, சரிங்க. "
            + _SLANG_COMMON),
    "coimbatore": ("REGIONAL FLAVOUR (VERY IMPORTANT): speak casual Coimbatore (Kongu) Tamil: ஏனுங்க, என்னுங்க, சொல்லுங்க, ஆமாங்க, இல்லீங்க, "
                   "நல்லாருக்குங்க, பாத்துக்கலாம், என்னப்பா, ஏண்டா, அப்பிடியா, தெரியுங்க, வந்துட்டு, சரிங்க. " + _SLANG_COMMON),
    "chennai": "",
    "off": "",
}
SLANG_BLOCK = _SLANG_TXT.get(TA_SLANG, _SLANG_TXT["mix"])
TA_STYLE = ("Casual spoken Tamil (இல்ல, வரேன், பண்றேன், நீங்க, அவங்க), never literary Tamil. "
            + (SLANG_BLOCK if SLANG_BLOCK else "Chennai street-casual flavour."))

LANGS = {
    "ta": dict(name="Tamil", native="தமிழ்", tag="tam", code="ta", rng=(0x0B80, 0x0BFF), script="Tamil",
               edge={"male": ["ta-IN-ValluvarNeural", "ta-LK-KumarNeural", "ta-MY-SuryaNeural", "ta-SG-AnbuNeural"],
                     "female": ["ta-IN-PallaviNeural", "ta-LK-SaranyaNeural", "ta-MY-KaniNeural", "ta-SG-VenbaNeural"]},
               ref="வணக்கம், நான் உங்க கூட கொஞ்சம் பேசணும். இன்னைக்கு என்ன நடந்துச்சுன்னு சொல்லுங்க, நான் கேக்குறேன்.",
               style=TA_STYLE),
    "te": dict(name="Telugu", native="తెలుగు", tag="tel", code="te", rng=(0x0C00, 0x0C7F), script="Telugu",
               edge={"male": ["te-IN-MohanNeural"], "female": ["te-IN-ShrutiNeural"]},
               ref="నమస్కారం, నేను మీతో కొంచెం మాట్లాడాలి. ఈ రోజు ఏం జరిగిందో చెప్పండి, నేను వింటున్నాను.",
               style="Everyday spoken Telugu (వ్యవహారిక భాష) as in Telugu-dubbed movies, never bookish/grandhika Telugu."),
    "ml": dict(name="Malayalam", native="മലയാളം", tag="mal", code="ml", rng=(0x0D00, 0x0D7F), script="Malayalam",
               edge={"male": ["ml-IN-MidhunNeural"], "female": ["ml-IN-SobhanaNeural"]},
               ref="നമസ്കാരം, എനിക്ക് നിങ്ങളോട് കുറച്ച് സംസാരിക്കണം. ഇന്ന് എന്താണ് സംഭവിച്ചതെന്ന് പറയൂ, ഞാൻ കേൾക്കുന്നുണ്ട്.",
               style="Everyday spoken Malayalam (സംസാരഭാഷ) as in Malayalam-dubbed movies, never bookish Malayalam."),
    "kn": dict(name="Kannada", native="ಕನ್ನಡ", tag="kan", code="kn", rng=(0x0C80, 0x0CFF), script="Kannada",
               edge={"male": ["kn-IN-GaganNeural"], "female": ["kn-IN-SapnaNeural"]},
               ref="ನಮಸ್ಕಾರ, ನಾನು ನಿಮ್ಮ ಜೊತೆ ಸ್ವಲ್ಪ ಮಾತನಾಡಬೇಕು. ಇವತ್ತು ಏನಾಯಿತು ಹೇಳಿ, ನಾನು ಕೇಳುತ್ತಿದ್ದೇನೆ.",
               style="Everyday spoken Kannada (ಆಡುಮಾತು) as in Kannada-dubbed movies, never bookish Kannada."),
    "hi": dict(name="Hindi", native="हिन्दी", tag="hin", code="hi", rng=(0x0900, 0x097F), script="Devanagari (Hindi)",
               edge={"male": ["hi-IN-MadhurNeural"], "female": ["hi-IN-SwaraNeural"]},
               ref="नमस्ते, मुझे आपसे थोड़ी बात करनी है। आज क्या हुआ, बताइए, मैं सुन रहा हूँ।",
               style="Natural everyday spoken Hindi (बोलचाल की हिंदी) as in Hindi-dubbed movies and OTT series; simple words, not shuddh/Sanskritised Hindi."),
}
LANG_ORDER = ["ta", "te", "ml", "kn", "hi"]


class Cancelled(Exception):
    """User Cancel button-a azhuthinaa idhu varum."""


CANCEL = threading.Event()
_P = lambda msg=None, pct=None: None      # dub() ithai set pannum (progress callback)


def check_cancel():
    if CANCEL.is_set():
        raise Cancelled("cancelled")


def run_cancellable(cmd, on_pct=None):
    """shell command-a odum pothu Cancel check pannum. demucs '%' progress-um padikkum."""
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         start_new_session=True)
    err = bytearray()

    def reader():
        buf = b""
        while True:
            ch = p.stderr.read(1)
            if not ch:
                break
            err.extend(ch)
            if ch in (b"\r", b"\n"):
                m = re.findall(rb"(\d+)%", buf)
                if m and on_pct:
                    try:
                        on_pct(min(100, int(m[-1])))
                    except Exception:  # noqa
                        pass
                buf = b""
            else:
                buf += ch

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    while p.poll() is None:
        if CANCEL.is_set():
            try:
                os.killpg(os.getpgid(p.pid), 9)
            except Exception:  # noqa
                p.kill()
            t.join(2)
            raise Cancelled("cancelled")
        time.sleep(0.5)
    t.join(5)
    return subprocess.CompletedProcess(cmd, p.returncode, "", bytes(err).decode("utf-8", "ignore"))


def sh(cmd, check=True):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"CMD FAILED: {cmd}\n{r.stderr[-1500:]}")
    return r


def ensure_deps():
    try:
        import google.genai  # noqa
    except ImportError:
        sh(f"{sys.executable} -m pip install -q google-genai")
    try:
        import demucs  # noqa
    except ImportError:
        sh(f"{sys.executable} -m pip install -q demucs", check=False)
    try:
        import edge_tts  # noqa
    except ImportError:
        sh(f"{sys.executable} -m pip install -q edge-tts", check=False)
    import numpy  # noqa


def _ver_tuple(v):
    out = []
    for part in str(v).split("."):
        m = re.match(r"\d+", part)
        if not m:
            break
        out.append(int(m.group()))
    return tuple(out)


_OMNI_TEST = r"""
import sys, traceback
try:
    import torch, soxr
    from transformers import HiggsAudioV2TokenizerModel
    from omnivoice import OmniVoice
except BaseException as e:
    r = e
    seen = 0
    while (r.__cause__ or r.__context__) is not None and seen < 10:
        r = r.__cause__ or r.__context__
        seen += 1
    try:
        import torch as _t0
        print("VERS: torch", _t0.__version__)
    except BaseException as e0:
        print("VERS: torch import fail:", type(e0).__name__, str(e0)[:200])
    try:
        import torchaudio as _a
        print("VERS: torchaudio", _a.__version__)
    except BaseException as e2:
        print("VERS: torchaudio import fail:", type(e2).__name__, str(e2)[:150])
    try:
        import torchvision as _v
        print("VERS: torchvision", _v.__version__)
    except BaseException as e3:
        print("VERS: torchvision import fail:", type(e3).__name__, str(e3)[:150])
    try:
        import transformers as _tf
        print("VERS: transformers", _tf.__version__)
    except BaseException:
        pass
    print("ROOT:", type(r).__name__ + ":", str(r).replace(chr(10), " ")[:500])
    traceback.print_exc()
    sys.exit(1)
"""
OMNI_BOOT = {"ok": None, "err": ""}
_PIPMAP = {"sklearn": "scikit-learn", "cv2": "opencv-python-headless", "PIL": "pillow", "yaml": "pyyaml"}


def _pip(args, timeout=1500):
    cmd = [sys.executable, "-m", "pip", "install", "--no-input", "--disable-pip-version-check", "-q"] + list(args)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            print("  pip fail:", " ".join(args), "->", (r.stderr or r.stdout)[-400:].replace("\n", " "))
        return r.returncode == 0
    except Exception as e:  # noqa
        print("  pip error:", str(e)[:150])
        return False


def _omni_import_test():
    """Puthu python process-la OmniVoice import aagudhaanu paarkkum. Transformers 'Could not import module' nu mooditta
    ORIGINAL error-a (ROOT) edukkum."""
    env = dict(os.environ, TRANSFORMERS_VERBOSITY="debug")
    try:
        r = subprocess.run([sys.executable, "-c", _OMNI_TEST], capture_output=True, text=True, timeout=900, env=env)
    except Exception as e:  # noqa
        return False, f"ROOT: import test error: {e}"
    if r.returncode == 0:
        return True, ""
    head = [l for l in (r.stdout or "").splitlines() if l.startswith(("ROOT:", "VERS:"))]
    return False, "\n".join(head) + "\n" + ((r.stderr or "")).strip()[-2500:]


def _root_of(err):
    m = re.findall(r"^ROOT: (.*)$", err, flags=re.M)
    return (m[-1] if m else (err.strip().splitlines() or ["?"])[-1])[:400]


_TC_TEST = r"""
import os, sys, tempfile
import numpy as np, soundfile as sf
p = os.path.join(tempfile.mkdtemp(), "t.wav"); sf.write(p, np.zeros(2400, dtype="float32"), 24000)
try:
    import torchcodec
except BaseException:
    print("TC:absent"); sys.exit(0)
try:
    from torchcodec.decoders import AudioDecoder
    AudioDecoder(p).get_all_samples()
    print("TC:ok")
except BaseException as e:
    print("TC:broken", str(e)[:200].replace(chr(10), " "))
"""


def _tc_state():
    try:
        r = subprocess.run([sys.executable, "-c", _TC_TEST], capture_output=True, text=True, timeout=300)
        m = re.findall(r"^TC:(\w+)", r.stdout or "", flags=re.M)
        return m[-1] if m else "absent"
    except Exception:  # noqa
        return "absent"


def ensure_torchcodec():
    """'Could not load libtorchcodec' (FFmpeg illa) -> OmniVoice ellaa variyum fail aagi Gemini/edge-ku pogum.
    1) apt-la ffmpeg + libs install  2) adhuvum mudiyalana torchcodec-ae uninstall (appo transformers/torchaudio vera vazhila padikkum).
    True = environment maaritchu."""
    if os.environ.get("TC_FIX", "1") == "0":
        return False
    if _tc_state() != "broken":
        return False
    print("  ⚠ torchcodec/FFmpeg problem (libtorchcodec) -> sari pannuren...")
    try:
        subprocess.run(["apt-get", "update", "-qq"], capture_output=True, timeout=300)
        subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], capture_output=True, timeout=900)
    except Exception as e:  # noqa
        print("  apt ffmpeg skip:", str(e)[:100])
    if _tc_state() != "broken":
        print("  torchcodec sari aachu (ffmpeg libs)")
        return True
    try:
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchcodec"], capture_output=True, timeout=300)
        print("  torchcodec neekkitten -> soundfile/ffmpeg vazhila padikkum")
    except Exception as e:  # noqa
        print("  torchcodec uninstall fail:", str(e)[:100])
    return True


def ensure_omni_deps():
    """OmniVoice (asal kural clone) vendiya packages-a TANAA sari pannum. Unmaiyaana (ROOT) error-a padichu adhukku thaguntha fix."""
    if os.environ.get("OMNIVOICE", "1") == "0":
        return
    had_tf = "transformers" in sys.modules
    tc_changed = ensure_torchcodec()
    ok, err = _omni_import_test()
    changed, tries, seen = tc_changed, 0, set()
    while not ok and tries < 6:
        tries += 1
        root = _root_of(err)
        vers = " | ".join(re.findall(r"^VERS: (.*)$", err, flags=re.M))
        print(f"  OmniVoice import fail (try {tries}): {root}")
        if vers:
            print(f"    versions: {vers}")
        low = root.lower()
        repeat = root in seen
        seen.add(root)
        m = re.search(r"No module named '([\w\.\-]+)'", root)
        if m:
            mod = m.group(1).split(".")[0]
            if repeat:
                break                                  # install panniyum varalai -> thodara vendaam
            _pip([_PIPMAP.get(mod, mod)])
        elif any(w in err.lower() for w in ("torchvision", "torchaudio", "torchcodec", "undefined symbol", "libtorch",
                                            "libcudart", "does not exist")):
            tv = re.search(r"torch (\d+)\.(\d+)\.(\d+)", vers or "")
            if tv and not repeat:                      # torch 2.8.x -> torchvision 0.23.*, torchaudio 2.8.x (version match vendum)
                maj, mnr, pat = tv.group(1), int(tv.group(2)), tv.group(3)
                print(f"    torch {maj}.{mnr}.{pat}-kku torchvision/torchaudio match pannuren...")
                _pip([f"torchaudio=={maj}.{mnr}.{pat}", f"torchvision==0.{mnr + 15}.*"])
            elif not repeat:
                _pip(["torchaudio", "torchvision"])
            elif tries <= 3:
                _pip(["torchcodec"])
            else:
                break
        elif "transformers" in low or "higgs" in low:
            if not repeat:
                _pip(["-U", "transformers>=5.4.0", "huggingface_hub", "tokenizers", "soxr", "accelerate"])
            elif tries <= 3:
                _pip(["-U", "--pre", "transformers"])
            else:
                _pip(["-U", "git+https://github.com/huggingface/transformers.git"])
        elif "huggingface_hub" in low or "tokenizers" in low or "safetensors" in low:
            _pip(["-U", "huggingface_hub", "tokenizers", "safetensors"])
        else:
            if repeat:
                break
            _pip(["-U", "transformers>=5.4.0", "soxr", "accelerate", "omnivoice"])
        changed = True
        ok, err = _omni_import_test()
    OMNI_BOOT.update(ok=ok, err=err)
    if ok:
        print("  OmniVoice packages OK" + (" (sari seyyappattathu)" if changed else ""))
    else:
        print("  ❌ OmniVoice packages sari aagala. UNMAIYAANA KAARANAM (ROOT):\n  " + _root_of(err))
        print("  --- full details ---\n" + err[-2500:])
    if ok and changed and had_tf and not os.environ.get("_ND_REEXEC"):
        print("  packages maaritchu -> process-a marubadi thodangurom (oru thadavai mattum)...")
        os.environ["_ND_REEXEC"] = "1"
        os.execv(sys.executable, [sys.executable] + sys.argv)


ensure_deps()
if VOICE_MODE == "clone":
    ensure_omni_deps()
import numpy as np
import super_dub
from google import genai
from google.genai import types


def get_api_key():
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret("GEMINI_API_KEY")
    except Exception:
        k = os.environ.get("GEMINI_API_KEY")
        if not k:
            raise SystemExit("GEMINI_API_KEY illa. Kaggle Secrets-la add pannunga.")
        return k


def _load_keys():
    """GEMINI_API_KEY, GEMINI_API_KEY_2..8, GEMINI_API_KEYS (comma) - ellaathaiyum serththu rotate pannum."""
    names = ["GEMINI_API_KEY"] + [f"GEMINI_API_KEY_{i}" for i in range(2, 9)] + ["GEMINI_API_KEYS"]
    try:
        from kaggle_secrets import UserSecretsClient
        us = UserSecretsClient()
    except Exception:  # noqa
        us = None
    keys = []
    for n in names:
        v = None
        try:
            v = us.get_secret(n) if us else None
        except Exception:  # noqa
            v = None
        v = v or os.environ.get(n)
        for k in str(v or "").split(","):
            k = k.strip()
            if k and k not in keys:
                keys.append(k)
    if not keys:
        keys = [get_api_key()]
    return keys


KEYS = _load_keys()
_KEY_I = [0]
GEMINI_TIMEOUT_MS = int(float(os.environ.get("GEMINI_TIMEOUT_SEC", "240")) * 1000)   # nindru pogaama (hang) irukka


def _new_client(key):
    try:
        return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS))
    except Exception:  # noqa  (pazhaya google-genai)
        return genai.Client(api_key=key)


client = _new_client(KEYS[0])
print(f"Gemini keys: {len(KEYS)}")


class KeyRotated(Exception):
    pass


def rotate_key():
    global client
    _KEY_I[0] = (_KEY_I[0] + 1) % len(KEYS)
    client = _new_client(KEYS[_KEY_I[0]])
    REPORT["key_rotations"] = REPORT.get("key_rotations", 0) + 1
    print(f"  Gemini key maatrinom -> #{_KEY_I[0] + 1}/{len(KEYS)}")


def _quota_err(e):
    m = str(e)
    return "429" in m or "RESOURCE_EXHAUSTED" in m or "quota" in m.lower() or "limit: 0" in m
os.makedirs(WORK, exist_ok=True)
os.makedirs(os.path.join(WORK, "tts"), exist_ok=True)


# ----------------------------- helpers --------------------------------------
def retry(fn, tries=6, base=4.0, what="call"):
    last = ""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa
            msg = str(e)
            last = msg
            wait = base * (2 ** i)
            print(f"  [{what}] error: {msg[:220].replace(chr(10), ' ')}")
            if "limit: 0" in msg:      # indha model-ku quota-ve illa, wait panni payan illa
                raise RuntimeError(f"{what}: quota 0 -> {msg[:250]}")
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg or "UNAVAILABLE" in msg:
                if i < tries - 1:
                    print(f"  [{what}] {wait:.0f}s kaathirukkirom...")
                    time.sleep(wait)
                continue
            if i == tries - 1:
                raise
            time.sleep(2)
    raise RuntimeError(f"{what} failed: {last[:300]}")


def ts_to_sec(t):
    if isinstance(t, (int, float)):
        return float(t)
    parts = [float(p) for p in str(t).strip().split(":")]
    s = 0.0
    for p in parts:
        s = s * 60 + p
    return s


def duration(path):
    r = sh(f'ffprobe -v error -show_entries format=duration -of csv=p=0 "{path}"')
    return float(r.stdout.strip())


def find_video():
    if VIDEO_PATH and os.path.exists(VIDEO_PATH):
        return VIDEO_PATH
    for root in ("/kaggle/input", "/kaggle/working", "."):
        for ext in ("mp4", "mkv", "mov", "webm", "avi"):
            hits = glob.glob(os.path.join(root, "**", f"*.{ext}"), recursive=True)
            hits = [h for h in hits if "dubbed_tamil" not in h and "/work/" not in h]
            if hits:
                return hits[0]
    raise SystemExit("Video kidaikala. VIDEO_PATH set pannunga.")


def gpu_info():
    """('cuda', 'Tesla T4') GPU irundhaa, illaiyaa ('cpu', 'CPU')."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", torch.cuda.get_device_name(0)
    except Exception:  # noqa
        pass
    return "cpu", "CPU"


# ----------------------------- STEP 1: BGM ----------------------------------
def _demucs_run(inp, outdir, dev, pct_cb=None):
    """Oru wav-a demucs (vocals / no_vocals) pirikkum. (no_vocals, vocals) path-a tharum."""
    r = run_cancellable(f'{sys.executable} -m demucs -d {dev} --two-stems=vocals -n {BGM_MODEL} '
                        f'-o "{outdir}" "{inp}"', on_pct=pct_cb)
    stem = os.path.splitext(os.path.basename(inp))[0]
    base = os.path.join(outdir, BGM_MODEL, stem)
    nv, vv = os.path.join(base, "no_vocals.wav"), os.path.join(base, "vocals.wav")
    if r.returncode != 0 or not os.path.exists(nv) or not os.path.exists(vv):
        raise RuntimeError("demucs fail: " + (r.stderr or "")[-300:])
    return nv, vv


def _concat_wavs(parts, out):
    if len(parts) == 1:
        sh(f'ffmpeg -y -i "{parts[0]}" -c:a pcm_s16le -ar 44100 -ac 2 "{out}"')
        return
    lst = out + ".txt"
    with open(lst, "w") as f:
        for q in parts:
            f.write("file '" + q.replace("'", "'\\''") + "'\n")
    sh(f'ffmpeg -y -f concat -safe 0 -i "{lst}" -c:a pcm_s16le -ar 44100 -ac 2 "{out}"')


def duck_bgm(bgm_in, voc_path, out_path, db):
    """Pesura idathula BGM-a konjam kuraikkum -> meedhi irukkura asal kural kasivu kekkaadhu. (low memory, 10s block)"""
    gain = 10 ** (-abs(db) / 20.0)
    mask = speech_mask(voc_path).copy()
    for s_, e_ in (SONGS if KEEP_SONGS else []):          # paattu idathula music-a kuraikka vendaam
        mask[int(max(0, s_) / FRAME): int(e_ / FRAME) + 1] = False
    g = np.where(mask, gain, 1.0).astype(np.float32)
    k = 7                                                   # ~0.35s smooth fade (click illa)
    g = np.convolve(np.pad(g, (k, k), mode="edge"), np.ones(k, dtype=np.float32) / k, "same")[k:-k]
    wi = wave.open(bgm_in, "rb")
    ch, sw, sr, nfr = wi.getnchannels(), wi.getsampwidth(), wi.getframerate(), wi.getnframes()
    if sw != 2 or len(g) == 0:
        wi.close()
        shutil.copy(bgm_in, out_path)
        return
    wo = wave.open(out_path, "wb")
    wo.setnchannels(ch); wo.setsampwidth(2); wo.setframerate(sr)
    blk, pos = sr * 10, 0
    xs = np.arange(len(g), dtype=np.float32)
    while pos < nfr:
        raw = wi.readframes(blk)
        if not raw:
            break
        x = np.frombuffer(raw, dtype=np.int16).reshape(-1, ch).astype(np.float32)
        t = (np.arange(len(x), dtype=np.float64) + pos) / sr / FRAME - 0.5
        gg = np.interp(t, xs, g).astype(np.float32)
        wo.writeframes(np.clip(x * gg[:, None], -32768, 32767).astype(np.int16).tobytes())
        pos += len(x)
    wi.close(); wo.close()


def step_bgm(video):
    """Video-la irundhu: BGM (kural illaadhadhu) + vocals. Asal kural BGM-la kasiyaama irukka:
    neelamaana video-va thundaa pirichu, BGM-a 2 thadavai demucs-la odi, pesura idathula konjam duck."""
    bgm_path = os.path.join(WORK, "bgm_clean.wav")
    if os.path.exists(bgm_path) and os.path.exists(os.path.join(WORK, "vocals.wav")):
        print("[1] BGM cache irukku, skip")
        return bgm_path
    dev, dev_name = gpu_info()
    tag = "GPU" if dev == "cuda" else "CPU - மெதுவா"
    print(f"[1] Audio eduthu BGM pirikkirom (device: {dev_name}, model: {BGM_MODEL}, passes: {BGM_PASSES})...")
    if dev != "cuda":
        print("  !! GPU illa -> BGM pirikka romba neram aagum.")
    full = os.path.join(WORK, "full_audio.wav")
    if not os.path.exists(full):
        sh(f'ffmpeg -y -i "{video}" -vn -ac 2 -ar 44100 "{full}"')
    check_cancel()
    total = duration(full)
    chunk_s = max(120.0, BGM_CHUNK_MIN * 60.0)
    n = max(1, int(np.ceil(total / chunk_s)))
    parts_dir = os.path.join(WORK, "bgm_parts")
    os.makedirs(parts_dir, exist_ok=True)
    nv_parts, voc_parts = [], []
    for k in range(n):
        check_cancel()
        nv_out = os.path.join(parts_dir, f"nv_{k:03d}.wav")
        vc_out = os.path.join(parts_dir, f"vc_{k:03d}.wav")
        nv_parts.append(nv_out); voc_parts.append(vc_out)
        if os.path.exists(nv_out) and os.path.exists(vc_out):
            continue                                       # mudincha thundu -> skip (nindru poyirundhaalum thodarum)
        if n == 1:
            src = full
        else:
            src = os.path.join(parts_dir, f"src_{k:03d}.wav")
            sh(f'ffmpeg -y -ss {k * chunk_s:.2f} -t {chunk_s:.2f} -i "{full}" -c:a pcm_s16le "{src}"')
        tmp = os.path.join(parts_dir, f"tmp_{k:03d}")
        lo, span = 10 + 20 * k / n, 20.0 / n / BGM_PASSES

        def cb_for(pass_i):
            return lambda x: _P(f"🎼 BGM பிரிக்கிறேன் ({tag}) {k + 1}/{n}...", lo + span * (pass_i + x / 100.0))
        try:
            nv, vv = _demucs_run(src, tmp, dev, cb_for(0))
            shutil.copy(vv, vc_out)
            cur = nv
            for ps in range(1, BGM_PASSES):                # 2nd pass: BGM-la meedhi irukkura kural-a neekkum
                p2 = os.path.join(parts_dir, f"p{ps}_{k:03d}.wav")
                shutil.copy(cur, p2)
                nv2, _ = _demucs_run(p2, tmp, dev, cb_for(ps))
                cur = nv2
            shutil.copy(cur, nv_out)
        except Cancelled:
            raise
        except Exception as e:  # noqa
            if not ALLOW_BGM_FALLBACK:
                raise RuntimeError(f"BGM பிரிக்க முடியல (demucs fail) - asal kural kalandha output kudukka maatten. {str(e)[:300]}")
            print("  !! demucs fail. ALLOW_BGM_FALLBACK=1 -> asal audio-va kuraichu BGM-aa use pannuren:", str(e)[:200])
            sh(f'ffmpeg -y -ss {k * chunk_s:.2f} -t {chunk_s:.2f} -i "{full}" -af volume=0.12 -c:a pcm_s16le "{nv_out}"')
            sh(f'ffmpeg -y -ss {k * chunk_s:.2f} -t {chunk_s:.2f} -i "{full}" -c:a pcm_s16le "{vc_out}"')
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            for q in glob.glob(os.path.join(parts_dir, f"src_{k:03d}.wav")) + glob.glob(os.path.join(parts_dir, f"p*_{k:03d}.wav")):
                try:
                    os.remove(q)
                except OSError:
                    pass
    voc_all = os.path.join(WORK, "vocals.wav")
    raw_bgm = os.path.join(WORK, "bgm_raw.wav")
    _concat_wavs(voc_parts, voc_all)
    _concat_wavs(nv_parts, raw_bgm)
    if BGM_DUCK_DB > 0:
        _P("🎼 BGM-la meedhi kural neekkuren...", 31)
        try:
            duck_bgm(raw_bgm, voc_all, bgm_path, BGM_DUCK_DB)
        except Exception as e:  # noqa
            print("  duck fail (raw BGM use aagum):", str(e)[:150])
            shutil.copy(raw_bgm, bgm_path)
    else:
        shutil.copy(raw_bgm, bgm_path)
    try:
        os.remove(raw_bgm)
    except OSError:
        pass
    shutil.rmtree(parts_dir, ignore_errors=True)
    return bgm_path


# ----------------------------- STEP 2: Gemini script ------------------------
SCRIPT_PROMPT = """You are a professional dubbing scriptwriter for Tamil movies and web series. Watch and listen to this video clip.

Task: list EVERY spoken line in this clip, from the very first second to the very last second, and write the
Tamil dubbing line for each. Do NOT skip any dialogue, not even short words like "hey", "no", "what".

Tamil style (VERY IMPORTANT): write the casual SPOKEN Tamil of everyday Chennai conversation, exactly like
dialogue in Tamil-dubbed movies. NEVER literary/formal Tamil (sentamil).
Examples: "என்ன சொல்கிறாய்?" -> "என்ன சொல்ற?",  "நான் வருகிறேன்" -> "நான் வரேன்",
"அது இருக்கிறது" -> "அது இருக்கு",  "எனக்கு வேண்டும்" -> "எனக்கு வேணும்",  "ஆனால்" -> "ஆனா",
"இல்லை" -> "இல்ல",  "நீங்கள்" -> "நீங்க",  "அவர்கள்" -> "அவங்க",  "பிறகு" -> "அப்புறம்".
Write the Tamil exactly like a real Tamil speaker talks in a casual voice message to a friend: relaxed slang,
one consistent casual register, never formal. Imagine real friends / family chatting casually and write what THAT character would really say in THAT situation
(a kid talks like a kid, an angry man like an angry man, a boss like a boss). Use everyday English words in Tamil
script when natural (டைம், பிளான், ப்ராப்ளம், ஓகே, சாரி, ப்ளீஸ்).
Never use words like மற்றும், ஏனெனில், எனவே. Use natural interjections (டா, சரி, ஆமா, அய்யோ) only where they fit.
Write in Tamil script. Common loanwords are fine (ஓகே, சாரி, போன்). No Hindi/English sentences.
Keep meaning, emotion and length close to the original so it fits the same time. Short, speakable sentences.

SCENE-AWARE DUBBING (VERY IMPORTANT): do NOT translate word by word. First understand the situation on screen:
where they are, what just happened, who is talking to whom (friend, kid, parent, boss, enemy, stranger), and the mood.
Then write what a real Tamil person would SAY in that exact situation, even if the wording is different from the original.
If the original is a formal or bookish sentence, say the same thing the way people actually speak. Prefer short natural
phrases, fillers and reactions (ஆமா, சரி, என்னடா, அட, ஹ்ம்ம், ச்சே, அய்யோ) over full textbook sentences.
Match respect level to the relationship: friends/younger use நீ/டா/டி, elders/strangers/boss use நீங்க/சார்/அண்ணா/அக்கா.
Read every line aloud in your head; if it sounds like reading from a book or a news bulletin, rewrite it.
Pronouns: angry / hostile / equal / younger -> நீ, உன், -ற, -ட forms (e.g. "என்ன தொட வந்தியா?"), NOT "நீங்கள் என்னை தொட வந்தீர்கள்".
Use நீங்க only for elders, boss, polite strangers. Every line is DIRECT speech, never reported speech (no "...என்று", no "...அப்படின்னு" at the end).
Give each character their own manner (cold / firm / playful); do not make every woman sound cute.
GROUP BANTER: when 2-3 people chat casually, write it like real friends talking - very short lines, quick reactions, interruptions,
half sentences, fillers (அட, டேய், ஹ்ம், சரி சரி, என்னடா, ஆமால்ல), questions answered with questions. NEVER explain in complete textbook sentences,
never make a casual chat sound like each person reciting a paragraph. Each line must be SHORTER or equal to the original in speaking time.

ADAPT, DON'T TRANSLATE (professional dub adaptation): the English subtitle is only the gist. Listen to the real voice and copy its rhythm,
length, pauses, shouts and fillers. Natural Tamil speech works like this:
(1) DROP subject pronouns when the verb already shows them ("நான் வரேன்" -> "வரேன்", "நீ என்ன பண்ற" -> "என்ன பண்ற");
(2) react in short bursts ("ஆமா", "சரி", "ம்ம்", "ச்சே", "அடப்பாவி", "என்னது?!");
(3) let particles carry the attitude: டா, டி, டேய், பா, மா, ல, தான், கூட, சும்மா, போதும், பாத்தியா;
(4) one idea per line, no long noun phrases, no "which/that" clauses; questions are short and end with -ஆ / -ல / -டா;
(5) NEVER write the "subtitle voice" (a complete grammatical sentence with subject + object + verb) unless the character is formal.
Examples: "I will never forgive you." -> "உன்ன மன்னிக்கவே மாட்டேன்டா!"   "What are you doing here?" -> "இங்க என்னடா பண்ற?"
          "Don't touch me." -> "தொடாத என்ன!"   "I didn't know that." -> "எனக்கு தெரியவே தெரியாதே!"

Speakers: use the video (who is on screen, who is speaking) and the voices to decide who speaks.
Use stable IDs like C1, C2, C3. The same person must ALWAYS get the same ID.
{roster}

Timestamps are relative to the START OF THIS CLIP in MM:SS.s format (e.g. 00:12.4).
Skip songs/singing/background noise. Include narrator voice-over as its own character.

Return ONLY JSON:
{{
 "characters": [ {{"id":"C1","gender":"male|female","age":"child|young|adult|elder",
                   "pitch":"low|mid|high","tone":"short English description of voice/personality",
                   "look":"short English note: face/hair/clothes/role so the same person is recognised in later clips",
                   "is_new": true}} ],
 "lines": [ {{"start":"00:01.2","end":"00:03.9","speaker":"C1",
              "original":"original words","english":"short natural English meaning","tamil":"colloquial Tamil",
              "to":"who they are talking to and relation, e.g. 'C2 (best friend)' or 'child' or 'boss'",
              "scene":"very short English note: what is happening in this moment",
              "emotion":"neutral|angry|sad|happy|scared|whisper|shout|calm"}} ]
}}
Only list characters that appear in this clip in "characters"."""


POLISH_PROMPT = """You are the top dialogue writer for Tamil-dubbed movies and web series (the kind of dub
people watch on TV/OTT). Rewrite the Tamil of every line below so it sounds like REAL spoken Tamil as people
talk in Chennai, as in a professional movie dub. NOT written / formal / literary Tamil.

STYLE REFERENCE - this is exactly how the audience talks (a real Tamil speaker's voice messages). Match THIS register:
  "நான் உங்ககிட்ட பேசுறேன்ல, நான் பேசுறது உனக்கு புரியுதுல்ல"
  "இப்போ நான் இங்க வந்தா என்ன பண்ணுவேன்"
  "எனக்கு என்ன பிரச்சனைன்னா, இது சரியா வேலை செய்யல"
Typical features: -ல / -ல்ல question tags, ன்னு / -னா endings, இங்க/அங்க/எங்க, பண்ணு, -றேன்/-றோம், -ங்க.
Keep ONE consistent casual register in every sentence. Never mix formal and casual words in the same sentence
(e.g. do not say "நாங்கள் இங்கு வந்தோம், அவர்தான் வந்தாங்க" -> say "நாங்க இங்க வந்தோம், அவருதான் வந்தாரு").

DUBBING STYLE: write it like a good modern Tamil dub of an anime / Hollywood / Korean series (the kind kids and teens watch
on Pogo, Netflix or Amazon): lively Chennai street-casual Tamil, short punchy lines, same energy as the original.
Friends say டா/டி, வாடா, போடா, மச்சி; juniors say அண்ணா/அக்கா/சார்; fights and shouts stay short and loud
("டேய்! என்ன பண்ற நீ?", "நான் உன்ன காப்பாத்துவேன், கண்டிப்பா!", "அது முடியாது, நிறுத்து!").
Never sound like a textbook, a news reader or a speech. If a line has both a formal word and a casual word, rewrite the whole line casual.

MOST IMPORTANT: use the scene info. Each item has "scene" (what is happening), "to" (who is being spoken to) and
prev2/prev/next/next2 (neighbouring lines). Do NOT translate the English literally. Ask: in THIS situation, what would a real
Tamil person blurt out? Rewrite so it flows like a real conversation with the previous and next line (answers, reactions,
"ஆமா", "இல்ல", "ஹே", "ச்சே"), not like separate sentences read from a script. Drop stiff phrases and use the short everyday way.
Bookish -> spoken examples:
  "நீங்கள் என்ன சொல்ல விரும்புகிறீர்கள்?" -> "என்ன சொல்ல வர்றீங்க?"
  "நான் அதைப் பற்றி யோசித்துக் கொண்டிருக்கிறேன்" -> "அதான் யோசிச்சிட்டு இருக்கேன்"
  "எனக்கு உன்னுடைய உதவி தேவைப்படுகிறது" -> "எனக்கு உன் உதவி வேணும்"
  "இது எப்படி சாத்தியம்?" -> "இது எப்படி முடியும்?"
  "அவசியம் இல்லை" -> "அதெல்லாம் வேணாம்"

THINK LIKE THIS: imagine this exact scene happening between real friends / family / colleagues in Chennai.
How would THIS character say it, in THIS situation, to THIS person? Casual, relaxed, a bit lazy, like talking
on the phone with a friend. It should never sound like a speech, a book or a news reader.
Fully re-write the sentence if needed. Do not just swap a few words.
Formal -> casual examples:
  "நாம் இங்கே வந்திருக்கிறோம், அதனால் தான் இங்கே போர் நடக்கிறது" -> "நாம இங்க வந்திருக்கோம், அதனாலதான் இங்க சண்டையே நடக்குது"
  "நீ என்ன செய்து கொண்டிருக்கிறாய்?" -> "நீ என்ன பண்ணிட்டு இருக்க?"
  "நான் உன்னிடம் ஒன்று சொல்ல வேண்டும்" -> "உன்கிட்ட ஒண்ணு சொல்லணும்"
  "தயவுசெய்து என்னை மன்னித்து விடுங்கள்" -> "ப்ளீஸ் என்ன மன்னிச்சிடுங்க"
  "அவர்கள் எங்கே சென்றிருக்கிறார்கள் என்று தெரியவில்லை" -> "அவங்க எங்க போயிருக்காங்கன்னே தெரியல"
Use everyday English words in Tamil script the way people really talk (டைம், பிளான், ப்ராப்ளம், ஃப்ரெண்ட், ஹெல்ப், சீக்கிரம்,
ஓகே, சாரி, ப்ளீஸ்) when it feels natural. Contractions and drops are good: -ிட்டு, -ிருக்கேன், -னு, -ன்னு, -ல்ல.
PRONOUN / RESPECT CHECK (very common mistake): look at "to" and "scene". If the speaker is angry, hostile, an equal, younger,
or confronting an enemy / stranger, use நீ / உன் / -ற / -ட forms, NOT நீங்கள் / -ீர்கள். Use நீங்க only for elders, a boss or a
polite stranger. Example: "நீங்கள் என்னை தொட வந்தீர்கள்" (stiff, sounds like a translation) -> "என்ன தொடவா வந்த?" or "என்ன தொட வந்தியா?".
In speech the object ending -ஐ is dropped: என்னை->என்ன, உன்னை->உன்ன, அவனை->அவன.
DIRECT SPEECH ONLY: every line is what the person SAYS to the other person. Never write it as a report or quote
(no "...என்று சொன்னாள்", no trailing "...ன்னு" / "...அப்படின்னு"). If the English is "You came to touch me?" the Tamil is "என்ன தொட வந்தியா?".
LENGTH BUDGET: every item has "sec" and "max_chars". The Tamil MUST be at most max_chars characters (it is spoken in "sec" seconds at normal
relaxed speed; if longer, the actor has to rush and it sounds like reciting). Cut words, keep the meaning and the attitude.
GROUP BANTER: if neighbouring lines (prev/next) are other speakers chatting casually, make it a quick back-and-forth: short, overlapping-feeling
reactions and fillers (அட, டேய், ஹ்ம், சரி சரி, ஆமால்ல), half sentences, not complete explanations.
EACH CHARACTER SOUNDS DIFFERENT: a cold or serious character speaks short, flat and sharp; a teacher / authority speaks firm;
only a clearly cute or childlike character gets soft, playful words. Do NOT give every woman a sweet, cute, high-pitched tone
and do not add cute endings (-ம்மா, -ங்க ணா, -ப்பா) unless the original character really talks like that.
ADAPT, DON'T TRANSLATE (professional dub adaptation): the English subtitle is only the gist. Listen to the real voice and copy its rhythm,
length, pauses, shouts and fillers. Natural Tamil speech works like this:
(1) DROP subject pronouns when the verb already shows them ("நான் வரேன்" -> "வரேன்", "நீ என்ன பண்ற" -> "என்ன பண்ற");
(2) react in short bursts ("ஆமா", "சரி", "ம்ம்", "ச்சே", "அடப்பாவி", "என்னது?!");
(3) let particles carry the attitude: டா, டி, டேய், பா, மா, ல, தான், கூட, சும்மா, போதும், பாத்தியா;
(4) one idea per line, no long noun phrases, no "which/that" clauses; questions are short and end with -ஆ / -ல / -டா;
(5) NEVER write the "subtitle voice" (a complete grammatical sentence with subject + object + verb) unless the character is formal.
Examples: "I will never forgive you." -> "உன்ன மன்னிக்கவே மாட்டேன்டா!"   "What are you doing here?" -> "இங்க என்னடா பண்ற?"
          "Don't touch me." -> "தொடாத என்ன!"   "I didn't know that." -> "எனக்கு தெரியவே தெரியாதே!"
Rules:
- Spoken forms: இருக்கிறது->இருக்கு, செய்கிறேன்->பண்றேன்/செய்றேன், சொல்கிறாய்->சொல்ற, வருகிறேன்->வரேன்,
  போகிறேன்->போறேன், இல்லை->இல்ல, வேண்டும்->வேணும், ஆனால்->ஆனா, அதனால்->அதனால, நீங்கள்->நீங்க,
  அவர்கள்->அவங்க, என்னுடைய->என்னோட, எப்படி இருக்கிறாய்->எப்படி இருக்க, பிறகு->அப்புறம்.
- Example: "இப்போ நான் இங்கே வந்தால் என்ன செய்வேன்" -> "இப்போ நான் இங்க வந்தா என்ன பண்ணுவேன்".
  Always: -ால் (if) -> -ா, இங்கே/அங்கே/எங்கே -> இங்க/அங்க/எங்க, செய் -> பண்ணு, -கிறேன் -> -றேன்.
- Never use: மற்றும், ஏனெனில், எனவே, ஆகையால், அவ்வாறு.
- Match the speaker: young/angry male can say டா, வாடா, போடா; polite or elder-facing speech uses நீங்க, சார்,
  -ங்க; kids and women talk naturally for their age. Use fillers (சரி, ஆமா, அய்யோ, ஹே) only when they fit the emotion.
- Keep the meaning and emotion of the original, keep length about the same (it must fit the same time).
- Write only Tamil script (loanwords like ஓகே, சாரி, போன் are fine). No explanations.

Input is JSON: each item has id, who, emotion, en (original words), ta (current Tamil), prev/next (neighbouring lines, only for\ncontext of the scene - do not rewrite them).
Return ONLY JSON: {{"lines":[{{"id":0,"tamil":"..."}}]}} with EVERY id exactly once.

INPUT:
{items}"""


if SLANG_BLOCK:
    _k1 = "dialogue in Tamil-dubbed movies. NEVER literary/formal Tamil (sentamil)."
    if _k1 in SCRIPT_PROMPT:
        SCRIPT_PROMPT = SCRIPT_PROMPT.replace(_k1, _k1 + "\n" + SLANG_BLOCK, 1)
    _k2 = "STYLE REFERENCE - this is exactly how the audience talks"
    if _k2 in POLISH_PROMPT:
        POLISH_PROMPT = POLISH_PROMPT.replace(_k2, SLANG_BLOCK + "\n\n" + _k2, 1)

TEXT_MODELS = []
for _m in [os.environ.get("GEMINI_TEXT_MODEL"), TEXT_MODEL,
           "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.1-flash-lite"]:
    if _m and _m not in TEXT_MODELS:
        TEXT_MODELS.append(_m)


def gen(contents, config=None, what="gemini"):
    """Text/video model-ku call. Oru model fail aana adutha model-ku maarum."""
    last = None
    try:                                                 # artham maaraama irukka: temperature kuraivu + fixed seed
        if config is not None:
            if getattr(config, "temperature", None) is not None and config.temperature > GEMINI_MAX_TEMP:
                config.temperature = GEMINI_MAX_TEMP
            if getattr(config, "seed", None) is None and GEMINI_SEED >= 0:
                config.seed = GEMINI_SEED
    except Exception:  # noqa
        pass
    items = contents if isinstance(contents, list) else [contents]
    has_file = any(not isinstance(c, str) for c in items)
    for _rot in range(max(1, len(KEYS))):
        for m in TEXT_MODELS:
            try:
                r = retry(lambda: client.models.generate_content(
                    model=m, contents=contents, config=config), tries=4 if len(KEYS) == 1 else 2, what=f"{what}:{m}")
                if m != TEXT_MODELS[0]:
                    print(f"  ({m} use aachu)")
                return r
            except Exception as e:  # noqa
                last = e
                if "seed" in str(e).lower() and config is not None and getattr(config, "seed", None) is not None:
                    config.seed = None                   # indha model seed-a ethukkala -> seed illaama thodarum
                print(f"  {m} work aagala, adutha model try pannuren...")
        if len(KEYS) > 1 and last is not None and _quota_err(last):
            rotate_key()
            if has_file:                         # upload panna file andha key-ku mattum sondham -> marubadi upload
                raise KeyRotated()
            continue
        break
    raise RuntimeError(f"ellaa models-um fail. Kadaisi error: {str(last)[:300]}")


def make_proxy(video):
    proxy = os.path.join(WORK, "proxy.mp4")
    if not os.path.exists(proxy):
        sh(f'ffmpeg -y -i "{video}" -vf "scale=-2:{PROXY_HEIGHT}" -r 12 '
           f'-c:v libx264 -preset veryfast -crf 30 -c:a aac -b:a 64k -ac 1 "{proxy}"')
    return proxy


def upload_wait(path):
    f = retry(lambda: client.files.upload(file=path), what="upload")
    _t0 = time.time()
    while getattr(f.state, "name", str(f.state)) == "PROCESSING":
        if time.time() - _t0 > 900:
            raise RuntimeError("Gemini file processing 15 nimisham aagiyum mudiyala")
        time.sleep(4)
        f = client.files.get(name=f.name)
    if getattr(f.state, "name", str(f.state)) != "ACTIVE":
        raise RuntimeError(f"Upload fail: {f.state}")
    return f


def parse_json(text):
    try:
        return json.loads(text)
    except Exception:
        return json.loads(re.sub(r"^```json|```$", "", text.strip(), flags=re.M))


def run_clip(clip, off, chars):
    for _ in range(max(1, len(KEYS)) * 2):
        try:
            return _run_clip_once(clip, off, chars)
        except KeyRotated:
            continue
    raise RuntimeError("ellaa Gemini key-um quota theernthuchu")


def _run_clip_once(clip, off, chars):
    """Oru video thundai Gemini-ku anuppi, varigalai (offset serthu) tharum."""
    f = upload_wait(clip)
    roster = ""
    if chars:
        roster = ("Characters already known from earlier clips. The SAME person must ALWAYS keep the SAME id. "
                  "Match by face, clothes/look, voice and role (use each character's 'look' note). The main hero and "
                  "recurring characters must never get a second id. Create a NEW id ONLY for a person who clearly "
                  "has never appeared before; when unsure, reuse the closest existing id:\n" +
                  json.dumps(chars, ensure_ascii=False))
    prompt = SCRIPT_PROMPT.format(roster=roster)
    resp = gen([f, prompt],
               types.GenerateContentConfig(response_mime_type="application/json",
                                           temperature=0.6), what="script")
    try:
        client.files.delete(name=f.name)
    except Exception:
        pass
    data = parse_json(resp.text)
    for c in data.get("characters", []):
        if "id" in c:
            chars.setdefault(c["id"], {k: v for k, v in c.items() if k != "is_new"})
    out = []
    for ln in data.get("lines", []):
        try:
            s_, e_ = ts_to_sec(ln["start"]) + off, ts_to_sec(ln["end"]) + off
        except Exception:
            continue
        if not str(ln.get("tamil", "")).strip() or e_ <= s_:
            continue
        out.append({"start": round(s_, 2), "end": round(e_, 2),
                    "speaker": ln.get("speaker", "C1"),
                    "original": ln.get("original", ""),
                    "english": ln.get("english", ""),
                    "tamil": ln["tamil"].strip(),
                    "to": ln.get("to", ""),
                    "scene": ln.get("scene", ""),
                    "emotion": ln.get("emotion", "neutral")})
    return out


def cut_clip(src, start, dur, dst):
    sh(f'ffmpeg -y -ss {start:.2f} -t {dur:.2f} -i "{src}" -c:v libx264 -preset ultrafast '
       f'-crf 32 -c:a aac -b:a 64k "{dst}"')


FRAME = 0.05
SONGS = []        # [(start, end)] paattu idangal - asal kural + music appadiyae irukkum (dub pannaadhu)


def _in_song(a, b, thr=0.5):
    d = max(b - a, 1e-6)
    return any(min(b, e) - max(a, s_) > thr * d for s_, e in SONGS)


def speech_mask(vocals_path):
    """vocals.wav-la yengellam kural irukku-nu frame-wise (0.05s) mask."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", vocals_path, "-ac", "1", "-ar", "16000",
                        "-f", "s16le", "-"], capture_output=True)
    x = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    n = int(len(x) // (FRAME * 16000))
    if n == 0:
        return np.zeros(0, dtype=bool)
    fr = x[: n * int(FRAME * 16000)].reshape(n, -1)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    loud = rms[rms > 0.003]
    thr = max(0.01, 0.15 * float(np.percentile(loud, 95))) if len(loud) else 0.01
    act = rms > thr
    dil = np.convolve(act.astype(int), np.ones(9), "same") > 0       # chinna idaiveli moodu
    return np.convolve(dil.astype(int), np.ones(9), "same") >= 9


def find_gaps(mask, lines, min_gap=0.5):
    """Kural kekkuthu aana script-la illatha idangal."""
    n = len(mask)
    covered = np.zeros(n, dtype=bool)
    for ln in lines:
        a = max(0, int((ln["start"] - 0.15) / FRAME))
        b = min(n, int((ln["end"] + 0.15) / FRAME) + 1)
        covered[a:b] = True
    for s_, e_ in SONGS:                                     # paattu idangalil gap fill vendaam
        covered[max(0, int(s_ / FRAME)):min(n, int(e_ / FRAME) + 1)] = True
    miss = mask & ~covered
    gaps, i = [], 0
    while i < n:
        if miss[i]:
            j = i
            while j < n and (miss[j] or (j + int(1.0 / FRAME) < n and miss[j: j + int(1.0 / FRAME)].any())):
                j += 1
            if (j - i) * FRAME >= min_gap:
                gaps.append((i * FRAME, j * FRAME))
            i = j
        else:
            i += 1
    return gaps


def fill_gaps(proxy, lines, chars, total):
    voc = os.path.join(WORK, "vocals.wav")
    if not os.path.exists(voc):
        return lines
    try:
        gaps = find_gaps(speech_mask(voc), lines)
    except Exception as e:  # noqa
        print("  gap check fail:", str(e)[:150])
        return lines
    if not gaps:
        print("  koraivu illa: ellaa pechum cover aachu")
        return lines
    pieces = []                                   # perisa gap-a 45s thundaa pirikkirom
    for gs, ge in gaps:
        a = gs
        while ge - a > 45:
            pieces.append((a, a + 45))
            a += 45
        pieces.append((a, ge))
    gaps = pieces
    print(f"  {len(gaps)} idathula pechu miss aachu, marubadi kekkurom...")
    added = 0
    for k, (gs, ge) in enumerate(gaps):
        check_cancel()
        cs = max(0.0, gs - 0.7)
        ce = min(total, ge + 0.7)
        if ce - cs < 2.5:
            ce = min(total, cs + 2.5)
        clip = os.path.join(WORK, f"gap_{uuid.uuid4().hex[:6]}_{k}.mp4")
        cut_clip(proxy, cs, ce - cs, clip)
        try:
            new = run_clip(clip, cs, chars)
        except Exception as e:  # noqa
            print("  gap fill fail:", str(e)[:150])
            continue
        for nl in new:
            dur = nl["end"] - nl["start"]
            ov = sum(max(0.0, min(nl["end"], o["end"]) - max(nl["start"], o["start"])) for o in lines)
            if dur > 0 and ov / dur < 0.4:
                lines.append(nl)
                added += 1
    lines.sort(key=lambda x: x["start"])
    print(f"  {added} puthu varigal serthom")
    return lines


def speech_segments(mask, merge=0.4, min_len=0.25):
    """Mask-la irundhu 'kural irukkura' (start, end) thundugal."""
    segs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            segs.append([i * FRAME, j * FRAME])
            i = j
        else:
            i += 1
    merged = []
    for sg in segs:
        if merged and sg[0] - merged[-1][1] < merge:
            merged[-1][1] = sg[1]
        else:
            merged.append(sg)
    return [m for m in merged if m[1] - m[0] >= min_len]


def align_lines(lines, mask, maxshift=15.0):
    """Oru chunk-la ellaa varigalum orey alavu munnaadi/pinnaadi irundhaa (Gemini neram thappu),
    asal pechoda match aagura shift-a kandupidichu motha chunk-aiyum nagarthum."""
    if len(lines) < 3 or len(mask) == 0:
        return 0.0
    K = int(maxshift / FRAME)
    a0 = max(0, int(min(l["start"] for l in lines) / FRAME))
    a1 = min(len(mask), int(max(l["end"] for l in lines) / FRAME) + 1)
    if a1 - a0 < 20:
        return 0.0
    act = np.zeros(a1 - a0)
    for l in lines:
        s_ = max(0, int(l["start"] / FRAME) - a0)
        e_ = min(len(act), int(l["end"] / FRAME) - a0 + 1)
        if e_ > s_:
            act[s_:e_] = 1.0
    m = np.where(mask, 1.0, -1.0)
    lo, hi = a0 - K, a1 + K
    win = np.full(hi - lo, -1.0)
    sl, sh_ = max(0, lo), min(len(m), hi)
    win[sl - lo: sh_ - lo] = m[sl:sh_]
    sc = np.correlate(win, act, mode="valid")          # 2K+1 shifts
    j = int(np.argmax(sc))
    if j == K or sc[j] - sc[K] < 0.08 * act.sum():
        return 0.0
    shift = (j - K) * FRAME
    for l in lines:
        l["start"] = round(max(0.0, l["start"] + shift), 2)
        l["end"] = round(max(l["start"] + 0.2, l["end"] + shift), 2)
    return shift


def snap_lines(lines, segs, window=5.0):
    """Gemini sollura neram konjam thappa irukkum. Asal kural nijama kekkura idathukku line-a nagarthum
    (adhaan 'kural oru pakkam, video oru pakkam' prachanai-ku theervu)."""
    if not segs:
        return 0

    def speech_ov(a, b):
        return sum(max(0.0, min(b, e) - max(a, s_)) for s_, e in segs if e > a - 1 and s_ < b + 1)

    moved, prev_end = 0, 0.0
    for ln in sorted(lines, key=lambda x: x["start"]):
        a, b = ln["start"], ln["end"]
        d = max(0.3, b - a)
        if speech_ov(a, b) >= 0.5 * d:            # already asal pechu mela than irukku
            prev_end = max(prev_end, ln["end"])
            continue
        best, bd = None, None
        for s_, e in segs:
            if s_ < a - window:
                continue
            if s_ > a + window:
                break
            if s_ < prev_end - 0.2:
                continue
            if any(o is not ln and s_ - 0.1 <= o["start"] <= s_ + d for o in lines):
                continue                          # anga vera line already irukku
            dist = abs(s_ - a)
            if bd is None or dist < bd:
                best, bd = s_, dist
        if best is not None:
            ln["start"], ln["end"] = round(best, 2), round(best + d, 2)
            moved += 1
        prev_end = max(prev_end, ln["end"])
    lines.sort(key=lambda x: x["start"])
    return moved


def polish(lines, chars, strict=False):
    """Ellaa varigalaiyum 'movie dub' pechu Tamil-a maatri ezhuthum."""
    print("  Tamil-a movie-dub pechu nadaikku maathurom..." + (" (strict)" if strict else ""))
    pos = {id(l): n for n, l in enumerate(lines)}
    B = 30
    done = 0
    for i in range(0, len(lines), B):
        batch = lines[i: i + B]
        items = []
        for k, ln in enumerate(batch):
            c = chars.get(ln["speaker"], {})
            n_ = pos.get(id(ln), 0)
            prev_ = lines[n_ - 1]["tamil"] if n_ > 0 else ""
            next_ = lines[n_ + 1]["tamil"] if n_ + 1 < len(lines) else ""
            prev2_ = lines[n_ - 2]["tamil"] if n_ > 1 else ""
            next2_ = lines[n_ + 2]["tamil"] if n_ + 2 < len(lines) else ""
            items.append({"id": k, "who": f"{c.get('age','adult')} {c.get('gender','male')} ({c.get('tone','')})",
                          "emotion": ln.get("emotion", "neutral"),
                          "scene": ln.get("scene", ""), "to": ln.get("to", ""),
                          "en": ln.get("english", "") or ln.get("original", ""), "ta": ln["tamil"],
                          "sec": round(ln["end"] - ln["start"], 1), "max_chars": max(6, int((ln["end"] - ln["start"]) * 11)),
                          "prev2": prev2_, "prev": prev_, "next": next_, "next2": next2_})
        prompt = POLISH_PROMPT.format(items=json.dumps(items, ensure_ascii=False))
        if strict:
            prompt = ("IMPORTANT: these lines are STILL too formal / bookish. Throw the old Tamil away and write each "
                      "line again from scratch, the way a close friend would actually say it in a casual chat.\n\n"
                      + prompt)
        try:
            resp = gen(prompt, types.GenerateContentConfig(
                response_mime_type="application/json", temperature=0.7), what="polish")
            data = parse_json(resp.text)
            for it in data.get("lines", []):
                k = int(it["id"])
                t = str(it.get("tamil", "")).strip()
                if 0 <= k < len(batch) and t and len(t) <= len(batch[k]["tamil"]) * 1.8 + 10:
                    batch[k]["tamil_formal"] = batch[k]["tamil"]
                    batch[k]["tamil"] = t
                    done += 1
        except Exception as e:  # noqa
            print("  polish fail (original Tamil-ae use aagum):", str(e)[:150])
    print(f"  {done}/{len(lines)} varigal maathapattana")


# Ezhuthu-Tamil -> pechu-Tamil. Gemini sila neram formal-aa ezhudhinaalum idhu pidichu maatthum.
_COLLOQ = [
    (r"அனைவரும்", "எல்லாரும்"), (r"அனைத்தும்", "எல்லாமே"), (r"அனைத்து", "எல்லா"), (r"யாவரும்", "எல்லாரும்"),
    (r"அவ்வாறு", "அப்படி"), (r"இவ்வாறு", "இப்படி"), (r"எவ்வாறு", "எப்படி"), (r"தாங்கள்", "நீங்க"),
    (r"உள்ளனர்", "இருக்காங்க"), (r"உள்ளார்", "இருக்காரு"), (r"உள்ளது", "இருக்கு"), (r"உள்ளன", "இருக்கு"),
    (r"குழந்தைகள்", "குழந்தைங்க"), (r"மனிதர்கள்", "மனுஷங்க"), (r"பள்ளிக்கு", "ஸ்கூலுக்கு"), (r"பள்ளியில்", "ஸ்கூல்ல"), (r"பள்ளி", "ஸ்கூல்"), (r"ஆசிரியர்", "டீச்சர்"),
    (r"மட்டுமே", "மட்டும்தான்"), (r"தயாராக", "ரெடியா"), (r"தயார்", "ரெடி"), (r"மன்னிக்கவும்", "சாரி"),
    (r"வாருங்கள்", "வாங்க"), (r"போங்கள்", "போங்க"),
    (r"பேசுவது", "பேசுறது"), (r"செய்வது", "பண்றது"), (r"வருவது", "வர்றது"), (r"போவது", "போறது"), (r"சொல்வது", "சொல்றது"),
    (r"நாங்கள் இங்கு", "நாங்க இங்க"), (r"அவர்தான்", "அவருதான்"), (r"இவர்தான்", "இவருதான்"), (r"அவள்தான்", "அவதான்"),
    (r"அவன்தான்", "அவன்தான்"), (r"அவர் தான்", "அவருதான்"), (r"இங்கு தான்", "இங்கதான்"), (r"இங்க தான்", "இங்கதான்"),
    (r"அங்கு தான்", "அங்கதான்"), (r"நான்தான்", "நான்தான்"), (r"வந்தோம்", "வந்தோம்"), (r"இருக்கிறீர்களா", "இருக்கீங்களா"),
    (r"புரிகிறதா", "புரியுதா"), (r"புரிந்ததா", "புரிஞ்சுதா"), (r"புரிந்தது", "புரிஞ்சுது"), (r"தெரியுமா", "தெரியுமா"),
    (r"கொள்ளுங்கள்", "கோங்க"), (r"கொண்டு", "கிட்டு"), (r"விட்டார்கள்", "விட்டாங்க"), (r"விட்டான்", "விட்டான்"),
    (r"அவர்களுக்கு", "அவங்களுக்கு"), (r"அவர்களை", "அவங்கள"), (r"அவர்களின்", "அவங்களோட"), (r"அவர்களது", "அவங்களோட"),
    (r"நம்முடைய", "நம்மளோட"), (r"உங்களுடைய", "உங்களோட"), (r"அவனுடைய", "அவனோட"), (r"நம்மை", "நம்மள"),
    (r"ன்\s+என்று(?![\u0B80-\u0BFF])", "ன்னு"), (r"ம்\s+என்று(?![\u0B80-\u0BFF])", "ம்னு"),
    (r"\s+என்று(?![\u0B80-\u0BFF])", "ன்னு"), (r"ஒன்று", "ஒண்ணு"),
    (r"சென்றிரு", "போயிரு"), (r"சென்றுவிட", "போயிட"),
    (r"அதனால் தான்", "அதனாலதான்"), (r"அதனால்தான்", "அதனாலதான்"), (r"இதனால்", "இதனால"), (r"அதனால்", "அதனால"),
    (r"தெரிகிறது", "தெரியுது"), (r"புரிகிறது", "புரியுது"), (r"தெரிகிறேன்", "தெரியுறேன்"),
    (r"வந்திருக்கிறோம்", "வந்திருக்கோம்"), (r"இருக்கிறோம்", "இருக்கோம்"), (r"கின்றது", "குது"), (r"கின்ற", "கிற"),
    (r"நாங்கள்", "நாங்க"), (r"\bநாம்(?![\u0B80-\u0BFF])", "நாம"), (r"மிகவும்", "ரொம்ப"), (r"தயவுசெய்து", "ப்ளீஸ்"),
    (r"நிச்சயமாக", "கண்டிப்பா"), (r"ஆமாம்", "ஆமா"), (r"உண்மையில்", "உண்மையா"), (r"அல்லது", "இல்லன்னா"),
    (r"ஏனென்றால்", "ஏன்னா"), (r"இருப்பினும்", "இருந்தாலும்"), (r"எனினும்", "இருந்தாலும்"), (r"ஆகவே", "அதனால"),
    (r"என்னிடம்", "என்கிட்ட"), (r"உன்னிடம்", "உன்கிட்ட"), (r"அவனிடம்", "அவன்கிட்ட"), (r"அவரிடம்", "அவர்கிட்ட"),
    (r"அவளிடம்", "அவகிட்ட"), (r"உங்களிடம்", "உங்ககிட்ட"), (r"நம்மிடம்", "நம்மகிட்ட"), (r"பற்றி", "பத்தி"),
    (r"அங்கு", "அங்க"), (r"இங்கு", "இங்க"), (r"எங்கு", "எங்க"), (r"இன்று", "இன்னைக்கு"), (r"நேற்று", "நேத்து"),
    (r"இவ்வளவு", "இவ்ளோ"), (r"அவ்வளவு", "அவ்ளோ"), (r"எவ்வளவு", "எவ்ளோ"), (r"ஒன்றும்", "ஒண்ணும்"),
    (r"இரண்டு", "ரெண்டு"), (r"மூன்று", "மூணு"), (r"நான்கு", "நாலு"), (r"ஐந்து", "அஞ்சு"),
    (r"சென்றேன்", "போனேன்"), (r"சென்றோம்", "போனோம்"), (r"சென்றான்", "போனான்"), (r"சென்றாள்", "போனாள்"),
    (r"சென்றார்கள்", "போனாங்க"), (r"சென்றார்", "போனாரு"), (r"சென்று", "போய்"),
    (r"கூறினான்", "சொன்னான்"), (r"கூறினாள்", "சொன்னாள்"), (r"கூறினார்", "சொன்னாரு"), (r"கூறு", "சொல்லு"),
    (r"என்றான்", "சொன்னான்"), (r"என்றாள்", "சொன்னாள்"), (r"என்றார்", "சொன்னாரு"),
    (r"தேவையில்லை", "தேவையில்ல"), (r"ாமல்(?![\u0B80-\u0BFF])", "ாம"),
    (r"(?<=\u0BCD)(தால்|றால்|டால்)(?![\u0B80-\u0BFF])", lambda m: m.group(1)[:-2]),
    (r"ுங்கள்", "ுங்க"), (r"ீர்கள்", "ீங்க"), (r"ார்கள்", "ாங்க"),
    (r"வருகிறேன்", "வரேன்"), (r"வருகிறாய்", "வர்ற"), (r"வருகிறார்கள்", "வராங்க"), (r"வருகிறார்", "வராரு"),
    (r"வருகிறான்", "வரான்"), (r"வருகிறாள்", "வராள்"), (r"வருகிறது", "வருது"), (r"வருவேன்", "வருவேன்"),
    (r"போகிறேன்", "போறேன்"), (r"போகிறாய்", "போற"), (r"போகிறார்கள்", "போறாங்க"), (r"போகிறான்", "போறான்"),
    (r"போகிறது", "போகுது"), (r"செய்வேன்", "பண்ணுவேன்"), (r"செய்வாய்", "பண்ணுவ"), (r"செய்வோம்", "பண்ணுவோம்"),
    (r"செய்கிறேன்", "பண்றேன்"), (r"செய்கிறாய்", "பண்ற"), (r"செய்கிறார்கள்", "பண்றாங்க"), (r"செய்கிறான்", "பண்றான்"),
    (r"செய்யுங்கள்", "பண்ணுங்க"), (r"செய்யலாம்", "பண்ணலாம்"), (r"செய்யவில்லை", "பண்ணல"), (r"செய்ய", "பண்ண"),
    (r"செய்தேன்", "பண்ணேன்"), (r"செய்தாய்", "பண்ண"), (r"செய்தார்", "பண்ணாரு"), (r"செய்து", "பண்ணி"),
    (r"இருக்கிறது", "இருக்கு"), (r"இருக்கிறேன்", "இருக்கேன்"), (r"இருக்கிறாய்", "இருக்க"), (r"இருக்கிறார்கள்", "இருக்காங்க"),
    (r"இருக்கிறார்", "இருக்காரு"), (r"இருக்கிறான்", "இருக்கான்"), (r"இருக்கின்றன", "இருக்கு"),
    (r"சொல்கிறேன்", "சொல்றேன்"), (r"சொல்கிறாய்", "சொல்ற"), (r"சொல்கிறார்கள்", "சொல்றாங்க"), (r"சொல்கிறான்", "சொல்றான்"),
    (r"பார்க்கிறேன்", "பாக்குறேன்"), (r"பார்க்கிறாய்", "பாக்குற"), (r"பார்க்கிறார்கள்", "பாக்குறாங்க"),
    (r"தெரியவில்லை", "தெரியல"), (r"புரியவில்லை", "புரியல"), (r"முடியவில்லை", "முடியல"), (r"வேண்டாம்", "வேணாம்"),
    (r"வேண்டும்", "வேணும்"), (r"இல்லை", "இல்ல"), (r"ஆனால்", "ஆனா"), (r"ஆகையால்", "அதனால"), (r"எனவே", "அதனால"),
    (r"ஏனெனில்", "ஏன்னா"), (r"மற்றும்", "அப்புறம்"), (r"பிறகு", "அப்புறம்"), (r"இப்போது", "இப்போ"), (r"அப்போது", "அப்போ"),
    (r"எப்போது", "எப்போ"), (r"இங்கே", "இங்க"), (r"அங்கே", "அங்க"), (r"எங்கே", "எங்க"), (r"இன்னும்", "இன்னும்"),
    (r"நீங்கள்", "நீங்க"), (r"உங்கள்", "உங்க"), (r"எங்கள்", "எங்க"), (r"அவர்கள்", "அவங்க"), (r"இவர்கள்", "இவங்க"),
    (r"என்னுடைய", "என்னோட"), (r"உன்னுடைய", "உன்னோட"), (r"அவனுடைய", "அவனோட"), (r"அவளுடைய", "அவளோட"),
    (r"எப்படி இருக்கிறீர்கள்", "எப்படி இருக்கீங்க"),
    # if-clauses: வந்தால் -> வந்தா
    (r"(வந்த|போன|சொன்ன|பார்த்த|செய்த|பண்ணின|இருந்த|கேட்ட|கொடுத்த|சென்ற|தெரிந்த|முடிந்த|ஆன)ால்(?![\u0B80-\u0BFF])", r"\1ா"),
    (r"(இருக்க|போக|வர|செய்ய|பார்க்க|சொல்ல)ிறது", r"\1ுது"),
    (r"சென்ற", "போன"),
    (r"க்கிறது", "க்குது"), (r"க்கிற", "க்குற"),
    # generic present tense: ...கிறேன் -> ...றேன், ...கிறாய் -> ...ற, ...கிறார்கள் -> ...றாங்க
    (r"கிறார்கள்", "றாங்க"), (r"கிறேன்", "றேன்"), (r"கிறாய்", "ற"), (r"கிறான்", "றான்"), (r"கிறாள்", "றாள்"),
    (r"கிறார்", "றாரு"), (r"கிறோம்", "றோம்"), (r"கிறீர்கள்", "றீங்க"), (r"கிறது", "குது"),
    (r"வில்லை(?![\u0B80-\u0BFF])", "ல"),
]


_COLLOQ_EXTRA = [
    # accusative -ஐ is dropped in speech: என்னை -> என்ன, உன்னை -> உன்ன
    (r"என்னை(?![\u0B80-\u0BFF])", "என்ன"), (r"உன்னை(?![\u0B80-\u0BFF])", "உன்ன"),
    (r"அவனை(?![\u0B80-\u0BFF])", "அவன"), (r"அவளை(?![\u0B80-\u0BFF])", "அவள"),
    (r"உங்களை(?![\u0B80-\u0BFF])", "உங்கள"), (r"நம்மை(?![\u0B80-\u0BFF])", "நம்மள"),
    # nee-form questions: வந்தாயா -> வந்தியா
    (r"வந்தாயா", "வந்தியா"), (r"போனாயா", "போனியா"), (r"பார்த்தாயா", "பாத்தியா"), (r"சொன்னாயா", "சொன்னியா"),
    (r"கேட்டாயா", "கேட்டியா"), (r"செய்தாயா", "பண்ணியா"), (r"வந்தாய்", "வந்த"), (r"போனாய்", "போன"),
    (r"வந்தீர்களா", "வந்தீங்களா"), (r"வந்தீர்கள்", "வந்தீங்க"),
]
# a line must be DIRECT speech. Trailing 'என்று / அப்படின்னு' makes the actor sound like he is quoting someone.
_QUOTE_TAIL = re.compile(r"[\s,]+(என்று|அப்படின்னு|அப்படினு|என்றே|ன்னு)\s*(?=[.!?…\"']*$)")


def colloquial(text):
    text = _QUOTE_TAIL.sub("", text)
    for pat, rp in _COLLOQ_EXTRA:
        text = re.sub(pat, rp, text)
    for pat, rp in _COLLOQ:
        text = re.sub(pat, rp, text)
    return text


# innum 'pustaga Tamil' maadhiri irukkura varigalai kandupidikka
FORMAL_RE = re.compile(r"(ீர்கள்|ாயா|என்னை(?![\u0B80-\u0BFF])|உன்னை(?![\u0B80-\u0BFF])|கிறே|கிறா|கிறோ|கிறீ|கிறது|இங்கே|அங்கே|எங்கே|ங்கள்|ார்கள்|ன்றால்|தால்(?![\u0B80-\u0BFF])|"
                       r"வேண்டும்|இல்லை|ஆனால்|மிகவும்|செய்|கொள்கிறே|இயலும்|இயலாது|வேண்டியது|அவர்களை|உள்ளது|உள்ளன|அனைவ|அவ்வாறு|இவ்வாறு|"
                       r"எவ்வாறு|தாங்கள்|யாது|ஆகிய|கொண்டிருக்|ிருக்கின்ற|இருந்தார்கள்|சென்ற|கூறி|அவனுடைய|அவளுடைய|இன்று|நேற்று)")


def _read_script_text(path):
    """.txt/.json mattum illa, .docx / .html-layum irundhu text edukkum."""
    import zipfile, html as _html
    raw_b = open(path, "rb").read()
    if raw_b[:2] == b"PK":                                   # .docx (zip)
        try:
            xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8", "ignore")
            xml = re.sub(r"</w:p>", "\n", xml)
            return _html.unescape(re.sub(r"<[^>]+>", "", xml))
        except Exception:  # noqa
            pass
    txt = raw_b.decode("utf-8-sig", "ignore")
    if re.search(r"<(html|body|script|div)\b", txt[:5000], re.I):   # .html viewer page
        txt = _html.unescape(re.sub(r"<(script|style)[^>]*>|</(script|style)>", "\n", txt, flags=re.I))
    return txt


def _extract_script_parts(raw):
    """Pala JSON paguthi (30 nimisha video-ku 5-5 nimisham) / vettupatta JSON-ilum irundhu characters + lines edukkum."""
    dec = json.JSONDecoder()
    chars, lines, songs = {}, [], []
    i = 0
    while True:
        i = raw.find("{", i)
        if i < 0:
            break
        try:
            obj, end = dec.raw_decode(raw, i)
        except Exception:
            i += 1                                           # vettupatta/thappa object -> ullae poi thedu
            continue
        if not isinstance(obj, dict):
            i += 1
            continue
        if "lines" in obj or "characters" in obj:
            cin = obj.get("characters") or {}
            if isinstance(cin, dict):
                cin = [dict(v, id=v.get("id", k)) for k, v in cin.items() if isinstance(v, dict)]
            for c in cin:
                if isinstance(c, dict) and c.get("id"):
                    chars.setdefault(str(c["id"]), c)
            try:                                             # "part_start": 600 -> indha paguthi video-vil 600s-la thodangum
                off = ts_to_sec(obj.get("part_start", 0) or 0)
            except Exception:
                off = 0.0
            for sg in obj.get("songs") or []:
                if isinstance(sg, dict) and "start" in sg and "end" in sg:
                    try:
                        songs.append((ts_to_sec(sg["start"]) + off, ts_to_sec(sg["end"]) + off))
                    except Exception:
                        pass
            for ln in obj.get("lines") or []:
                if isinstance(ln, dict):
                    if off:
                        try:
                            ln = dict(ln, start=ts_to_sec(ln["start"]) + off, end=ts_to_sec(ln["end"]) + off)
                        except Exception:
                            continue
                    lines.append(ln)
            i = end
        elif "start" in obj and "end" in obj:
            lines.append(obj)
            i = end
        elif "id" in obj and "gender" in obj:
            chars.setdefault(str(obj["id"]), obj)
            i = end
        else:
            i += 1
    return chars, lines, songs


def _md_emotion(direction):
    d = direction or ""
    for emo, keys in (("shout", ("கூச்சல்", "கத்தி", "கத்த", "அலறல்")),
                      ("scared", ("பயம்", "நடுக்க", "மிரண்டு")),
                      ("angry", ("ஆவேச", "கோபம்", "கோபத்", "மிரட்டல்", "முறைப்பு", "கடுப்பு", "எரிச்சல்", "ஆத்திரம்")),
                      ("whisper", ("முணுமுணுப்பு", "கிசுகிசு", "மெல்லிய குரல்")),
                      ("sad", ("சோக", "வருத்த", "அழுகை", "கலக்கம்", "நெகிழ்ச்சி", "கண்ணீர்")),
                      ("happy", ("சிரிப்பு", "மகிழ்ச்சி", "உற்சாக", "சந்தோஷ")),
                      ("calm", ("நிதானம்", "அமைதி", "கம்பீரம்", "பவ்ய"))):
        if any(k in d for k in keys):
            return emo
    return "neutral"


def _md_char_traits(row_text):
    t = row_text
    gender = "female" if any(k in t for k in ("பெண்", "தங்கை", "அக்கா", "அம்மா", "பாட்டி")) else "male"
    age = "adult"
    if any(k in t for k in ("முதியவர்", "பெரியவர்", "தாத்தா")):
        age = "elder"
    elif any(k in t for k in ("இளம்", "இளைஞன்", "சுட்டி")):
        age = "young"
    elif any(k in t for k in ("சிறுவன்", "சிறுமி", "குழந்தை")):
        age = "child"
    pitch = "mid"
    if any(k in t for k in ("ஆழமான", "கனத்த", "பேஸ்", "கரகர")):
        pitch = "low"
    elif any(k in t for k in ("மெல்லிய", "சுட்டி", "கீச்")):
        pitch = "high"
    return gender, age, pitch


def _parse_markdown_script(raw):
    """Gemini-yin 'MM:SS - MM:SS | C3 (Klein) [emotion]: "vasanam"' vadivam (.md/.docx/.txt) -> characters + lines."""
    chars, lines, songs = {}, [], []
    hdr = re.compile(r"^(\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?)\s*[–—\-]+\s*(\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?)\s*\|\s*(.*)$")
    quotes = "\"“”„‟«»"
    scene_title, scene_desc = "", ""
    cur = None

    def flush():
        nonlocal cur
        if cur and cur["tamil"].strip():
            lines.append(cur)
        cur = None

    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.count("|") >= 3:         # character table row
            cells = [c.strip().replace("*", "") for c in stripped.strip("|").split("|")]
            m = re.search(r"\bC\d+\b", cells[0]) if cells else None
            if m and len(cells) >= 2:
                cid = m.group(0)
                row = " ".join(cells[1:])
                g, a, pch = _md_char_traits(row)
                chars[cid] = {"id": cid, "gender": g, "age": a, "pitch": pch,
                              "tone": " / ".join(c for c in cells[2:] if c)[:120] or cells[1], "look": cells[1]}
            continue
        clean = re.sub(r"^[\s>*\-•]+", "", stripped).replace("**", "").strip()
        m = hdr.match(clean)
        if m:
            flush()
            rest = m.group(3)
            qpos = [rest.find(q) for q in quotes if rest.find(q) >= 0]
            text = ""
            if qpos:
                k = min(qpos)
                rest, text = rest[:k], rest[k:]
            spk = re.search(r"\bC\d+\b", rest)
            if not spk:
                if re.search(r"பாடல்|பாட்டு|song", rest, re.I):          # "MM:SS - MM:SS | பாடல்" -> paattu idam
                    songs.append((m.group(1), m.group(2)))
                cur = None
                continue
            dm = re.findall(r"\[([^\]]*)\]", rest)
            direction = " ".join(dm)
            nm = re.search(r"\(([^)]*)\)", rest)
            cur = {"start": m.group(1), "end": m.group(2), "speaker": spk.group(0),
                   "tamil": text.strip(quotes + " :"), "emotion": _md_emotion(direction),
                   "scene": " | ".join(x for x in (scene_title, scene_desc, direction) if x)[:300]}
            if nm and spk.group(0) not in chars:
                chars[spk.group(0)] = {"id": spk.group(0), "gender": "male", "age": "adult", "pitch": "mid",
                                       "tone": nm.group(1), "look": nm.group(1)}
            continue
        rm = re.match(r"^(?:\d+[.)]\s*)?(C\d+)\s*[-–—]\s*(.*?)\s*:\s*(.*)$", clean)   # "1. **C0 - Narrator:** kural vivaram"
        if rm and cur is None:
            cid, nm_, desc_ = rm.group(1), rm.group(2).strip(), rm.group(3).strip()
            g, a, pch = _md_char_traits(nm_ + " " + desc_)
            chars[cid] = {"id": cid, "gender": g, "age": a, "pitch": pch,
                          "tone": (desc_ or nm_)[:120], "look": nm_}
            continue
        if not clean or clean.startswith("---") or clean.startswith("#"):
            if clean.startswith("#"):
                flush()
                scene_title, scene_desc = clean.lstrip("# ").strip(), ""
            elif not clean:
                flush()
            continue
        mm = re.match(r"^\(?\s*காட்சி\s*:\s*(.*?)\)?$", clean)
        if mm:
            flush()
            scene_desc = mm.group(1)
            continue
        if cur is not None:                                              # vasanam adutha varigalil thodarndhaal
            cur["tamil"] = (cur["tamil"] + " " + clean.strip(quotes + " ")).strip()
    flush()
    return chars, lines, songs


def load_external_script(path):
    """Gemini app-la nee eluthina script (JSON / pala paguthi / .txt / .docx)-a bot-oda format-ku maathum."""
    raw = _read_script_text(path)
    chars_in, raw_lines, raw_songs = _extract_script_parts(raw)
    md_mode = False
    if not raw_lines:                                  # JSON illa -> 'MM:SS - MM:SS | C1 (..) [..]: "..."' vadivam-a try pannum
        md_chars, md_lines, md_songs = _parse_markdown_script(raw)
        if md_lines:
            chars_in, raw_lines, md_mode, raw_songs = md_chars, md_lines, True, md_songs
    data = {"lines": raw_lines}
    lines = []
    for ln in data.get("lines") or []:
        try:
            st, en = ts_to_sec(ln["start"]), ts_to_sec(ln["end"])
        except Exception:
            continue
        tamil = str(ln.get("tamil", "")).strip()
        if en <= st or not tamil:
            continue
        lines.append({"start": round(st, 2), "end": round(en, 2),
                      "speaker": str(ln.get("speaker", "C1")),
                      "original": str(ln.get("original", "")),
                      "english": str(ln.get("english", "")),
                      "tamil": tamil,
                      "to": str(ln.get("to", "")), "scene": str(ln.get("scene", "")),
                      "emotion": str(ln.get("emotion", "neutral")) or "neutral"})
    if not lines:
        raise ValueError("script-la 'lines' onnum illa (start, end, speaker, tamil venum)")
    lines.sort(key=lambda x: x["start"])
    seen, uniq = set(), []
    for l in lines:                                          # rendu paguthi overlap aanaa irukkura dupe varigalai neekkum
        k = (l["start"], l["end"], l["speaker"])
        if k not in seen:
            seen.add(k)
            uniq.append(l)
    lines = uniq
    chars = {}
    for sp in {l["speaker"] for l in lines}:
        c = dict(chars_in.get(sp, {}))
        chars[sp] = {"id": sp, "gender": c.get("gender", "male"), "age": c.get("age", "adult"),
                     "pitch": c.get("pitch", "mid"), "tone": c.get("tone", "neutral"),
                     "look": c.get("look", "")}
    if md_mode:                                        # script-la Tamil already per-character slang-la irukku -> thirumba maatha vendaam
        for l in lines:
            l["original"] = l["tamil"]
            l["md"] = True                             # 'original' unmaiyaana asal pechu illai (OmniVoice ref text-ku use panna koodaadhu)
    songs_out = []
    for a_, b_ in raw_songs:
        try:
            a_, b_ = ts_to_sec(a_), ts_to_sec(b_)
            if b_ > a_:
                songs_out.append([round(a_, 2), round(b_, 2)])
        except Exception:
            pass
    return {"characters": chars, "lines": lines, "tamil_done": md_mode, "external": True, "songs": songs_out}



# ------------------- English subtitle-first mode (SUB_FIRST) -------------------
SUB_POLISH = os.environ.get("SUB_POLISH", "1") != "0"        # subtitle mode-lum muzhu "pechu nadai" polish pass
SCRIPT_SOURCE = os.environ.get("SCRIPT_SOURCE", "audio").lower()   # audio (default): asal KURALAI kettu script (emotion / yaar pesuraanga sariyaa); subtitle: pazhaya subtitle-first
SUB_CROSSCHECK = os.environ.get("SUB_CROSSCHECK", "1") != "0"      # audio script-ku subtitle-a 'sariyaana artham' hint-aa + audio-la miss aana varigalukku gap-fill-aa use pannum
MEANING_CHECK = os.environ.get("MEANING_CHECK", "1") != "0"        # kadaisiyaa ovvoru Tamil variyum asal artham-oda othukkudhaanu check panni thappaanadhai sari seyyum
GEMINI_SEED = int(os.environ.get("GEMINI_SEED", "7"))              # orey input-ku orey output (ovvoru thadavaiyum vera artham varaadhu)
GEMINI_MAX_TEMP = float(os.environ.get("GEMINI_MAX_TEMP", "0.3"))
SUB_FIRST = os.environ.get("SUB_FIRST", "1") != "0"        # input-la English subtitle irundhaa adhaiye script-aa edukkum (transcribe / gap-fill thevai illa)
KEEP_ORIG_SUBS = os.environ.get("KEEP_ORIG_SUBS", "1") != "0"   # asal (English) subtitle track-a output-lum vechukkum
_TEXT_SUB = ("subrip", "ass", "ssa", "mov_text", "webvtt", "text")
_STYLE_BLOCK = SCRIPT_PROMPT[SCRIPT_PROMPT.index("Tamil style (VERY IMPORTANT)"): SCRIPT_PROMPT.index("Speakers:")]

SUB_SCRIPT_PROMPT = """You are a professional dubbing scriptwriter for Tamil movies and web series. Watch and listen to this video clip.

Below are the ORIGINAL English subtitles of this clip with their exact timing. The text and timing are CORRECT: do NOT add, remove,
merge, split or retime any line. For EVERY subtitle id decide who speaks it (use the video: who is on screen, who is talking, and the voices),
the emotion, who it is said to, and write the Tamil dubbing line.

""" + _STYLE_BLOCK + """
TIME FIT: each item has "sec" and "max_chars". The Tamil MUST be at most max_chars characters (spoken in "sec" seconds at a relaxed speed);
if longer the actor has to rush and sounds like reciting. Cut words, keep the meaning and attitude. Use prev/next only to understand the scene.
EMOTION: judge from the video (face, body, situation) AND the voice, per line.

Speakers: use stable IDs like C1, C2, C3. The same person must ALWAYS get the same ID.
{roster}

SUBTITLES (id, sec, max_chars, en):
{items}

Return ONLY JSON:
{{
 "characters": [ {{"id":"C1","gender":"male|female","age":"child|young|adult|elder","pitch":"low|mid|high",
                   "tone":"short English description of voice/personality",
                   "look":"short English note: face/hair/clothes/role so the same person is recognised in later clips","is_new":true}} ],
 "lines": [ {{"id":0,"speaker":"C1","tamil":"colloquial Tamil","to":"who they are talking to and relation, e.g. 'C2 (friend)'",
              "scene":"very short English note","emotion":"neutral|angry|sad|happy|scared|whisper|shout|calm"}} ]
}}
Every id exactly once. Only list characters that appear in this clip in "characters"."""


SUB_PREFER = os.environ.get("SUB_PREFER", "ta").lower()          # ta -> Tamil subtitle irundhaa adhaiye script-aa edukkum (mozhi peyarkka thevai illa); en -> English
SUB_TA_POLISH = os.environ.get("SUB_TA_POLISH", "0") != "0"      # 1 -> Tamil subtitle-aiyum Gemini-ya pechu nadaikku maatha vechchu

SUB_TA_PROMPT = """You are a dubbing director for Tamil movies and web series. Watch and listen to this video clip.

Below are the Tamil subtitle lines of this clip (they ARE the dubbing script) with exact timing, sometimes with the English meaning ("en") for context.
Do NOT rewrite, add, remove, merge, split or retime any line. For EVERY id decide only: who speaks it (use the video: who is on screen, who is
talking, and the voices), the emotion (from face, body, situation AND the voice), who it is said to, and a very short scene note.

Speakers: use stable IDs like C1, C2, C3. The same person must ALWAYS get the same ID.
{roster}

SUBTITLES (id, sec, ta, en):
{items}

Return ONLY JSON:
{{
 "characters": [ {{"id":"C1","gender":"male|female","age":"child|young|adult|elder","pitch":"low|mid|high",
                   "tone":"short English description of voice/personality",
                   "look":"short English note: face/hair/clothes/role so the same person is recognised in later clips","is_new":true}} ],
 "lines": [ {{"id":0,"speaker":"C1","to":"who they are talking to, e.g. 'C2 (friend)'","scene":"very short English note",
              "emotion":"neutral|angry|sad|happy|scared|whisper|shout|calm"}} ]
}}
Every id exactly once. Only list characters that appear in this clip in "characters"."""


def _clean_sub_text(t):
    t = re.sub(r"\{\\[^}]*\}", "", t)                       # ASS {\an8}
    t = re.sub(r"<[^>]+>", "", t).replace("\\N", "\n").replace("\\n", "\n")
    t = re.sub(r"&nbsp;", " ", t)
    return t.strip()


def parse_srt_text(raw):
    """SRT text -> [{start,end,text}] (music / sound-effect / paattu varigal neekki, '- A / - B' dialogue-a pirikkum)."""
    items = []
    for blk in re.split(r"\n\s*\n", raw.replace("\r", "").strip()):
        rows = [r for r in blk.split("\n") if r.strip()]
        k = next((i for i, r in enumerate(rows) if "-->" in r), None)
        if k is None:
            continue
        m = re.match(r"\s*(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", rows[k])
        if not m:
            continue
        g = [int(x) for x in m.groups()]
        st = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / (10 ** len(m.group(4)))
        en = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / (10 ** len(m.group(8)))
        txt_rows = [_clean_sub_text(r) for r in rows[k + 1:]]
        txt_rows = [r for r in txt_rows if r]
        if not txt_rows or en - st < 0.25:
            continue
        parts, cur = [], []
        for r in txt_rows:                                   # '- Hi' / '- Hello' = rendu per
            if re.match(r"^[-–—]\s*\S", r) and cur:
                parts.append(" ".join(cur)); cur = []
            cur.append(re.sub(r"^[-–—]\s*", "", r))
        if cur:
            parts.append(" ".join(cur))
        parts = [re.sub(r"\s+", " ", x).strip() for x in parts]
        keep = []
        for x in parts:
            if not x or "♪" in x or "♫" in x:
                continue
            if re.fullmatch(r"[\[\(][^\]\)]*[\]\)]\s*[:.]?", x):    # [door slams] (sighs)
                continue
            x = re.sub(r"^[\[\(][^\]\)]*[\]\)]\s*", "", x).strip()    # [Man] Hello -> Hello
            x = re.sub(r"^[A-Z][A-Z .]{1,20}:\s*", "", x).strip()     # MAN: Hello
            if x:
                keep.append(x)
        if not keep:
            continue
        tot = sum(len(x) for x in keep) or 1
        t0 = st
        for x in keep:
            d = (en - st) * len(x) / tot
            items.append({"start": round(t0, 2), "end": round(t0 + d, 2), "text": x})
            t0 += d
    items.sort(key=lambda x: x["start"])
    out = []
    for it in items:
        if out and out[-1]["text"] == it["text"] and it["start"] - out[-1]["end"] < 0.3:
            out[-1]["end"] = it["end"]
            continue
        out.append(it)
    return out


_EN_WORDS = set("the you i to a and is it that of me what in this we for do not no on are your my be have with but he she they was so just "
                "can will don't it's i'm you're yes oh ok well now here there if how why who where get go know see".split())


def _english_ratio(texts):
    toks = re.findall(r"[a-zA-Z']+", " ".join(texts).lower())
    return (sum(t in _EN_WORDS for t in toks) / len(toks)) if len(toks) >= 8 else 0.0


def _tamil_ratio(texts):
    t = "".join(texts)
    letters = [c for c in t if c.isalpha()]
    return (sum(1 for c in letters if "\u0B80" <= c <= "\u0BFF") / len(letters)) if letters else 0.0


def find_input_subs(video):
    """Pala subtitle track irundhaalum EDHU Tamil / EDHU English-nu ULLE padichu kandupidikkum (label thappaa irundhaalum).
    -> {"ta": (label, items) | None, "en": (label, items) | None}"""
    out = {"ta": None, "en": None}
    try:
        tracks = []                                           # (label, items, bonus)
        side = [f for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(video)), "*.srt")) if "dubbed" not in os.path.basename(f)]
        for f_ in sorted(side):
            tracks.append((f"file {os.path.basename(f_)}", parse_srt_text(open(f_, encoding="utf-8", errors="ignore").read()), 3))
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries",
                            "stream=index,codec_name:stream_tags=language,title", "-of", "json", video], capture_output=True, text=True)
        want = os.environ.get("SUB_STREAM", "").strip()
        for st_ in json.loads(r.stdout or "{}").get("streams", []):
            if st_.get("codec_name") not in _TEXT_SUB:
                continue
            tg = {k.lower(): str(v).lower() for k, v in (st_.get("tags") or {}).items()}
            lang, title = tg.get("language", ""), tg.get("title", "")
            idx = st_["index"]
            if want and str(idx) != want:
                continue
            tmp = os.path.join(WORK, f"input_subs_{idx}.srt")
            rr = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-map", f"0:{idx}", "-f", "srt", tmp], capture_output=True)
            if rr.returncode != 0 or not os.path.exists(tmp):
                continue
            it = parse_srt_text(open(tmp, encoding="utf-8", errors="ignore").read())
            bonus = 2 if (lang in ("eng", "en", "tam", "ta") or "english" in title or "tamil" in title) else 0
            if re.search(r"sign|song|forced|karaoke|lyric|commentary", title):
                bonus -= 5                                    # 'Signs & Songs' / forced track = dialogue illa
            tracks.append((f"#{idx} {lang or '-'} '{title}'", it, bonus))
        best = {"ta": [], "en": []}
        for lab, it, bonus in tracks:
            texts = [x["text"] for x in it]
            tr, er = _tamil_ratio(texts), _english_ratio(texts)
            print(f"  subtitle track {lab}: {len(it)} varigal, Tamil {tr:.2f}, English {er:.2f}")
            if len(it) < 3:
                continue
            if tr >= 0.5:
                best["ta"].append((bonus * 100 + len(it), lab, it))
            elif er >= 0.22:                                  # UNMAIYAANA English content
                best["en"].append((bonus * 100 + len(it), lab, it))
        for k in ("ta", "en"):
            if best[k]:
                _, lab, it = sorted(best[k], key=lambda g: -g[0])[0]
                out[k] = (lab, it)
                print(f"  ✅ {k.upper()} subtitle: {lab} ({len(it)} varigal)")
    except Exception as e:  # noqa
        print("  subtitle read fail:", str(e)[:120])
    return out


def _run_sub_clip_once(clip, off, chars, items, lang="en", use_video=True):
    f = upload_wait(clip) if use_video else None
    roster = ""
    if chars:
        roster = ("Characters already known from earlier clips. The SAME person must ALWAYS keep the SAME id. Match by face, "
                  "clothes/look, voice and role. Create a NEW id ONLY for a person who clearly never appeared before:\n"
                  + json.dumps(chars, ensure_ascii=False))
    rows = []
    for i, it in enumerate(items):
        sec = it["end"] - it["start"]
        if lang == "ta":
            rows.append({"id": i, "sec": round(sec, 1), "ta": it["text"], "en": it.get("en", "")})
        else:
            rows.append({"id": i, "sec": round(sec, 1), "max_chars": max(6, int(sec * 11)), "en": it["text"],
                         "prev": items[i - 1]["text"] if i else "", "next": items[i + 1]["text"] if i + 1 < len(items) else ""})
    prompt = (SUB_TA_PROMPT if lang == "ta" else SUB_SCRIPT_PROMPT).format(roster=roster, items=json.dumps(rows, ensure_ascii=False))
    resp = gen([f, prompt] if use_video else [prompt], types.GenerateContentConfig(response_mime_type="application/json", temperature=0.5), what="script")
    if f is not None:
        try:
            client.files.delete(name=f.name)
        except Exception:  # noqa
            pass
    data = parse_json(resp.text)
    for c in data.get("characters", []):
        if "id" in c:
            chars.setdefault(c["id"], {k: v for k, v in c.items() if k != "is_new"})
    got = {}
    for ln in data.get("lines", []):
        try:
            got[int(ln["id"])] = ln
        except Exception:  # noqa
            continue
    return got


def run_sub_clip(clip, off, chars, items, lang="en", use_video=True):
    for _ in range(max(1, len(KEYS)) * 2):
        try:
            return _run_sub_clip_once(clip, off, chars, items, lang, use_video)
        except KeyRotated:
            continue
    raise RuntimeError("ellaa Gemini key-um quota theernthuchu")


def script_from_subs(video, subs, lang="en", en_items=None):
    """English subtitle (text + neram sari) + video -> ORE Gemini call-la speaker / emotion / Tamil."""
    proxy = make_proxy(video)
    total = duration(proxy)
    step = CHUNK_MIN * 60
    chars, lines = {}, []
    n = max(1, int(np.ceil(total / step)))
    for i in range(n):
        off = i * step
        check_cancel()
        items = [dict(it, start=it["start"] - off, end=it["end"] - off) for it in subs if off <= it["start"] < off + step]
        if lang == "ta" and en_items:                         # English track-um irundhaa scene purinjukka (emotion / yaarukku) udhavum
            for it in items:
                ov = max(en_items, key=lambda e: min(e["end"], it["end"] + off) - max(e["start"], it["start"] + off))
                if min(ov["end"], it["end"] + off) - max(ov["start"], it["start"] + off) > 0.2:
                    it["en"] = ov["text"]
        if not items:
            continue
        _P(f"📝 Subtitle-ல இருந்து script (பகுதி {i + 1}/{n})", 30 + 20 * i / n)
        clip = os.path.join(WORK, f"chunk_{i}.mp4")
        cut_clip(proxy, off, step, clip)
        got = {}
        for attempt in range(3):
            check_cancel()
            try:
                got = run_sub_clip(clip, off, chars, items, lang)
                key_ = "speaker" if lang == "ta" else "tamil"
                missing = [k for k in range(len(items)) if not str(got.get(k, {}).get(key_, "")).strip()]
                if not missing:
                    break
                print(f"  chunk {i + 1}: {len(missing)} varigal Tamil illa (try {attempt + 1}/3)")
            except Exception as e:  # noqa
                REPORT["script_err"] = str(e)[:160]
                print(f"  chunk {i + 1} fail (try {attempt + 1}/3): {str(e)[:150]}")
                time.sleep(5)
        key0_ = "speaker" if lang == "ta" else "tamil"
        if any(not str(got.get(k, {}).get(key0_, "")).strip() for k in range(len(items))):
            try:                                          # video upload / video call fail aanaalum: text mattum anuppi marubadi
                print(f"  chunk {i + 1}: video illaama text-only try...")
                got2 = run_sub_clip(clip, off, chars, items, lang, use_video=False)
                for k_, v_ in got2.items():
                    if not str(got.get(k_, {}).get(key0_, "")).strip():
                        got[k_] = v_
            except Exception as e:  # noqa
                REPORT["script_err"] = str(e)[:160]
                print(f"  chunk {i + 1} text-only fail: {str(e)[:150]}")
        for k, it in enumerate(items):
            g = got.get(k) or {}
            tamil = it["text"] if lang == "ta" else (str(g.get("tamil", "")).strip() or "[[TR]]")
            lines.append({"start": round(it["start"] + off, 2), "end": round(it["end"] + off, 2),
                          "speaker": str(g.get("speaker", "C1")), "original": "", "english": it.get("en", "") if lang == "ta" else it["text"],
                          "tamil": tamil, "to": g.get("to", ""), "scene": g.get("scene", ""),
                          "emotion": g.get("emotion", "neutral") or "neutral"})
    lines.sort(key=lambda x: x["start"])
    lines = fill_tamil_placeholders(lines)
    voc = os.path.join(WORK, "vocals.wav")
    if os.path.exists(voc):
        try:
            n_moved = snap_lines(lines, speech_segments(speech_mask(voc)))
            print(f"  {n_moved} varigal asal kural neram-ku nagarthappattana")
        except Exception as e:  # noqa
            print("  snap fail:", str(e)[:150])
    for sp in {l["speaker"] for l in lines}:
        chars.setdefault(sp, {"id": sp, "gender": "male", "age": "adult", "pitch": "mid", "tone": "neutral"})
    if lang == "ta" and not SUB_TA_POLISH:                   # Tamil subtitle = asal script; mozhi peyarkka / polish thevai illa
        for ln in lines:
            ln["tamil"] = colloquial(ln["tamil"])
        out = {"characters": chars, "lines": lines, "tamil_done": True, "sub_source": True}
        json.dump(out, open(os.path.join(WORK, "script.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"  {len(lines)} varigal (Tamil subtitle-la irundhu), {len(chars)} characters")
        return out
    if SUB_POLISH or lang == "ta":                           # subtitle-la irundhu vandha Tamil 'padikkura' maadhiri irukkum -> muzhu polish
        _P("📝 தமிழை பேச்சு நடைக்கு மாத்துறேன்...", 46)
        polish(lines, chars)
    for ln in lines:
        ln["tamil"] = colloquial(ln["tamil"])
    still = [ln for ln in lines if FORMAL_RE.search(ln["tamil"])]
    if still:
        print(f"  {len(still)} varigal innum formal -> strict polish")
        polish(still, chars, strict=True)
        for ln in still:
            ln["tamil"] = colloquial(ln["tamil"])
    out = {"characters": chars, "lines": lines, "tamil_done": True, "sub_source": True}
    json.dump(out, open(os.path.join(WORK, "script.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  {len(lines)} varigal (English subtitle-la irundhu), {len(chars)} characters")
    return out


_NOISE_SUB = re.compile(r"^\W*(?:[♪♫♬]|\[[^\]]*\]|\([^)]*\)|\*[^*]*\*)\W*$")


def _sub_clean(t):
    t = re.sub(r"<[^>]+>|\{[^}]*\}", " ", str(t))
    t = re.sub(r"\[[^\]]*\]|♪+|♫+", " ", t)
    return re.sub(r"\s+", " ", t).strip(" -")


def sub_crosscheck(video, lines, chars):
    """Audio-la irundhu eduththa script-ku: (1) overlap aagura subtitle text-a 'sub' hint-aa attach (artham correct-a irukka)
    (2) audio-la miss aana subtitle varigalai Gemini-la Tamil aakki serkkum."""
    found = find_input_subs(video)
    src = found["en"] or found["ta"]
    if not src:
        return lines
    lab, items = src
    is_en = bool(found["en"])
    used, miss = 0, []
    for it in items:
        txt = _sub_clean(it["text"])
        if not txt or re.search(r"[♪♫♬]", str(it["text"])) or _NOISE_SUB.match(str(it["text"]).strip()) or len(_norm_chars(txt)) < 2:
            continue
        best, bo = None, 0.0
        for ln in lines:
            ov = min(ln["end"], it["end"]) - max(ln["start"], it["start"])
            if ov > bo:
                best, bo = ln, ov
        if best is not None and bo >= 0.25:
            best["sub"] = (best.get("sub", "") + " " + txt).strip() if txt not in best.get("sub", "") else best["sub"]
            used += 1
        else:
            miss.append((it, txt))
    print(f"  subtitle cross-check: {used} subtitle varigal audio-oda match, {len(miss)} audio-la miss")
    REPORT["sub_hint"] = used
    if not miss:
        return lines
    ids = sorted(chars.keys())
    added = 0
    B = 25
    for i in range(0, len(miss), B):
        batch = miss[i:i + B]
        pay = []
        for k, (it, txt) in enumerate(batch):
            prev_ = max((l for l in lines if l["end"] <= it["start"] + 0.2), key=lambda l: l["end"], default=None)
            nxt_ = min((l for l in lines if l["start"] >= it["end"] - 0.2), key=lambda l: l["start"], default=None)
            pay.append({"id": k, "sub": txt, "sec": round(it["end"] - it["start"], 1),
                        "prev": (prev_ or {}).get("tamil", ""), "next": (nxt_ or {}).get("tamil", ""),
                        "prev_speaker": (prev_ or {}).get("speaker", ""), "next_speaker": (nxt_ or {}).get("speaker", "")})
        prompt = (f"You are a Tamil dubbing writer. These subtitle lines were NOT caught by the audio transcript. For each, give the casual spoken "
                  f"Tamil dub line (Tamil script, same meaning, short, speakable in 'sec' seconds), the most likely speaker id from {ids} "
                  f"(use prev_speaker/next_speaker as hints) and the emotion (neutral|angry|sad|happy|scared|whisper|shout|calm). "
                  f"Keep every fact; do not add anything. Subtitle language: {'English' if is_en else 'Tamil'}.\n"
                  f"Return ONLY JSON: {{\"lines\":[{{\"id\":0,\"tamil\":\"...\",\"speaker\":\"C1\",\"emotion\":\"neutral\"}}]}}\n\nINPUT:\n"
                  + json.dumps(pay, ensure_ascii=False))
        try:
            resp = gen(prompt, types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2), what="sub-gap")
            for r_ in parse_json(resp.text).get("lines", []):
                k = int(r_["id"])
                t = str(r_.get("tamil", "")).strip()
                if not (0 <= k < len(batch)) or not t or not in_script(t, LANGS["ta"]["rng"]):
                    continue
                it, txt = batch[k]
                sp = r_.get("speaker") if r_.get("speaker") in chars else (ids[0] if ids else "C1")
                lines.append({"start": round(it["start"], 2), "end": round(it["end"], 2), "speaker": sp, "original": txt,
                              "english": txt if is_en else "", "tamil": t, "to": "", "scene": "",
                              "emotion": r_.get("emotion", "neutral"), "sub": txt, "from_sub": True})
                added += 1
        except Exception as e:  # noqa
            print("  subtitle gap-fill fail:", str(e)[:150])
    lines.sort(key=lambda x: x["start"])
    REPORT["sub_added"] = added
    print(f"  subtitle-la irundhu {added} miss aana varigal serthom")
    return lines


MEANING_PROMPT = """You are a strict Tamil dubbing editor. For each item, check whether the Tamil line "ta" carries EXACTLY the same meaning as what the character said.
Evidence you have: "src" (original words heard in the audio), "en" (English meaning from the audio), "sub" (the official subtitle for that moment - use it to
resolve mis-heard words and to pick the CORRECT meaning when a phrase has several possible meanings), plus emotion / scene / neighbouring lines.
Check: facts, names, numbers, negation (not / never), question vs statement, who does what to whom, politeness level, attitude / emotion.
Return ONLY the items whose Tamil is WRONG, adds something, drops something or has a different meaning. For each give a corrected line in the same casual
SPOKEN Tamil register (Tamil script, direct speech, no "...என்று" ending, similar length - at most "max_chars" characters).
Do NOT touch lines that are already right. Do not rewrite for style only.
Return ONLY JSON: {{"fix":[{{"id":0,"tamil":"corrected line","why":"very short English reason"}}]}}  (empty list if everything is fine)

INPUT:
{items}"""


def meaning_check(lines, chars):
    """Polish-ukku appuram: ovvoru Tamil vari-yum asal artham (audio text + subtitle)-oda othukkudhaanu paarkkum; thappaanadhai maatthum."""
    idx, items = [], []
    for n, ln in enumerate(lines):
        t = str(ln.get("tamil", "")).strip()
        ref = (ln.get("english") or "") + (ln.get("original") or "") + (ln.get("sub") or "")
        if not t or not ref.strip():
            continue
        idx.append(n)
        items.append({"id": len(items), "src": ln.get("original", ""), "en": ln.get("english", ""), "sub": ln.get("sub", ""),
                      "emotion": ln.get("emotion", "neutral"), "scene": ln.get("scene", ""), "to": ln.get("to", ""),
                      "ta": t, "max_chars": max(8, int(max(t.__len__(), (ln["end"] - ln["start"]) * 11) * 1.15)),
                      "prev": lines[n - 1].get("tamil", "") if n > 0 else "", "next": lines[n + 1].get("tamil", "") if n + 1 < len(lines) else ""})
    fixed = 0
    B = 25
    for i in range(0, len(items), B):
        batch = items[i:i + B]
        try:
            resp = gen(MEANING_PROMPT.format(items=json.dumps(batch, ensure_ascii=False)),
                       types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0), what="meaning")
            for r_ in parse_json(resp.text).get("fix", []):
                k = int(r_["id"])
                t = str(r_.get("tamil", "")).strip()
                if not (0 <= k < len(batch)) or not t:
                    continue
                ln = lines[idx[i + k]]
                if len(t) > len(ln["tamil"]) * 1.6 + 10 or (ln["tamil"] == t):
                    continue
                if not in_script(t, LANGS["ta"]["rng"]):
                    continue
                print(f"  artham sari: [{ln['tamil']}] -> [{t}]  ({str(r_.get('why', ''))[:60]})")
                ln["tamil_before_check"] = ln["tamil"]
                ln["tamil"] = colloquial(t)
                fixed += 1
        except Exception as e:  # noqa
            print("  meaning check fail (skip):", str(e)[:150])
    REPORT["meaning_fixed"] = fixed
    print(f"  meaning check: {fixed}/{len(items)} varigal artham sari seyyappattana")


def step_script(video):
    SONGS[:] = []                                       # munnaadi job-oda paattu idangal maraiyatum
    script_path = os.path.join(WORK, "script.json")
    if os.path.exists(script_path):
        print("[2] script.json cache irukku, skip")
        cached = json.load(open(script_path, encoding="utf-8"))
        SONGS[:] = [(float(a_), float(b_)) for a_, b_ in cached.get("songs", [])]
        if SONGS:
            print(f"  paattu idangal: {len(SONGS)} (asal paattu appadiyae irukkum)")
        voc_ = os.path.join(WORK, "vocals.wav")
        if cached.get("external") and not cached.get("snapped") and os.path.exists(voc_):
            try:                                   # unga script-oda neram-a asal kural neram-ku othukkum
                n_moved = snap_lines(cached["lines"], speech_segments(speech_mask(voc_)))
                print(f"  external script: {n_moved} varigal asal kural neram-ku nagarthappattana")
            except Exception as e:  # noqa
                print("  external snap fail:", str(e)[:150])
            cached["snapped"] = True
            json.dump(cached, open(script_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        if cached.get("external") and not cached.get("gaps_filled") and os.path.exists(voc_):
            try:                                   # unga script-la illatha pechu idangalai Gemini-ae Tamil-la eluthi nirappum
                _P("🧩 Script-ல இல்லாத இடங்களை Gemini தமிழ்ல எழுதுது...", 35)
                proxy = make_proxy(video)
                total = duration(proxy)
                n0 = len(cached["lines"])
                chars_ = cached.setdefault("characters", {})
                lines_ = fill_gaps(proxy, cached["lines"], chars_, total)
                lines_ = fill_gaps(proxy, lines_, chars_, total)
                try:
                    snap_lines(lines_, speech_segments(speech_mask(voc_)))
                except Exception as e:  # noqa
                    print("  gap snap fail:", str(e)[:100])
                lines_.sort(key=lambda x: x["start"])
                cached["lines"] = lines_
                for sp in {l["speaker"] for l in lines_}:
                    chars_.setdefault(sp, {"id": sp, "gender": "male", "age": "adult", "pitch": "mid",
                                           "tone": "neutral", "look": ""})
                print(f"  external script: Gemini {len(lines_) - n0} puthu varigal serthathu")
                cached["gaps_filled"] = True
            except Cancelled:
                raise
            except Exception as e:  # noqa
                print("  external gap fill fail:", str(e)[:150])
            json.dump(cached, open(script_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return cached

    if SUB_FIRST and SCRIPT_SOURCE == "subtitle":
        found = find_input_subs(video)
        pick = None
        if SUB_PREFER == "ta" and found["ta"]:
            pick = ("ta", found["ta"], found["en"][1] if found["en"] else None)
        elif found["en"]:
            pick = ("en", found["en"], None)
        elif found["ta"]:
            pick = ("ta", found["ta"], None)
        if pick:
            lg, (lab, subs_), en_it = pick
            print(f"[2] {'Tamil' if lg == 'ta' else 'English'} subtitle kidaichuthu ({len(subs_)} varigal) -> adhai script-aa edukkurom")
            REPORT["sub_source"] = len(subs_)
            REPORT["sub_track"] = f"{'Tamil' if lg == 'ta' else 'English'} {lab}"
            try:
                return script_from_subs(video, subs_, lg, en_it)
            except Cancelled:
                raise
            except Exception as e:  # noqa
                print("  subtitle-first fail -> Gemini transcribe mode:", str(e)[:150])
    print("[2] Gemini-ku video anuppi script eluthurom...")
    proxy = make_proxy(video)
    total = duration(proxy)
    voc0 = os.path.join(WORK, "vocals.wav")
    mask0 = None
    if os.path.exists(voc0):
        try:
            mask0 = speech_mask(voc0)
        except Exception as e:  # noqa
            print("  speech mask fail:", str(e)[:120])
    step = CHUNK_MIN * 60
    chars, lines = {}, []
    n = int(np.ceil(total / step))
    for i in range(n):
        off = i * step
        check_cancel()
        _P(f"📝 Script எழுதுறேன் (பகுதி {i+1}/{n})", 30 + 20 * i / n)
        clip = os.path.join(WORK, f"chunk_{i}.mp4")
        cut_clip(proxy, off, step, clip)
        print(f"  chunk {i+1}/{n} ({off/60:.0f} min-la irundhu)")
        got = None
        for attempt in range(3):                  # oru chunk fail aanaalum vittuda koodaadhu
            check_cancel()
            try:
                got = run_clip(clip, off, chars)
                break
            except Exception as e:  # noqa
                print(f"  chunk {i+1} fail (try {attempt+1}/3): {str(e)[:150]}")
                time.sleep(5)
        if not got and WHISPER_FALLBACK:
            print(f"  chunk {i+1}: Gemini fail -> Whisper fallback")
            got = whisper_fallback(clip, off, chars)
        got = got or []
        if mask0 is not None and got:
            sh_ = align_lines(got, mask0)
            if sh_:
                print(f"  chunk {i+1}: neram {sh_:+.1f}s sari pannapattathu")
        lines += got
        _P(f"📝 Script எழுதுறேன் (பகுதி {i+1}/{n})", 30 + 20 * (i + 1) / n)

    if not lines and SUB_FIRST and SCRIPT_SOURCE != "subtitle":      # kural-la irundhu onnume kidaikkala -> kadaisi vazhiyaa subtitle
        try:
            found_ = find_input_subs(video)
            pk_ = ("ta", found_["ta"], found_["en"][1] if found_["en"] else None) if (SUB_PREFER == "ta" and found_["ta"]) else \
                  (("en", found_["en"], None) if found_["en"] else (("ta", found_["ta"], None) if found_["ta"] else None))
            if pk_:
                lg_, (lab_, subs_), en_it_ = pk_
                print(f"[2] kural-la script kidaikkala -> {lg_} subtitle ({len(subs_)} varigal) use pannuren")
                REPORT["sub_source"] = len(subs_)
                REPORT["sub_track"] = f"{'Tamil' if lg_ == 'ta' else 'English'} {lab_} (backup)"
                return script_from_subs(video, subs_, lg_, en_it_)
        except Cancelled:
            raise
        except Exception as e:  # noqa
            print("  subtitle backup fail:", str(e)[:150])
    lines.sort(key=lambda x: x["start"])
    lines = fill_tamil_placeholders(lines)
    lines = fill_gaps(proxy, lines, chars, total)
    lines = fill_gaps(proxy, lines, chars, total)         # rendavadhu pass: innum miss aana idam irundhaa
    lines = fill_gaps(proxy, lines, chars, total)         # moonravadhu pass (Gemini limit-la miss aanavai)
    if SUB_CROSSCHECK:
        try:
            lines = sub_crosscheck(video, lines, chars)
        except Cancelled:
            raise
        except Exception as e:  # noqa
            print("  subtitle cross-check fail (skip):", str(e)[:150])
    voc = os.path.join(WORK, "vocals.wav")
    if os.path.exists(voc):
        try:
            n_moved = snap_lines(lines, speech_segments(speech_mask(voc)))
            print(f"  {n_moved} varigal asal kural neram-ku nagarthappattana")
        except Exception as e:  # noqa
            print("  snap fail:", str(e)[:150])
    for sp in {l["speaker"] for l in lines}:
        chars.setdefault(sp, {"id": sp, "gender": "male", "age": "adult",
                              "pitch": "mid", "tone": "neutral"})
    out = {"characters": chars, "lines": lines, "tamil_done": False}
    json.dump(out, open(script_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  {len(lines)} varigal, {len(chars)} characters")
    return out


def finish_tamil(script):
    """Tamil mattum thervu aanaa: Tamil-a movie-dub pechu nadaikku maathi script.json-la save pannum."""
    if script.get("tamil_done"):
        return
    lines, chars = script["lines"], script["characters"]
    for ln in lines:
        ln.setdefault("tamil", "")
    polish(lines, chars)
    for ln in lines:                                       # kadaisiyaa pechu-Tamil-a urudhi seyyum
        ln["tamil"] = colloquial(ln["tamil"])
    still = [ln for ln in lines if FORMAL_RE.search(ln["tamil"])]
    if still:                                              # innum formal-aa irukkura varigal -> thirumba strict-aa
        print(f"  {len(still)} varigal innum formal-aa irukku, thirumba maatthurom...")
        polish(still, chars, strict=True)
        for ln in still:
            ln["tamil"] = colloquial(ln["tamil"])
    if MEANING_CHECK:
        try:
            meaning_check(lines, chars)
        except Cancelled:
            raise
        except Exception as e:  # noqa
            print("  meaning check skip:", str(e)[:150])
    script["tamil_done"] = True
    json.dump(script, open(os.path.join(WORK, "script.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


TRANSLATE_PROMPT = """You are the top dubbing dialogue writer for {name} movies and web series (the kind of dub people
watch on TV/OTT). Translate every line below into natural SPOKEN {name}, exactly how real people talk in daily
conversation and in a professional {name} dub. {style}
Rules:
- Write ONLY in {script} script. Common everyday English loanwords (ok, sorry, please, time, phone) may be written in
  {script} script. NO Latin letters, NO explanations, NO transliteration notes.
- Keep meaning, emotion and energy of the original. Match the speaker (age, gender, mood). Short, speakable sentences.
- TIME FIT: each item has "sec" = seconds available. The translated line must be speakable in about that time
  (max roughly {cps} characters per second). Shorten wording if needed, never drop the meaning.
- Use prev/next only to understand the scene, do not translate them.
Input items: id, who, emotion, src (original words), en (English meaning), sec, prev, next.
Return ONLY JSON: {{"lines":[{{"id":0,"text":"..."}}]}} with EVERY id exactly once.

INPUT:
{items}"""


# ---- FAITHFUL (default ON): வசனம் மாறாம அசல் அர்த்தத்தோட டப் பண்ண ----
DUB_FAITHFUL = os.environ.get("DUB_FAITHFUL", "1") != "0"
FAITHFUL_BLOCK = """FAITHFUL BUT SPOKEN (this rule OVERRIDES any 'adapt' / 'rewrite' / 'shorten' advice above):
The meaning must stay the same as the original line, but the WORDS must be how real people talk in everyday life.
- Keep every fact, name, number, question/statement type and the speaker's attitude. Do NOT add new information, do NOT drop an idea.
- Do NOT translate word by word. Say it the way a normal Tamil person says the same thing to family or friends in a casual chat:
  short, relaxed, everyday words, Chennai / Kongu street talk. NEVER senthamil, book Tamil, news-reader Tamil or textbook Tamil.
- Write it exactly as it is PRONOUNCED, so a voice reads it like a chat and not like a book. Spoken Tamil examples:
  இருக்கிறது->இருக்கு, செய்கிறேன்->பண்றேன், வருகிறேன்->வரேன், போகிறேன்->போறேன், இல்லை->இல்ல, வேண்டும்->வேணும்,
  என்று->ன்னு, நீங்கள்->நீங்க, அவர்கள்->அவங்க, எங்கே->எங்க, எப்படி இருக்கிறாய்->எப்படி இருக்க, நான் உன்னிடம் சொல்கிறேன்->உன்கிட்ட சொல்றேன்.
- Never use bookish words like மற்றும், ஏனெனில், எனவே, ஆகையால், அவ்வாறு, தாங்கள், அனைவரும், உள்ளது, கூறினார், சென்றார்.
- Keep proper names as they are. If the line is too long for the time, drop fillers first; never change the meaning to make it shorter.
"""


def _inject_faithful():
    global SCRIPT_PROMPT, POLISH_PROMPT, SUB_SCRIPT_PROMPT, SUB_TA_PROMPT, TRANSLATE_PROMPT
    if not DUB_FAITHFUL:
        return
    for name, anchor in (("SCRIPT_PROMPT", "Speakers: use the video"), ("SUB_SCRIPT_PROMPT", "Speakers: use stable IDs"),
                         ("SUB_TA_PROMPT", "Speakers: use stable IDs"), ("TRANSLATE_PROMPT", "Rules:\n- Write ONLY"),
                         ("POLISH_PROMPT", "Rules:\n- Spoken forms")):
        v = globals().get(name)
        if v and anchor in v and "FAITHFUL DUBBING" not in v:
            globals()[name] = v.replace(anchor, FAITHFUL_BLOCK + "\n" + anchor, 1)
        elif v and "FAITHFUL DUBBING" not in v:
            globals()[name] = v + "\n\n" + FAITHFUL_BLOCK.replace("{", "(").replace("}", ")")


_inject_faithful()


def in_script(text, rng):
    letters = [ch for ch in str(text) if ch.isalpha()]
    if not letters:
        return False
    hit = sum(1 for ch in letters if rng[0] <= ord(ch) <= rng[1])
    return hit / len(letters) >= 0.6


def step_translate(script, lang):
    """Ellaa varigalaiyum {lang}-la mozhipeyarkkum. Cache: work/script_<lang>.json. Tamil -> script['tamil']."""
    lines, chars = script["lines"], script["characters"]
    if lang == "ta":
        blank = [ln for ln in lines if not str(ln.get("tamil", "")).strip() and (ln.get("english") or ln.get("original"))]
        if blank:
            print(f"  {len(blank)} varigalukku Tamil illa -> Gemini/NLLB-la ippo mozhipeyarkkurom")
            for ln in blank:
                ln["tamil"] = "[[TR]]"
                ln["english"] = ln.get("english") or ln.get("original")
            fill_tamil_placeholders(blank)                    # (list-a maatrum; thorkaadha varigal [[TR]]-laeye nirkkum)
            for ln in blank:
                if ln.get("tamil") == "[[TR]]":
                    ln["tamil"] = ""
        return [str(ln.get("tamil", "")) for ln in lines]
    L = LANGS[lang]
    path = os.path.join(WORK, f"script_{lang}.json")
    texts = [""] * len(lines)
    if os.path.exists(path):
        try:
            old = json.load(open(path, encoding="utf-8"))
            if isinstance(old, list) and len(old) == len(lines):
                texts = [str(t) for t in old]
        except Exception:  # noqa
            pass
    todo = [i for i in range(len(lines)) if not in_script(texts[i], L["rng"])]
    if not todo:
        return texts
    print(f"  {L['name']} mozhipeyarpu: {len(todo)}/{len(lines)} varigal...")
    B = 25
    for a in range(0, len(todo), B):
        check_cancel()
        ids = todo[a: a + B]
        for attempt in range(3):
            need = [i for i in ids if not in_script(texts[i], L["rng"])]
            if not need:
                break
            items = []
            for k, i in enumerate(need):
                ln = lines[i]
                c = chars.get(ln["speaker"], {})
                prv = lines[i - 1] if i > 0 else {}
                nxt = lines[i + 1] if i + 1 < len(lines) else {}
                items.append({"id": k,
                              "who": f"{c.get('age', 'adult')} {c.get('gender', 'male')} ({c.get('tone', '')})",
                              "emotion": ln.get("emotion", "neutral"),
                              "src": ln.get("original", ""), "en": ln.get("english", "") or ln.get("original", ""),
                              "sec": round(max(0.6, ln["end"] - ln["start"]), 1),
                              "prev": prv.get("english") or prv.get("original", ""),
                              "next": nxt.get("english") or nxt.get("original", "")})
            prompt = TRANSLATE_PROMPT.format(name=L["name"], style=L["style"], script=L["script"],
                                             cps=14, items=json.dumps(items, ensure_ascii=False))
            if attempt:
                prompt = (f"IMPORTANT: answer ONLY in {L['script']} script, every line, no Latin letters.\n\n" + prompt)
            try:
                resp = gen(prompt, types.GenerateContentConfig(
                    response_mime_type="application/json", temperature=0.4), what=f"translate-{lang}")
                data = parse_json(resp.text)
                for it in data.get("lines", []):
                    k = int(it["id"])
                    t = str(it.get("text", "")).strip()
                    if 0 <= k < len(need) and t and in_script(t, L["rng"]):
                        texts[need[k]] = t
            except Exception as e:  # noqa
                print(f"  translate {lang} fail (try {attempt + 1}/3): {str(e)[:150]}")
                time.sleep(3)
        json.dump(texts, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    still = {i: (lines[i].get("english") or lines[i].get("original") or "").strip()
             for i in range(len(lines)) if not in_script(texts[i], L["rng"])}
    still = {i: t for i, t in still.items() if t}
    if still:                                          # Gemini mudiyaadha varigal -> offline NLLB (asal kural-a vida nallathu)
        print(f"  {len(still)} varigal Gemini-la varala -> NLLB offline try...")
        ok = 0
        for i, t in nllb_translate(still, lang).items():
            if t and in_script(t, L["rng"]):
                texts[i] = t
                ok += 1
        if ok:
            print(f"  NLLB: {ok} varigal mozhipeyarthathu")
            json.dump(texts, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    missing = sum(1 for t in texts if not in_script(t, L["rng"]))
    if missing:
        print(f"  {missing} varigal {L['name']}-la mozhipeyarkka mudiyala")
    return texts


# ----------------------------- STEP 3: voices -------------------------------
# name: (gender, age, pitch)
VOICE_POOL = {
    "Charon": ("male", "adult", "low"), "Orus": ("male", "adult", "low"),
    "Alnilam": ("male", "adult", "low"), "Enceladus": ("male", "adult", "low"),
    "Algenib": ("male", "elder", "low"), "Rasalgethi": ("male", "elder", "mid"),
    "Iapetus": ("male", "adult", "mid"), "Umbriel": ("male", "adult", "mid"),
    "Algieba": ("male", "adult", "mid"), "Schedar": ("male", "adult", "mid"),
    "Zubenelgenubi": ("male", "adult", "mid"), "Sadaltager": ("male", "adult", "mid"),
    "Fenrir": ("male", "young", "mid"), "Achird": ("male", "young", "mid"),
    "Puck": ("male", "young", "high"), "Sadachbia": ("male", "young", "high"),
    "Kore": ("female", "adult", "mid"), "Callirrhoe": ("female", "adult", "mid"),
    "Despina": ("female", "adult", "mid"), "Erinome": ("female", "adult", "mid"),
    "Sulafat": ("female", "adult", "mid"), "Autonoe": ("female", "young", "mid"),
    "Aoede": ("female", "young", "mid"), "Pulcherrima": ("female", "young", "mid"),
    "Zephyr": ("female", "young", "high"), "Leda": ("female", "young", "high"),
    "Laomedeia": ("female", "young", "high"), "Achernar": ("female", "young", "high"),
    "Gacrux": ("female", "elder", "low"), "Vindemiatrix": ("female", "elder", "mid"),
}


def assign_voices(chars):
    used, mapping = set(), {}
    # adhigam pesuravanga mudhalla (nalla voice kidaikkum)
    for cid, c in chars.items():
        g = c.get("gender", "male")
        age = c.get("age", "adult")
        pitch = c.get("pitch", "mid")
        if age == "child":
            age, pitch = "young", "high"
        best, best_score = None, -1
        for name, (vg, va, vp) in VOICE_POOL.items():
            if vg != g:
                continue
            score = (3 if va == age else 0) + (2 if vp == pitch else 0)
            if name not in used:
                score += 4
            if score > best_score:
                best, best_score = name, score
        mapping[cid] = best or "Kore"
        used.add(mapping[cid])
    return mapping


def style_text(c, emotion, lang="ta"):
    age = c.get("age", "adult")
    g = c.get("gender", "male")
    who = "a child" if age == "child" else f"a {age} {g}"
    nm = LANGS[lang]["name"]
    return (f"You are the {nm} dubbing voice actor for {who} in a professional {nm} movie dub. "
            f"Voice character: {c.get('tone','natural')}. Current emotion: {emotion}. "
            f"Speak casual, everyday spoken {nm} exactly as written, with a relaxed conversational rhythm "
            f"and real acting emotion, like dialogue in a {nm} film. Not like a news reader and not formal. "
            f"Do NOT read it like a text: talk it naturally, with natural pauses, quick casual pacing, "
            f"stress on the emotional words, and slightly lazy everyday pronunciation, as if chatting with a friend. "
            f"Read only the user's text, never read these instructions.")


# ----------------------------- STEP 4: TTS ----------------------------------
def pcm_to_np(data):
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def trim_silence(x, thr=0.01, pad=int(0.04 * SR)):
    idx = np.where(np.abs(x) > thr)[0]
    if len(idx) == 0:
        return x
    return x[max(0, idx[0] - pad): min(len(x), idx[-1] + pad)]



def squeeze_pauses(x, max_pause=None):
    """Variyin NADUVULA PAUSE_MAX-ku mela nirkkura kaalai idaiveli (model 'nirutthi nirutthi pesura' artefact) -> PAUSE_MAX aakkum."""
    if max_pause is None:
        max_pause = PAUSE_MAX
    W = int(0.01 * SR)
    n = len(x) // W
    if n < 20:
        return x
    rms = np.sqrt((x[: n * W].reshape(n, W) ** 2).mean(axis=1))
    mx = float(rms.max())
    if mx < 1e-4:
        return x
    act = rms > max(0.003, 0.02 * mx)
    idx = np.where(act)[0]
    first, last = int(idx[0]), int(idx[-1])
    keep = np.ones(n, dtype=bool)
    half = int(max_pause * 100 / 2)
    i, cut = first, 0
    while i <= last:
        if act[i]:
            i += 1
            continue
        j = i
        while j <= last and not act[j]:
            j += 1
        if (j - i) * 0.01 > max_pause:
            keep[i + half: j - half] = False
            cut += 1
        i = j
    if not cut:
        return x
    STATS["pauses_fixed"] = STATS.get("pauses_fixed", 0) + cut
    parts = [x[k * W:(k + 1) * W] for k in range(n) if keep[k]]
    return np.concatenate(parts + [x[n * W:]]).astype(np.float32)


def drop_tail_burst(x):
    """Pechu mudinjapuram varra 'kleech' maadhiri thaniyaa oru burst (OmniVoice/TTS artefact) irundha vettidum.
    Veliyae ulla silence-ku piragu varum 0.45s-kku kuraivaana chinna sathathai thaan vettum (unmaiyaana vaarthai vettaadhu)."""
    W = int(0.01 * SR)
    n = len(x) // W
    if n < 12:
        return x
    rms = np.sqrt((x[: n * W].reshape(n, W) ** 2).mean(axis=1))
    mx = float(rms.max())
    if mx < 1e-4:
        return x
    thr = max(0.004, 0.04 * mx)
    act = rms > thr
    segs, i = [], 0
    while i < n:
        if act[i]:
            j = i
            while j < n and act[j]:
                j += 1
            segs.append([i, j])
            i = j
        else:
            i += 1
    # 40ms-kku kuraivaana idaivelaiyai onnaa serkkum (oru vaarthai ullae vittu vittu pogum)
    merged = []
    for sg in segs:
        if merged and (sg[0] - merged[-1][1]) * 0.01 < 0.04:
            merged[-1][1] = sg[1]
        else:
            merged.append(sg)
    for _ in range(2):                                   # 2 thadavai varai (rendu burst irundhaalum)
        if len(merged) < 2:
            break
        last, prev = merged[-1], merged[-2]
        l_dur = (last[1] - last[0]) * 0.01
        gap = (last[0] - prev[1]) * 0.01
        l_peak = float(rms[last[0]:last[1]].max())
        # thaniyaa (gap >= 80ms), chinnadhu (< 0.45s) -> burst, alladhu mudhal pechai vida romba mella
        seg_ = x[last[0] * W: last[1] * W]
        zcr = float(np.mean(np.abs(np.diff(np.signbit(seg_).astype(np.int8))))) if len(seg_) > 8 else 0.0
        noisy = zcr > 0.30 and l_dur < 0.7                # 'kleech' = hissy/noisy thaniyaana burst
        if (gap >= 0.08 and (l_dur < 0.45 or l_peak < 0.15 * mx)) or (gap >= 0.05 and noisy):
            x = x[: (prev[1] + 3) * W]
            merged.pop()
        else:
            break
    return x


def _hp_dc(x, fc=70.0):
    """DC offset + romba thaazhndha rumble neekkum (clip-oda arambam/mudivula 'thump' varaadhu)."""
    if len(x) < 64:
        return x
    a = float(np.exp(-2 * np.pi * fc / SR))
    y = np.empty_like(x, dtype=np.float32)
    # 1-pole high-pass, vectorised via scipy if available else simple loop-free fallback
    try:
        from scipy.signal import lfilter
        y = lfilter([a, -a], [1.0, -a], x.astype(np.float64)).astype(np.float32)
    except Exception:  # noqa
        y = (x - float(np.mean(x))).astype(np.float32)
    return y


def declick(x):
    """Clip-oda arambam/mudivu click-ku: tail burst vettu, DC/rumble neekki, nalla neelamaana fade.
    (Peak-normalize SEIYAADHU - match_loudness set panna sathathai maathaadhu.)"""
    if len(x) < int(0.2 * SR):
        return x
    x = drop_tail_burst(x).astype(np.float32)
    if len(x) < int(0.05 * SR):
        return x
    x = _hp_dc(x)
    # mudivu: pechu mudiyura idathula kadaisi kural vara pogum point-a kandupidichu angeyae fade (kadaisi sample-a alla)
    W = int(0.01 * SR)
    n = len(x) // W
    if n >= 4:
        rms = np.sqrt((x[: n * W].reshape(n, W) ** 2).mean(axis=1))
        thr = max(0.003, 0.03 * float(rms.max()))
        idx = np.where(rms > thr)[0]
        if len(idx):
            end_i = min(len(x), (int(idx[-1]) + 1) * W + int(0.03 * SR))
            thr0 = max(0.002, 0.015 * float(rms.max()))        # arambam: mella consonant-a vettaama, aana neenda mounam illaama
            i0 = np.where(rms > thr0)[0]
            st_i = max(0, int(i0[0]) * W - int(0.03 * SR)) if len(i0) else 0
            x = x[st_i:end_i]                                   # voice onset = line start (lip sync)
    fi = min(int(0.012 * SR), len(x) // 4)
    fo = min(int(0.15 * SR), len(x) // 3)
    x = x.copy()
    if fi > 0:
        x[:fi] *= (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fi))).astype(np.float32)
    if fo > 0:
        x[-fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fo))).astype(np.float32)
    pk = float(np.abs(x).max())
    if pk > 0.97:                                       # clipping mattum thadukka (loudness maatraadhu)
        x *= 0.97 / pk
    return x.astype(np.float32)


def tts_once(text, voice, system, model, use_system=True):
    cfg = dict(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice))),
    )
    if use_system:
        cfg["system_instruction"] = system
    resp = client.models.generate_content(
        model=model, contents=text, config=types.GenerateContentConfig(**cfg))
    part = resp.candidates[0].content.parts[0]
    return pcm_to_np(part.inline_data.data)


_state = {"model": TTS_MODEL, "use_system": True}


def tts(text, voice, system):
    def go():
        try:
            return tts_once(text, voice, system, _state["model"], _state["use_system"])
        except Exception as e:  # noqa
            m = str(e)
            if _state["use_system"] and ("system_instruction" in m or "INVALID_ARGUMENT" in m):
                print("  system_instruction support illa pola, adhu illama try pannuren")
                _state["use_system"] = False
                return tts_once(text, voice, system, _state["model"], False)
            if "404" in m or "NOT_FOUND" in m:
                if _state["model"] != TTS_FALLBACK:
                    print(f"  {_state['model']} kidaikkala, {TTS_FALLBACK}-ku maaruren")
                    _state["model"] = TTS_FALLBACK
                    return tts_once(text, voice, system, _state["model"], _state["use_system"])
            raise
    return trim_silence(retry(go, tries=2, base=3.0, what="tts"))


_state_tts = {"fails": 0, "dead_until": 0.0}
def assign_edge_voices(chars, lang="ta"):
    """Ovvoru character-kum vera voice + vera pitch (ellarukkum ore kural varaadhu)."""
    pool = LANGS[lang]["edge"]
    if VOICE_MODE == "fixed":                                # 'random' aana seed-aala ORE order -> ovvoru murai ORE character = ORE kural
        import random as _rnd
        rg = _rnd.Random(VOICE_SEED)
        pool = {g_: rg.sample(v_, len(v_)) for g_, v_ in pool.items()}
    manual = {}
    for kv in re.split(r"[,;]", VOICE_MAP):                  # VOICE_MAP="C1=ta-IN-ValluvarNeural,..."
        if "=" in kv:
            k_, v_ = kv.split("=", 1)
            manual[k_.strip()] = v_.strip()
    cnt = {"male": 0, "female": 0}
    out = {}
    for cid, c in chars.items():
        g = c.get("gender", "male")
        g = g if g in cnt else "male"
        k = cnt[g]
        cnt[g] += 1
        n = len(pool[g])
        voice = pool[g][k % n]
        hz = {"child": 45, "young": 8, "adult": 0, "elder": -12}.get(c.get("age", "adult"), 0)
        hz += {"high": 14, "mid": 0, "low": -14}.get(c.get("pitch", "mid"), 0)
        r = k // n                                           # ore voice thirumba vandha pitch maathi
        hz += (0, -10, 10, -20, 20)[min(r, 4)] if n else 0
        if cid in manual:
            voice = manual[cid]
        out[cid] = (voice, int(max(-50, min(50, hz))))
    if VOICE_MODE == "fixed":
        for cid, (v_, hz_) in out.items():
            print(f"  🎤 {cid} ({chars[cid].get('gender','?')}/{chars[cid].get('age','?')}) -> {v_} pitch {hz_:+d}Hz")
    return out


EMO_RATE = {"angry": 8, "shout": 10, "happy": 6, "scared": 8, "sad": -10, "whisper": -8, "calm": -4}


def edge_tts_np(text, ev, emotion="neutral"):
    """Gemini TTS limit/fail aana edge-tts (ilavasam, limit illa) Tamil kural."""
    import asyncio as _aio
    import edge_tts
    uid = uuid.uuid4().hex[:10]
    mp3 = os.path.join(WORK, f"_e_{uid}.mp3")
    wav = os.path.join(WORK, f"_e_{uid}.wav")
    voice, hz = ev
    rate = EMO_RATE.get(emotion, 0)

    async def go():
        await _aio.wait_for(edge_tts.Communicate(text, voice, rate=f"{rate:+d}%", pitch=f"{hz:+d}Hz").save(mp3), timeout=60)
    try:
        _aio.run(go())
        sh(f'ffmpeg -y -i "{mp3}" -ac 1 -ar {SR} "{wav}"')
        return trim_silence(read_wav(wav))
    finally:
        for t in (mp3, wav):
            if os.path.exists(t):
                os.remove(t)


def _eng(name):
    try:
        _TL.last_engine = name
    except Exception:  # noqa
        pass
    e = STATS.setdefault("engine", {})
    e[name] = e.get(name, 0) + 1


_TA_U = ["பூஜ்ஜியம்", "ஒன்று", "இரண்டு", "மூன்று", "நான்கு", "ஐந்து", "ஆறு", "ஏழு", "எட்டு", "ஒன்பது"]
_TA_T1 = ["பத்து", "பதினொன்று", "பன்னிரண்டு", "பதிமூன்று", "பதினான்கு", "பதினைந்து", "பதினாறு", "பதினேழு", "பதினெட்டு", "பத்தொன்பது"]
_TA_TENS = ["", "", "இருபது", "முப்பது", "நாற்பது", "ஐம்பது", "அறுபது", "எழுபது", "எண்பது", "தொண்ணூறு"]
_TA_TENS_P = ["", "", "இருபத்து", "முப்பத்து", "நாற்பத்து", "ஐம்பத்து", "அறுபத்து", "எழுபத்து", "எண்பத்து", "தொண்ணூற்று"]
_TA_H = ["", "நூறு", "இருநூறு", "முந்நூறு", "நானூறு", "ஐந்நூறு", "அறுநூறு", "எழுநூறு", "எண்ணூறு", "தொள்ளாயிரம்"]
_TA_HP = ["", "நூற்று", "இருநூற்று", "முந்நூற்று", "நானூற்று", "ஐந்நூற்று", "அறுநூற்று", "எழுநூற்று", "எண்ணூற்று", "தொள்ளாயிரத்து"]


def _ta_num(n):
    """0-99999 -> Tamil words (TTS 'digit'-a thappaa padikkaama irukka). Perisa number-na None."""
    if n < 0 or n > 99999:
        return None
    if n < 10:
        return _TA_U[n]
    if n < 20:
        return _TA_T1[n - 10]
    if n < 100:
        t, u = divmod(n, 10)
        return _TA_TENS[t] if u == 0 else f"{_TA_TENS_P[t]} {_TA_U[u]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return _TA_H[h] if r == 0 else f"{_TA_HP[h]} {_ta_num(r)}"
    th, r = divmod(n, 1000)
    head = "ஆயிரம்" if th == 1 else f"{_ta_num(th)} ஆயிரம்"
    if r == 0:
        return head
    return (head[:-2] + "த்து" if head.endswith("ம்") else head) + " " + _ta_num(r)


def ta_numbers(text):
    """Vari-la irukkura 1 / 25 / 2024 / 50% pola numbers-a Tamil vaarththaiyaa maatthum (OmniVoice sariyaa uchcharikka)."""
    t = str(text)
    t = re.sub(r"(\d{1,5})\s*%", lambda m: (_ta_num(int(m.group(1))) or m.group(1)) + " சதவீதம்", t)
    t = re.sub(r"(?<![\d.,:/-])(\d{1,5})(?![\d.,:/%-])", lambda m: _ta_num(int(m.group(1))) or m.group(1), t)
    return t


def _is_generic_ref(path):
    return bool(re.match(r"^ref_(ta|te|ml|kn|hi)_", os.path.basename(str(path))))


def _borrow_real_ref(cid, chars):
    """Character-ku asal clip kidaikkala -> adhey gender-la, asal video-la irundhu eduththa vera character-oda REAL kural reference
    (generic edge-tts kural-a vida asal video kural-ku nerukkam)."""
    chars = chars or {}
    g = chars.get(cid, {}).get("gender")
    for k, v in OMNI["refs"].items():
        if k != cid and not _is_generic_ref(v[0]) and chars.get(k, {}).get("gender") == g:
            return v
    return None


def _match_fallback(a, cid):
    """Gemini/edge fallback-la vandha varigal asal character kural-oda pitch-ku konduvarum (kural 'thaavi' maaraama irukka)."""
    try:
        ref = OMNI["refs"].get(cid)
        if ref is None or _is_generic_ref(ref[0]):
            return a
        cache = OMNI.setdefault("ref_f0", {})
        if ref[0] not in cache:
            cache[ref[0]] = f0_median(read_wav(ref[0]))
        f_r, f_a = cache[ref[0]], f0_median(a)
        if not f_r or not f_a:
            return a
        semi = 12.0 * float(np.log2(f_r / f_a))
        if abs(semi) < 0.7:
            return a
        STATS["fallback_pitch"] = STATS.get("fallback_pitch", 0) + 1
        return pitch_shift_np(a, float(np.clip(semi, -6.0, 6.0)))
    except Exception as e:  # noqa
        print("  fallback pitch match skip:", str(e)[:100])
        return a


def _sanitize_tts(text):
    """TTS-ai kuzhappura ([tcr/yogi], (SFX), *, emoji, rendu mel thodarum kuriyeedugal) neekki suththamaakkum."""
    t = str(text)
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)|\{[^}]*\}|<[^>]*>", " ", t)
    t = re.sub(r"[*_#~`|\\/^=+<>@]", " ", t)
    t = re.sub(r"[\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F]", " ", t)
    t = re.sub(r"([.!?,])\1+", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip(" -,;:")
    return t or str(text)


def omni_reload():
    """OmniVoice thodarndhu fail aanaa (OOM / GPU state kedu) model-a free panni marubadi etthum. Fail na pazhaya model-ae."""
    with _omni_lock:
        old = OMNI.get("model")
        try:
            import torch
            from omnivoice import OmniVoice
            OMNI["model"] = None
            free_gpu()
            m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
            OMNI["model"], OMNI["variant"], OMNI["fails"], OMNI["off_until"] = m, None, 0, 0.0
            print("  OmniVoice reload OK")
            return True
        except Exception as e:  # noqa
            OMNI["model"] = old
            print("  OmniVoice reload fail:", str(e)[:160])
            return False


def speak(text, voice, system, ev, emotion="neutral", cid=None, lang="ta"):
    _TL.last_engine = None
    a = _speak_core(text, voice, system, ev, emotion, cid, lang)
    if VOICE_MODE != "fixed" and cid is not None and getattr(_TL, "last_engine", None) in ("Gemini", "edge", "Parler"):
        a = _match_fallback(a, cid)
    return a


def _speak_core(text, voice, system, ev, emotion="neutral", cid=None, lang="ta"):
    """OmniVoice -> Gemini -> edge-tts. (ethuvum fail aanaa exception)  |  VOICE_MODE=fixed -> edge-tts MATTUM (ore character = ore kural)"""
    if VOICE_MODE == "fixed":
        last = None
        for _ in range(4):
            try:
                _a = edge_tts_np(text, ev, emotion)
                _eng("edge")
                return _a
            except Exception as e:  # noqa
                last = e
                time.sleep(2)
        raise RuntimeError(f"edge-tts fail: {str(last)[:100]}")
    if cid is not None and OMNI["model"] is not None:
        if super_dub.ENABLED:                          # 2 engine -> சிறந்த take
            try:
                a = super_dub.best_take(sys.modules[__name__], text, cid, ev, emotion, lang)
                if a is not None:
                    _eng("OmniVoice")
                    return a
            except Exception as e:  # noqa
                print("  super dub skip:", str(e)[:160])
        for _try in range(6 if STRICT_VOICE else 3):   # same character voice-ae irukka: thirumba try pannum
            try:
                _t_try = _sanitize_tts(text) if _try >= 3 else text            # 4-vadhu try-la kuzhappura kuriyeedu / [..] neekki
                a = omni_speak(_t_try, cid, ev, emotion, lang, bare=(_try >= 2))   # 3-vadhu try-la options illaama (varaadha varigal fix)
                if a is not None:
                    OMNI["fails"] = 0
                    _eng("OmniVoice")
                    return a
                break
            except Exception as e:  # noqa
                OMNI["fails"] += 1
                REPORT["omni_fail_n"] = REPORT.get("omni_fail_n", 0) + 1
                print(f"  OmniVoice fail ({OMNI['fails']}): {str(e)[:160]}")
                if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                    free_gpu()
                if OMNI["fails"] in (4, 10, 20):                # thodarndhu fail -> model-a marubadi etthu (kural maaraama sari aagum)
                    omni_reload()
                REPORT["omni_status"] = "speak error: " + (OMNI.get("last_err") or f"{type(e).__name__}: {str(e)[:200]}")
                if OMNI["fails"] <= 2:
                    import traceback
                    print(traceback.format_exc()[-1500:])
                time.sleep(0.5)
        if super_dub.INDIC_ENABLED and not super_dub._indic["dead"] and OMNI["refs"].get(cid) is not None:
            try:                                           # OmniVoice fail -> Gemini/edge-ku munnaadi: IndicF5-la ADHE asal kural clone
                _ia = super_dub.indic_take(sys.modules[__name__], _sanitize_tts(text), OMNI["refs"][cid][0], lang)
                if _ia is not None and len(_ia) > int(0.2 * SR):
                    _eng("IndicF5")
                    return _ia
            except Exception as e:  # noqa
                print("  IndicF5 fallback skip:", str(e)[:120])
        if STRICT_VOICE and not _ALLOW_FALLBACK["v"] and OMNI["refs"].get(cid) is not None:
            raise RuntimeError("OmniVoice fail - kural maaraama irukka vera engine-ku pogala (marubadi try)")
        if OMNI["fails"] >= 30:                    # romba fail aanaa mattum konja neram off (voice maaruvathai thavirkka)
            OMNI["off_until"] = time.time() + 60
            OMNI["fails"] = 0
    if VOICE_MODE != "fixed" and cid is not None and OMNI["model"] is not None and OMNI["refs"].get(cid) is not None:
        OMNI["rescue_n"] = OMNI.get("rescue_n", 0) + 1               # vera kural-ku pogum munnaadi kadaisi OmniVoice uyir-kaappu
        try:
            if OMNI["rescue_n"] % 6 == 1:
                omni_reload()
            OMNI["off_until"] = 0.0
            a = omni_speak(_sanitize_tts(text), cid, ev, emotion, lang, bare=True)
            if a is not None:
                _eng("OmniVoice")
                return a
        except Exception as e:  # noqa
            print(f"  OmniVoice rescue fail: {str(e)[:140]}")
    text = _sanitize_tts(text)
    if cid is not None and super_dub.parler_ready():            # Gemini-ku badhil: Indic Parler-TTS (AI4Bharat, thamizh)
        try:
            _fem = set(LANGS[lang]["edge"].get("female", []))
            _g = "female" if (ev and ev[0] in _fem) else "male"
            _pa = super_dub.parler_take(sys.modules[__name__], text, _g, emotion, lang)
            if _pa is not None and len(_pa) > int(0.2 * SR):
                _eng("Parler")
                return _pa
        except Exception as e:  # noqa
            print("  Parler skip:", str(e)[:120])
    if GEMINI_TTS and time.time() >= _state_tts["dead_until"]:
        try:
            a = tts(text, voice, system)
            _state_tts["fails"] = 0
            _eng("Gemini")
            return a
        except Exception as e:  # noqa
            _state_tts["fails"] += 1
            print(f"  Gemini TTS fail ({_state_tts['fails']}): {str(e)[:100]}")
            if _state_tts["fails"] >= 3:           # limit pola: konja neram Gemini-a vittuda
                _state_tts["dead_until"] = time.time() + 120
                _state_tts["fails"] = 0
    last = None
    for _ in range(3):
        try:
            _a = edge_tts_np(text, ev, emotion)
            _eng("edge")
            return _a
        except Exception as e:  # noqa
            last = e
            time.sleep(2)
    raise RuntimeError(f"edge-tts fail: {str(last)[:100]}")


def tts_text_prep(text):
    """TTS model '...', 'a, b, c', ' - ' kuriyeedugalai 'nillu' (pause)-aa padikkum. Idhai kuraichchu, ore ottaa pesura madhiri aakkum."""
    if not TTS_TEXT_CLEAN:
        return text
    t = str(text)
    t = re.sub(r"[\"“”‘’*_`~<>\[\]{}()]", "", t)                 # quotes / brackets TTS-la thevai illa
    t = re.sub(r"\s*(\.{2,}|…)\s*", " ", t)                      # ellipsis = neenda nirutham -> neekku
    t = re.sub(r"\s*[—–]\s*|\s+-\s+", ", ", t)                   # dash -> chinna comma
    t = re.sub(r"([!?])[!?]+", r"\1", t)                          # !!, ?! -> orey kuri
    t = re.sub(r",\s*,+", ",", t)
    # romba chinna thundu (1-3 ezhuthu) mun irukkum comma-vai neekku: "அட, சரி" madhiri idangalil nirkkaadhu
    t = re.sub(r"(?<![\u0B80-\u0BFF])([\u0B80-\u0BFF]{1,3}),\s+", r"\1 ", t)
    return re.sub(r"\s{2,}", " ", t).strip(" ,")


def shorten(text, ratio, lang="ta"):
    nm = LANGS[lang]["name"]
    prompt = (f"Shorten this colloquial {nm} dubbing line to about {int(ratio*100)}% of its length. "
              f"Keep meaning and tone, keep it spoken {nm}, keep the same script. Return ONLY the {nm} text.\n\n{text}")
    r = gen(prompt, what="shorten")
    return r.text.strip().strip('"')


def speed_np(x, factor):
    """ffmpeg atempo (pitch maaraamal vegam)."""
    if factor <= 1.01:
        return x
    uid = uuid.uuid4().hex[:10]       # thread-ku thani file (munnadi ore file-a share panni mix aachu)
    tmp_in, tmp_out = os.path.join(WORK, f"_s_{uid}_in.wav"), os.path.join(WORK, f"_s_{uid}_out.wav")
    write_wav(tmp_in, x)
    try:
        sh(f'ffmpeg -y -i "{tmp_in}" -filter:a "atempo={factor:.3f}" "{tmp_out}"')
        return read_wav(tmp_out)
    finally:
        for t in (tmp_in, tmp_out):
            if os.path.exists(t):
                os.remove(t)


def write_wav(path, x, sr=SR):
    x16 = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x16.tobytes())


def read_wav(path):
    with wave.open(path, "rb") as w:
        data = w.readframes(w.getnframes())
    return pcm_to_np(data)


STATS = {"tts_failed": 0}


# ------------------- OmniVoice (GPU-la local, limit illaadha Tamil TTS) -------------------
PAUSE_MAX = float(os.environ.get("PAUSE_MAX", "0.6" if os.environ.get("SUPER_DUB", "1") != "0" else "0.35"))            # vari NADUVULA ivlo sec-ku mela nirkkum amaidhi = vettum (munnaadi 0.35)
OMNI_POS_TEMP = float(os.environ.get("OMNI_POS_TEMP", "-1"))      # OmniVoice position_temperature (upstream default 5.0 = romba random -> idaiyila nirkkum). 0 = stable, 5 = pazhaya
OMNI_CLASS_TEMP = float(os.environ.get("OMNI_CLASS_TEMP", "-1"))
OMNI_STEPS = int(os.environ.get("OMNI_STEPS", "0"))               # diffusion steps (adhigam = nalla quality, slow)
TTS_TEXT_CLEAN = os.environ.get("TTS_TEXT_CLEAN", "0") == "1"      # TTS-ku anuppum munnaadi ... , - " pola pause-uruvaakkura kuriyeedugalai suththam seyyum
OMNI_ENABLE = os.environ.get("OMNIVOICE", "1") != "0"        # 0 -> OmniVoice off
OMNI_REF = os.environ.get("OMNI_REF", "orig")                # edge = Tamil kural reference (Tamil uchcharippu), orig = asal nadigar kural clone
OMNI_PACE = os.environ.get("OMNI_PACE", "none")                # edge = Tamil TTS-oda vegam/nadai-ya eduthukkum, speed = OMNI_SPEED, none = model-oda vegam
OMNI_SPEED = float(os.environ.get("OMNI_SPEED", "1.0"))     # OMNI_PACE=speed na use aagum (1.0 = normal)
OMNI_LANG = os.environ.get("OMNI_LANG", "auto")                    # "auto" -> ovvoru mozhikkum adhoda code-a sollum | "ta" pola kuduthaa adhai ellaathukkum                    # "ta" kuduthaa language-a sollum (default: sollaadhu - munnaadi mathiri)

OMNI_EMO_REF = os.environ.get("OMNI_EMO_REF", "0") == "1"       # 1 -> emotion-wise vera reference clip (kural maaralaam!). Default 0 = ovvoru character-kum ORE kural
_ALLOW_FALLBACK = {"v": False}                                   # kadaisi marubadi round-la mattum vera engine-a anumadhikkum (line vittu pogaama irukka)
KEEP_NONVERBAL = os.environ.get("KEEP_NONVERBAL", "1") != "0"    # 1 -> dub illaadha chinna sathangal (moochu, munangal, kathal <=0.7s) asal-a serkkum
GEMINI_TTS = os.environ.get("GEMINI_TTS", "0") != "0"            # 0 (default) -> Gemini TTS vendaam (mosamaana kural); 1 -> mattum use pannum
STRICT_VOICE = os.environ.get("STRICT_VOICE", "1") != "0"        # 1 -> OmniVoice fail aanaalum Gemini/edge-ku maaraadhu (oru character = oru kural); marubadi try pannum
OMNI_FIT = os.environ.get("OMNI_FIT", "0") != "0"             # 1 -> neelamaana varigalai atempo-vukku munnaadi OmniVoice-ae neram-ku othukki pesum (iyalbaana vegam)
LOUD_MATCH = os.environ.get("LOUD_MATCH", "1") != "0"         # 1 -> ovvoru dub varium asal kural-oda sathathukku (shout/whisper/normal) othukkum
NLLB_FALLBACK = os.environ.get("NLLB_FALLBACK", "1") != "0"   # 1 -> Gemini mozhipeyarkka mudiyaadha varigalai offline NLLB-200 mozhipeyarkkum
EDGE_REF_TEXT = "வணக்கம், நான் உங்க கூட கொஞ்சம் பேசணும். இன்னைக்கு என்ன நடந்துச்சுன்னு சொல்லுங்க, நான் கேக்குறேன்."
OMNI = {"model": None, "refs": {}, "tried": False, "fails": 0, "off_until": 0.0, "status": ""}
ALLOW_GENERIC_VOICE = os.environ.get("ALLOW_GENERIC_VOICE", "0") == "1"   # 1 -> OmniVoice illaina Gemini/edge pothu kural-la dub panni mudikkum
_omni_lock = threading.Lock()


def omni_load():
    """OmniVoice model-a (Hugging Face-la irundhu) onnu thadavai ethum. GPU illa / fail na None."""
    if OMNI["tried"]:
        if OMNI["model"] is None and OMNI.get("status"):
            REPORT["omni_status"] = OMNI["status"]
        return OMNI["model"]
    OMNI["tried"] = True
    if not OMNI_ENABLE:
        REPORT["omni_status"] = "OMNIVOICE=0 (off)"
        return None
    try:
        import torch
        if not torch.cuda.is_available():
            print("  GPU illa -> OmniVoice skip")
            REPORT["omni_status"] = "GPU illa"
            return None
        _patch_torchaudio_load()
        try:
            import omnivoice  # noqa
        except ImportError:
            print("  omnivoice install aaguthu...")
            sh(f"{sys.executable} -m pip install -q omnivoice", check=False)
            import importlib
            importlib.invalidate_caches()
        from omnivoice import OmniVoice
        print("  OmniVoice model etthuthu (modhal thadavai download aagum)...")
        OMNI["model"] = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0",
                                                  dtype=torch.float16)
        print("  OmniVoice ready")
    except Exception as e:  # noqa
        import traceback
        tb = traceback.format_exc()
        print("  OmniVoice load fail:\n" + tb[-1800:])
        _m = str(e)
        last = ([l for l in tb.strip().splitlines() if l.strip()] or [_m])[-1][:170]
        hint = ""
        if "Higgs" in _m or "soxr" in _m or "transformers" in _m:
            hint = " | pip install -U 'transformers>=5.4.0' soxr omnivoice, appuram bot restart"
        elif any(w in _m.lower() for w in ("connection", "resolve", "offline", "max retries", "timed out")):
            hint = " | Kaggle internet ON-a?"
        elif "out of memory" in _m.lower():
            hint = " | GPU memory illa - bot restart"
        if OMNI_BOOT.get("ok") is False and OMNI_BOOT.get("err"):
            last = _root_of(OMNI_BOOT["err"])[:200]
        OMNI["status"] = "load fail: " + last + hint
        REPORT["omni_status"] = OMNI["status"]
        OMNI["model"] = None
    return OMNI["model"]


def _ref_gender_ok(gender, f0):
    if not f0:
        return True
    if gender == "female":
        return f0 >= 150
    return f0 <= 190


def omni_prepare_refs(chars, lines, edge_voices, lang="ta"):
    """Ovvoru character-kum oru reference kural clip thayaar pannum."""
    voc = os.path.join(WORK, "vocals.wav")
    mask = None
    OMNI["refs"] = {}
    if OMNI_REF != "edge" and os.path.exists(voc):
        try:
            mask = speech_mask(voc)
        except Exception:  # noqa
            mask = None
    ref_text = LANGS[lang]["ref"]
    first_edge = LANGS[lang]["edge"]["male"][0]
    OMNI["ctx"] = dict(chars=chars, lines=lines, mask=mask, voc=voc, edge_voices=edge_voices, lang=lang)   # வரி பேசும்போது reference இல்லன்னா அப்பவே உருவாக்க
    for cid in chars:
        path = os.path.join(WORK, f"ref_{cid}.wav")
        got = None
        if mask is not None:
            try:
                pk = pick_reference(cid, lines, mask, voc)
            except Exception as e:  # noqa
                print(f"  ref {cid} thervu fail: {str(e)[:100]}")
                pk = None
            if pk is not None:
                write_wav(path, pk[0], SR)
                got = (path, None if REF_TEXT_AUTO else pk[1])
                print(f"  ref {cid}: asal kural clip {len(pk[0]) / SR:.1f}s")
        if got is None and OMNI_REF != "orig_only":
            epath = os.path.join(WORK, f"ref_{lang}_{cid}.wav")
            try:                                             # asal clip illa -> edge-tts clip reference (andha mozhiyil)
                ev = edge_voices.get(cid, (first_edge, 0))
                write_wav(epath, edge_tts_np(ref_text, ev), SR)
                got = (epath, ref_text)
            except Exception as e:  # noqa
                print(f"  ref {cid} fail: {str(e)[:100]}")
        if got and os.path.basename(got[0]).startswith("ref_" + lang + "_"):
            print(f"  ⚠️ {cid}: asal kural clip kidaikkala -> generic kural reference (kural match aagaadhu)")
            REPORT["ref_generic"] = REPORT.get("ref_generic", 0) + 1
        if got:
            OMNI["refs"][cid] = got
    if os.environ.get("REF_BORROW", "1") != "0":
        for cid_ in list(OMNI["refs"].keys()):
            if _is_generic_ref(OMNI["refs"][cid_][0]):
                b_ = _borrow_real_ref(cid_, chars)
                if b_ is not None:
                    OMNI["refs"][cid_] = b_
                    REPORT["ref_generic"] = max(0, REPORT.get("ref_generic", 0) - 1)
                    REPORT["ref_borrowed"] = REPORT.get("ref_borrowed", 0) + 1
                    print(f"  ⚠️ {cid_}: asal clip illa -> adhey gender asal kural reference (vera character) use pannuren")
    for cid in list(OMNI["refs"].keys()):                    # reference clip-oda gender character-oda gender-ku othukkanum (pombalaikku aambala kural varaama)
        try:
            c_ = chars.get(cid, {})
            if c_.get("age") == "child" or os.path.basename(OMNI["refs"][cid][0]).startswith("ref_" + lang + "_"):
                continue
            g_ = c_.get("gender", "male")
            f0_ = f0_median(read_wav(OMNI["refs"][cid][0]))
            if _ref_gender_ok(g_, f0_):
                continue
            print(f"  ⚠️ ref {cid}: gender {g_} aanaa reference pitch {f0_:.0f}Hz (opposite) -> maatthuren")
            alt, best_d = None, 0.0
            if mask is not None:
                for ln in lines:
                    d = ln["end"] - ln["start"]
                    if ln.get("speaker") != cid or d < 1.2 or d <= best_d:
                        continue
                    if any(o is not ln and o["start"] < ln["end"] and o["end"] > ln["start"] for o in lines):
                        continue
                    ca = _cut_voc(voc, ln["start"], ln["start"] + min(d, 8.0))
                    fa = f0_median(ca)
                    if len(ca) >= int(1.0 * SR) and fa and _ref_gender_ok(g_, fa):
                        alt, best_d = ca, d
            path = os.path.join(WORK, f"ref_{cid}.wav")
            if alt is not None:
                write_wav(path, alt, SR)
                OMNI["refs"][cid] = (path, None)
            else:
                ev = edge_voices.get(cid, (first_edge, 0))
                epath = os.path.join(WORK, f"ref_{lang}_{cid}.wav")
                write_wav(epath, edge_tts_np(ref_text, ev), SR)
                OMNI["refs"][cid] = (epath, ref_text)
                REPORT["ref_generic"] = REPORT.get("ref_generic", 0) + 1
            REPORT["ref_gender"] = REPORT.get("ref_gender", 0) + 1
        except Exception as e:  # noqa
            print(f"  ref gender check {cid} skip:", str(e)[:100])
    OMNI["ref_stats"] = {}                                   # character -> {emb, f0} (kural check-ku)
    if VOICE_MATCH:
        for cid, rf in OMNI["refs"].items():
            try:
                ra = read_wav(rf[0])
                OMNI["ref_stats"][cid] = {"emb": spk_embed(ra), "f0": f0_median(ra)}
            except Exception as e:  # noqa
                print(f"  ref stats {cid} fail: {str(e)[:100]}")
        print("  reference pitch (Hz):", {c: (round(v["f0"]) if v.get("f0") else None) for c, v in OMNI["ref_stats"].items()})
    KNN["sets"], KNN["cent"] = {}, {}
    if KNN_VC and mask is not None:
        knn_prepare(chars, lines, mask, voc)
    OMNI["refs_emo"] = {}                                    # (character, emotion) -> andha uNarchiyil pesina asal clip
    if mask is not None and (OMNI_EMO_REF or OMNI_STYLE_REF):   # emotion-wise clip; STYLE_REF-la base kural-oda othukkaadha clip reject aagum
        for cid in chars:
            base_e = OMNI.get("ref_stats", {}).get(cid, {}).get("emb")
            if base_e is None and not OMNI_EMO_REF:
                continue
            others_ = [o for o in lines if o.get("speaker") != cid]
            for emo in ("angry", "shout", "sad", "scared", "happy", "whisper"):
                cand = []
                for ln in lines:
                    if ln.get("speaker") != cid or ln.get("emotion") != emo:
                        continue
                    d = ln["end"] - ln["start"]
                    if not 1.5 <= d <= 14.0:
                        continue
                    if any(o["start"] < ln["end"] and o["end"] > ln["start"] for o in others_):
                        continue
                    a, b = int(ln["start"] / FRAME), int(ln["end"] / FRAME)
                    frac = float(mask[a:b].mean()) if b > a else 0.0
                    if frac >= 0.5:
                        cand.append((frac * min(d, 8.0), ln))
                for _, ln in sorted(cand, key=lambda t: -t[0])[:3]:
                    ca = _cut_voc(voc, ln["start"], ln["start"] + min(ln["end"] - ln["start"], 10.0))
                    if len(ca) < int(1.0 * SR):
                        continue
                    if not OMNI_EMO_REF:
                        ce = spk_embed(ca)
                        if ce is None or float(np.dot(ce, base_e)) < STYLE_REF_MIN_SIM:
                            continue                           # vera kural pola irukku -> base kural-ae
                    epath = os.path.join(WORK, f"ref_{cid}_{emo}.wav")
                    write_wav(epath, ca, SR)
                    OMNI["refs_emo"][(cid, emo)] = (epath, None if (REF_TEXT_AUTO or ln.get("md")) else ln["original"])
                    break
        print(f"  OmniVoice emotion reference clips: {len(OMNI['refs_emo'])}")
    for cid, rf in OMNI["refs"].items():                      # OmniVoice illaama edge-ku poyaalum asal nadigar pitch-ku kittaa irukkum
        try:
            if os.path.basename(rf[0]).startswith("ref_" + lang + "_") or cid not in edge_voices:
                continue
            f0_ = (OMNI.get("ref_stats", {}).get(cid) or {}).get("f0") or f0_median(read_wav(rf[0]))
            if not f0_:
                continue
            base_ = 205.0 if chars.get(cid, {}).get("gender") == "female" else 125.0
            hz_ = int(max(-35, min(35, 0.6 * (f0_ - base_))))
            edge_voices[cid] = (edge_voices[cid][0], hz_)
        except Exception as e:  # noqa
            print(f"  edge pitch match {cid} skip:", str(e)[:80])
    n_orig = sum(1 for v in OMNI["refs"].values() if not os.path.basename(v[0]).startswith("ref_" + lang + "_"))
    print(f"  OmniVoice reference: {len(OMNI['refs'])}/{len(chars)} characters ({n_orig} asal kural clone, "
          f"{len(OMNI['refs']) - n_orig} edge-tts reference)")



# ------------------- kNN-VC: asal nadigar kural-ukku mari (free, MIT) -------------------
KNN_VC = os.environ.get("KNN_VC", "0") != "0"                       # OmniVoice kural-ai asal nadigar kural-ukku maatrum (torch.hub: bshall/knn-vc)
KNN_MIN_SEC = float(os.environ.get("KNN_MIN_SEC", "8"))           # character-oda suththamaana asal pechu idhukkum kammi na kNN-VC use pannaadhu
KNN_MAX_SEC = float(os.environ.get("KNN_MAX_SEC", "150"))
KNN_MIN_LINE = float(os.environ.get("KNN_MIN_LINE", "0.5"))        # kuttu varigalum matching set-ku (kuttu video-la clean pechu kammi)          # matching set max neram
KNN_TOPK = int(os.environ.get("KNN_TOPK", "4"))
KNN_MIN_GAIN = float(os.environ.get("KNN_MIN_GAIN", "0.04"))        # speaker similarity idhukku mela munnera na mattum maatrum
KNN = {"model": None, "tried": False, "sets": {}, "cent": {}}


def knn_load():
    if KNN["tried"]:
        return KNN["model"]
    KNN["tried"] = True
    if not KNN_VC:
        return None
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        KNN["model"] = torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True, pretrained=True, device=dev)
        print("  kNN-VC (voice conversion) ready")
    except Exception as e:  # noqa
        print("  kNN-VC load fail (OmniVoice kural mattum):", str(e)[:160])
        KNN["model"] = None
    return KNN["model"]


def knn_prepare(chars, lines, mask, voc):
    """Ovvoru character-oda suththamaana asal pechu ellaathaiyum serththu 'matching set' (WavLM features) seyyum."""
    kv = knn_load()
    if kv is None or mask is None:
        return
    for cid in chars:
        try:
            others = [o for o in lines if o.get("speaker") != cid]
            segs, tot = [], 0.0
            for ln in sorted([l for l in lines if l.get("speaker") == cid], key=lambda l: -(l["end"] - l["start"])):
                d = ln["end"] - ln["start"]
                if d < KNN_MIN_LINE or any(o["start"] < ln["end"] and o["end"] > ln["start"] for o in others):
                    continue
                a_, b_ = int(ln["start"] / FRAME), int(ln["end"] / FRAME)
                if b_ <= a_ or float(mask[a_:b_].mean()) < 0.6:
                    continue
                segs.append((ln, d))
                tot += d
                if tot >= KNN_MAX_SEC:
                    break
            STATS.setdefault("clean_sec", {})[cid] = round(tot, 1)
            if tot < KNN_MIN_SEC:
                print(f"  kNN-VC {cid}: asal pechu {tot:.0f}s mattum (<{KNN_MIN_SEC:.0f}s) -> OmniVoice kural appadiye")
                continue
            paths, embs = [], []
            for k, (ln, d) in enumerate(segs):
                x = _cut_voc(voc, ln["start"], ln["start"] + min(d, 12.0))
                if len(x) < int(0.6 * SR):
                    continue
                pth = os.path.join(WORK, f"knn_ref_{cid}_{k}.wav")
                write_wav(pth, _to16k(x), 16000)
                paths.append(pth)
                if len(embs) < 12:
                    e = spk_embed(x)
                    if e is not None:
                        embs.append(e)
            if not paths:
                continue
            KNN["sets"][cid] = kv.get_matching_set(paths)
            if embs:
                c = np.mean(embs, axis=0)
                KNN["cent"][cid] = (c / (np.linalg.norm(c) + 1e-9)).astype(np.float32)
            print(f"  kNN-VC {cid}: {tot:.0f}s asal pechu ({len(paths)} clips) -> matching set ready")
        except Exception as e:  # noqa
            print(f"  kNN-VC {cid} prepare fail:", str(e)[:140])


def knn_convert(a, cid):
    """a (SR) -> asal nadigar kural-la maatriya audio (SR) | None."""
    kv, ms = KNN["model"], KNN["sets"].get(cid)
    if kv is None or ms is None:
        return None
    import torch
    from math import gcd
    from scipy.signal import resample_poly
    tmp = os.path.join(WORK, f"knn_q_{threading.get_ident()}.wav")
    write_wav(tmp, _to16k(np.asarray(a, dtype=np.float32)), 16000)
    with torch.no_grad():
        try:
            q = kv.get_features(tmp, vad_trigger_level=0)         # veliyae irukkura silence-a vettaadhey (neram maaraadhu)
        except TypeError:
            q = kv.get_features(tmp)
        out = kv.match(q, ms, topk=KNN_TOPK)
    y16 = out.detach().cpu().numpy().astype(np.float32).reshape(-1)
    g = gcd(16000, SR)
    y = resample_poly(y16, SR // g, 16000 // g).astype(np.float32)
    pk = float(np.abs(y).max())
    if pk > 1.0:
        y = y / pk
    return y


def knn_pick(a, cid, text, lang):
    """kNN-VC maatriya kural nallaa irundhaa (asal kural-oda adhiga othukkudhu + purigiradhu) adhai tharum; illa na original."""
    cent = KNN["cent"].get(cid)
    if KNN["model"] is None or cid not in KNN["sets"] or cent is None:
        return a
    STATS["knn_total"] = STATS.get("knn_total", 0) + 1
    try:
        conv = knn_convert(a, cid)
        if conv is None or len(conv) < int(0.2 * SR):
            return a
        e0, e1 = spk_embed(a), spk_embed(conv)
        if e0 is None or e1 is None:
            return a
        s0, s1 = float(np.dot(e0, cent)), float(np.dot(e1, cent))
        if s1 < s0 + KNN_MIN_GAIN:
            return a
        if not asr_ok(conv, text, lang):                          # kural maatrina pin pechu purila na vendaam
            return a
        STATS["knn_used"] = STATS.get("knn_used", 0) + 1
        STATS.setdefault("knn_gain", []).append(s1 - s0)
        return conv
    except Exception as e:  # noqa
        print("  kNN-VC convert fail:", str(e)[:120])
        return a


def omni_ensure_ref(cid):
    """இந்த character-க்கு reference குரல் இல்லன்னா (speaker ID மாறியிருக்கலாம் / clip கிடைக்கல) அப்பவே உருவாக்கும்.
    முன்னாடி இங்க None வந்து OmniVoice-ஐ சத்தமில்லாம தவிர்த்துட்டு Gemini/edge பொது குரலுக்கு போயிடும் (அதான் ரோபோ குரல்)."""
    if cid is None:
        return None
    if OMNI["refs"].get(cid):
        return OMNI["refs"][cid]
    ctx = OMNI.get("ctx") or {}
    lang = ctx.get("lang", "ta")
    got = None
    try:                                                     # 1) அசல் வீடியோவில் அந்த character பேசின clip
        if ctx.get("mask") is not None and ctx.get("voc"):
            pk = pick_reference(cid, ctx["lines"], ctx["mask"], ctx["voc"])
            if pk is not None:
                path = os.path.join(WORK, f"ref_{cid}.wav")
                write_wav(path, pk[0], SR)
                got = (path, None if REF_TEXT_AUTO else pk[1])
                print(f"  ref {cid}: (தாமதமா) அசல் குரல் clip {len(pk[0]) / SR:.1f}s")
    except Exception as e:  # noqa
        print(f"  ref {cid} late-pick fail: {str(e)[:100]}")
    if got is None and os.environ.get("REF_BORROW", "1") != "0":     # 1b) adhey gender asal kural (generic-ku munnaadi)
        got = _borrow_real_ref(cid, ctx.get("chars"))
        if got is not None:
            REPORT["ref_borrowed"] = REPORT.get("ref_borrowed", 0) + 1
            print(f"  ⚠️ {cid}: adhey gender asal kural reference use pannuren")
    if got is None:                                          # 2) edge-tts reference (அந்த மொழியில்)
        try:
            ev = (ctx.get("edge_voices") or {}).get(cid) or (LANGS[lang]["edge"]["male"][0], 0)
            epath = os.path.join(WORK, f"ref_{lang}_{cid}.wav")
            write_wav(epath, edge_tts_np(LANGS[lang]["ref"], ev), SR)
            got = (epath, LANGS[lang]["ref"])
            REPORT["ref_generic"] = REPORT.get("ref_generic", 0) + 1
            print(f"  ⚠️ {cid}: reference clip இல்ல -> generic reference")
        except Exception as e:  # noqa
            print(f"  ref {cid} generic fail: {str(e)[:100]}")
    if got is None and OMNI["refs"]:                         # 3) கடைசியா: இருக்கிற ஏதாவது ஒரு reference
        got = next(iter(OMNI["refs"].values()))
        print(f"  ⚠️ {cid}: வேற character reference பயன்படுத்துறேன்")
    if got:
        OMNI["refs"][cid] = got
    return got


def _patch_torchaudio_load():
    """torchaudio.load 'Could not load libtorchcodec' (ffmpeg/torchcodec illa) nu fail aanaa soundfile / ffmpeg-la padikkum.
    OmniVoice reference wav-a torchaudio.load-la thaan padikkum -> adhu fail aanaa ellaa line-um generic kural-ku poidum."""
    try:
        import torch
        import torchaudio
        if getattr(torchaudio, "_nd_patched", False):
            return
        orig = torchaudio.load

        def load(uri, *a, **k):
            try:
                return orig(uri, *a, **k)
            except Exception as e:  # noqa
                if not isinstance(uri, (str, os.PathLike)):
                    raise
                try:
                    import soundfile as sf
                    data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
                    return torch.from_numpy(np.ascontiguousarray(data.T)), int(sr)
                except Exception:  # noqa
                    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(uri), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                                       capture_output=True)
                    if r.returncode != 0 or not r.stdout:
                        raise e
                    return torch.from_numpy(np.frombuffer(r.stdout, dtype=np.float32).copy()).unsqueeze(0), SR
        orig_save = getattr(torchaudio, "save", None)

        def save(uri, src, sample_rate, *a, **k):
            try:
                return orig_save(uri, src, sample_rate, *a, **k)
            except Exception:  # noqa
                import soundfile as sf
                arr = src.detach().cpu().numpy() if hasattr(src, "detach") else np.asarray(src)
                if arr.ndim == 2:
                    arr = arr.T
                sf.write(str(uri), arr, int(sample_rate))
        torchaudio.load = load
        if orig_save is not None:
            torchaudio.save = save
        for _m in list(sys.modules.values()):          # 'from torchaudio import load' nu import pannina module-layum maatthum
            try:
                if getattr(_m, "load", None) is orig:
                    _m.load = load
                if orig_save is not None and getattr(_m, "save", None) is orig_save:
                    _m.save = save
            except Exception:  # noqa
                pass
        torchaudio._nd_patched = True
        print("  torchaudio.load patch (soundfile/ffmpeg fallback) ON")
    except Exception as e:  # noqa
        print("  torchaudio patch skip:", str(e)[:100])


def _omni_to_np(out, m):
    """OmniVoice output (list / tensor / cuda tensor / vera sample-rate) -> SR float32 numpy."""
    x = out[0] if isinstance(out, (list, tuple)) else out
    try:
        import torch
        if torch.is_tensor(x):
            x = x.detach().float().cpu().numpy()
    except Exception:  # noqa
        pass
    a = np.asarray(x, dtype=np.float32).reshape(-1)
    sr = getattr(m, "sampling_rate", None) or getattr(getattr(m, "config", None), "sampling_rate", None) or SR
    try:
        sr = int(sr)
    except Exception:  # noqa
        sr = SR
    if sr > 0 and sr != SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(sr, SR)
        a = resample_poly(a, SR // g, sr // g).astype(np.float32)
    return a


def _omni_ref_text(ref):
    """OmniVoice-oda ulla ASR (Whisper) load aagalena, namma ASR-la reference clip-oda text edukkum."""
    cache = OMNI.setdefault("ref_txt", {})
    key = ref[0]
    if key in cache:
        return cache[key]
    t = None
    try:
        out = _asr_run(_to16k(read_wav(key)), "english")
        t = (out or {}).get("text", "").strip() or None
    except Exception as e:  # noqa
        print("  ref text ASR fail:", str(e)[:100])
    cache[key] = t
    return t


def _omni_generate(m, text, ref, kw, skw, bare=False):
    """m.generate-a pala vidhamaa try pannum (language / duration / ref_text options pirachanai pannina adhai vittuttu).
    Velai seiyra variant-a nyabagam vachukkum. Ellaam fail na ORIGINAL error-a OMNI['last_err']-la vaikkum."""
    if bare:
        rt_ = ref[1] or _omni_ref_text(ref)            # ref_text kuduthaa OmniVoice thaanaaga ASR (torchcodec) odaadhu
        order = []
        if rt_:
            order.append(("bare-wave", {"ref_audio": "__wave__", "ref_text": rt_}, False))
            order.append(("bare-txt", {"ref_text": rt_}, False))
        order.append(("bare", {}, False))
    else:
        k_nolang = {k: v for k, v in kw.items() if k != "language"}
        k_min = {k: v for k, v in kw.items() if k not in ("language", "duration", "speed")}
        order = [("full", dict(kw, **skw), False)]
        if "language" in kw:
            order.append(("no-lang", dict(k_nolang, **skw), False))
        order.append(("min", dict(k_min), False))
        if not k_min.get("ref_text"):
            order.append(("own-asr", dict(k_min), True))
        order.append(("bare", {}, False))
    if not bare:
        k_w = {k: v for k, v in kw.items() if k not in ("language", "duration", "speed")}
        order.append(("wave", dict(k_w, ref_audio="__wave__"), False))
    _patch_torchaudio_load()
    if OMNI.get("tc_broken"):                          # torchcodec udaindhirukku -> file decode illaama tensor variant mudhalil
        order = [o for o in order if o[1].get("ref_audio") == "__wave__"] + [o for o in order if o[1].get("ref_audio") != "__wave__"]
    pref = OMNI.get("variant")
    if pref:
        order.sort(key=lambda t: 0 if t[0] == pref else 1)
    last = None
    for name, extra, need_asr in order:
        e = dict(extra)
        if need_asr:
            rt = _omni_ref_text(ref)
            if not rt:
                continue
            e["ref_text"] = rt
        try:
            ra = e.pop("ref_audio", ref[0])
            if ra == "__wave__" and not e.get("ref_text"):
                rt_w = ref[1] or _omni_ref_text(ref)
                if rt_w:
                    e["ref_text"] = rt_w
            if ra == "__wave__":                       # file decode illaama, tensor-aave kuduppom
                import torch
                ra = (torch.from_numpy(read_wav(ref[0]).astype(np.float32)).unsqueeze(0), SR)
            out = m.generate(text=text, ref_audio=ra, **e)
            a = _omni_to_np(out, m)
            if OMNI.get("variant") != name and not bare:
                OMNI["variant"] = name
                print(f"  OmniVoice generate OK (variant: {name})")
            return a
        except Exception as ex:  # noqa
            last = ex
            OMNI["last_err"] = f"{name}: {type(ex).__name__}: {str(ex).strip()[:220]}"
            if "torchcodec" in str(ex).lower():
                OMNI["tc_broken"] = True
            print("  OmniVoice generate fail ->", OMNI["last_err"])
            if "out of memory" in str(ex).lower():
                free_gpu()
    raise last or RuntimeError("OmniVoice generate fail")


def omni_speak(text, cid, ev=None, emotion="neutral", lang="ta", fit=None, bare=False):
    m = OMNI["model"]
    ref = getattr(_TL, "ref", None) or OMNI.get("refs_emo", {}).get((cid, emotion)) or OMNI["refs"].get(cid)   # andha uNarchi clip irundhaa adhai use pannum
    if m is not None and ref is None:
        ref = omni_ensure_ref(cid)
    if m is None or ref is None or time.time() < OMNI["off_until"]:
        if m is not None and "omni_status" not in REPORT:        # இனி "காரணம் தெரியல" வராது
            REPORT["omni_status"] = (f"'{cid}' character-க்கு reference குரல் உருவாக்க முடியல (refs: {sorted(map(str, OMNI['refs']))})"
                                     if ref is None else "OmniVoice தற்காலிகமா நிறுத்தம் (பல தடவை fail)")
            print("  OmniVoice skip:", REPORT["omni_status"])
        return None
    kw = {}
    if OMNI_PACE == "edge" and ev is not None:
        try:                                                 # asal TTS evvalavu neram pesuthu -> adhey vegam
            kw["duration"] = round(len(edge_tts_np(text, ev, emotion)) / SR + 0.15, 2)
        except Exception:  # noqa
            kw = {}
    if fit is not None:                                      # varikku othukkina neram-ku ore kural-lae pesum (atempo-vukku badhil)
        kw = {"duration": round(float(fit), 2)}
    if not kw and OMNI_PACE != "none" and OMNI_SPEED != 1.0:
        kw["speed"] = OMNI_SPEED
    if OMNI_LANG:
        kw["language"] = LANGS[lang]["code"] if OMNI_LANG.lower() in ("auto", "1", "on", "yes") else OMNI_LANG
    if bare:                                                 # rescue: kuzhappam tharra options ellaam ilaama (duration/language/ref_text)
        kw = {}
    elif ref[1]:
        kw["ref_text"] = ref[1]                              # transcript illaiyaa OmniVoice thaanaaga ketkum
    best = None
    tries = max(1, VOICE_TRIES, VOICE_BEST_OF) if (VOICE_MATCH and OMNI.get("ref_stats", {}).get(cid)) else 1
    with _omni_lock:                                         # oru GPU model -> orey nerathula onnu
        for k in range(tries):
            try:                                             # oru character-ku oru seed -> orey kural; check fail na vera seed
                import torch
                torch.manual_seed((sum(ord(ch) for ch in str(cid)) * 7919 + (getattr(_TL, 'bump', 0) + k * 3) * 104729) % 2**31)
            except Exception:  # noqa
                pass
            skw = {}
            if not bare and OMNI.get("samp_ok", True):          # default: onnum anuppaadhu (pazhaya behaviour); env-la set pannaa mattum
                if OMNI_STEPS > 0:
                    skw["num_step"] = OMNI_STEPS
                if OMNI_POS_TEMP >= 0:
                    skw["position_temperature"] = OMNI_POS_TEMP
                if OMNI_CLASS_TEMP >= 0:
                    skw["class_temperature"] = OMNI_CLASS_TEMP
            a = _omni_generate(m, text, ref, kw, skw, bare)
            if len(a) < int(0.2 * SR):
                continue
            a = squeeze_pauses(trim_silence(a))
            try:
                score, semi, ok = voice_check(a, cid, emotion)
            except Exception as e:  # noqa
                print("  voice_check error:", str(e)[:100])
                score, semi, ok = 0.5, None, True
            if best is None or score > best[0]:
                best = (score, a, semi, ok, _LAST["sim"])
            sim_ = _LAST["sim"]
            if ok and (sim_ is None or sim_ >= VOICE_GOOD_SIM or k + 1 >= VOICE_BEST_OF):
                break
            if not ok and best[3] and k + 1 >= VOICE_BEST_OF:      # oru nalla candidate irukku, melum try vendaam
                break
            STATS["voice_retry"] = STATS.get("voice_retry", 0) + 1
    if best is None:
        raise RuntimeError("OmniVoice too short")
    _, a, semi, ok, bsim = best
    if bsim is not None:
        STATS.setdefault("sims", {}).setdefault(cid, []).append(bsim)
    if not ok and VOICE_PITCH_FIX and semi is not None and abs(semi) > VOICE_MAX_SEMI:
        # poonai / kuzhandhai pola melum uyarndha (alladhu thaazhndha) kural -> asal pitch-ku konduvaruvom
        shift = float(np.clip(-semi + (1.0 if emotion in ("shout", "angry", "scared", "happy") and semi > 0 else 0.0), -7.0, 7.0))
        a = pitch_shift_np(a, shift)
        STATS["pitch_fixed"] = STATS.get("pitch_fixed", 0) + 1
    if KNN["sets"] and not bare:
        with _omni_lock:
            a = knn_pick(a, cid, text, lang)
    return a



# ------------------- Asal kural-ku othukkura: reference thervu + kural check (VOICE_MATCH) -------------------
OMNI_STYLE_REF = os.environ.get("OMNI_STYLE_REF", "0") != "0"        # 1 -> kobam/sogam/kathal variga-ku andha uNarchiyil pesina (aana ADHE kural) clip
STYLE_REF_MIN_SIM = float(os.environ.get("STYLE_REF_MIN_SIM", "0.55"))
REF_TEXT_AUTO = os.environ.get("REF_TEXT_AUTO", "1") != "0"          # 1 -> reference clip-oda text-a OmniVoice-ae ketkum (Gemini text/neram thappaa irundhaa clone kedum)
VOICE_MATCH    = os.environ.get("VOICE_MATCH", "1") != "0"          # 1 -> dub kural asal kural-oda (speaker embedding + pitch) othukkudhaanu paarkkum, illaina vera seed-la marubadi
VOICE_MIN_SIM  = float(os.environ.get("VOICE_MIN_SIM", "0.50"))      # ECAPA cosine kuraivu (0.30-0.45 vara)
VOICE_MAX_SEMI = float(os.environ.get("VOICE_MAX_SEMI", "3.0"))      # asal kural-ai vida evvalavu semitone maaralaam (shout / angry-ku +2 extra)
VOICE_TRIES    = int(os.environ.get("VOICE_TRIES", "6"))
VOICE_BEST_OF  = int(os.environ.get("VOICE_BEST_OF", "3"))           # ovvoru varikkum 3 seed uruvaakki asal kural-oda adhigam othukkura (speaker similarity) thervu
VOICE_GOOD_SIM = float(os.environ.get("VOICE_GOOD_SIM", "0.68"))     # idhukku mela sim irundhaa udane edukkum
REF_LONG_SEC   = float(os.environ.get("REF_LONG_SEC", "6.0"))        # reference kuraindhapatcham idhu varai (neelamaana clean reference = nalla clone)
_LAST = {"sim": None}             # oru varikku max seed try
VOICE_PITCH_FIX = os.environ.get("VOICE_PITCH_FIX", "1") != "0"      # 4 try-kkum pitch off na pitch-a asal pitch-ku sari seyyum (poonai / kuzhandhai kural fix)
REF_TARGET_SEC = float(os.environ.get("REF_TARGET_SEC", "5.0"))      # reference clip kuraindhapatcham evvalavu neram irukkanum (kuttu varigalai serththu)
_SPK = {"clf": None, "tried": False, "dev": "cpu"}


def _spk_clf():
    """ECAPA speaker model (onnu thadavai mattum ethuthu)."""
    if _SPK["tried"]:
        return _SPK["clf"]
    _SPK["tried"] = True
    try:
        import torch
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _SPK["dev"] = dev
        _SPK["clf"] = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                                     savedir=os.path.join(WORK, "spk_ecapa"), run_opts={"device": dev})
    except Exception as e:  # noqa
        print("  speaker model load fail (kural check pitch mattum):", str(e)[:120])
        _SPK["clf"] = None
    return _SPK["clf"]


def spk_embed(x):
    """x = SR (24k) mono float32 -> unit-norm ECAPA embedding (illaina None)."""
    clf = _spk_clf()
    if clf is None or len(x) < int(0.8 * SR):
        return None
    try:
        import torch
        y = _to16k(np.asarray(x, dtype=np.float32))[:16000 * 12]
        with torch.no_grad():
            e = clf.encode_batch(torch.from_numpy(y).unsqueeze(0).to(_SPK["dev"])).squeeze().cpu().numpy()
        return (e / (np.linalg.norm(e) + 1e-9)).astype(np.float32)
    except Exception as e:  # noqa
        print("  spk_embed fail:", str(e)[:100])
        return None


def f0_median(x):
    """Median pitch (Hz) of voiced frames (autocorrelation). Whisper / too short -> None."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) < int(0.35 * SR):
        return None
    y = _to16k(x)
    fs = 16000
    fl, hop = int(0.04 * fs), int(0.02 * fs)
    lo, hi = int(fs / 450), int(fs / 70)
    rms_all = float(np.sqrt((y ** 2).mean() + 1e-12))
    win = np.hanning(fl).astype(np.float32)
    vals = []
    for i in range((len(y) - fl) // hop):
        f = y[i * hop: i * hop + fl]
        f = f - f.mean()
        if float(np.sqrt((f ** 2).mean())) < 0.5 * rms_all:
            continue
        sp = np.fft.rfft(f * win, 2 * fl)
        ac = np.fft.irfft(sp * np.conj(sp))[:fl]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        seg = ac[lo: hi + 2]
        m = float(seg.max())
        if m < 0.5:
            continue
        k = None
        for j in range(1, len(seg) - 1):                  # first strong peak = real period (not octave-down)
            if seg[j] >= 0.9 * m and seg[j] >= seg[j - 1] and seg[j] >= seg[j + 1]:
                k = j
                break
        if k is None:
            continue
        vals.append(fs / (lo + k))
    if len(vals) < 5:
        return None
    return float(np.median(vals))


def pitch_shift_np(x, semi):
    """Neram maaraama pitch maatthum (asetrate + atempo)."""
    r = 2.0 ** (semi / 12.0)
    if abs(semi) < 0.2:
        return x
    af = f"asetrate={int(SR * r)},aresample={SR},atempo={1.0 / r:.5f}"
    p = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-af", af,
                        "-f", "f32le", "-ar", str(SR), "-ac", "1", "-"],
                       input=np.asarray(x, dtype=np.float32).tobytes(), capture_output=True)
    if p.returncode != 0 or not p.stdout:
        return x
    return np.frombuffer(p.stdout, dtype=np.float32).copy()


def voice_check(a, cid, emotion="neutral"):
    """(score, semitone_diff, ok). Asal reference kural-oda eppadi othukkudhu."""
    st = OMNI.get("ref_stats", {}).get(cid)
    if not VOICE_MATCH or not st:
        return 1.0, None, True
    sim = semi = None
    if st.get("emb") is not None:
        e = spk_embed(a)
        if e is not None:
            sim = float(np.dot(e, st["emb"]))
    _LAST["sim"] = sim
    f = f0_median(a)
    if f and st.get("f0"):
        semi = 12.0 * float(np.log2(f / st["f0"]))
    up = VOICE_MAX_SEMI + (2.0 if emotion in ("shout", "angry", "scared", "happy") else 0.0)
    ok = (sim is None or sim >= VOICE_MIN_SIM) and (semi is None or -VOICE_MAX_SEMI <= semi <= up)
    score = (sim if sim is not None else 0.5) - 0.05 * abs(semi or 0.0)
    return score, semi, ok


def _cut_voc(voc, s, e):
    if e - s > 1.2:
        s, e = s + 0.08, e - 0.08
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{s:.2f}", "-t", f"{e - s:.2f}", "-i", voc,
                        "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


def _ref_from_mask(cid, lines, mask, voc):
    """Vari-neram thappaa irundhaalum (subtitle offset), vocals-la 'kural irukkura' idangalil, indha character-oda varigal kitta
    irukkura (mathavanga pesaadha) thundugalai serththu asal-kural reference aakkum."""
    segs = speech_segments(mask, merge=0.3, min_len=0.8)
    others = [o for o in lines if o.get("speaker") != cid]
    mine = [o for o in lines if o.get("speaker") == cid]
    cand = []
    for a, b in segs:
        if any(o["start"] < b and o["end"] > a for o in others):
            continue
        if mine and not any(o["start"] - 2.0 < b and o["end"] + 2.0 > a for o in mine):
            continue
        if _in_song(a, b):
            continue
        cand.append((min(b - a, 8.0), a, b))
    if not cand:
        return None
    parts, tot = [], 0.0
    for d, a, b in sorted(cand, reverse=True):
        if tot >= max(REF_TARGET_SEC, 5.0) or len(parts) >= 6:
            break
        x = _cut_voc(voc, a, a + min(b - a, 8.0))
        if len(x) < int(0.6 * SR):
            continue
        parts += [x, np.zeros(int(0.15 * SR), dtype=np.float32)]
        tot += len(x) / SR
    if not parts or tot < 1.0:
        return None
    print(f"  ref {cid}: vari-neram match aagala -> vocals-la irundhu {tot:.1f}s asal kural eduthen")
    return (np.concatenate(parts[:-1]), None, 0.5 * min(tot, 8.0), 0)


def pick_reference(cid, lines, mask, voc):
    """Character-oda SUTHAMANA asal kural reference: ?mathavanga ore neram pesura idam illa, speech mattum,
    kuttu varigal mattum irundha 2-4 varigalai serththu >= REF_TARGET_SEC. Palla clip irundha 'medoid' (mathavatrodu adhigam othukkura) clip."""
    others = [o for o in lines if o.get("speaker") != cid]
    segs = []
    for ln in lines:
        if ln.get("speaker") != cid:
            continue
        s_, e_ = ln["start"], ln["end"]
        d = e_ - s_
        if d < 0.6:
            continue
        overl = any(o["start"] < e_ and o["end"] > s_ for o in others)                 # mathavanga kuralum kalandhirukkum
        a, b = int(s_ / FRAME), int(e_ / FRAME)
        frac = float(mask[a:b].mean()) if b > a else 0.0
        if frac < 0.3:
            continue
        segs.append((ln, frac, d, overl))
    if not segs:                                       # romba kuttu / neram thappu -> thalarthi (0.35s, 12% kural) paarkkum
        for ln in lines:
            if ln.get("speaker") != cid:
                continue
            s_, e_ = ln["start"], ln["end"]
            a, b = int(s_ / FRAME), int(e_ / FRAME)
            frac = float(mask[a:b].mean()) if b > a else 0.0
            if e_ - s_ >= 0.35 and frac >= 0.12:
                segs.append((ln, frac, e_ - s_, any(o["start"] < e_ and o["end"] > s_ for o in others)))
    clean = [t for t in segs if not t[3]]
    segs = [(l, f, d) for l, f, d, _ in (clean or segs)]    # suththamaana clip illaina kooda asal kural-ae (generic TTS-ku pogaadhu)
    if not segs:
        return _ref_from_mask(cid, lines, mask, voc)
    cands = []                                       # (audio, text|None, score)
    for ln, frac, d in segs:
        if d >= 2.5:
            e2 = ln["start"] + min(d, 10.0)
            emo_w = {"shout": 0.4, "whisper": 0.5, "angry": 0.7, "scared": 0.7, "sad": 0.8}.get(ln.get("emotion"), 1.0)   # casual pechu clip = casual dub
            cands.append((_cut_voc(voc, ln["start"], e2), None if ln.get("md") else ln.get("original"), frac * min(d, 8.0) * emo_w, 1))
    if len(cands) < 3 or max(c[2] for c in cands) < 2.0:       # kuttu varigal mattum -> serththu oru reference aakkum
        order = sorted(segs, key=lambda t: -(t[1] * min(t[2], 5.0)))
        parts, texts, tot = [], [], 0.0
        for ln, frac, d in order:
            if tot >= REF_TARGET_SEC or len(parts) >= 5:
                break
            seg_a = _cut_voc(voc, ln["start"], ln["start"] + min(d, 6.0))
            if len(seg_a) < int(0.4 * SR):
                continue
            parts += [seg_a, np.zeros(int(0.15 * SR), dtype=np.float32)]
            texts.append(ln.get("original") or "")
            tot += d
        if parts and tot >= 1.0:
            txt = None if (any(not t for t in texts) or any(l.get("md") for l, _, _ in order[:len(texts)])) else " ".join(texts)
            cands.append((np.concatenate(parts), txt, 0.5 * min(tot, 8.0), 0))
    cands = [c for c in cands if len(c[0]) >= int(0.8 * SR)]
    if not cands:
        return None
    best = max(cands, key=lambda c: c[2])
    singles = [c for c in cands if c[3] == 1]
    if len(singles) >= 3:                              # medoid: mathavanga-kooda adhigam othukkura clip = suththamaana / orey aal
        embs = [spk_embed(c[0]) for c in singles]
        if all(e is not None for e in embs):
            M = np.stack(embs)
            sims = M @ M.T
            med = (sims.sum(1) - 1.0) / (len(singles) - 1)
            idx = int(np.argmax(med + 0.02 * np.array([c[2] for c in singles])))
            best = singles[idx]
    if len(best[0]) < int(REF_LONG_SEC * SR) and len(singles) >= 2:    # neelam kammi -> adhe kural clip-galai serththu neelamaakkum
        try:
            be = spk_embed(best[0])
            parts, txt_ok, tot = [best[0]], best[1] is not None, len(best[0]) / SR
            for c in sorted([c for c in singles if c is not best], key=lambda c: -c[2]):
                if tot >= REF_LONG_SEC or len(parts) >= 4:
                    break
                if tot + 0.2 + len(c[0]) / SR > 10.0:                  # OmniVoice: 3-10s reference nalladhu (neelam = clone kedum)
                    continue
                ce = spk_embed(c[0])
                if be is not None and ce is not None and float(np.dot(be, ce)) < 0.6:
                    continue                                         # vera kural-pola irukku -> serkkaadhu
                parts += [np.zeros(int(0.2 * SR), dtype=np.float32), c[0]]
                tot += 0.2 + len(c[0]) / SR
            if len(parts) > 1:
                best = (np.concatenate(parts), None, best[2], 0)     # text OmniVoice-ae ketkum
        except Exception as e:  # noqa
            print("  ref lengthen skip:", str(e)[:100])
    return best


# ------------------- Asal kural-ku othukkura (loudness) + offline NLLB fallback -------------------
ENV_HOP = int(0.02 * SR)          # 20ms frame


def orig_envelope():
    """vocals.wav-oda 20ms RMS envelope (asal nadigar kural evvalavu sathama irukku). Memory kuraiya chunk-aa padikkum."""
    voc = os.path.join(WORK, "vocals.wav")
    if not os.path.exists(voc):
        return None
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", voc, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                           capture_output=True)
        x = np.frombuffer(r.stdout, dtype=np.int16)
        n = len(x) // ENV_HOP
        if n < 10:
            return None
        env = np.zeros(n, dtype=np.float32)
        B = 4000
        for a in range(0, n, B):
            b = min(n, a + B)
            fr = x[a * ENV_HOP: b * ENV_HOP].astype(np.float32).reshape(b - a, ENV_HOP) / 32768.0
            env[a:b] = np.sqrt((fr ** 2).mean(axis=1))
        return env
    except Exception as e:  # noqa
        print("  loudness envelope fail:", str(e)[:120])
        return None


def _active_rms(env):
    """Pechu irukkura frame-gal mattum (mouna idaiveli ellaam vittu) RMS."""
    if len(env) < 5:
        return None
    thr = max(0.004, 0.25 * float(np.percentile(env, 90)))
    act = env[env > thr]
    if len(act) < 5:
        return None
    return float(np.sqrt((act ** 2).mean()))


def match_loudness(a, env, start, end):
    """Dub varium, asal varigal pesina sathathukku (kathal / mella / normal) othukkum. Mix-la voice:BGM balance asal maathiriye irukkum."""
    if env is None or len(a) < int(0.3 * SR):
        return a
    try:
        i0, i1 = int(start / 0.02), int(end / 0.02) + 1
        target = _active_rms(env[i0:i1])
        n = len(a) // ENV_HOP
        if target is None or n < 5:
            return a
        d = np.sqrt((a[: n * ENV_HOP].reshape(n, ENV_HOP) ** 2).mean(axis=1))
        cur = _active_rms(d)
        if cur is None or cur < 1e-5:
            return a
        g = float(np.clip(target / cur, 0.35, 3.0))
        out = a * g
        pk = float(np.abs(out).max())
        if pk > 0.97:
            out *= 0.97 / pk
        return out.astype(np.float32)
    except Exception:  # noqa
        return a


NLLB_CODES = {"ta": "tam_Taml", "te": "tel_Telu", "ml": "mal_Mlym", "kn": "kan_Knda", "hi": "hin_Deva"}
_NLLB = {"tried": False, "tok": None, "model": None}


def nllb_translate(src_by_idx, lang):
    """Gemini-yaal mudiyaadha varigalukku offline NLLB-200 (open-dubbing project-la use pannura engine). {idx: text}"""
    if not NLLB_FALLBACK or not src_by_idx or lang not in NLLB_CODES:
        return {}
    try:
        import torch
        if not _NLLB["tried"]:
            _NLLB["tried"] = True
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            name = "facebook/nllb-200-distilled-600M"
            print("  NLLB model etthuthu (modhal thadavai ~2.4GB download)...")
            _NLLB["tok"] = AutoTokenizer.from_pretrained(name, src_lang="eng_Latn")
            m = AutoModelForSeq2SeqLM.from_pretrained(name)
            if torch.cuda.is_available():
                m = m.half().to("cuda")
            _NLLB["model"] = m.eval()
        tok, m = _NLLB["tok"], _NLLB["model"]
        if m is None:
            return {}
        dev = next(m.parameters()).device
        bos = tok.convert_tokens_to_ids(NLLB_CODES[lang])
        items, out = list(src_by_idx.items()), {}
        for a in range(0, len(items), 16):
            check_cancel()
            batch = items[a: a + 16]
            enc = tok([t for _, t in batch], return_tensors="pt", padding=True, truncation=True,
                      max_length=200).to(dev)
            with torch.no_grad():
                ids = m.generate(**enc, forced_bos_token_id=bos, max_new_tokens=200, num_beams=4)
            for (i, _), r in zip(batch, tok.batch_decode(ids, skip_special_tokens=True)):
                out[i] = r.strip()
        return out
    except Cancelled:
        raise
    except Exception as e:  # noqa
        _NLLB["model"] = None
        print("  NLLB fallback fail:", str(e)[:150])
        return {}




def step_tts(script, texts, lang="ta", p0=50, p1=90):
    chars, lines = script["characters"], script["lines"]
    L = LANGS[lang]
    voices = assign_voices(chars)
    edge_voices = assign_edge_voices(chars, lang)
    STATS.update(engine={}, super={}, sped=0, asr_retry=0, shortened=0, voice_retry=0, pitch_fixed=0, pauses_fixed=0, knn_used=0, knn_total=0, knn_gain=[], sims={}, lines_total=len(lines))
    tdir = os.path.join(WORK, "tts", lang)
    os.makedirs(tdir, exist_ok=True)
    print(f"[3] Kural thervu ({L['name']}):", {k: voices[k] for k in voices})
    print(f"[4] {len(lines)} varigalukku {L['name']} kural uruvaakkurom...")
    if VOICE_MODE != "fixed" and omni_load():
        _P("🧠 OmniVoice குரல்களை தயார் பண்றேன்...", p0)
        if SILENT_REF.get("chars"):                      # Silent video: ஒவ்வொரு character-க்கும் user கொடுத்த தனி குரல்
            omni_prepare_refs(chars, lines, edge_voices, lang)   # குரல் கொடுக்காத character-க்கு auto reference
            for cid_, rp_ in SILENT_REF["chars"].items():
                if cid_ not in chars or not rp_ or not os.path.exists(rp_):
                    continue
                OMNI["refs"][cid_] = (rp_, None)
                OMNI.get("ref_stats", {}).pop(cid_, None)
                KNN.get("sets", {}).pop(cid_, None)
                for k_ in [k_ for k_ in OMNI.get("refs_emo", {}) if k_[0] == cid_]:
                    OMNI["refs_emo"].pop(k_, None)
            print("  user கொடுத்த character குரல்கள்:", sorted(SILENT_REF["chars"].keys()))
        elif SILENT_REF.get("path"):                     # Silent video: user கொடுத்த reference குரல் -> எல்லா வரிக்கும் அதே குரல்
            if SILENT_REF.get("per_char") and len(chars) > 1:
                # ஒவ்வொரு character-க்கும் தனி குரல்: எல்லாருக்கும் (gender/age-க்கு ஏத்த) தனி reference, அதிக வரி பேசுறவருக்கு மட்டும் user குரல்
                omni_prepare_refs(chars, lines, edge_voices, lang)
                cnt = {}
                for l_ in lines:
                    cnt[l_.get("speaker")] = cnt.get(l_.get("speaker"), 0) + 1
                main = max((c_ for c_ in chars if c_ in cnt), key=lambda c_: cnt[c_], default=None)
                if main is not None:
                    OMNI["refs"][main] = (SILENT_REF["path"], None)
                    OMNI.get("ref_stats", {}).pop(main, None)
                    OMNI.get("refs_emo", {}).pop(main, None)
                    for k_ in [k_ for k_ in OMNI.get("refs_emo", {}) if k_[0] == main]:
                        OMNI["refs_emo"].pop(k_, None)
                print(f"  ஒவ்வொரு character-க்கும் தனி குரல்; user reference -> {main}")
            else:
                OMNI["refs"] = {cid: (SILENT_REF["path"], None) for cid in chars}   # text இல்ல -> OmniVoice தானே கேட்டு எடுக்கும்
                OMNI["ref_stats"], OMNI["refs_emo"] = {}, {}
                KNN["sets"], KNN["cent"] = {}, {}
                print(f"  OmniVoice reference (user கொடுத்தது): {os.path.basename(SILENT_REF['path'])}")
        else:
            omni_prepare_refs(chars, lines, edge_voices, lang)
    todo = [i for i in range(len(lines)) if str(texts[i]).strip()]
    first_edge = L["edge"]["male"][0]
    env = orig_envelope() if LOUD_MATCH else None
    if env is not None:
        print("  asal kural sathathukku othukkum (loudness match) ON")

    def wav_path(i):
        return os.path.join(tdir, f"{i:05d}.wav")

    def work(i):
        check_cancel()
        ln = lines[i]
        path = wav_path(i)
        if os.path.exists(path):
            return i, read_wav(path)
        c = chars.get(ln["speaker"], {})
        system = style_text(c, ln.get("emotion", "neutral"), lang)
        _TL.line = (ln, lines)                         # super dub: இந்த வரியின் அசல் நடிப்பு
        text = re.sub(r"\s*\.\s*$", "", str(texts[i])).replace(" - ", ", ")   # nadu-vula 'padikkura' maadhiri full-stop varaadhu
        text = tts_text_prep(text) or str(texts[i])
        if lang == "ta":
            text = colloquial(text)                    # kadaisi nimisham varaikkum 'ezhuthu Tamil' irundha pechu Tamil-aa maatthum
            text = ta_numbers(text)
        nxt = lines[i + 1]["start"] if i + 1 < len(lines) else ln["end"] + 1.5
        orig_len = ln["end"] - ln["start"]
        allowed = max(orig_len, min(nxt - ln["start"] - 0.05, orig_len * 1.6 + 0.5))
        ev = edge_voices.get(ln["speaker"], (first_edge, 0))
        emo = ln.get("emotion", "neutral")
        vname = voices.get(ln["speaker"], "Kore")
        try:
            audio = speak(text, vname, system, ev, emo, ln["speaker"], lang)
        except Exception as e:  # noqa
            print(f"  line {i} TTS fail: {str(e)[:120]}")
            return i, np.zeros(int(0.1 * SR), dtype=np.float32)
        for _k in range(0 if VOICE_MODE == "fixed" else ASR_RETRIES):                  # ulaRal/amaidhi/romba neelam -> vera seed-la marubadi
            if tts_sane(audio, text) and asr_ok(audio, text, lang):
                break
            _TL.bump = _k + 1
            try:
                audio = speak(text, vname, system, ev, emo, ln["speaker"], lang)
                STATS["asr_retry"] += 1
            except Exception:  # noqa
                break
            finally:
                _TL.bump = 0
        dur = len(audio) / SR
        cur_text = text
        for _pass in range(2):                         # romba neelamaa irundha 2 thadavai varai suruukki marubadi
            if not (dur > allowed * 1.25 and len(cur_text) > 12):
                break
            try:
                short = shorten(cur_text, max(0.45, allowed / dur * (0.9 if _pass else 1.0)), lang)
                if lang == "ta":
                    short = colloquial(short)
                if in_script(short, L["rng"]):
                    audio = speak(short, vname, system, ev, emo, ln["speaker"], lang)
                    ln.setdefault("short", {})[lang] = short
                    dur = len(audio) / SR
                    cur_text = short
                    STATS["shortened"] += 1
            except Exception as e:  # noqa
                print(f"  line {i} shorten fail: {str(e)[:100]}")
                break
        if VOICE_MODE != "fixed" and OMNI_FIT and dur > allowed * 1.05 and OMNI["model"] is not None:
            try:                                   # atempo (vegam-aakki) badhil: model-ae andha neram-la iyalbaa pesum
                fit_t = max(allowed, dur / MAX_SPEEDUP)
                a2 = omni_speak(cur_text, ln["speaker"], ev, emo, lang, fit=fit_t)
                if a2 is not None and 0.7 * fit_t <= len(a2) / SR <= dur * 1.02:
                    audio, dur = a2, len(a2) / SR
            except Exception as e:  # noqa
                print(f"  line {i} fit fail: {str(e)[:100]}")
        if dur > allowed:
            if dur / allowed > 1.15:
                STATS["sped"] += 1
            audio = speed_np(audio, min(dur / allowed, MAX_SPEEDUP))
        audio = match_loudness(audio, env, ln["start"], ln["end"])
        audio = declick(audio)
        write_wav(path, audio)
        return i, audio

    results = {i: np.zeros(0, dtype=np.float32) for i in range(len(lines))}
    _workers = 1 if (VOICE_MODE != "fixed" and OMNI["model"] is not None) else TTS_WORKERS   # GPU model orey nerathula onnu dhaan; thread-ellaam ASR/GPU-la mothi fail aagum
    with ThreadPoolExecutor(max_workers=_workers) as ex:
        for k, (i, a_) in enumerate(ex.map(work, todo)):
            results[i] = a_
            _P(f"🎙️ {L['native']} குரல் உருவாக்குறேன் ({k+1}/{len(todo)} வரிகள்)",
               p0 + (p1 - p0) * 0.9 * (k + 1) / max(1, len(todo)))
            if k % 10 == 0:
                print(f"  {k+1}/{len(todo)}")
    # fail aana varigalai thaniya marubadi (cache-la illaadhavai)
    for rnd in range(4):
        _ALLOW_FALLBACK["v"] = (rnd == 3)                  # 3 round same kural-la try; 4-vadhu round-la vera engine (line illaama pogaadhu)
        failed = [i for i in todo if not os.path.exists(wav_path(i))]
        if not failed:
            break
        print(f"  {len(failed)} varigal fail aachu, marubadi try (round {rnd+1})...")
        time.sleep(10)
        for i in failed:
            check_cancel()
            _, results[i] = work(i)
    _ALLOW_FALLBACK["v"] = False
    _TL.line = (None, None)
    failed = [i for i in todo if not os.path.exists(wav_path(i))]
    if failed:                                             # kadaisi uyir-kaappu: edge-tts (vera vera kural + suththamaana text) - vari amaithiyaa pogaadhu
        print(f"  {len(failed)} varigal innum varala -> emergency edge-tts pass")
        pool_ = list(L["edge"]["male"]) + list(L["edge"]["female"])
        for i in failed:
            ln = lines[i]
            ev0 = edge_voices.get(ln["speaker"], (first_edge, 0))
            cands_ = [ev0] + [(v_, ev0[1]) for v_ in pool_ if v_ != ev0[0]]
            t_ = _sanitize_tts(str(texts[i]))
            for ev_ in cands_[:4]:
                try:
                    a_ = edge_tts_np(t_, ev_, ln.get("emotion", "neutral"))
                    if len(a_) < int(0.15 * SR):
                        continue
                    a_ = _match_fallback(a_, ln["speaker"])
                    nxt_ = lines[i + 1]["start"] if i + 1 < len(lines) else ln["end"] + 1.5
                    allowed_ = max(ln["end"] - ln["start"], min(nxt_ - ln["start"] - 0.05, (ln["end"] - ln["start"]) * 1.6 + 0.5))
                    if len(a_) / SR > allowed_:
                        a_ = speed_np(a_, min(len(a_) / SR / allowed_, MAX_SPEEDUP))
                    a_ = declick(match_loudness(a_, env, ln["start"], ln["end"]))
                    write_wav(wav_path(i), a_)
                    results[i] = a_
                    _eng("edge")
                    break
                except Exception as e:  # noqa
                    print(f"  emergency line {i} fail: {str(e)[:100]}")
                    time.sleep(1)
    failed = [i for i in todo if not os.path.exists(wav_path(i))]
    STATS["tts_failed"] = len(failed)
    STATS["untranslated"] = len(lines) - len(todo)
    return [results[i] for i in range(len(lines))]


# ----------------------------- STEP 5: mix ----------------------------------
def add_song_vocals(track):
    """Paattu idangalil asal paadal kural (vocals.wav) muzhusaa serkkum; music ('no_vocals') BGM-la already irukku."""
    voc = os.path.join(WORK, "vocals.wav")
    if not SONGS or not os.path.exists(voc):
        return 0
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", voc, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                           capture_output=True)
        x = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception as e:  # noqa
        print("  song vocals fail:", str(e)[:120])
        return 0
    n = 0
    for s_, e_ in SONGS:
        i0, i1 = int(max(0, s_) * SR), min(len(x), len(track), int(e_ * SR))
        if i1 - i0 < SR:
            continue
        seg = x[i0:i1].copy()
        f = min(len(seg) // 2, int(0.3 * SR))
        if f > 0:
            seg[:f] *= np.linspace(0, 1, f, dtype=np.float32)
            seg[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
        track[i0:i1] += seg
        n += 1
    return n


def keep_original_where_undubbed(track, lines, audios):
    """Dub kural varaadha idathula: KEEP_ORIGINAL=1 na asal kural-a serkkum. Default (0) -> asal kural VARAADHU
    (andha idam amaithi / BGM mattum). Return: serththa idangal; STATS['undubbed'] = dub illaadha pesum idangal."""
    STATS["undubbed"] = 0
    voc = os.path.join(WORK, "vocals.wav")
    if not os.path.exists(voc):
        return 0
    x = None
    try:
        segs = speech_segments(speech_mask(voc))
        if KEEP_ORIGINAL or KEEP_NONVERBAL:
            r = subprocess.run(["ffmpeg", "-v", "error", "-i", voc, "-ac", "1", "-ar", str(SR),
                                "-f", "s16le", "-"], capture_output=True)
            x = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception as e:  # noqa
        print("  original voice check fail:", str(e)[:120])
        return 0
    spans = []
    for ln, a in zip(lines, audios):
        dur = len(a) / SR
        if dur > 0.3:                      # fail aana (silent) varigal count aagaadhu
            spans.append((ln["start"], max(ln["end"], ln["start"] + dur) + 0.2))
    kept = undub = 0
    for s_, e_ in segs:
        if any(min(e_, b) - max(s_, a) > 0.15 for a, b in spans):
            continue
        if KEEP_SONGS and any(min(e_, b) - max(s_, a) > 0.15 for a, b in SONGS):      # paattu idam already serthachu
            continue
        if not KEEP_ORIGINAL and not (KEEP_NONVERBAL and (e_ - s_) <= 0.7):
            undub += 1
            continue
        i0, i1 = int(max(0, s_ - 0.1) * SR), min(len(x), len(track), int((e_ + 0.1) * SR))
        if i1 - i0 < int(0.2 * SR):
            continue
        seg = x[i0:i1].copy()
        f = min(len(seg) // 2, int(0.05 * SR))
        if f > 0:
            seg[:f] *= np.linspace(0, 1, f)
            seg[-f:] *= np.linspace(1, 0, f)
        track[i0:i1] += seg * 0.9
        kept += 1
    STATS["undubbed"] = undub
    if KEEP_ORIGINAL or kept:
        print(f"  {kept} idathula dub illa -> asal sathathai serthom; {undub} idam amaithi")
    else:
        print(f"  {undub} pesum idathula dub illa -> asal kural serkkala (amaithi)")
    return kept


# ============================ QUALITY MODULE (reliability + original-dub feel) ============================
ASR_CHECK = os.environ.get("ASR_CHECK", "1") != "0"                  # dub vari-a thirumba Whisper-la ketu text-oda othukkudhaa-nu paarkkum
ASR_MODEL = os.environ.get("ASR_MODEL", "openai/whisper-small")
ASR_MODEL_TA = os.environ.get("ASR_MODEL_TA", "vasista22/whisper-tamil-medium")   # Tamil-ku IIT-Madras fine-tuned Whisper (Apache-2.0) - small-a vida romba nalla Tamil ASR
ASR_MAX_CER = float(os.environ.get("ASR_MAX_CER", "0.75"))           # idhukku mela 'ulaRal' -> marubadi uruvaakkum
ASR_RETRIES = int(os.environ.get("ASR_RETRIES", "2"))
WHISPER_FALLBACK = os.environ.get("WHISPER_FALLBACK", "1") != "0"    # Gemini script fail aanaa Whisper-la mattum

SPEAKER_MERGE = os.environ.get("SPEAKER_MERGE", "1") != "0"          # orey aalukku Gemini vera vera ID kudutha merge
SPEAKER_MERGE_THR = float(os.environ.get("SPEAKER_MERGE_THR", "0.76"))
ROOM_MATCH = os.environ.get("ROOM_MATCH", "1") != "0"                # asal kural-oda EQ + echo-vai dub kural-ku poduradhu
ROOM_MAX_WET = float(os.environ.get("ROOM_MAX_WET", "0.12"))
EQ_MAX_DB = float(os.environ.get("EQ_MAX_DB", "4"))
LOUDNORM = os.environ.get("LOUDNORM", "1") != "0"                    # final mix loudness = asal video loudness
_TL = threading.local()
_asr_lock = threading.Lock()
_ASR = {"pipes": {}, "bad_models": set()}
_ROOM = {}
REPORT = {}


def free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:  # noqa
        pass


def _asr_pipe(lang_name="english"):
    key = ASR_MODEL_TA if (str(lang_name).lower() == "tamil" and ASR_MODEL_TA) else ASR_MODEL
    if key in _ASR["bad_models"]:
        if key != ASR_MODEL:                                  # Tamil model load aagala -> pazhaya small-a use pannum
            key = ASR_MODEL
            if key in _ASR["bad_models"]:
                return None
        else:
            return None
    if key not in _ASR["pipes"]:
        try:
            import torch
            from transformers import pipeline
            if not torch.cuda.is_available():
                raise RuntimeError("GPU illa -> ASR check off")
            try:
                _ASR["pipes"][key] = pipeline("automatic-speech-recognition", model=key, device=0, dtype=torch.float16)
            except TypeError:                       # pazhaya transformers
                _ASR["pipes"][key] = pipeline("automatic-speech-recognition", model=key, device=0, torch_dtype=torch.float16)
            print(f"  ASR model ready: {key}")
        except Exception as e:  # noqa
            print(f"  ASR model load fail ({key}):", str(e)[:150])
            _ASR["bad_models"].add(key)
            return _asr_pipe(lang_name) if key != ASR_MODEL else None
    return _ASR["pipes"][key]


def _asr_run(y16, lang_name, timestamps=False):
    pipe = _asr_pipe(lang_name)
    if pipe is None:
        return None
    with _asr_lock:
        return pipe({"raw": y16.astype(np.float32), "sampling_rate": 16000}, chunk_length_s=30,
                    generate_kwargs={"language": lang_name, "task": "transcribe"},
                    return_timestamps=timestamps)


def _to16k(x):
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(16000, SR)
    return resample_poly(x, 16000 // g, SR // g).astype(np.float32)


def _norm_chars(t):
    import unicodedata
    return "".join(ch.lower() for ch in str(t) if ch.isalnum() or unicodedata.category(ch).startswith("M"))


def _cer(ref, hyp):
    a, b = _norm_chars(ref), _norm_chars(hyp)
    if not a:
        return 0.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)


def tts_sane(audio, text):
    """Dependency-illaadha sari paarppu: romba kuttiyaa/neelamaa/amaidhiyaa irundha = ulaRal."""
    n = len(_norm_chars(text))
    if n < 4:
        return True
    dur = len(audio) / SR
    if float(np.sqrt((audio.astype(np.float32) ** 2).mean() + 1e-12)) < 0.003:
        return False
    return 0.25 * n / 14.0 <= dur <= max(2.5, 4.0 * n / 6.0)


def asr_ok(audio, text, lang):
    """True = nalla irukku (alladhu check seiya mudiyala)."""
    if not ASR_CHECK or len(_norm_chars(text)) < 8:
        return True
    try:
        out = _asr_run(_to16k(audio), LANGS[lang]["name"].lower())
    except Exception as e:  # noqa
        print("  ASR check error:", str(e)[:100])
        return True
    if out is None:
        return True
    return _cer(text, out.get("text", "")) <= ASR_MAX_CER


def whisper_fallback(clip, off, chars):
    """Gemini script fail aana chunk-ku: Whisper-la English text + neram eduththu varigal uruvaakkum (speaker = W1)."""
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                           capture_output=True)
        y = np.frombuffer(r.stdout, dtype=np.float32)
        out = _asr_run(y, "english", timestamps=True)
        if not out:
            return []
        chars.setdefault("W1", {"id": "W1", "gender": "male", "age": "adult", "pitch": "mid", "tone": "neutral", "look": ""})
        res = []
        for ck in out.get("chunks", []):
            t = str(ck.get("text", "")).strip()
            s_, e_ = (ck.get("timestamp") or (None, None))
            if not t or s_ is None:
                continue
            e_ = e_ if e_ is not None else s_ + 2.0
            if e_ <= s_:
                continue
            res.append({"start": round(off + s_, 2), "end": round(off + e_, 2), "speaker": "W1", "original": t,
                        "english": t, "tamil": "[[TR]]", "to": "", "scene": "", "emotion": "neutral"})
        print(f"  Whisper fallback: {len(res)} varigal")
        REPORT["whisper_lines"] = REPORT.get("whisper_lines", 0) + len(res)
        return res
    except Exception as e:  # noqa
        print("  Whisper fallback fail:", str(e)[:150])
        return []


def fill_tamil_placeholders(lines):
    """[[TR]] varigalai Gemini-la pechu-Tamil-aa maathum. Mudiyalana andha varigalai neekkidum (ulaRal vara koodaadhu)."""
    todo = [l for l in lines if l.get("tamil") == "[[TR]]"]
    if not todo:
        return lines
    for k in range(0, len(todo), 40):
        part = todo[k:k + 40]
        items = [{"id": i, "en": l["english"], "sec": round(l["end"] - l["start"], 1)} for i, l in enumerate(part)]
        prompt = ("Translate each English line into natural spoken Tamil (Tamil script only, movie-dub style, short and "
                  "speakable in about 'sec' seconds). Return ONLY JSON: {\"lines\":[{\"id\":0,\"tamil\":\"...\"}]}\n\n"
                  + json.dumps(items, ensure_ascii=False))
        try:
            r = gen(prompt, types.GenerateContentConfig(response_mime_type="application/json", temperature=0.4), what="fb-translate")
            for it in parse_json(r.text).get("lines", []):
                if 0 <= int(it["id"]) < len(part) and str(it.get("tamil", "")).strip():
                    part[int(it["id"])]["tamil"] = str(it["tamil"]).strip()
        except Exception as e:  # noqa
            print("  fallback translate fail:", str(e)[:120])
    left = [l for l in todo if l.get("tamil") == "[[TR]]"]
    if left:                                                  # Gemini mudiyala -> offline NLLB (internet/quota thevai illa)
        print(f"  {len(left)} varigal Gemini-la varala -> NLLB offline try...")
        got_ = nllb_translate({i: (l.get("english") or "") for i, l in enumerate(left) if l.get("english")}, "ta")
        for i, t in got_.items():
            if t and in_script(t, LANGS["ta"]["rng"]):
                left[i]["tamil"] = colloquial(t)
    before = len(lines)
    lines = [l for l in lines if l.get("tamil") != "[[TR]]"]
    if before != len(lines):
        print(f"  {before - len(lines)} fallback varigal mozhipeyarkka mudiyala -> neekkapattana")
    return lines


def _read_mono(path, sr):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(r.stdout, dtype=np.float32)


def merge_similar_speakers(script):
    """Orey aalukku Gemini vera vera ID kuduththiruntha (kural maara kaaranam) -> ECAPA speaker embedding-la kandupidichu merge."""
    if not SPEAKER_MERGE or script.get("merged_done"):
        return 0
    voc = os.path.join(WORK, "vocals.wav")
    chars, lines = script["characters"], script["lines"]
    if len(chars) < 2 or not os.path.exists(voc):
        return 0
    merged = 0
    try:
        import torch
        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        clf = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                             savedir=os.path.join(WORK, "spk_ecapa"), run_opts={"device": dev})
        y = _read_mono(voc, 16000)
        by = {}
        for ln in lines:
            by.setdefault(ln["speaker"], []).append(ln)
        embs = {}
        for cid, ls_ in by.items():
            segs = sorted([l for l in ls_ if l["end"] - l["start"] >= 1.5], key=lambda l: l["start"] - l["end"])[:8]
            vs = []
            for l in segs:
                a = y[int(l["start"] * 16000): int(l["end"] * 16000)][:16000 * 12]
                if len(a) < 16000:
                    continue
                with torch.no_grad():
                    e = clf.encode_batch(torch.from_numpy(a).unsqueeze(0).to(dev)).squeeze().cpu().numpy()
                vs.append(e / (np.linalg.norm(e) + 1e-9))
            if vs:
                m = np.mean(vs, 0)
                embs[cid] = m / (np.linalg.norm(m) + 1e-9)
        order = sorted(embs, key=lambda c: -len(by[c]))
        reps, mapping = [], {}

        def overlap(c1_lines, c2_lines):
            tot = 0.0
            for a_ in c1_lines:
                for b_ in c2_lines:
                    tot += max(0.0, min(a_["end"], b_["end"]) - max(a_["start"], b_["start"]))
                    if tot > 0.3:
                        return tot
            return tot
        def alternations(c1_lines, c2_lines):
            """Rendu perum maatri maatri pesinaa (A,B,A,B) = vera vera aal; merge pannaadhu."""
            allx = sorted([(l["start"], 1) for l in c1_lines] + [(l["start"], 2) for l in c2_lines])
            return sum(1 for k in range(1, len(allx)) if allx[k][1] != allx[k - 1][1])
        members = {}
        for cid in order:
            best, bs = None, SPEAKER_MERGE_THR
            for rep in reps:
                if chars.get(rep, {}).get("gender") != chars.get(cid, {}).get("gender"):
                    continue
                sc = float(np.dot(embs[rep], embs[cid]))
                if sc >= bs and overlap(members[rep], by[cid]) <= 0.3 and alternations(members[rep], by[cid]) <= 2:
                    best, bs = rep, sc
            if best is None:
                reps.append(cid)
                members[cid] = list(by[cid])
            else:
                mapping[cid] = best
                members[best] += by[cid]
                print(f"  speaker merge: {cid} -> {best} (similarity {bs:.2f})")
        for ln in lines:
            if ln["speaker"] in mapping:
                ln["speaker"] = mapping[ln["speaker"]]
        for cid in mapping:
            chars.pop(cid, None)
        merged = len(mapping)
        del clf
        free_gpu()
    except Exception as e:  # noqa
        print("  speaker merge skip:", str(e)[:150])
        return 0
    script["merged_done"] = True
    try:
        json.dump(script, open(os.path.join(WORK, "script.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    except Exception:  # noqa
        pass
    return merged



SPK_VERIFY = os.environ.get("SPK_VERIFY", "1") != "0"                # ovvoru variyum asal kural-oda yaaru pesinaanu embedding-la check pannum
SPK_VERIFY_MARGIN = float(os.environ.get("SPK_VERIFY_MARGIN", "0.12"))
SPK_VERIFY_SUB = os.environ.get("SPK_VERIFY_SUB", "0") == "1"       # 1 -> subtitle script-layum embedding-la speaker maathum (siru video-la thappaa maatha vaaippu)


def fix_gender_mismatch(chars, lines, voc):
    """Pombala vari aambala character-ku (alladhu opposite) poyirundhaa: asal kural pitch (f0) paarthu sari character-ku maatthum.
    Romba urudhiyaana (outlier) variyai mattum maatthum. -> 'pombala aambala kural-la varudhu' fix."""
    males = [c for c, v in chars.items() if v.get("gender") == "male" and v.get("age") != "child"]
    females = [c for c, v in chars.items() if v.get("gender") == "female" and v.get("age") != "child"]
    if not males or not females:
        return 0
    f0s = {}
    for i, ln in enumerate(lines):
        d = ln["end"] - ln["start"]
        if d < 1.2 or any(o is not ln and o["start"] < ln["end"] and o["end"] > ln["start"] for o in lines):
            continue
        f = f0_median(_cut_voc(voc, ln["start"], ln["start"] + min(d, 8.0)))
        if f:
            f0s[i] = f
    cnt = {c: sum(1 for l in lines if l["speaker"] == c) for c in chars}
    moved = 0
    for i, f in sorted(f0s.items()):
        ln = lines[i]
        c = ln["speaker"]
        g = chars.get(c, {}).get("gender")
        rest = [f0s[j] for j in f0s if j != i and lines[j]["speaker"] == c]
        m = float(np.median(rest)) if rest else None
        tgt = None
        if g == "male" and ((m is not None and f >= 190 and f >= 1.45 * m) or (m is None and f >= 230)):
            tgt = max(females, key=lambda x: cnt.get(x, 0))
        elif g == "female" and ((m is not None and f <= 140 and f <= m / 1.35) or (m is None and f <= 115)):
            tgt = max(males, key=lambda x: cnt.get(x, 0))
        if tgt:
            print(f"  gender check: {ln['start']:.1f}s {c} ({g}, pitch {f:.0f}Hz) -> {tgt}")
            ln["speaker"] = tgt
            moved += 1
    return moved


def verify_speakers(script):
    """Gemini thappaa 'A pesinaan'-nu sonna varigalai (asal audio-la vera aal kural) sari seyyum;
    asal audio-la kural illaadha (Gemini karpanai) varigalai neekkum. => 'pesaadhavan kural varadhu' fix."""
    if not SPK_VERIFY or script.get("verified_done"):
        return 0, 0
    voc = os.path.join(WORK, "vocals.wav")
    chars, lines = script["characters"], script["lines"]
    if not os.path.exists(voc) or not lines:
        return 0, 0
    moved = dropped = 0
    sub_src = bool(script.get("sub_source"))                    # subtitle-la irundhu vandha vari = unmaiyaana dialogue -> NEEKKAADHU
    try:
        mask = speech_mask(voc)
        keep = []
        for ln in lines:                                        # kural-ae illaadha idam -> karpanai vari
            a, b = int(ln["start"] / FRAME), int(ln["end"] / FRAME)
            frac = float(mask[a:b].mean()) if b > a else 1.0
            if ln["end"] - ln["start"] >= 0.5 and frac < 0.08 and not _in_song(ln["start"], ln["end"]) and not sub_src:
                dropped += 1
                print(f"  verify: {ln['start']:.1f}-{ln['end']:.1f}s asal audio-la kural illa -> vari neekkapattadhu")
                continue
            keep.append(ln)
        lines[:] = keep
        moved += fix_gender_mismatch(chars, lines, voc)
        if len(chars) >= 2 and _spk_clf() is not None and (not sub_src or SPK_VERIFY_SUB):
            embs = []
            for i, ln in enumerate(lines):
                d = ln["end"] - ln["start"]
                ov = any(o is not ln and o["start"] < ln["end"] and o["end"] > ln["start"] for o in lines)
                e = None
                if d >= 1.0 and not ov:
                    e = spk_embed(_cut_voc(voc, ln["start"], ln["start"] + min(d, 10.0)))
                embs.append(e)
            for i, ln in enumerate(lines):
                if embs[i] is None:
                    continue
                sims = {}
                for cid in chars:
                    others = [embs[j] for j, l2 in enumerate(lines) if j != i and l2["speaker"] == cid and embs[j] is not None]
                    if others:
                        c = np.mean(others, 0)
                        sims[cid] = float(np.dot(embs[i], c / (np.linalg.norm(c) + 1e-9)))
                if not sims:
                    continue
                best = max(sims, key=sims.get)
                own = sims.get(ln["speaker"])
                if best != ln["speaker"] and sims[best] >= 0.45 and (own is None or sims[best] > own + SPK_VERIFY_MARGIN) \
                        and chars.get(best, {}).get("gender") == chars.get(ln["speaker"], {}).get("gender"):
                    print(f"  verify: {ln['start']:.1f}s {ln['speaker']} -> {best} (sim {sims[best]:.2f} vs {own if own is None else round(own, 2)})")
                    ln["speaker"] = best
                    moved += 1
        used = {l["speaker"] for l in lines}
        for cid in [c for c in chars if c not in used]:
            chars.pop(cid, None)
    except Exception as e:  # noqa
        print("  speaker verify skip:", str(e)[:150])
        return 0, 0
    script["verified_done"] = True
    try:
        json.dump(script, open(os.path.join(WORK, "script.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    except Exception:  # noqa
        pass
    return moved, dropped


def _band_db(x, n_fft=2048, nfr=3000):
    """Active frames-oda sarasari spectrum (dB) - 64 log-band."""
    n = (len(x) - n_fft) // (n_fft // 2)
    if n < 10:
        return None
    idx = np.arange(n) * (n_fft // 2)
    win = np.hanning(n_fft).astype(np.float32)
    rms = np.array([np.sqrt((x[i:i + n_fft] ** 2).mean()) for i in idx[:: max(1, n // 6000)]])
    thr = max(0.004, 0.25 * float(np.median(rms[rms > 0.002])) if (rms > 0.002).any() else 0.004)
    sel = [i for i in idx[:: max(1, n // nfr)] if np.sqrt((x[i:i + n_fft] ** 2).mean()) > thr]
    if len(sel) < 10:
        return None
    ps = np.mean([np.abs(np.fft.rfft(x[i:i + n_fft] * win)) ** 2 for i in sel], axis=0)
    f = np.fft.rfftfreq(n_fft, 1.0 / SR)
    edges = np.geomspace(80, min(10000, SR / 2 - 100), 65)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (f >= lo) & (f < hi)
        out.append(10 * np.log10(ps[m].mean() + 1e-12) if m.any() else np.nan)
    return edges, np.array(out)


def room_match(track):
    """Dub kural-ku asal kural-oda EQ + echo (room) poduradhu - 'ootla/oorla pesura' maadhiri, studio-la pesina maadhiri alla."""
    if not ROOM_MATCH:
        return track
    voc = os.path.join(WORK, "vocals.wav")
    if not os.path.exists(voc) or float(np.abs(track).max()) < 1e-4:
        return track
    try:
        from scipy.signal import firwin2, oaconvolve, lfilter
        if "p" not in _ROOM:
            vx = _read_mono(voc, SR)
            segs = speech_segments(speech_mask(voc))
            mask = np.zeros(len(vx), dtype=bool)
            for s_, e_ in segs:
                mask[int(s_ * SR): int(e_ * SR)] = True
            _ROOM["vx"], _ROOM["mask"] = vx, mask
            drops = []
            for i, (s_, e_) in enumerate(segs):
                nxt = segs[i + 1][0] if i + 1 < len(segs) else 1e9
                if nxt - e_ < 0.45 or e_ - s_ < 0.6:
                    continue
                a = vx[int((e_ - 0.15) * SR): int(e_ * SR)]
                b = vx[int((e_ + 0.08) * SR): int((e_ + 0.28) * SR)]
                if len(a) < 100 or len(b) < 100:
                    continue
                drops.append(20 * np.log10((np.sqrt((b ** 2).mean()) + 1e-9) / (np.sqrt((a ** 2).mean()) + 1e-9)))
            med = float(np.median(drops)) if len(drops) >= 8 else None
            wet = 0.0 if med is None else float(np.clip((med + 42.0) / 28.0, 0.0, 1.0)) * ROOM_MAX_WET
            _ROOM["p"] = {"med": med, "wet": wet}
        p = _ROOM["p"]
        ob = _band_db(_ROOM["vx"][_ROOM["mask"]])
        db = _band_db(track)
        note = []
        if ob is not None and db is not None:
            edges, o = ob
            _, d = db
            diff = o - d
            diff = diff - np.nanmean(diff)
            diff = np.nan_to_num(np.clip(diff, -EQ_MAX_DB, EQ_MAX_DB)) * 0.6
            centers = np.sqrt(edges[:-1] * edges[1:])
            fr = np.concatenate([[0.0], centers, [min(12000.0, SR / 2 - 50), SR / 2]])
            gn = np.concatenate([[diff[0]], diff, [0.0, 0.0]])
            h = firwin2(1025, fr / (SR / 2), 10 ** (gn / 20.0))
            track = oaconvolve(track, h, mode="same").astype(np.float32)
            note.append(f"EQ +-{float(np.abs(diff).max()):.1f}dB")
        if p["wet"] > 0.01:
            rt = 0.2 + 0.5 * p["wet"] / max(ROOM_MAX_WET, 1e-6)
            n = int(rt * SR)
            t = np.arange(n) / SR
            rng = np.random.default_rng(7)
            h = rng.standard_normal(n) * np.exp(-6.9 * t / rt)
            h = lfilter([0.3], [1, -0.7], h)
            h = np.concatenate([np.zeros(int(0.012 * SR)), h])
            h /= (np.sqrt((h ** 2).sum()) + 1e-9)
            wetsig = oaconvolve(track, h.astype(np.float32), mode="full")[: len(track)]
            track = (track + p["wet"] * wetsig).astype(np.float32)
            note.append(f"echo wet {p['wet']:.2f} rt {rt:.2f}s")
        if note:
            REPORT["room"] = ", ".join(note)
            print("  room match:", REPORT["room"])
    except Exception as e:  # noqa
        print("  room match skip:", str(e)[:150])
    return track


def measure_lufs(video):
    try:
        r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", video, "-map", "0:a:0", "-af", "ebur128=peak=true",
                            "-f", "null", "-"], capture_output=True, text=True)
        m = re.findall(r"I:\s+(-?\d+\.\d+)\s+LUFS", r.stderr)
        if m:
            return float(m[-1])
    except Exception as e:  # noqa
        print("  lufs measure fail:", str(e)[:100])
    return None


AUDIO_PLAN = {}


def _default_plan():
    return dict(enc="aac", codec="aac", ch=2, sr=48000, br=192)


def plan_audio(video):
    """Asal video-vin mudhal audio track-a (codec, bitrate, channels, sample rate) ffprobe-la padichu, dub audio-vai
    adhey maathiri encode panna plan. Dolby Digital Plus -> eac3, Dolby Digital -> ac3, AAC -> aac."""
    plan = _default_plan()
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                            "stream=codec_name,bit_rate,channels,sample_rate:stream_tags=BPS", "-of", "json", video],
                           capture_output=True, text=True)
        st = (json.loads(r.stdout or "{}").get("streams") or [{}])[0]
    except Exception as e:  # noqa
        print("  ffprobe audio fail:", str(e)[:100])
        return plan
    codec = (st.get("codec_name") or "aac").lower()
    chn = int(st.get("channels") or 2)
    ch = 6 if chn >= 6 else (1 if chn == 1 else 2)
    try:
        sr = int(st.get("sample_rate") or 48000)
    except Exception:  # noqa
        sr = 48000
    br = 0
    for v in (st.get("bit_rate"), (st.get("tags") or {}).get("BPS")):
        try:
            br = int(v) // 1000
            if br > 0:
                break
        except Exception:  # noqa
            br = 0
    encs = {"eac3": "eac3", "ac3": "ac3", "aac": "aac", "mp3": "libmp3lame", "opus": "libopus"}
    if codec in encs:
        enc = encs[codec]
    else:                                         # dts / truehd / flac / pcm ... -> nearest vaazhum codec
        enc, codec = ("ac3", "ac3") if ch == 6 else ("aac", "aac")
    if codec in ("ac3", "eac3", "aac") and sr not in (32000, 44100, 48000):
        sr = 48000
    if codec == "opus":
        sr = 48000
    default_br = {"eac3": 640 if ch == 6 else 192, "ac3": 640 if ch == 6 else 192,
                  "aac": 384 if ch == 6 else (96 if ch == 1 else 192),
                  "mp3": 192, "opus": 128 if ch != 6 else 256}[codec]
    br = br or default_br
    if codec == "ac3":
        br = min(br, 640)                         # AC-3 max 640 kbps
    br = max(br, 64)
    plan = dict(enc=enc, codec=codec, ch=ch, sr=sr, br=br)
    print(f"  asal audio: {codec} {chn}ch {sr}Hz ~{br}kbps -> dub audio: {enc} {ch}ch {sr}Hz {br}kbps")
    return plan


def mix_language(total, bgm, lines, audios, lang):
    """Oru mozhiyin kural + BGM-a kalandhu oru audio file (.mka, asal codec-la) aakkum. Video length-ke sariyaa irukkum."""
    check_cancel()
    track = np.zeros(int((total + 5) * SR), dtype=np.float32)
    if SONGS and KEEP_SONGS:                                  # paattu idangal: dub varigal vendaam, asal paattu-a serkkum
        keep = [(ln, a) for ln, a in zip(lines, audios) if not _in_song(ln["start"], ln["start"] + len(a) / SR)]
        lines, audios = [k[0] for k in keep], [k[1] for k in keep]
        print(f"  paattu: {add_song_vocals(track)} idathula asal paattu serthom")
    for idx, (ln, a) in enumerate(zip(lines, audios)):
        s = int(ln["start"] * SR)
        if idx + 1 < len(lines):                           # adutha vari aarambikkum podhu ippo pesura kural romba overlap aanaa, mella fade-out
            lim = int((lines[idx + 1]["start"] + 0.35 - ln["start"]) * SR)
            if 0.3 * SR < lim < len(a):
                a = a[:lim].copy()
                fo = min(int(0.08 * SR), len(a) // 2)
                a[-fo:] *= (0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fo))).astype(np.float32)
        a = np.asarray(a, dtype=np.float32).copy()          # ovvoru variyin rendu mulaiyum fade (click-ke vaaippu illa)
        fi_, fo_ = min(int(0.008 * SR), len(a) // 4), min(int(0.06 * SR), len(a) // 3)
        if fi_ > 1:
            a[:fi_] *= np.linspace(0.0, 1.0, fi_, dtype=np.float32)
        if fo_ > 1:
            a[-fo_:] *= np.linspace(1.0, 0.0, fo_, dtype=np.float32)
        e = min(len(track), s + len(a))
        if s < len(track) and e > s:
            track[s:e] += a[: e - s]
    track = room_match(track)                              # asal kural-oda EQ + echo (dub kural mattum)
    STATS["orig_kept"] = keep_original_where_undubbed(track, lines, audios)
    peak = np.abs(track).max()
    if peak > 1.0:
        track /= peak
    dub_wav = os.path.join(WORK, f"dub_track_{lang}.wav")
    write_wav(dub_wav, track)
    out = os.path.join(WORK, f"mix_{lang}.mka")
    plan = AUDIO_PLAN.get("plan") or _default_plan()

    def build(pl, tail_filter=None, out_path=None, null=False):
        sr, ch = pl["sr"], pl["ch"]
        if ch == 6:      # 5.1: dub -> center (FC), BGM -> L/R + konjam surround
            lay = "pan=5.1|c0=c0+0.25*c2|c1=c1+0.25*c2|c2=c2|c3=0*c0|c4=0.4*c0|c5=0.4*c1"
        elif ch == 1:
            lay = "pan=mono|c0=0.5*c0+0.5*c1+c2"
        else:
            lay = "pan=stereo|c0=c0+c2|c1=c1+c2"
        tail = tail_filter if tail_filter is not None else f"alimiter=limit=0.95"
        fc = (f"[0:a]aformat=channel_layouts=stereo,aresample={sr},volume={BGM_VOLUME}[b];"
              f"[1:a]aformat=channel_layouts=mono,aresample={sr},volume={VOICE_VOLUME}[d];"
              f"[b][d]join=inputs=2:channel_layout=FL+FR+FC:map=0.0-FL|0.1-FR|1.0-FC,{lay},{tail}[a]")
        if null:
            return (f'ffmpeg -hide_banner -nostats -y -i "{bgm}" -i "{dub_wav}" -filter_complex "{fc}" -map "[a]" '
                    f'-t {total:.3f} -f null -')
        br = f"-b:a {pl['br']}k " if pl.get("br") else ""
        dn = ""
        if pl["enc"] in ("ac3", "eac3"):
            dn = f"-dialnorm {int(np.clip(round(AUDIO_PLAN.get('lufs') or -27), -31, -1))} "
        return (f'ffmpeg -y -i "{bgm}" -i "{dub_wav}" -filter_complex "{fc}" -map "[a]" '
                f'-c:a {pl["enc"]} -strict -2 {br}{dn}-ar {sr} -t {total:.3f} "{out}"')

    tail_final = None
    lufs = AUDIO_PLAN.get("lufs")
    if LOUDNORM and lufs is not None:
        try:                                               # 2-pass loudnorm: final mix loudness = asal video loudness
            tgt = float(np.clip(lufs, -31.0, -14.0))
            base = f"loudnorm=I={tgt:.1f}:TP=-1.5:LRA=14"
            r1 = subprocess.run(build(plan, tail_filter=base + ":print_format=json", null=True), shell=True,
                                capture_output=True, text=True)
            m = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", r1.stderr, flags=re.S)
            if m:
                j = json.loads(m[-1])
                tail_final = (f"{base}:measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}:"
                              f"measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true,"
                              f"aresample={plan['sr']},alimiter=limit=0.95")
                REPORT["loudnorm"] = f"{tgt:.1f} LUFS (mix {float(j['input_i']):.1f} -> {tgt:.1f})"
        except Exception as e:  # noqa
            print("  loudnorm skip:", str(e)[:120])
            tail_final = None

    r = sh(build(plan, tail_filter=tail_final), check=False)
    if r.returncode != 0 and tail_final:        # loudnorm-la prachanai -> adhu illaama marubadi
        print("  loudnorm encode fail -> without loudnorm:", r.stderr[-150:])
        r = sh(build(plan), check=False)
    if r.returncode != 0:                      # andha codec-la encode aagala -> AAC fallback (same channels)
        print(f"  {plan['enc']} encode fail -> AAC fallback:", r.stderr[-200:])
        fb = dict(plan, enc="aac", br=384 if plan["ch"] == 6 else (96 if plan["ch"] == 1 else 192), sr=48000)
        sh(build(fb))
    return out


SUBTITLES = os.environ.get("SUBTITLES", "0") != "0"                 # (pazhaya) 1 = soft subtitle
if SUB_MODE not in ("off", "soft", "burn", "both"):
    SUB_MODE = "soft" if SUBTITLES else "off"
SUBS = {}


def _srt_time(t):
    t = max(0.0, t)
    h, rem = divmod(int(t * 1000), 3600000)
    m, rem = divmod(rem, 60000)
    sec, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


def _wrap_sub(text, width=38):
    words, out, cur = str(text).split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        out.append(cur)
    if len(out) > 2:                                       # 2 vari-ku mela vendaam -> rendaa samamaa pirikkum
        half = (len(words) + 1) // 2
        out = [" ".join(words[:half]), " ".join(words[half:])]
    return "\n".join(out)


def write_srt(lines, texts, audios, lang):
    """Dub-la pesura text-a (suruukkina vari irundhaa adhu) .srt file-aa ezhuthum. Neram = dub kural neram."""
    path = os.path.join(WORK, f"sub_{lang}.srt")
    items = []
    for i, ln in enumerate(lines):
        a = audios[i] if i < len(audios) else None
        txt = (ln.get("short", {}) or {}).get(lang) or (texts[i] if i < len(texts) else "")
        txt = str(txt).strip()
        if not txt or a is None or len(a) < int(0.2 * SR):
            continue                                       # dub kural illaadha vari-ku subtitle-um illa
        st = ln["start"]
        en = max(ln["end"], st + len(a) / SR)
        items.append([st, en, txt])
    for k in range(len(items) - 1):                        # adutha vari-oda overlap aagaadhu
        if items[k][1] > items[k + 1][0] - 0.04:
            items[k][1] = max(items[k][0] + 0.5, items[k + 1][0] - 0.04)
    with open(path, "w", encoding="utf-8") as f:
        for n, (st, en, txt) in enumerate(items, 1):
            f.write(f"{n}\n{_srt_time(st)} --> {_srt_time(max(en, st + 0.8))}\n{_wrap_sub(txt)}\n\n")
    print(f"  subtitle: {len(items)} vari -> {path}")
    return path


_OUT_SUB_CACHE = {}


def find_output_sub(video):
    """Output video-la vekka vendiya ORE subtitle: English (content padichu kandupidikkum).
    English illa-naa mattum Tamil fallback. -> (kind, ref, label) | None ; kind = 'stream' | 'file'"""
    key = os.path.abspath(video)
    if key in _OUT_SUB_CACHE:
        return _OUT_SUB_CACHE[key]
    best = {"en": [], "ta": []}
    try:
        side = [f for f in glob.glob(os.path.join(os.path.dirname(key), "*.srt")) if "dubbed" not in os.path.basename(f)]
        cands = []
        for f_ in sorted(side):
            cands.append(("file", f_, f"file {os.path.basename(f_)}", parse_srt_text(open(f_, encoding="utf-8", errors="ignore").read()), 3))
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "s", "-show_entries",
                            "stream=index,codec_name:stream_tags=language,title", "-of", "json", video], capture_output=True, text=True)
        for st_ in json.loads(r.stdout or "{}").get("streams", []):
            if st_.get("codec_name") not in _TEXT_SUB:
                continue
            tg = {k.lower(): str(v).lower() for k, v in (st_.get("tags") or {}).items()}
            lang, title = tg.get("language", ""), tg.get("title", "")
            idx = st_["index"]
            tmp = os.path.join(WORK, f"outsub_probe_{idx}.srt")
            rr = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-map", f"0:{idx}", "-f", "srt", tmp], capture_output=True)
            if rr.returncode != 0 or not os.path.exists(tmp):
                continue
            it = parse_srt_text(open(tmp, encoding="utf-8", errors="ignore").read())
            bonus = 2 if (lang in ("eng", "en", "tam", "ta") or "english" in title or "tamil" in title) else 0
            if re.search(r"sign|song|forced|karaoke|lyric|commentary", title):
                bonus -= 5                                    # Signs & Songs / forced track venaam
            cands.append(("stream", idx, f"#{idx} {lang or '-'} '{title}'", it, bonus))
        for kind, ref, lab, it, bonus in cands:
            texts = [x["text"] for x in it]
            if len(it) < 3:
                continue
            tr, er = _tamil_ratio(texts), _english_ratio(texts)
            if tr >= 0.5:
                best["ta"].append((bonus * 100 + len(it), kind, ref, lab))
            elif er >= 0.22:
                best["en"].append((bonus * 100 + len(it), kind, ref, lab))
    except Exception as e:  # noqa
        print("  output subtitle detect fail:", str(e)[:120])
    pick = None
    for k in ("en", "ta"):
        if best[k]:
            _, kind, ref, lab = sorted(best[k], key=lambda g: -g[0])[0]
            pick = (kind, ref, lab)
            print(f"  output subtitle ({k.upper()}): {lab}  (matha ellaa subtitle-um remove)")
            break
    _OUT_SUB_CACHE[key] = pick
    return pick



def burn_subs(video, srt, out):
    """srt-a video-vulle ottum (libass). Windows path / colon prachanai varaama WORK folder-la irundhu relative name-la odum."""
    check_cancel()
    name = "burn_sub.srt"
    shutil.copy(srt, os.path.join(WORK, name))
    force = (f"FontName={SUB_FONT},FontSize={SUB_SIZE},PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
             f"BorderStyle=1,Outline=1,Shadow=0,Alignment=2,MarginV=14")
    vf = f"subtitles={name}:force_style='{force}'"
    if SUB_FONTS_DIR:
        vf = f"subtitles={name}:fontsdir='{SUB_FONTS_DIR}':force_style='{force}'"
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", os.path.abspath(video), "-map", "0:v:0", "-vf", vf, "-an", "-sn",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", os.path.abspath(out)]
    r = subprocess.run(cmd, cwd=WORK, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-300:])
    print(f"  🔤 Tamil subtitle video-vulle ottiyaachu (font: {SUB_FONT})")


def mux_all(video, mixes, fmt):
    """Ellaa mozhi audio track-aiyum ORE video file-la serkkum (thaniththaniyaa varaadhu)."""
    check_cancel()
    is_mkv = fmt == "mkv"
    n = len(mixes)
    inputs = f'-i "{video}" ' + "".join(f'-i "{p}" ' for _, p in mixes)
    maps = "-map 0:v:0 " + "".join(f"-map {k + 1}:a " for k in range(n))
    sub_list = [(l_, SUBS[l_]) for l_, _ in mixes if SUBS.get(l_) and os.path.exists(SUBS[l_])] if SUB_MODE in ("soft", "both") else []
    keep = []                                                   # asal-la irundhu English subtitle MATTUM (matha ellaam remove)
    if KEEP_ORIG_SUBS:
        pk = find_output_sub(video)
        if pk:
            keep = [pk]
    next_in = n + 1
    if SUB_MODE in ("burn", "both"):                            # Tamil subtitle-a video-vulle ottum (ellaa player-lum theriyum)
        first = next((l_ for l_, _ in mixes if SUBS.get(l_) and os.path.exists(SUBS[l_])), None)
        if first:
            try:
                burned = os.path.join(WORK, "burned_video.mkv")
                burn_subs(video, SUBS[first], burned)
                inputs += f'-i "{burned}" '
                maps = maps.replace("-map 0:v:0 ", f"-map {next_in}:v:0 ", 1)
                next_in += 1
            except Exception as e:  # noqa
                print("  burn subtitle fail (subtitle ottaama video varum):", str(e)[:200])
    for kind, ref, _lab in keep:                                # English subtitle MUDHALIL (default aagum)
        if kind == "stream":
            maps += f"-map 0:{ref} "
        else:
            inputs += f'-i "{ref}" '
            maps += f"-map {next_in}:0 "
            next_in += 1
    for _, sp in sub_list:                                      # dub subtitle track-gal (irundhaa) adhukku appuram
        inputs += f'-i "{sp}" '
        maps += f"-map {next_in}:0 "
        next_in += 1
    orig_subs = keep
    orig_t = is_mkv and ORIG_TRACK
    if orig_t:
        maps += "-map 0:a:0? "                      # asal audio kadaisi track-aa (ORIG_TRACK=1 mattum)
    meta = ""
    for k, (lang, _) in enumerate(mixes):
        L = LANGS[lang]
        meta += f'-metadata:s:a:{k} language={L["tag"]} -metadata:s:a:{k} title="{L["name"]} Dub" '
    if orig_t:
        meta += f'-metadata:s:a:{n} language=und -metadata:s:a:{n} title="Original" '
    disp = "-disposition:a:0 default " + "".join(
        f"-disposition:a:{k} 0 " for k in range(1, n + (1 if orig_t else 0)))
    sub_codec = ""
    if sub_list or orig_subs:
        only_streams = not sub_list and all(k_ == "stream" for k_, _, _ in orig_subs)
        sub_codec = f"-c:s {'copy' if (is_mkv and only_streams) else ('srt' if is_mkv else 'mov_text')} "
        for j in range(len(orig_subs)):
            meta += f'-metadata:s:s:{j} language=eng -metadata:s:s:{j} title="English" '
        for j, (l_, _) in enumerate(sub_list):
            jj = len(orig_subs) + j
            meta += f'-metadata:s:s:{jj} language={LANGS[l_]["tag"]} -metadata:s:s:{jj} title="{LANGS[l_]["name"]}" '
        total_s = len(orig_subs) + len(sub_list)
        if orig_subs:                                           # English subtitle thaan default (keezhe varum)
            disp += "-disposition:s:0 default " + "".join(f"-disposition:s:{j} 0 " for j in range(1, total_s))
        else:
            disp += "".join(f"-disposition:s:{j} 0 " for j in range(total_s))
    tail = "" if is_mkv else "-movflags +faststart "
    out = f'"{OUTPUT_VIDEO}"'
    r = sh(f"ffmpeg -y {inputs}{maps}-c copy {sub_codec}{meta}{disp}{tail}{out}", check=False)
    if r.returncode != 0:                           # video codec container-ku set aagala -> re-encode
        print("  copy fail, video-va re-encode pannuren:", r.stderr[-200:])
        sh(f"ffmpeg -y {inputs}{maps}-c:v libx264 -preset veryfast -crf 20 -c:a copy {sub_codec}{meta}{disp}{tail}{out}")
    print(f"\nMudinjadhu -> {OUTPUT_VIDEO}")


# ----------------------------- MAIN -----------------------------------------
def dub(video, job_dir, progress=print, fmt="mp4", cancel=None, langs=("ta",), voice_mode=None, sub_mode=None):
    """Oru video-va thervu seytha mozhi(galil) dub panni, ORE video file-aa output path-a tharum. (Bot idhai kooppidum)
    voice_mode: "clone" | "fixed" (None = VOICE_MODE env)   sub_mode: "off" | "soft" | "burn" | "both" (None = SUB_MODE env)"""
    global WORK, OUTPUT_VIDEO, CANCEL, _P, VOICE_MODE, SUB_MODE, OMNI_ENABLE, _OMNI_ENSURED
    if voice_mode:
        VOICE_MODE = "fixed" if str(voice_mode).lower() in ("fixed", "edge", "random") else "clone"
    if sub_mode and str(sub_mode).lower() in ("off", "soft", "burn", "both"):
        SUB_MODE = str(sub_mode).lower()
    OMNI_ENABLE = (os.environ.get("OMNIVOICE", "1") != "0") and VOICE_MODE == "clone"
    if VOICE_MODE == "clone" and not _OMNI_ENSURED:
        _OMNI_ENSURED = True
        ensure_omni_deps()
    print(f"  குரல் முறை: {VOICE_MODE} | subtitle: {SUB_MODE}")
    CANCEL = cancel if cancel is not None else threading.Event()

    def _P(msg=None, pct=None):  # noqa: F811  (progress + percentage)
        try:
            progress(msg, pct)
        except TypeError:          # pazhaya progress(msg) mattum edukkum function
            progress(msg)
        except Exception:  # noqa
            pass
    langs = [l for l in LANG_ORDER if l in set(langs)] or ["ta"]
    WORK = os.path.join(job_dir, "work")
    fmt = "mkv" if (str(fmt).lower() == "mkv" or len(langs) > 1) else "mp4"   # pala mozhi -> orey MKV
    OUTPUT_VIDEO = os.path.join(job_dir, f"dubbed_{'_'.join(langs)}.{fmt}")
    os.makedirs(os.path.join(WORK, "tts"), exist_ok=True)
    total = duration(video)
    AUDIO_PLAN["plan"] = plan_audio(video)
    REPORT.clear()
    SUBS.clear()
    AUDIO_PLAN["lufs"] = measure_lufs(video) if LOUDNORM else None
    if AUDIO_PLAN["lufs"] is not None:
        print(f"  asal video loudness: {AUDIO_PLAN['lufs']:.1f} LUFS")
    if OMNI_ENABLE:                                    # OmniVoice illaama dub panna kural match aagaadhu -> modhalle sari paarkkum (neram vilanga vendaam)
        _P("🧠 OmniVoice (அசல் குரல் clone) சரிபார்க்கிறேன்...", 8)
        if OMNI["model"] is None:
            OMNI["tried"] = False                      # munnaadi fail aanaalum marubadi try
        if omni_load() is None and not ALLOW_GENERIC_VOICE:
            raise RuntimeError("OmniVoice load aagala -> " + str(OMNI.get("status") or REPORT.get("omni_status") or "?")[:230]
                               + "  (பொது குரல் வராம இருக்க நிறுத்திட்டேன். அப்படியே வேணும்னா ALLOW_GENERIC_VOICE=1)")
    _P(f"Video: {total/60:.1f} நிமிடம். BGM பிரிக்கிறேன்...", 10)
    bgm = step_bgm(video)
    free_gpu()                                         # demucs memory vidudhalai (neelamaana video-ku OmniVoice-ku idam)
    check_cancel()
    _P("📝 Script எழுதுறேன் (யார் என்ன பேசுறாங்க + நேரம்)...", 30)
    script = step_script(video)
    if REPORT.get("script_err"):
        progress(f"⚠️ Gemini script call-ல பிரச்சனை: {REPORT['script_err']} -> text-only / offline மொழிபெயர்ப்புக்கு மாறினேன். API key / quota பாருங்க.")
    if "ta" in langs and not script.get("tamil_done"):
        _P("📝 தமிழை பேச்சு நடைக்கு மாத்துறேன்...", 46)
        finish_tamil(script)
    n_merged = merge_similar_speakers(script)
    if n_merged:
        REPORT["merged"] = n_merged
        progress(f"👥 {n_merged} duplicate characters-a ore aalaa merge pannitten (kural maaraadhu).")
    n_moved, n_dropped = verify_speakers(script)
    if n_moved or n_dropped:
        REPORT["verify"] = f"{n_moved} வரி குரல் மாற்றம், {n_dropped} வரி நீக்கம்"
    ls = script["lines"]
    voc_ = os.path.join(WORK, "vocals.wav")
    if script.get("external") and ls and os.path.exists(voc_):
        try:                                           # unga script video-vin ethanai sadhaveegatham-a cover pannuthu?
            segs_ = speech_segments(speech_mask(voc_))
            gap_ = sum(1 for a_, b_ in segs_ if not any(min(b_, l["end"]) - max(a_, l["start"]) > 0.15 for l in ls))
            if len(segs_) > 15 and gap_ / len(segs_) > 0.3:
                progress(f"⚠️ Script-ல {len(ls)} வரிகள் மட்டும்தான் இருக்கு, ஆனா வீடியோவுல சுமார் {len(segs_)} பேச்சு "
                         f"இடங்கள் இருக்கு. {gap_} இடங்கள்ல அசல் (English) குரல் அப்படியே இருக்கும். "
                         f"முழு episode script அனுப்பிட்டு மறுபடி முயற்சி பண்ணுங்க.")
        except Exception as e:  # noqa
            print("  script coverage check fail:", str(e)[:100])
    span = f" ({ls[0]['start']:.0f}s - {ls[-1]['end']:.0f}s)" if ls else ""
    names = " + ".join(LANGS[l]["native"] for l in langs)
    _P(f"{len(ls)} வரிகள்{span}, {len(script['characters'])} characters. {names} குரல் உருவாக்குறேன்...", 50)
    mixes, n = [], len(langs)
    for k, lang in enumerate(langs):
        check_cancel()
        L = LANGS[lang]
        p0, p1 = 50 + 40 * k / n, 50 + 40 * (k + 1) / n
        _P(f"🌐 {L['native']} மொழிபெயர்க்கிறேன்...", p0)
        texts = step_translate(script, lang)
        audios = step_tts(script, texts, lang, p0, p1)
        if SUB_MODE != "off":
            try:
                SUBS[lang] = write_srt(script["lines"], texts, audios, lang)
            except Exception as e:  # noqa
                print("  subtitle fail:", str(e)[:120])
        if STATS["tts_failed"]:
            progress(f"⚠️ {L['native']}: {STATS['tts_failed']} வரிகளுக்கு குரல் வரல (TTS/Gemini limit). அந்த இடங்கள்ல அமைதி. மறுபடி அனுப்பிப் பாருங்க.")
        if STATS.get("untranslated"):
            progress(f"⚠️ {L['native']}: {STATS['untranslated']} வரிகளை மொழிபெயர்க்க முடியல, அங்க குரல் இருக்காது (அமைதி). மறுபடி ஓட்டினா சரியாகலாம்.")
        _P(f"🎬 {L['native']} audio கலக்கிறேன்...", p1)
        mixes.append((lang, mix_language(total, bgm, script["lines"], audios, lang)))
        del audios
        if STATS.get("undubbed"):
            progress(f"ℹ️ {L['native']}: {STATS['undubbed']} பேச்சு இடங்கள்ல dub வரி இல்ல -> அசல் குரல் சேர்க்கல (அமைதி). "
                     f"Script-ல அந்த வரிகள் விடுபட்டிருக்கலாம்.")
        _eng_ = STATS.get("engine") or {}
        _fb_ = sum(v for k, v in _eng_.items() if k != "OmniVoice")
        if VOICE_MODE == "clone" and _eng_ and _fb_ and _eng_.get("OmniVoice"):
            progress(f"⚠️ {_fb_}/{STATS.get('lines_total', 0)} வரிகள் OmniVoice-ல வரல (Gemini/edge குரல்). "
                     f"காரணம்: {OMNI.get('last_err') or REPORT.get('omni_status') or 'தெரியல'}")
        if VOICE_MODE == "clone" and STATS.get("engine") and not STATS["engine"].get("OmniVoice"):
            progress(f"⚠️ OmniVoice வேலை செய்யல ({REPORT.get('omni_status', 'காரணம் தெரியல')}) -> Gemini/edge பொது குரல் பயன்படுத்தப்பட்டது. "
                     f"அதனாலதான் அசல் குரல் match ஆகாது, படிக்கிற மாதிரி இருக்கும். Kaggle-ல GPU ON, internet ON இருக்கான்னு பாருங்க.")
        rep_ = [f"📊 {L['native']} report: {STATS.get('lines_total', 0)} வரிகள்"]
        if STATS.get("super"):
            rep_.append("Super dub தேர்வு: " + ", ".join(f"{k} {v}" for k, v in STATS["super"].items()))
        if STATS.get("engine"):
            rep_.append("குரல் இன்ஜின்: " + ", ".join(f"{k} {v}" for k, v in STATS["engine"].items()))
        if STATS.get("sped"):
            rep_.append(f"{STATS['sped']} வரிகள் வேகப்படுத்தப்பட்டன")
        if STATS.get("shortened"):
            rep_.append(f"{STATS['shortened']} சுருக்கப்பட்டன")
        if REPORT.get("ref_gender"):
            rep_.append(f"{REPORT['ref_gender']} reference gender சரிசெய்தல்")
        if REPORT.get("ref_generic"):
            rep_.append(f"⚠️ {REPORT['ref_generic']} characters-ku asal குரல் clip கிடைக்கல")
        if REPORT.get("ref_borrowed"):
            rep_.append(f"{REPORT['ref_borrowed']} characters-ku சொந்த clip இல்ல -> அதே gender அசல் குரல் பயன்படுத்தினேன்")
        if STATS.get("fallback_pitch"):
            rep_.append(f"{STATS['fallback_pitch']} fallback வரிகள் அசல் குரல் pitch-க்கு சரிசெய்தல்")
        if STATS.get("voice_retry") or STATS.get("pitch_fixed"):
            rep_.append(f"குரல் match: {STATS.get('voice_retry', 0)} மறுமுயற்சி, {STATS.get('pitch_fixed', 0)} pitch சரிசெய்தல்")
        if STATS.get("asr_retry"):
            rep_.append(f"{STATS['asr_retry']} உளறல் வரிகள் மறுபடி உருவாக்கப்பட்டன")
        if REPORT.get("merged"):
            rep_.append(f"{REPORT['merged']} characters merge")
        if not REPORT.get("sub_source") and REPORT.get("sub_hint") is not None:
            rep_.append(f"Script: அசல் குரலில் இருந்து | subtitle உதவி {REPORT.get('sub_hint', 0)} வரிகள், {REPORT.get('sub_added', 0)} miss வரிகள் சேர்த்தது")
        if REPORT.get("meaning_fixed"):
            rep_.append(f"{REPORT['meaning_fixed']} வரிகள் அர்த்தம் சரிசெய்யப்பட்டன")
        if REPORT.get("sub_source"):
            rep_.append(f"Subtitle-ல இருந்து script ({REPORT['sub_source']} வரிகள், {REPORT.get('sub_track', '?')})")
        if STATS.get("knn_total"):
            rep_.append(f"அசல் குரல் மாற்றி (kNN-VC): {STATS.get('knn_used', 0)}/{STATS['knn_total']} வரிகள்")
        if STATS.get("pauses_fixed"):
            rep_.append(f"{STATS['pauses_fixed']} நடு இடைவெளி சரி")
        if STATS.get("sims"):
            _weak = []
            _sims = []
            for c, v in STATS["sims"].items():
                m_ = float(np.mean(v))
                if m_ < 0.45:
                    _weak.append(c)
                    _sims.append(f"{c} {m_:.2f} ⚠️(தெளிவான அசல் பேச்சு {STATS.get('clean_sec', {}).get(c, 0):.0f}s)")
                else:
                    _sims.append(f"{c} {m_:.2f}")
            rep_.append("குரல் ஒற்றுமை: " + ", ".join(_sims))
            if _weak:
                rep_.append("⚠️ " + ", ".join(_weak) + ": அசல் தெளிவான பேச்சு கம்மி (மத்தவங்க குரல் கலந்திருக்கு) -> குரல் சரியா match ஆகல. நீளமான வீடியோ / அந்த கேரக்டர் தனியா பேசுற இடம் இருந்தா சரியாகும்")
        if REPORT.get("verify"):
            rep_.append(f"speaker check: {REPORT['verify']}")
        if REPORT.get("whisper_lines"):
            rep_.append(f"{REPORT['whisper_lines']} வரிகள் Whisper fallback")
        if REPORT.get("key_rotations"):
            rep_.append(f"Gemini key {REPORT['key_rotations']} முறை மாறியது")
        if REPORT.get("room"):
            rep_.append(f"room: {REPORT['room']}")
        if REPORT.get("loudnorm"):
            rep_.append(f"loudness: {REPORT['loudnorm']}")
        progress(" | ".join(rep_))
        if STATS.get("orig_kept"):
            progress(f"ℹ️ {L['native']}: {STATS['orig_kept']} இடங்கள்ல சின்ன அசல் சத்தங்கள் (மூச்சு, முனகல், கத்தல்) சேர்த்தேன்.")
    _P("🎬 எல்லாத்தையும் ஒரே வீடியோவில் சேர்க்கிறேன்...", 94)
    mux_all(video, mixes, fmt)
    return OUTPUT_VIDEO


# ============================ SILENT VIDEO MODE (audio illaadha video + subtitle) ============================
# Video-la audio / BGM illa, aana Tamil subtitle irukku -> subtitle-a ovvoru character-kum ORE nilaiyaana kural-la pesa vechchu,
# BGM-um thaanaaga serththu (bgm/ folder-la unga paadal irundhaa adhu, illaina thaanaaga uruvaakkum), subtitle-oda oru video aakkum.
BGM_DIR      = os.environ.get("BGM_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "bgm"))
SIL_BGM_VOL  = float(os.environ.get("SIL_BGM_VOL", "0.35"))      # BGM sathham (0.2 = mella, 0.5 = nalla kekkum)
SIL_DUCK_DB  = float(os.environ.get("SIL_DUCK_DB", "7"))         # pesura idathula BGM-a ivlo dB kuraikkum
SIL_LINE_GAP  = float(os.environ.get("SIL_LINE_GAP", "0.10"))      # ரெண்டு வரிக்கு நடுவுல குறைந்த இடைவெளி (நொடி)
SIL_MAX_SHIFT = float(os.environ.get("SIL_MAX_SHIFT", "2.5"))     # ஒரு வரிய அதிகபட்சம் இவ்ளோ நொடி தள்ளி வைக்கலாம்
SIL_VOICE_RMS = float(os.environ.get("SIL_VOICE_RMS", "0.1"))    # ellaa kuralum ore alavu sathathula
BGM_SR       = 44100

SCREEN_PROMPT = """This video has NO audio. Tamil subtitles are shown on the screen (burned into the picture).
Read EVERY subtitle exactly as shown, with the time it appears and disappears (times relative to the start of THIS clip).
For each subtitle decide WHICH character speaks it (use who is on screen and the story), and their gender / age.
{roster}
Return ONLY JSON:
{{"characters":[{{"id":"C1","gender":"male|female","age":"child|young|adult|elder","pitch":"low|mid|high","tone":"very short note"}}],
 "lines":[{{"start":"MM:SS.s","end":"MM:SS.s","speaker":"C1","tamil":"subtitle text exactly as shown","emotion":"neutral|happy|sad|angry|scared|shout|whisper|calm"}}]}}
The SAME person must ALWAYS keep the SAME id. Do not invent lines that are not on screen. Skip on-screen titles/credits that are not dialogue."""


def screen_script(video):
    """Subtitle track illa (video-la ottiyirukku) -> Gemini screen-la irukkura Tamil subtitle-a padichu script aakkum."""
    proxy = make_proxy(video)
    total = duration(proxy)
    step = CHUNK_MIN * 60
    chars, lines = {}, []
    n = max(1, int(np.ceil(total / step)))
    for i in range(n):
        check_cancel()
        off = i * step
        _P(f"👁️ Screen-ல இருக்கிற subtitle-ஐ படிக்கிறேன் ({i + 1}/{n})", 8 + 22 * i / n)
        clip = os.path.join(WORK, f"scr_chunk_{i}.mp4")
        cut_clip(proxy, off, step, clip)
        roster = ""
        if chars:
            roster = "Characters known from earlier clips (keep ids, add new ids only for new people):\n" + json.dumps(chars, ensure_ascii=False)
        data = None
        for attempt in range(3):
            try:
                for _ in range(max(1, len(KEYS)) * 2):
                    try:
                        f = upload_wait(clip)
                        resp = gen([f, SCREEN_PROMPT.format(roster=roster)],
                                   types.GenerateContentConfig(response_mime_type="application/json", temperature=0.3), what="screen-sub")
                        try:
                            client.files.delete(name=f.name)
                        except Exception:  # noqa
                            pass
                        data = parse_json(resp.text)
                        break
                    except KeyRotated:
                        continue
                if data:
                    break
            except Cancelled:
                raise
            except Exception as e:  # noqa
                print(f"  screen chunk {i + 1} fail (try {attempt + 1}/3): {str(e)[:150]}")
                time.sleep(5)
        if not data:
            continue
        for c in data.get("characters", []):
            if "id" in c:
                chars.setdefault(c["id"], {k: v for k, v in c.items()})
        for ln in data.get("lines", []):
            try:
                s_, e_ = ts_to_sec(ln["start"]) + off, ts_to_sec(ln["end"]) + off
                t_ = str(ln.get("tamil", "")).strip()
                if t_ and e_ > s_:
                    lines.append({"start": round(s_, 2), "end": round(e_, 2), "speaker": str(ln.get("speaker", "C1")), "original": "",
                                  "english": "", "tamil": t_, "to": "", "scene": "", "emotion": ln.get("emotion", "neutral") or "neutral"})
            except Exception:  # noqa
                continue
    lines.sort(key=lambda x: x["start"])
    for sp in {l["speaker"] for l in lines}:
        chars.setdefault(sp, {"id": sp, "gender": "male", "age": "adult", "pitch": "mid", "tone": "neutral"})
    return {"characters": chars, "lines": lines, "tamil_done": True}


def _bgm_files():
    out = []
    for ext in ("mp3", "wav", "m4a", "ogg", "flac", "aac", "opus"):
        out += glob.glob(os.path.join(BGM_DIR, f"*.{ext}")) + glob.glob(os.path.join(BGM_DIR, f"*.{ext.upper()}"))
    return sorted(set(out))


def synth_bgm(total, mood="up"):
    """Royalty-free BGM-a numpy-la thaanaaga uruvaakkum (pad + bass + arpeggio + mella beat). mood: up = ookkam tharum | sad = mella sogam."""
    sr = BGM_SR
    bpm = 96 if mood == "up" else 70
    beat = 60.0 / bpm
    bar = 4 * beat
    n = int((total + 3) * sr)
    out = np.zeros((n, 2), dtype=np.float32)
    # (root midi, chord tones) - up: C G Am F | sad: Am F C G
    prog = [(48, (0, 4, 7)), (43, (0, 4, 7)), (45, (0, 3, 7)), (41, (0, 4, 7))] if mood == "up" else \
           [(45, (0, 3, 7)), (41, (0, 4, 7)), (48, (0, 4, 7)), (43, (0, 4, 7))]

    def hz(m):
        return 440.0 * 2 ** ((m - 69) / 12.0)

    def put(start, w, gl=1.0, gr=1.0):
        s = int(start * sr)
        if s >= n:
            return
        e = min(n, s + len(w))
        out[s:e, 0] += w[: e - s] * gl
        out[s:e, 1] += w[: e - s] * gr

    nb = int(np.ceil((total + 3) / bar))
    tb = np.arange(int((bar + 0.6) * sr)) / sr
    env_pad = np.minimum(tb / 0.5, 1.0) * np.clip((bar + 0.5 - tb) / 0.6, 0, 1)
    ta = np.arange(int(0.9 * sr)) / sr
    tk = np.arange(int(0.22 * sr)) / sr
    kick = (np.sin(2 * np.pi * (50 * tk + 70 * (1 - np.exp(-tk * 30)) / 30)) * np.exp(-tk * 22)).astype(np.float32)
    rng = np.random.default_rng(3)
    for b in range(nb):
        root, tones = prog[b % 4]
        t0 = b * bar
        pad = np.zeros(len(tb), dtype=np.float32)
        for tn in tones:
            f = hz(root + 12 + tn)
            pad += np.sin(2 * np.pi * f * 1.003 * tb) + np.sin(2 * np.pi * f * 0.997 * tb)
        put(t0, (pad * env_pad * 0.045).astype(np.float32), 1.0, 1.0)
        bass = np.sin(2 * np.pi * hz(root - 12) * tb) * env_pad * 0.16
        put(t0, bass.astype(np.float32), 1.0, 1.0)
        pat = (0, 1, 2, 1, 0, 1, 2, 1) if mood == "up" else (0, 2, 1, 2, 0, 2, 1, 2)
        for k, pi in enumerate(pat):
            f = hz(root + 24 + tones[pi])
            w = (np.sin(2 * np.pi * f * ta) + 0.35 * np.sin(2 * np.pi * 2 * f * ta)) * np.exp(-ta * 5.5) * 0.07
            pan = 0.65 + 0.35 * (k % 2)
            put(t0 + k * beat / 2, w.astype(np.float32), pan, 1.65 - pan)
        if mood == "up":
            for kb in (0, 2):
                put(t0 + kb * beat, kick * 0.22, 1.0, 1.0)
            for kh in range(4):                                # mella hi-hat (offbeat)
                nz = np.diff(rng.standard_normal(int(0.05 * sr) + 1)).astype(np.float32) * np.exp(-np.arange(int(0.05 * sr)) / (0.012 * sr))
                put(t0 + (kh + 0.5) * beat, nz * 0.035, 0.9, 0.9)
    out = out[: int((total + 1) * sr)]
    fi, fo = int(2.0 * sr), int(3.0 * sr)
    out[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)[:, None]
    out[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)[:, None]
    pk = float(np.abs(out).max())
    return (out * (0.9 / pk)).astype(np.float32) if pk > 0 else out


def load_bgm_file(path, total):
    """bgm/ folder paattu-a stereo 44.1k-aa eduththu video neelam varai loop pannum."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-stream_loop", "-1", "-i", path, "-t", f"{total + 1:.2f}", "-ac", "2",
                        "-ar", str(BGM_SR), "-f", "f32le", "-"], capture_output=True)
    x = np.frombuffer(r.stdout, dtype=np.float32)
    x = x[: len(x) // 2 * 2].reshape(-1, 2).copy()
    if len(x) < BGM_SR:
        raise RuntimeError("BGM file padikka mudiyala")
    fi, fo = int(1.5 * BGM_SR), int(3.0 * BGM_SR)
    x[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)[:, None]
    x[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)[:, None]
    pk = float(np.abs(x).max())
    return x * (0.9 / pk) if pk > 0 else x


def build_bgm(total, lines):
    import random as _rnd
    files = _bgm_files()
    if files:
        pick = _rnd.choice(files)
        try:
            print(f"  🎵 BGM: {os.path.basename(pick)} (bgm folder)")
            return load_bgm_file(pick, total), os.path.basename(pick)
        except Exception as e:  # noqa
            print("  bgm file fail -> thaanaaga uruvaakkuren:", str(e)[:120])
    sad = sum(1 for l in lines if l.get("emotion") in ("sad", "scared", "whisper"))
    mood = "sad" if lines and sad / len(lines) > 0.4 else "up"
    print(f"  🎵 BGM thaanaaga uruvaakkapattathu (mood: {mood})")
    return synth_bgm(total, mood), f"auto ({'mella sogam' if mood == 'sad' else 'ookkam tharum'})"


BGM_LEVELS = {"low": 0.6, "mid": 1.0, "high": 1.5}                 # BGM அளவு பட்டன் (குறைவு / நடு / அதிகம்) -> SIL_BGM_VOL-ஓட பெருக்கல்


def video_has_audio(video):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type",
                        "-of", "csv=p=0", video], capture_output=True, text=True)
    return "audio" in (r.stdout or "")


def load_original_audio(video, total):
    """வீடியோவோட சொந்த audio (அதுல இருக்குற த்ரில்லிங் இசை) -> 44.1k stereo float32. audio இல்லன்னா None."""
    if not video_has_audio(video):
        return None
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-map", "0:a:0", "-t", f"{total + 1:.2f}", "-ac", "2",
                        "-ar", str(BGM_SR), "-f", "f32le", "-"], capture_output=True)
    x = np.frombuffer(r.stdout, dtype=np.float32)
    x = x[: len(x) // 2 * 2].reshape(-1, 2).copy()
    if len(x) < BGM_SR // 2:
        return None
    n = int((total + 1) * BGM_SR)
    if len(x) < n:
        x = np.concatenate([x, np.zeros((n - len(x), 2), dtype=np.float32)])
    return x[:n]


def mix_silent(total, lines, audios, bgm, bgm_gain=1.0, orig_mode=False):
    """Kural (24k mono) + BGM (44.1k stereo) -> 44.1k stereo wav. Pesura idathula BGM thaanaaga kuraiyum."""
    from scipy.signal import resample_poly
    sr = BGM_SR
    n = len(bgm)
    voice = np.zeros(n, dtype=np.float32)
    duck = np.ones(int(n / (sr * 0.01)) + 2, dtype=np.float32)          # 10ms alavula gain
    g_low = 10 ** (-SIL_DUCK_DB / 20.0)
    cursor = 0.0                                                          # முந்தின குரல் முடியுற நேரம்
    for idx, (ln, a) in enumerate(zip(lines, audios)):
        if a is None or len(a) < int(0.1 * SR):
            continue
        a = a.astype(np.float32)
        act = a[np.abs(a) > 0.01]
        rms = float(np.sqrt((act ** 2).mean())) if len(act) else 0.0
        if rms > 1e-4:
            a = np.clip(a * float(np.clip(SIL_VOICE_RMS / rms, 0.3, 4.0)), -0.95, 0.95)
        # முந்தின வரி இன்னும் பேசிட்டிருந்தா இந்த வரிய கொஞ்சம் தள்ளி வைக்கும் (குரல வெட்டவே வெட்டாது / விடவே விடாது)
        t0 = float(ln["start"])
        t_place = max(t0, cursor + SIL_LINE_GAP)
        t_place = min(t_place, t0 + SIL_MAX_SHIFT)                        # ரொம்ப தள்ளிப்போனா மட்டும் லேசா overlap
        ln["start"] = round(t_place, 2)                                   # subtitle file-உம் குரலோட நேரத்துக்கு வரும்
        ln["end"] = round(max(float(ln["end"]), t_place + len(a) / SR), 2)
        cursor = t_place + len(a) / SR
        w = resample_poly(a, 147, 80).astype(np.float32)                  # 24000 -> 44100
        s = int(t_place * sr)
        e = min(n, s + len(w))
        if s < n and e > s:
            voice[s:e] += w[: e - s]
            duck[int(s / (sr * 0.01)): int(e / (sr * 0.01)) + 1] = g_low
    k = 25                                                                # 0.25s smooth
    sm = np.convolve(duck, np.ones(k, dtype=np.float32) / k, mode="same")
    for i in range(len(sm)):
        a0, a1 = int(i * sr * 0.01), int((i + 1) * sr * 0.01)
        if a0 >= n:
            break
        bgm[a0:a1] *= sm[i]
    if orig_mode:                                                         # அசல் வீடியோ இசை: அதே சத்தத்துல (peak normalize பண்ணாம) வைக்கும்
        mix = bgm * bgm_gain + voice[:, None] * VOICE_VOLUME
    else:
        mix = bgm * SIL_BGM_VOL * bgm_gain + voice[:, None] * VOICE_VOLUME
    pk = float(np.abs(mix).max())
    if pk > 0.95:
        mix *= 0.95 / pk
    path = os.path.join(WORK, "silent_mix.wav")
    x16 = (np.clip(mix, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w_:
        w_.setnchannels(2)
        w_.setsampwidth(2)
        w_.setframerate(sr)
        w_.writeframes(x16.tobytes())
    return path


def fix_missing_voices(lines, texts, audios, ev, lang="ta"):
    """Text இருந்தும் குரல் இல்லாத / ரொம்ப குட்டியா வந்த / சத்தமே இல்லாத வரிகளை தனியா திரும்ப உருவாக்கும்.
    (edge-tts சில வரிக்கு fail ஆனா, பழைய முறையில அந்த வரி அமைதியா போயிடும்.) -> இன்னும் வராத வரிகளோட index list தரும்."""
    first_edge = LANGS[lang]["edge"]["male"][0]
    tdir = os.path.join(WORK, "tts", lang)

    def bad(i):
        a = audios[i]
        return bool(str(texts[i]).strip()) and (a is None or len(a) < int(0.15 * SR) or float(np.abs(a).max()) < 0.02)

    miss = [i for i in range(len(lines)) if bad(i)]
    if not miss:
        return []
    print(f"  குரல் இல்லாத {len(miss)} வரிகள் -> திரும்ப முயற்சி...")
    for i in miss:
        check_cancel()
        raw = str(texts[i])
        tamil_only = re.sub(r"[^\u0B80-\u0BFF0-9 ,.?!]", " ", raw)
        variants = [tts_text_prep(raw) or raw, re.sub(r"\s+", " ", tamil_only).strip(" ,"), re.sub(r"[^\u0B80-\u0BFF ]", " ", raw).strip()]
        voices_try = [ev.get(lines[i].get("speaker"), (first_edge, 0)), (first_edge, 0)]
        got = None
        for v in voices_try:
            for txt in variants:
                if not txt or not re.search(r"[\u0B80-\u0BFF]", txt):
                    continue
                for _ in range(3):
                    try:
                        x = edge_tts_np(txt, v, "neutral")
                        if x is not None and len(x) >= int(0.15 * SR) and float(np.abs(x).max()) >= 0.02:
                            got = x
                            break
                    except Exception as e:  # noqa
                        print(f"    வரி {i} retry fail: {str(e)[:80]}")
                    time.sleep(1.5)
                if got is not None:
                    break
            if got is not None:
                break
        if got is None:
            continue
        ln = lines[i]
        nxt = lines[i + 1]["start"] if i + 1 < len(lines) else ln["end"] + 1.5
        allowed = max(ln["end"] - ln["start"], min(nxt - ln["start"] - 0.05, (ln["end"] - ln["start"]) * 1.6 + 0.5))
        dur = len(got) / SR
        if dur > allowed:
            got = speed_np(got, min(dur / allowed, MAX_SPEEDUP))
        got = declick(got)
        try:
            write_wav(os.path.join(tdir, f"{i:05d}.wav"), got)
        except Exception:  # noqa
            pass
        audios[i] = got
    return [i for i in miss if bad(i)]


# ------------------- Silent video: reference குரல் + காட்சிக்கு ஏத்த BGM -------------------
try:                                                               # scene_bgm.py (அதே folder-ல இருக்கணும்)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import scene_bgm
except Exception as _e:  # noqa
    scene_bgm = None
    print("  scene_bgm.py இல்ல/படிக்க முடியல -> பழைய BGM முறை:", str(_e)[:100])

SCENE_BGM     = os.environ.get("SCENE_BGM", "1") != "0"           # 1 -> காட்சிக்கு ஏத்த BGM (love / horror / action ...). 0 -> பழைய ஒரே BGM
SCENE_MIN_SEC = float(os.environ.get("SCENE_MIN_SEC", "8"))       # இதைவிட குட்டி காட்சிக்கு தனி BGM போடாது (BGM அடிக்கடி மாறாம இருக்க)
SCENE_XFADE   = float(os.environ.get("SCENE_XFADE", "2.0"))       # காட்சி மாறும்போது BGM மெல்ல மாறும் நேரம் (நொடி)
REF_VOICE_MAX_SEC = float(os.environ.get("REF_VOICE_MAX_SEC", "12"))   # reference-ல இருந்து எடுக்கும் அதிகபட்ச நீளம்
REF_VOICE_MIN_SEC = float(os.environ.get("REF_VOICE_MIN_SEC", "2.5"))
SILENT_REF = {"path": None, "per_char": True, "chars": {}}                                       # Silent video-க்கு user கொடுத்த reference clip (step_tts பார்க்கும்)


def prepare_ref_voice(src, tag="main"):
    """User அனுப்பின voice / audio / video-ல இருந்து குரல் மட்டும் எடுத்து OmniVoice reference clip (24k mono wav) உருவாக்கும்.
    Video-வா இருந்தா BGM / சத்தம் நீக்கி குரல் மட்டும் (demucs), அப்புறம் தெளிவா பேசுற பகுதி (<= REF_VOICE_MAX_SEC) எடுக்கும்."""
    wd = os.path.join(WORK, "refvoice" if tag == "main" else f"refvoice_{re.sub(r'[^A-Za-z0-9_]', '_', tag)}")
    os.makedirs(wd, exist_ok=True)
    raw = os.path.join(wd, "raw.wav")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vn", "-t", "120", "-ac", "2", "-ar", "44100",
                        "-c:a", "pcm_s16le", raw], capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(raw) or os.path.getsize(raw) < 20000:
        raise RuntimeError("Reference-ல audio கிடைக்கல (" + (r.stderr or "")[-120:].strip() + ")")
    voc = raw
    try:                                                           # BGM / noise நீக்கி குரல் மட்டும்
        _, voc = _demucs_run(raw, os.path.join(wd, "sep"), gpu_info()[0])
        print("  reference: demucs-ல குரல் மட்டும் பிரிச்சாச்சு")
    except Cancelled:
        raise
    except Exception as e:  # noqa
        print("  reference demucs skip (அசல் audio-வே பயன்படும்):", str(e)[:120])
        voc = raw
    rr = subprocess.run(["ffmpeg", "-v", "error", "-i", voc, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True)
    x = np.frombuffer(rr.stdout, dtype=np.float32).copy()
    hop = int(0.025 * SR)
    nfr = len(x) // hop
    if nfr < int(REF_VOICE_MIN_SEC / 0.025):
        raise RuntimeError("Reference மிகக் குறுகியது. குறைந்தது 4-5 நொடி தெளிவா பேசுற voice அனுப்புங்க.")
    fr = x[: nfr * hop].reshape(nfr, hop)
    rms = np.sqrt((fr ** 2).mean(axis=1))
    loud = rms[rms > 0.002]
    if len(loud) == 0:
        raise RuntimeError("Reference-ல குரல் எதுவும் கேக்கல (அமைதியா இருக்கு).")
    thr = max(0.008, 0.2 * float(np.percentile(loud, 90)))
    act = np.convolve((rms > thr).astype(int), np.ones(13), "same") > 0       # 0.3s வரை சின்ன இடைவெளி = பேச்சு தான்
    win = int(REF_VOICE_MAX_SEC / 0.025)
    if nfr <= win:
        a, b = 0, nfr
    else:
        cs = np.concatenate([[0], np.cumsum(act)])
        best_s, best_v = 0, -1
        for st in range(0, nfr - win + 1, 20):
            v = cs[st + win] - cs[st]
            if v > best_v:
                best_s, best_v = st, v
        a, b = best_s, best_s + win
    seg = trim_silence(x[a * hop: b * hop])
    if len(seg) < int(REF_VOICE_MIN_SEC * SR):
        raise RuntimeError("Reference-ல தெளிவான குரல் போதுமான அளவு இல்ல (குறைந்தது 3 நொடி தெளிவா பேசணும்).")
    pk = float(np.abs(seg).max())
    if pk > 0:
        seg = seg * (0.9 / pk)
    path = os.path.join(wd, "ref_voice.wav")
    write_wav(path, seg.astype(np.float32), SR)
    print(f"  reference குரல் clip: {len(seg) / SR:.1f}s")
    return path


MOOD_PROMPT = """This video has NO audio (a silent clip). The Tamil dialogue (subtitles) with times is given below to help you.
Split THIS clip into SCENES and choose the best background-music mood for each scene by what you SEE and the story.
Allowed moods: romantic, horror, suspense, action, sad, happy, calm, epic.
romantic = love / couple / affection / wedding. horror = ghost / scary / dark / blood. suspense = thriller / tension / investigation / danger building.
action = fight / chase / anger / shouting. sad = crying / loss / emotional. happy = comedy / fun / celebration. calm = normal talking / peaceful / daily life.
epic = hero entry / mass moment / triumph.
Times are MM:SS.s relative to the start of THIS clip. Scenes must cover the whole clip without gaps; each scene at least 6 seconds; change mood only when the scene really changes.
Dialogue:
{dialogue}
Return ONLY JSON: {{"scenes":[{{"start":"MM:SS.s","end":"MM:SS.s","mood":"romantic"}}]}}"""


def _mmss(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def scene_plan(video, total, lines):
    """காட்சி வாரியா BGM mood plan: Gemini வீடியோவை பார்த்து -> [{start,end,mood}]. Gemini முடியலன்னா வசனத்தோட emotion-ல இருந்து."""
    cache = os.path.join(WORK, "scene_plan.json")
    if os.path.exists(cache):
        try:
            with open(cache, encoding="utf-8") as f:
                plan = json.load(f)
            if plan:
                print(f"  scene plan cache: {len(plan)} காட்சிகள்")
                return plan
        except Exception:  # noqa
            pass
    fb = scene_bgm.plan_from_lines(lines, total)
    scenes, ok_chunks = [], 0
    try:
        proxy = make_proxy(video)
        step = CHUNK_MIN * 60
        n = max(1, int(np.ceil(total / step)))
        for i in range(n):
            check_cancel()
            off = i * step
            end = min(total, off + step)
            _P(f"🎬 காட்சிகளை பாத்து BGM mood தேர்ந்தெடுக்கிறேன் ({i + 1}/{n})", 82 + 4 * i / n)
            dia = "\n".join(f"{_mmss(l['start'] - off)} {l.get('speaker', '')}: {str(l.get('tamil', ''))[:90]}"
                            for l in lines if off <= l["start"] < end)[:6000] or "(no dialogue)"
            clip = os.path.join(WORK, f"mood_chunk_{i}.mp4")
            cut_clip(proxy, off, step, clip)
            data = None
            for attempt in range(2):
                try:
                    for _ in range(max(1, len(KEYS)) * 2):
                        try:
                            f = upload_wait(clip)
                            resp = gen([f, MOOD_PROMPT.format(dialogue=dia)],
                                       types.GenerateContentConfig(response_mime_type="application/json", temperature=0.2),
                                       what="scene-mood")
                            try:
                                client.files.delete(name=f.name)
                            except Exception:  # noqa
                                pass
                            data = parse_json(resp.text)
                            break
                        except KeyRotated:
                            continue
                    if data:
                        break
                except Cancelled:
                    raise
                except Exception as e:  # noqa
                    print(f"  scene mood chunk {i + 1} fail (try {attempt + 1}/2): {str(e)[:140]}")
                    time.sleep(4)
            got = []
            for sc in (data or {}).get("scenes", []):
                try:
                    a, b = ts_to_sec(sc["start"]) + off, ts_to_sec(sc["end"]) + off
                    if b > a:
                        got.append({"start": a, "end": min(b, end), "mood": sc.get("mood", "calm")})
                except Exception:  # noqa
                    continue
            if got:
                ok_chunks += 1
                scenes += got
            else:                                                 # இந்த பகுதிக்கு Gemini வரல -> வசன emotion plan
                scenes += [dict(s_, start=max(s_["start"], off), end=min(s_["end"], end)) for s_ in fb
                           if s_["end"] > off and s_["start"] < end]
    except Cancelled:
        raise
    except Exception as e:  # noqa
        print("  scene plan Gemini fail:", str(e)[:150])
        scenes = []
    if not scenes:
        scenes = fb
    plan = scene_bgm.clean_plan(scenes, total, SCENE_MIN_SEC)
    print(f"  scene plan: {len(plan)} காட்சிகள் (Gemini {ok_chunks} பகுதி)")
    try:
        with open(cache, "w", encoding="utf-8") as f:
            json.dump(plan, f, ensure_ascii=False)
    except Exception:  # noqa
        pass
    return plan


def dub_silent(video, job_dir, progress=print, fmt="mp4", cancel=None, ref_voice=None, per_char=True,
               bgm_mode="auto", bgm_level="mid", ask_voices=None):
    """Audio / BGM இல்லாத, Tamil subtitle மட்டும் இருக்கிற video -> subtitle-ஐ பேச வச்சு + காட்சிக்கு ஏத்த BGM சேர்த்து audio-வோட video தரும்.
    per_char=True -> ஒவ்வொரு character-க்கும் தனி குரல் (user reference அதிக வரி பேசுறவருக்கு); False -> எல்லா வரிக்கும் அதே reference குரல்.
    ref_voice = user அனுப்பின voice / audio / video path (OmniVoice-ல அந்த குரல்ல பேசும்; GPU வேணும்).
    bgm_mode = "auto" -> காட்சிக்கு ஏத்த BGM தானா சேர்க்கும் | "none" -> BGM சேர்க்காது; வீடியோவோட அசல் audio (இசை) இருந்தா அதையே வச்சு அதுக்கு மேல குரல் போடும்.
    bgm_level = "low" | "mid" | "high" (BGM / அசல் இசை சத்தம்).
    ask_voices = callable(chars, lines) -> {character_id: voice file path | None}. Script + characters வந்ததும் கூப்பிடும் (bot, user-கிட்ட ஒவ்வொரு character-க்கும் குரல் கேட்கும்).
    ref_voice இல்லன்னா தானா (edge-tts நிலையான குரல்). (Bot-ல 'Silent video' button இதை கூப்பிடும்)"""
    global WORK, OUTPUT_VIDEO, CANCEL, _P, VOICE_MODE, OMNI_ENABLE, _OMNI_ENSURED
    CANCEL = cancel if cancel is not None else threading.Event()

    def _P(msg=None, pct=None):  # noqa: F811
        try:
            progress(msg, pct)
        except TypeError:
            progress(msg)
        except Exception:  # noqa
            pass
    WORK = os.path.join(job_dir, "work")
    fmt = "mkv" if str(fmt).lower() == "mkv" else "mp4"
    OUTPUT_VIDEO = os.path.join(job_dir, f"dubbed_silent.{fmt}")
    os.makedirs(os.path.join(WORK, "tts"), exist_ok=True)
    old = (VOICE_MODE, OMNI_ENABLE)
    VOICE_MODE, OMNI_ENABLE = "fixed", False                 # reference இல்ல: ஒவ்வொரு character-கும் நிலையான குரல்
    SILENT_REF["path"], SILENT_REF["per_char"], SILENT_REF["chars"] = None, bool(per_char), {}
    used_ref = False
    try:
        REPORT.clear()
        SUBS.clear()
        SONGS[:] = []
        total = duration(video)
        if ref_voice and os.path.exists(ref_voice):
            _P("🎤 Reference குரலை தயார் பண்றேன் (குரல் மட்டும் பிரிக்கிறேன்)...", 3)
            try:
                rp = prepare_ref_voice(ref_voice)
                VOICE_MODE, OMNI_ENABLE = "clone", True
                if not _OMNI_ENSURED:
                    _OMNI_ENSURED = True
                    ensure_omni_deps()
                if OMNI["model"] is None:
                    OMNI["tried"] = False
                if omni_load() is None:
                    raise RuntimeError("OmniVoice load ஆகல: " + str(OMNI.get("status") or REPORT.get("omni_status") or "GPU இல்ல?")[:150])
                SILENT_REF["path"], used_ref = rp, True
            except Cancelled:
                raise
            except Exception as e:  # noqa
                VOICE_MODE, OMNI_ENABLE = "fixed", False
                progress(f"⚠️ Reference குரல் பயன்படுத்த முடியல ({str(e)[:170]}) -> Auto குரல்ல தொடர்றேன்.")
        _P(f"🔇 Silent video: {total / 60:.1f} நிமிடம். Subtitle தேடுறேன்...", 5)
        script, screen = None, False
        found = find_input_subs(video)
        try:
            if found["ta"]:
                script = script_from_subs(video, found["ta"][1], "ta", found["en"][1] if found["en"] else None)
            elif found["en"]:
                script = script_from_subs(video, found["en"][1], "en", None)
        except Cancelled:
            raise
        except Exception as e:  # noqa
            print("  subtitle script fail:", str(e)[:150])
        if not script or not script.get("lines"):
            progress("ℹ️ Subtitle track கிடைக்கல -> screen-ல ஒட்டியிருக்கிற subtitle-ஐ Gemini படிக்கும்.")
            script, screen = screen_script(video), True
        if not script["lines"]:
            raise RuntimeError("Subtitle எதுவும் கிடைக்கல (track-உம் இல்ல, screen-ல படிக்கவும் முடியல).")
        lines, chars = script["lines"], script["characters"]
        ev = assign_edge_voices(chars, "ta")
        if used_ref:
            progress("🎤 குரல்: நீங்க கொடுத்த reference குரல் (முக்கிய character) + மற்றவங்களுக்கு தனி குரல்" if (per_char and len(chars) > 1)
                     else "🎤 குரல்: நீங்க கொடுத்த reference குரல் (எல்லா வரிக்கும் அதே குரல்)")
        else:
            progress("🎤 குரல்கள்: " + ", ".join(f"{c}={v[0].split('-')[-1].replace('Neural', '')}" for c, v in ev.items()))
        char_refs = {}
        if ask_voices is not None and not used_ref:
            _P(f"🎭 {len(chars)} characters கிடைச்சாங்க. உங்க குரல் தேர்வுக்காக காத்திருக்கேன்...", 30)
            try:
                got_ = ask_voices(chars, lines) or {}
            except Cancelled:
                raise
            except Exception as e:  # noqa
                print("  character voice கேள்வி fail:", str(e)[:150])
                got_ = {}
            for cid_, src_ in got_.items():
                if not src_ or cid_ not in chars:
                    continue
                try:
                    _P(f"🎤 {cid_}-க்கான குரலை தயார் பண்றேன்...", 31)
                    char_refs[cid_] = prepare_ref_voice(src_, tag=str(cid_))
                except Cancelled:
                    raise
                except Exception as e:  # noqa
                    progress(f"⚠️ {cid_}-ன் குரல் பயன்படுத்த முடியல ({str(e)[:140]}) -> அவருக்கு Auto குரல்.")
            if char_refs:
                VOICE_MODE, OMNI_ENABLE = "clone", True
                try:
                    if not _OMNI_ENSURED:
                        _OMNI_ENSURED = True
                        ensure_omni_deps()
                    if OMNI["model"] is None:
                        OMNI["tried"] = False
                    if omni_load() is None:
                        raise RuntimeError("OmniVoice load ஆகல: " + str(OMNI.get("status") or REPORT.get("omni_status") or "GPU இல்ல?")[:150])
                    SILENT_REF["chars"] = char_refs
                    used_ref = True
                    progress("🎭 உங்க குரல் வச்சிருக்கிற characters: " + ", ".join(sorted(char_refs)) + " (மத்தவங்களுக்கு Auto குரல்)")
                except Cancelled:
                    raise
                except Exception as e:  # noqa
                    VOICE_MODE, OMNI_ENABLE = "fixed", False
                    char_refs = {}
                    progress(f"⚠️ உங்க குரல்களை பயன்படுத்த முடியல ({str(e)[:170]}) -> Auto குரல்ல தொடர்றேன்.")
        _P(f"{len(lines)} வரிகள், {len(chars)} characters. குரல் உருவாக்குறேன்...", 32)
        texts = [str(l.get("tamil", "")) for l in lines]
        audios = step_tts(script, texts, "ta", 32, 80)
        if used_ref:
            free_gpu()
        left = fix_missing_voices(lines, texts, audios, ev, "ta")
        if left:
            progress("⚠️ இந்த நேரங்களில் குரல் வரல: " + ", ".join(_mmss(lines[i]["start"]) for i in left[:15]) + (" ..." if len(left) > 15 else ""))
        bgm_gain = BGM_LEVELS.get(str(bgm_level), 1.0)
        bgm, bgm_name, orig_mode = None, "", False
        if str(bgm_mode) == "none":
            _P("🎼 BGM சேர்க்கல. வீடியோவோட அசல் இசையை எடுக்கிறேன்...", 82)
            try:
                bgm = load_original_audio(video, total)
            except Exception as e:  # noqa
                print("  அசல் audio படிக்க முடியல:", str(e)[:120])
                bgm = None
            if bgm is not None:
                orig_mode, bgm_name = True, "BGM வேண்டாம் (வீடியோவோட அசல் இசை)"
            else:
                bgm = np.zeros((int((total + 1) * BGM_SR), 2), dtype=np.float32)
                bgm_name = "BGM இல்ல (குரல் மட்டும்)"
                progress("ℹ️ வீடியோவுல அசல் audio இல்ல -> குரல் மட்டும் இருக்கும் (BGM இல்ல).")
        else:
            _P("🎵 BGM தயார் பண்றேன்...", 82)
            if SCENE_BGM and scene_bgm is not None:
                try:
                    plan = scene_plan(video, total, lines)
                    _P("🎵 காட்சிக்கு ஏத்த BGM உருவாக்குறேன்...", 86)
                    bgm, bgm_name = scene_bgm.render_scene_bgm(plan, total, BGM_DIR, BGM_SR, SCENE_XFADE)
                    if len(plan) > 1 or plan[0]["mood"] != "calm":
                        desc = "; ".join(f"{_mmss(p_['start'])} {scene_bgm.MOOD_TA.get(p_['mood'], p_['mood'])}" for p_ in plan[:12])
                        progress("🎞 காட்சி BGM: " + desc + (" ..." if len(plan) > 12 else ""))
                except Cancelled:
                    raise
                except Exception as e:  # noqa
                    print("  scene BGM fail -> பழைய BGM:", str(e)[:150])
                    bgm = None
            if bgm is None:
                bgm, bgm_name = build_bgm(total, lines)
        _P("🎬 குரல் + BGM கலக்கிறேன்...", 90)
        mixwav = mix_silent(total, lines, audios, bgm, bgm_gain, orig_mode)
        del bgm
        inputs = ["-i", video, "-i", mixwav]
        maps = ["-map", "0:v:0", "-map", "1:a:0"]
        sub_args = []
        if not screen:                                       # subtitle track-a (neram + Tamil text) video-la serkkum
            try:
                srt = write_srt(lines, texts, audios, "ta")
                inputs += ["-i", srt]
                maps += ["-map", "2:0"]
                sub_args = ["-c:s", "srt" if fmt == "mkv" else "mov_text", "-metadata:s:s:0", "language=tam",
                            "-metadata:s:s:0", "title=Tamil", "-disposition:s:0", "default"]
            except Exception as e:  # noqa
                print("  subtitle track fail:", str(e)[:120])
        tail = [] if fmt == "mkv" else ["-movflags", "+faststart"]
        base = ["ffmpeg", "-y", "-v", "error"] + inputs + maps
        aud = ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-metadata:s:a:0", "language=tam",
               "-metadata:s:a:0", "title=Tamil Voice" + ("" if str(bgm_mode) == "none" and bgm_name.startswith("BGM இல்ல") else " + " + ("Original Music" if orig_mode else "BGM")), "-disposition:a:0", "default", "-t", f"{total:.3f}"]
        r = subprocess.run(base + ["-c:v", "copy"] + aud + sub_args + tail + [OUTPUT_VIDEO], capture_output=True, text=True)
        if r.returncode != 0:
            print("  copy fail, re-encode:", r.stderr[-200:])
            r = subprocess.run(base + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"] + aud + sub_args + tail
                               + [OUTPUT_VIDEO], capture_output=True, text=True)
            if r.returncode != 0 and sub_args:               # subtitle container-ku set aagala -> subtitle illaama
                base2 = ["ffmpeg", "-y", "-v", "error", "-i", video, "-i", mixwav, "-map", "0:v:0", "-map", "1:a:0"]
                r = subprocess.run(base2 + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"] + aud + tail
                                   + [OUTPUT_VIDEO], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError("ffmpeg mux fail: " + r.stderr[-300:])
        progress(f"📊 {len(lines)} வரிகள் | குரல்: {'reference குரல் clone (OmniVoice)' if used_ref else 'edge-tts நிலையான குரல்'} | "
                 f"BGM: {bgm_name} | subtitle: {'screen-ல இருந்து' if screen else 'track-ல இருந்து'}")
        print(f"\nMudinjadhu -> {OUTPUT_VIDEO}")
        return OUTPUT_VIDEO
    finally:
        VOICE_MODE, OMNI_ENABLE = old
        SILENT_REF["path"], SILENT_REF["chars"] = None, {}


if __name__ == "__main__":
    video = find_video()
    dub(video, OUT_DIR, langs=[x for x in os.environ.get("DUB_LANGS", "ta").split(",") if x])
