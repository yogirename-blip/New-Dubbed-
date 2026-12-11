# -*- coding: utf-8 -*-
"""
secrets_vault.py - Secrets (API ID/HASH, Bot token, Gemini keys...) -> encrypt -> உங்க Telegram chat-க்கு backup.
புது Kaggle account-ல ஒரே command-ல திரும்ப எடுக்கலாம்.

Backup (தானா): tamil_bot.py ஸ்டார்ட் ஆகும்போது + Telegram-ல /backup அனுப்பினா.
Restore (புது account):
  Kaggle Secrets-ல 2 மட்டும்:  TELEGRAM_BOT_TOKEN , BACKUP_PASS
  !python secrets_vault.py restore      -> Telegram-ல bot-க்கு dub_secrets.enc ஃபைலை forward பண்ணுங்க
Backup ஃபைல் உங்க BACKUP_PASS இல்லாம திறக்காது. GitHub-ல ஒருபோதும் போடாதீங்க.
"""
import base64, hashlib, json, os, sys, time

FILENAME = "dub_secrets.enc"
OUT = "/kaggle/working/restored_secrets.json" if os.path.exists("/kaggle/working") else "./restored_secrets.json"
HASH_FILE = OUT + ".sent"
KEYS = (["TELEGRAM_API_ID", "TELEGRAM_API_HASH", "TELEGRAM_BOT_TOKEN", "TELEGRAM_ALLOWED",
         "GEMINI_API_KEY", "GEMINI_API_KEYS", "HF_TOKEN"] + [f"GEMINI_API_KEY_{i}" for i in range(2, 9)])


def _need(mod, pip=None):
    try:
        return __import__(mod)
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip or mod])
        return __import__(mod)


def load_all():
    """Env-ல இல்லாத key-களை (1) restore ஆன ஃபைல் (2) Kaggle Secrets-ல இருந்து எடுக்கும்."""
    try:
        with open(OUT, encoding="utf-8") as f:
            for k, v in json.load(f).items():
                os.environ.setdefault(k, v)
    except Exception:  # noqa
        pass
    try:
        from kaggle_secrets import UserSecretsClient
        s = UserSecretsClient()
        for k in KEYS + ["BACKUP_PASS"]:
            if not os.environ.get(k):
                try:
                    os.environ[k] = s.get_secret(k)
                except Exception:  # noqa
                    pass
    except Exception:  # noqa
        pass


def _fernet(pw, salt):
    _need("cryptography")
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=400_000)
    return Fernet(base64.urlsafe_b64encode(kdf.derive(pw.encode("utf-8"))))


def encrypt(data, pw):
    salt = os.urandom(16)
    return salt + _fernet(pw, salt).encrypt(json.dumps(data).encode("utf-8"))


def decrypt(blob, pw):
    return json.loads(_fernet(pw, blob[:16]).decrypt(blob[16:]).decode("utf-8"))


def _api(token, m):
    return f"https://api.telegram.org/bot{token}/{m}"


def backup(chat_ids, force=False):
    """Encrypt பண்ணி chat_ids-க்கு அனுப்பும். (அனுப்பியது உண்மையான உரிமையாளர்க்கு மட்டும் - TELEGRAM_ALLOWED)"""
    requests = _need("requests")
    pw, token = os.environ.get("BACKUP_PASS", ""), os.environ.get("TELEGRAM_BOT_TOKEN", "")
    if not pw:
        return "BACKUP_PASS இல்ல (Kaggle Secrets-ல சேர்த்தா backup தானா வரும்)"
    if not chat_ids:
        return "TELEGRAM_ALLOWED இல்ல - backup யாருக்கும் அனுப்பல (உங்க Telegram id-ஐ சேர்ங்க)"
    data = {k: os.environ[k] for k in KEYS if os.environ.get(k)}
    sig = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    try:
        if not force and open(HASH_FILE).read().strip() == sig:
            return "backup ஏற்கனவே அனுப்பியாச்சு (மாற்றம் இல்ல)"
    except Exception:  # noqa
        pass
    blob = encrypt(data, pw)
    ok = 0
    for cid in chat_ids:
        try:
            r = requests.post(_api(token, "sendDocument"), data={
                "chat_id": cid,
                "caption": f"🔐 Secrets backup ({len(data)} keys). இதை Saved Messages-லயும் வச்சுக்கோங்க. "
                           "புது account-ல: secrets_vault.py restore -> இந்த ஃபைலை bot-க்கு forward பண்ணுங்க."},
                files={"document": (FILENAME, blob)}, timeout=60)
            ok += bool(r.json().get("ok"))
        except Exception as e:  # noqa
            print("backup send fail:", str(e)[:120])
    if ok:
        try:
            open(HASH_FILE, "w").write(sig)
        except Exception:  # noqa
            pass
    return f"{ok}/{len(chat_ids)} chat-க்கு backup போச்சு ({len(data)} keys)"


def restore(wait_min=30):
    requests = _need("requests")
    token, pw = os.environ.get("TELEGRAM_BOT_TOKEN", ""), os.environ.get("BACKUP_PASS", "")
    if not token or not pw:
        raise SystemExit("Kaggle Secrets-ல TELEGRAM_BOT_TOKEN, BACKUP_PASS ரெண்டும் வேணும் (Attached டிக் போடுங்க).")
    print(f"✅ தயார். Telegram-ல உங்க bot-க்கு போய் {FILENAME} ஃபைலை forward பண்ணுங்க ({wait_min} நிமிஷம் காத்திருக்கும்)")
    offset, end = None, time.time() + wait_min * 60
    while time.time() < end:
        try:
            r = requests.get(_api(token, "getUpdates"), params={"timeout": 25, "offset": offset}, timeout=40).json()
        except Exception:  # noqa
            time.sleep(3)
            continue
        for u in r.get("result", []):
            offset = u["update_id"] + 1
            m = u.get("message") or {}
            cid, d = (m.get("chat") or {}).get("id"), m.get("document")
            if cid is None:
                continue
            if not d or d.get("file_name") != FILENAME:
                requests.post(_api(token, "sendMessage"), data={"chat_id": cid, "text": f"{FILENAME} ஃபைலை forward பண்ணுங்க 🔐"})
                continue
            try:
                path = requests.get(_api(token, "getFile"), params={"file_id": d["file_id"]}).json()["result"]["file_path"]
                blob = requests.get(f"https://api.telegram.org/file/bot{token}/{path}", timeout=60).content
                data = decrypt(blob, pw)
            except Exception:  # noqa
                requests.post(_api(token, "sendMessage"), data={"chat_id": cid, "text": "❌ திறக்க முடியல - BACKUP_PASS தப்பா இருக்கலாம்."})
                continue
            with open(OUT, "w", encoding="utf-8") as f:
                json.dump(data, f)
            try:
                os.chmod(OUT, 0o600)
            except Exception:  # noqa
                pass
            requests.post(_api(token, "sendMessage"), data={"chat_id": cid, "text": f"✅ Restore ஆச்சு ({len(data)} keys). இனி bot-ஐ ஓட்டுங்க."})
            print(f"✅ Restore ஆச்சு: {len(data)} keys ->", OUT)
            return
    raise SystemExit("நேரம் முடிஞ்சு - ஃபைல் வரல.")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "restore":
        restore()
    else:
        print("usage: python secrets_vault.py restore")
