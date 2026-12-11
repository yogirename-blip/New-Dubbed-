# New-Dubbed (Auto Dubbing Bot: தமிழ் / తెలుగు / മലയാളം / ಕನ್ನಡ / हिन्दी)

வீடியோவை Telegram-ல் அனுப்பினா, பட்டன்களில் மொழி தேர்ந்தெடுக்கலாம் (தமிழ், தெலுங்கு, மலையாளம், கன்னடம், ஹிந்தி - ஒண்ணு அல்லது பல). அதே கேரக்டர் குரலில், அதே நேரத்தில் டப்பிங் பண்ணி ஒரே வீடியோவா திருப்பி அனுப்பும்.

## Features
- வீடியோ அனுப்பினதும் பட்டன் பேனல்: மொழி (பல தேர்வு), MP4/MKV, Video/File, 🚀 தொடங்கு / ❌ ரத்து
- ஒண்ணுக்கு மேல மொழி தேர்ந்தா: எல்லா மொழி audio-வும் ஒரே MKV-க்குள்ள தனித்தனி track (Tamil Dub, Telugu Dub ... + Original). தனித்தனி வீடியோ வராது. Player-ல (MX Player / VLC) audio track மாத்தலாம்
- ஒரே மொழின்னா MP4 (அல்லது MKV)
- மொழிபெயர்ப்பு: அந்த மொழியின் எழுத்துலயே வந்திருக்கான்னு சோதிக்கும்; தப்பா வந்தா திரும்ப கேட்கும்; முடியலன்னா அந்த இடத்துல அசல் குரல் இருக்கும் (அமைதி ஆகாது)
- ஒரு வீடியோவுக்கு BGM பிரிப்பு + script ஒரே தடவை; அப்புறம் ஒவ்வொரு மொழிக்கும் மொழிபெயர்ப்பு + குரல் மட்டும்
- குரல் / BGM பிரிப்பு (demucs) - BGM, effects அப்படியே இருக்கும்
- பேச்சு + நேரம் எடுத்தல் (faster-whisper), மொழி தானா கண்டுபிடிப்பு
- தமிழ் மொழிபெயர்ப்பு (Gemini) - நேரத்துக்கு ஏத்த மாதிரி சுருக்கமா; key இல்லாட்டி Google Translate fallback
- அதே கேரக்டர் குரல் clone (OmniVoice) - தமிழில் பேசும்
- ஒவ்வொரு வசனமும் அசல் நேரத்தில் தொடங்கும், overlap ஆகாது; நீளமா இருந்தா சுருக்கும் (அதிகபட்சம் 1.35x)
- குரல் + BGM கலந்து வீடியோவோடு இணைப்பு (ffmpeg)
- Progress message, ஒரு நேரத்தில் ஒரு வீடியோ (queue)
- ஒரு வசனம் fail ஆனா மத்தது தொடரும்

## புதுசா சேர்த்தது (அசல் டப்பர் மாதிரி)
- **Loudness match (`LOUD_MATCH=1`)**: ஒவ்வொரு dub வரியும் அசல் நடிகர் பேசின சத்தத்துக்கு (கத்தல் / மெல்ல / சாதாரணம்) ஒத்துப்போகும். BGM-க்கும் குரலுக்கும் இடையிலான balance அசல் மாதிரியே இருக்கும்
- **நேரத்துக்கு ஏத்த பேச்சு (`OMNI_FIT=1`)**: வரி நீளமா இருந்தா முதல்ல சுருக்கும்; அப்புறம் OmniVoice-யே அந்த நேரத்துக்குள்ள இயல்பா பேசும்; அதுக்கும் மேல தேவைன்னா மட்டும் ffmpeg atempo (அதிகபட்சம் 1.5x). குரல் வேகமா "ஓடுற" மாதிரி கேக்காது
- **Offline NLLB-200 fallback (`NLLB_FALLBACK=1`)**: Gemini மொழிபெயர்க்க முடியாத வரிகளை facebook/nllb-200-distilled-600M மூலம் மொழிபெயர்க்கும் (அந்த இடத்துல அசல் குரல் வராது). முதல் தடவை ~2.4GB download. தேவையில்லன்னா `NLLB_FALLBACK=0`
- புது package எதுவும் தேவையில்ல (requirements.txt அப்படியே). NLLB-க்கு `transformers` வேணும் (Kaggle-ல இருக்கும்)
- பழைய cache-ல உள்ள குரலுக்கு இது பொருந்தாது: `work/tts` folder-ஐ delete பண்ணிட்டு மறுபடி ஓட்டுங்க

## Setup
1. ffmpeg install ஆகியிருக்கணும்
2. `pip install torch==2.8.0 torchaudio==2.8.0`
3. `pip install -r requirements.txt`
4. Environment variables:
   - `API_ID`, `API_HASH`, `BOT_TOKEN` (கட்டாயம்)
   - `GEMINI_API_KEY` (aistudio.google.com - இலவசம்)
   - விருப்பம்: `OMNI_LANG=auto` (OmniVoice-க்கு ஒவ்வொரு மொழி code-ஐ சொல்லும்), `SOURCE_LANG` (ja/hi/en), `BG_GAIN` (0.8), `NUM_STEP` (32; 16 = வேகம்), `WHISPER_MODEL` (large-v3)
5. `python tamil_bot.py`

GPU வேணும் (Kaggle / Colab / GPU server). Render CPU-ல் practical இல்ல.

## ✅ Pazhaya kural (asal kural) neekkum fix
- BGM பிரிப்பு இப்போ **2 தடவை** demucs-ல ஓடும் (`BGM_PASSES=2`) -> BGM-ல மீதி இருந்த சின்ன அசல் குரல் போயிடும்
- பேசுற இடங்கள்ல BGM-ஐ 3 dB குறைக்கும் (`BGM_DUCK_DB=3`, 0 = off)
- நீளமான வீடியோ (1 மணி நேரம்) 10 நிமிட துண்டுகளா பிரிச்சு பிரிக்கும் (`BGM_CHUNK_MIN=10`) -> RAM பத்தும்; நடுவுல நின்னா தொடரும்
- dub இல்லாத இடத்துல அசல் குரல் **சேர்க்காது** (`KEEP_ORIGINAL=0` default). பழைய மாதிரி வேணும்னா `KEEP_ORIGINAL=1`
- MKV-ல 'Original' track சேர்க்காது (`ORIG_TRACK=1` போட்டா சேர்க்கும்)
- demucs fail ஆனா அசல் ஆடியோவை BGM-ஆ போடாது, error காட்டும் (`ALLOW_BGM_FALLBACK=1` போட்டா பழைய மாதிரி)
- பாட்டு இடங்கள்ல அசல் பாடல் இருக்கும் (`KEEP_SONGS=1`); பாட்டும் டப் பண்ணனும்னா `KEEP_SONGS=0`
- `OMNI_LANG` default இப்போ `auto` -> தெலுங்கு/மலையாளம்/கன்னடம்/ஹிந்தி சரியான உச்சரிப்புல வரும்
- இன்னும் சுத்தமா வேணும்னா `BGM_MODEL=htdemucs_ft` (4 மடங்கு நேரம்)
- **பழைய work folder-ஐ delete பண்ணிட்டு ஓட்டுங்க** (பழைய BGM cache-ல கசிவு இருக்கும்)

## ✅ Click / kural-maatram / codec fix (latest)
- **Click ("க்ளீச்") fix**: ovvoru dub vari mudivulayum varra thaniyaa burst-a (80ms silence-ku piragu varra chinna sathathai) vettum; mudivula 120ms cosine fade, arambathula 12ms fade, DC/rumble neekkum. Munnaadi `declick` peak-normalize panni `match_loudness`-a azhichchudum - ippo adhu illa.
- Adutha vari aarambikkum podhu munnaadi vari 0.35s-kku mela overlap aanaa mella fade-out aagum (rendu per ore neram pesura gliche varaadhu).
- **Kural maaradhu fix**: `OMNI_EMO_REF=0` (default) -> ovvoru character-kum ORE reference clip. Munnaadi emotion-ku oru clip use pannadhaal angry/sad varigalil vera kural vandhuchu. Emotion-wise clip vendumna `OMNI_EMO_REF=1`.
- `STRICT_VOICE=1` (default): OmniVoice fail aanaa Gemini/edge-tts-ku maaraadhu (adhaan kural maaraikkaaranam); 6 thadavai + 3 round marubadi try pannum.
- **Codec / bitrate match**: asal video-vin mudhal audio track-a ffprobe-la padichu: Dolby Digital Plus (eac3) -> eac3, Dolby Digital (ac3) -> ac3, AAC -> aac, same bitrate (AC-3 max 640k), same sample rate, same channels (5.1 na dub center-la, BGM L/R + surround). DTS/TrueHD/FLAC -> AC3 (5.1) alladhu AAC (stereo).
- **Pazhaya `work/tts` folder-a delete pannitu odunga** (pazhaya cache-la click irukkum).
- **Missing-line fix**: kural varaadha line-ku kadaisi (4-vadhu) marubadi round-la mattum vera engine fallback (line vittu pogaadhu). Script-la miss aana idangal-ku 3-vadhu Gemini gap-fill pass. Dub illaadha <=0.7s chinna sathangal (moochu/munangal) asal-a serkkum (`KEEP_NONVERBAL=0` na off).

## 🚀 Quality + reliability upgrade (latest)
**Reliability (30-60 min videos)**
- **Gemini key rotation**: Kaggle Secrets-la `GEMINI_API_KEY`, `GEMINI_API_KEY_2` ... `GEMINI_API_KEY_8` (alladhu `GEMINI_API_KEYS` = comma-separated) add pannunga. Quota theernthaa adutha key-ku maarum. Notebook-la secrets loop-la indha peyargalaiyum serkkanum.
- **Whisper fallback** (`WHISPER_FALLBACK=1`): Gemini oru chunk-la fail aanaa Whisper-la text+neram eduththu, Gemini-la Tamil aakkum (speaker W1).
- **Resume**: `rm -rf .../jobs/*/work` vara-ya remove pannunga. Session nindraalum script.json + ovvoru vari wav cache-la irundhu thodarum.
- **GPU memory cleanup** demucs mudinjadhum.
- **Final report** (Telegram): vari count, veegam kootina, suruukkina, marubadi uruvaakkina, key maatram, room/loudness.

**Original-dub feel**
- **Speaker merge** (`SPEAKER_MERGE=1`, `SPEAKER_MERGE_THR=0.68`): ECAPA speaker embedding-la orey aalukku vera ID kuduththa characters-a merge (gender same + ore neram pesaadha).
- **ASR check** (`ASR_CHECK=1`, `ASR_MODEL=openai/whisper-small`, `ASR_MAX_CER=0.75`): uruvaakkina ovvoru vari-yum Whisper-la thirumba ketu text-oda othukkalana / amaidhi / romba neelam na vera seed-la marubadi (2 thadavai).
- **Neelamaana vari**: 2 thadavai suruukki marubadi uruvaakkum, appuram OmniVoice fit, appuram veegam.
- **Room match** (`ROOM_MATCH=1`, `ROOM_MAX_WET=0.12`, `EQ_MAX_DB=4`): asal kural-oda EQ + echo alavai dub kural-ku poduthu.
- **Loudness match** (`LOUDNORM=1`): asal video loudness-ku 2-pass loudnorm; AC3/EAC3-ku dialnorm set.

## 📝 Subtitles + 🎭 Lip-sync (optional)
- **Subtitle track** (`SUBTITLES=1` default): ovvoru mozhikkum dub pesura text-a soft subtitle track-aa serkkum (MKV -> SRT, MP4 -> mov_text). Dub kural illaadha vari-ku subtitle-um illa.
- **lipsync.py** (thaniyaa, opt-in): `python lipsync.py --setup` appuram `--video --audio --start --end`. Kurukkiya close-up scene-ku mattum. Detail: file-oda mela docstring.

## 🎯 Original-voice match + natural Tamil fix (latest)
- **Reference clip fix**: kuttu varigal mattum pesura character-ku (<2s) munnaadi asal clip illaama generic edge-tts kural reference aagiduchu -> kural maaridhu. Ippo andha character-oda suththamaana (mathavanga overlap illaadha) kuttu varigalai serththu 5s reference aakkum. Palla clip irundha ECAPA 'medoid' clip thervu (`REF_TARGET_SEC=5`).
- **Voice check (`VOICE_MATCH=1`)**: ovvoru dub variyum asal reference-oda speaker similarity (`VOICE_MIN_SIM=0.35`) + pitch (`VOICE_MAX_SEMI=3` semitone; shout/angry-ku +2) check pannum. Fail na vera seed-la `VOICE_TRIES=4` thadavai marubadi; innum off na pitch-a asal pitch-ku sari seyyum (`VOICE_PITCH_FIX=1`) -> 'poonai / kuzhandhai' kural pogum.
- **Natural Tamil**: relationship-aware pronoun (kobam / equal / enemy -> நீ-form, "என்ன தொட வந்தியா?"; நீங்க elders-ku mattum), direct speech only (trailing "...என்று / அப்படின்னு" neekkum), என்னை->என்ன, வந்தீர்கள்->வந்தீங்க, each character-ku thani nadai (ellaa pennum cute-aa pesaadhu).
- **Pazhaya `work/script.json` (`tamil_done`) + `work/tts` folder-a delete pannitu odunga**, appo dhaan புது Tamil + புது குரல் varum.

## 🔧 Fix 2: asal kural reference + varigal miss
- Reference clip thervu: neighbour speaker-oda 0.25s margin thevai illa (anime-la varigal 0.05s gap-la varum -> ellaa clip-um reject aagi generic kural vandhuchu). Ippo strict overlap mattum; clean clip illaina kooda asal kural-ae use pannum. Clip-oda 0.08s ovvoru pakkamum trim.
- `REF_TEXT_AUTO=1`: reference-oda text-a OmniVoice-ae ketkum (Gemini text/neram thappaa irundhaa clone kedaadhu).
- Generic reference vandhaa log-la `⚠️ C2: asal kural clip kidaikkala` + Telegram report-la kaattum.
- Varadha vari: 3-vadhu try-la OmniVoice-a options (duration/language/ref_text) illaama try pannum; voice_check error vandhaalum vari vittu pogaadhu.
- Script miss: gap detection 1.0s -> 0.5s (chinna "அப்படியா?!" maadhiri varigal).
- Dub-aana pazhaya `work` folder-a delete pannitu odunga.

## 🎭 Fix 3: yaaru pesinaan + casual group chat
- **Speaker verify (`SPK_VERIFY=1`)**: ovvoru variyum asal vocals-la ECAPA embedding-la check; Gemini thappaa vera aal-nu sonna varigal sari aagum. Asal audio-la kural-ae illaadha (karpanai) varigal neekkapadum. Report-la "speaker check".
- **Merge strict**: `SPEAKER_MERGE_THR` 0.68 -> 0.76; maatri maatri pesura (A,B,A,B) rendu per merge aagaadhu.
- **Style reference (`OMNI_STYLE_REF=1`)**: kobam / sogam / happy / kathal varigalukku andha uNarchiyil asal nadigar pesina clip, aana base kural-oda sim >= `STYLE_REF_MIN_SIM` (0.55) irundha mattum. Base reference calm/casual pechu clip-a prefer pannum -> 'padikkura' maadhiri varaadhu.
- **Neram budget**: polish prompt-ku ovvoru variyum "sec" + "max_chars" -> vari neram-ku adangum (rushed / ozhikka maadhiri irukkaadhu). Group banter style: chinna, fillers, half sentences.
- Pazhaya `work` folder-a delete pannitu odunga.

## 🎯 Fix 4: asal kural-ku innum nerukkam
- Ovvoru variyum `VOICE_BEST_OF=3` seed uruvaakki asal kural-oda speaker similarity adhigamaa irukkura-dhai edukkum (sim >= `VOICE_GOOD_SIM` 0.68 na udane). `VOICE_MIN_SIM` 0.35 -> 0.50, `VOICE_TRIES` 6.
- Reference clip neelam kammiyaa irundhaa adhe kural-oda vera clean clip-galai serththu `REF_LONG_SEC=8`s varai neelamaakkum.
- Telegram report-la "குரல் ஒற்றுமை: C1 0.62, C2 0.55" (1.0 = asal kural). 0.5-kku kezhe irundhaa clone weak.

## ⚡ Fix 5: English subtitle-first mode (vegamaana script)
- Input video-la **English subtitle track** (alladhu video-kooda `.srt` file) irundhaa, adhaiye script-aa edukkum (`SUB_FIRST=1`): text + neram correct, transcribe / gap-fill / 3 pass thevai illa.
- Gemini-ku video + subtitle anuppi **ORE call-la**: yaaru pesuraanga (character), emotion, yaarukku, Tamil dub line (neram budget-oda) -> work vegamaa mudiyum, varigal miss aagaadhu.
- Music / [sound effect] / ♪ varigal neekkapadum; '- A / - B' dialogue rendu perukku pirikkum.
- Tamil subtitle output-la serkkaadhu (`SUBTITLES=0` default); asal English subtitle track output-lum appadiyae irukkum (`KEEP_ORIG_SUBS=1`).
- Subtitle illaina pazhaya Gemini mode thaan.

## 🎯 Fix 6: sariyaana subtitle track + pechu Tamil
- Pala subtitle track irundhaa ovvonnaiyum padichu **unmaiyaana English dialogue track**-a thervu seyyum (label thappaa irundhaalum: Spanish/Hindi... English word ratio check; 'Signs & Songs' / forced / commentary track avoid; adhiga dialogue varigal irukkura track-ku priority). Log-la ovvoru track-um + thervu seyyappatta track kaattum; Telegram report-lum "track #N".
- Venumna kaiyaala: `SUB_STREAM=<stream index>` env.
- Subtitle mode-la muzhu "pechu nadai" polish pass thirumba vanthuchu (`SUB_POLISH=1`) - munnaadi adhai skip pannadhaala Tamil 'padikkura' maadhiri irundhuchu.
- Puthu rule ("ADAPT, DON'T TRANSLATE"): pronoun-a drop, short reactions, particles (டா, டி, ல, தான்), one idea per line, subtitle-voice (muzhu grammar vaakkiyam) varaadhu.

## 🇮🇳 Fix 7: Tamil subtitle irundhaa adhaiye script
- Input-la **Tamil subtitle track** irundhaa (English kooda irundhaalum) adhaiye script-aa edukkum (`SUB_PREFER=ta` default): mozhi peyarkka thevai illa, asal Tamil text + neram appadiyae. Gemini-ku video anuppi **speaker / emotion / yaarukku** mattum ketkum (Tamil-a maatraadhu) -> romba vegam.
- English track-um irundhaa adhai "en" context-aa Gemini-ku kodukkum (emotion, scene purinjukka).
- Track Tamil-aa English-aa-nu **label paarkkaama ullae padichu** kandupidikkum (Tamil letter ratio / English word ratio). Signs & Songs / forced / commentary track avoid.
- Tamil subtitle-um English-um illaina / `SUB_PREFER=en` -> English subtitle (mozhi peyarthu); rendum illaina Gemini transcribe.
- Tamil subtitle-a kooda pechu nadaikku maathanum-na `SUB_TA_POLISH=1`.
- Output-la asal subtitle track-gal (Tamil + English) appadiyae irukkum.

## 🔧 Fix 8: voice cut / pauses + kNN-VC (asal kural)
- **Kural paadhiyil nirkkum / nirutthi pesum** -> kaaranam: `OMNI_FIT` model-kku *fixed duration* (neelamaana varigalai 1.5x suruukki) kodukkirathu; OmniVoice docs: duration = output length fix -> varthaigal vettapadum. Ippo `OMNI_FIT=0` (default), `MAX_SPEEDUP` 1.3: model iyalba pesum; neelam na text suruukkum, melum thevai na lesaa atempo.
- **Variyin nadula nirkkura idaiveli** (0.35s mela) -> `squeeze_pauses` 0.35s aakkum.
- Reference clip max 10s (OmniVoice: 3-10s nalladhu; neelam na clone kedum).
- **kNN-VC (free, MIT, `bshall/knn-vc`)**: OmniVoice-la uruvaana ovvoru variyaiyum character-oda *ellaa suththamaana asal pechu* (matching set) vaichchu asal nadigar kural-ukku maatrum. Per-line A/B: speaker similarity `KNN_MIN_GAIN`(0.04) mela munnera + Whisper purigiradhu na mattum maatrum, illaina OmniVoice original. Character-ku asal pechu `KNN_MIN_SEC` (20s)-ku kammi na skip. `KNN_VC=0` na off. torch.hub GitHub-la irundhu download (Kaggle internet ON).
- Telegram report: "அசல் குரல் மாற்றி (kNN-VC): X/Y வரிகள்", "N நடு இடைவெளி சரி".

## Optional voice tuning settings (all OFF by default = original behaviour)

| Env var | Default | What it does |
|---|---|---|
| `OMNI_POS_TEMP` | off (`-1`) | OmniVoice `position_temperature`. Upstream default is 5.0. Set `0`-`3` to test more stable delivery |
| `OMNI_CLASS_TEMP` | off (`-1`) | OmniVoice `class_temperature` |
| `OMNI_STEPS` | off (`0`) | OmniVoice diffusion steps (e.g. 48 = better, slower) |
| `PAUSE_MAX` | `0.35` | Silence inside a line longer than this (sec) is cut down to it |
| `TTS_TEXT_CLEAN` | `0` | `1` removes `...`, ` - `, quotes and commas after tiny words before TTS |
| `ASR_MODEL_TA` | empty | e.g. `vasista22/whisper-tamil-medium` to verify Tamil lines with a Tamil-specific Whisper |

## Speaker / voice safety (new)

- Lines that come from a subtitle are never dropped by the speaker check (before, a line could be removed when the vocal separator found no voice there). Set `SPK_VERIFY_SUB=1` to also let embeddings re-assign speakers for subtitle scripts (default off, unreliable on short clips).
- `gender check`: if a line's original pitch clearly belongs to the opposite gender of its assigned character, it is re-assigned to a character of the right gender.
- Reference clips are checked against the character's gender; a mismatching clip is replaced by a better clip of the same character, or by a generic voice of the correct gender.
- The Telegram report now shows which voice engine produced the lines (OmniVoice / Gemini / edge) and warns when OmniVoice did not run.

## OmniVoice not loading? (`HiggsAudioV2TokenizerModel` import error)

OmniVoice needs `transformers>=5.4.0` and `soxr`. The bot now checks this at start-up and upgrades automatically (it restarts itself once if transformers was already imported). If you set up manually:

```
pip install -U "transformers>=5.4.0" soxr accelerate
```
then restart the bot. `requirements.txt` is updated accordingly. When OmniVoice still fails, the Telegram report names the reason.

## 🛠️ Fix 9: OmniVoice load aagaama pothu kural + naduvula stuck
- **Kaaranam**: OmniVoice load aagala -> ellaa varigalum Gemini/edge pothu kural-la poachu (asal kural match aagala), Gemini TTS 429 wait-um serndhu 'stuck' pola irundhuchu.
- **Self-heal**: bot start aagumbodhu puthu python process-la `transformers (HiggsAudioV2TokenizerModel) + soxr + omnivoice` import test pannum. Fail aanaa **unmaiyaana error-a** padichu thaguntha package-a (missing module / transformers / huggingface_hub) install pannitu marubadi test pannum. Log-la "OmniVoice import fail (try N): ..." kaattum.
- **Fail-fast**: video modhale OmniVoice load check; load aagalana BGM / script ellaam seyyaama udane "❌ பிழை: OmniVoice load aagala -> <unmaiyaana kaaranam>" nu sollum. Pothu kural-la appadiyae mudikkanum-na `ALLOW_GENERIC_VOICE=1`.
- **Hang fix**: Gemini calls-ku timeout (`GEMINI_TIMEOUT_SEC`, default 240), file-processing wait 15 min cap, edge-tts 60s timeout, Gemini TTS retry kuraichchaachu (429-la neenda kaaththirukkaadhu).
- ASR (Whisper) pipeline: transformers 5-ku `dtype=` use pannum.
- **Muhkiyam**: update pannina piragu Kaggle notebook-ai **restart** pannitu bot-a odunga; pazhaya `jobs/*/work/tts` folder-a delete pannunga.

## 🎭 Super Dub (2 engine, நடிப்போடு பேச)
- `SUPER_DUB=1` (default): ஒவ்வொரு வரிக்கும் அந்த வரியின் அசல் நடிப்பே reference. OmniVoice (2 take) + Maya 2 Native (1 take) -> குரல் ஒற்றுமை + தொனி + நேரம் பார்த்து சிறந்தது.
- Maya install (ஒரு தடவை): `!bash setup_maya.sh` (Kaggle internet ON). install ஆகலைன்னா OmniVoice மட்டும் வச்சு ஓடும்.
- `MAYA_REF_LANG=en` : அசல் வீடியோ மொழி (hi, te ...). Japanese/Chinese/Korean வீடியோவுக்கு Maya skip ஆகும் (`MAYA_REF_LANG=none`).
- Maya தனி GPU-ல ஓட Kaggle "GPU T4 x2" தேர்ந்தெடுங்க (`MAYA_GPU` மூலம் மாத்தலாம்).
- ஓட்டும் முன் பழைய `jobs/*/work/tts` folder-ஐ delete பண்ணுங்க. 3 மடங்கு வரை நேரம் எடுக்கும்.
- `SUPER_DUB=0` = பழைய முறை.

## 🛠️ Fix 8: வரிகள் இடையில விட்டுப்போகுது / குரல் மாறுது (latest)
**பிரச்சனை (report-ல பார்த்தது):** `OmniVoice 1, Gemini 4, edge 9` -> 14 வரில 13 வரி வேற (Gemini/edge) குரல்ல வந்துச்சு; 1 character-க்கு அசல் குரல் clip கிடைக்கல.
- **Gemini/edge-க்கு போறதுக்கு முன்னாடி கடைசி OmniVoice மீட்பு**: model-ஐ reload பண்ணி, சுத்தமான text-ல bare mode-ல மறுபடி முயற்சி (`[tcr/yogi]`, `(..)`, emoji இதெல்லாம் நீக்கி).
- **GPU-ல ஒரே நேரத்துல ஒரு வரி** (OmniVoice இருக்கும்போது) -> thread மோதல் / OOM fail இல்ல.
- **OmniVoice தொடர்ந்து fail** ஆனா (4, 10, 20-வது fail) model auto-reload. OOM வந்தா GPU cache free.
- **வேற குரல்ல வந்த வரி** (இனி அரிதா மட்டும்) -> அசல் character குரலோட pitch-க்கு auto சரிசெய்யும் (`fallback pitch` report-ல வரும்).
- **கடைசி uyir-kaappu**: எந்த வரியும் அமைதியா போகாது (emergency edge pass).
- **அசல் clip இல்லாத character**: முதல்ல vocals-ல பேசற இடங்கள்ல இருந்து எடுக்கும்; அதுவும் இல்லன்னா அதே gender-ஓட வேற character-ஓட *அசல் குரல்* reference (generic TTS குரல் இல்ல). `REF_BORROW=0` போட்டா நிறுத்தலாம்.
- **குரல் check default ON**: `VOICE_MATCH=1`, `VOICE_PITCH_FIX=1` (report-ல `குரல் ஒற்றுமை` வரும்).
- **தமிழ் உச்சரிப்பு**: எண்கள் (3, 25, 100, 50%) தமிழ் வார்த்தையா மாறி TTS-க்கு போகும். **இலவச தமிழ் ASR** `vasista22/whisper-tamil-medium` (IIT Madras) உளறல் check-க்கு default. load ஆகலன்னா பழைய small-க்கு தானா போகும்.
- **பழைய `work/tts` folder-ஐ delete பண்ணிட்டு ஓட்டுங்க.**

## 🎙️ IndicF5 (இலவச AI4Bharat தமிழ் குரல் clone) - 2-வது engine
- **என்ன செய்யும்**: OmniVoice fail ஆனா, Gemini/edge (வேற குரல்) போறதுக்கு முன்னாடி **IndicF5**-ல அதே அசல் குரல் clone பண்ணி பேசும். `SUPER_DUB=1`-ல ஒவ்வொரு வரிக்கும் OmniVoice / Maya / IndicF5 takes-ல குரல் ஒற்றுமை + தொனி + நேரம் பார்த்து சிறந்தது தேர்வாகும்.
- **Setup (ஒரு தடவை, Kaggle Internet ON)**:
  1. huggingface.co -> Settings -> Access Tokens -> Create new token (Read) -> `hf_...` copy.
  2. huggingface.co/ai4bharat/IndicF5 பக்கத்துல **"Agree and access repository"** அழுத்தணும்.
  3. Kaggle Secrets-ல `HF_TOKEN` சேர்த்து notebook-ல attach பண்ணணும்.
  4. `!bash setup_indic.sh`
- install ஆகலன்னா / token இல்லன்னா IndicF5 தானா skip ஆகும் (bot பழைய மாதிரி ஓடும்). `INDIC_F5=0` போட்டா நிறுத்தலாம்.
- `SOURCE_LANG` (ja/en/hi...) / `INDIC_REF_LANG`: அசல் வீடியோ மொழி - reference clip-ஓட text எடுக்க.
- License: model weights non-commercial, குரல் clone-க்கு அனுமதி உள்ள குரல்களுக்கு மட்டும் பயன்படுத்தணும்.

## 🎧 Fix 9: அசல் குரல்ல இருந்து டப் (subtitle இல்ல) + சரியான அர்த்தம்
- **`SCRIPT_SOURCE=audio` (default)**: வீடியோவோட **அசல் குரலை கேட்டு** script எழுதும் -> யார் பேசுறாங்க, emotion, tone சரியா வரும். English subtitle இருந்தாலும் அதை script-ஆ எடுக்காது. பழைய மாதிரி வேணும்னா `SCRIPT_SOURCE=subtitle`.
- **Subtitle உதவி (`SUB_CROSSCHECK=1`)**: subtitle-ஐ "சரியான அர்த்தம்" hint-ஆ மட்டும் வச்சுக்கும்; குரல்ல கேட்காம miss ஆன வரிகள் இருந்தா subtitle-ல இருந்து சேர்க்கும். (♪ பாட்டு / [sound] வரிகள் சேராது.)
- **குரல்ல ஒண்ணுமே கிடைக்கலன்னா** மட்டும் subtitle-ல இருந்து script (backup).
- **அர்த்த check (`MEANING_CHECK=1`)**: Tamil polish முடிஞ்சதும் ஒவ்வொரு வரியையும் அசல் வார்த்தை + subtitle உடன் ஒப்பிட்டு, அர்த்தம் மாறின / விட்டுப்போன / கூடுதலா சேர்ந்த வரிகளை மட்டும் திருத்தும் (negation, கேள்வி/கூற்று, யாருக்கு யார் என்ன செய்றாங்க). Log-ல `artham sari: [பழசு] -> [புதுசு]` வரும்; report-ல "N வரிகள் அர்த்தம் சரிசெய்யப்பட்டன".
- **ஒவ்வொரு தடவையும் வேற வேற அர்த்தம் வராம இருக்க**: Gemini temperature அதிகபட்சம் 0.3 (`GEMINI_MAX_TEMP`), fixed seed (`GEMINI_SEED=7`).
- **பழைய `work/script.json`-ஐ delete பண்ணிட்டு ஓட்டுங்க** (இல்லன்னா பழைய subtitle script-ஏ cache-ல இருந்து வரும்).

---
## Fix notes (Dec 2026)
- `libtorchcodec` error → `ensure_torchcodec()` auto-fixes (apt ffmpeg, else removes torchcodec); OmniVoice bare mode now uses tensor ref + our own ASR text. Disable with `TC_FIX=0`.
- End-of-line "kleech" → stronger tail-burst removal, lead trim (lip sync), fades on every line in the mix.
- Gemini TTS is now OFF by default (`GEMINI_TTS=1` to turn on). New fallback: Indic Parler-TTS → run `!bash setup_parler.sh` once. Disable with `PARLER_TTS=0`.
- Engine order: OmniVoice (clone) → IndicF5 → Indic Parler-TTS → edge-tts.
