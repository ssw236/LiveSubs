"""
LiveSubs - real-time subtitles for whatever your PC is playing.

Speech -> text:   Qwen3-ASR and SenseVoice (Chinese, English, Korean, Japanese and more), or Whisper
Text -> captions: a local AI model (Qwen3, run by a built-in llama.cpp engine on your GPU) that translates for
                  natural meaning into English or another language, using the previous lines as context

Everything runs offline on your PC after setup.

First time:  double-click "LiveSubs.exe"
After that:  open "LiveSubs" from your desktop or Start menu
"""

import collections
import itertools
import json
import math
import os
import queue
import re
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request
from math import gcd

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(APP_DIR, "settings.json")
LOG_PATH = os.path.join(APP_DIR, "livesubs.log")
ICON_PATH = os.path.join(APP_DIR, "livesubs.ico")
MODELS_DIR = os.path.join(APP_DIR, "models")
HISTORY_DIR = os.path.join(APP_DIR, "history")
# "Save each line's audio": every caption's sound, with what was heard and how it was translated,
# for teaching the AI later. Kept until the user deletes it (unlike chat logs).
TRAINING_DIR = os.path.join(APP_DIR, "training")

# Launched without a console (from the shortcut): write output to a log file.
if sys.stdout is None or sys.stderr is None:
    _logf = open(LOG_PATH, "w", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _logf
    if sys.stderr is None:
        sys.stderr = _logf

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
sys.coinit_flags = 0  # comtypes: use the multithreaded COM apartment (needed for per-app audio)

import numpy as np  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

WHISPER_SR = 16000
BG = "#10152b"
TEXT_KEY = "#10152a"  # text-layer background that Windows makes see-through (close to BG so letter edges blend in)
DEFAULT_AUDIO = "Default speakers"

ENGINES = {
    "Best accuracy · Qwen3-ASR + SenseVoice": "qwen3",
    "Fastest: SenseVoice only": "sensevoice",
    "Whisper large-v3 (all languages)": "whisper-large-v3",
    "Whisper medium (all languages)": "whisper-medium",
    "Whisper small (all languages, light)": "whisper-small",
}
DEVICES = {"Auto": "auto", "GPU": "cuda", "CPU": "cpu"}
# The translator is picked for the graphics card: Qwen3 14B needs more than 12 GB of video memory,
# smaller cards get Qwen3 8B. The only choice left is on or off.
BIG_CARD_GB = 12.5
_VRAM_GB = None


def gpu_memory_gb():
    """The biggest graphics card's video memory in GB, or 0 if it can't be told."""
    global _VRAM_GB
    if _VRAM_GB is not None:
        return _VRAM_GB
    best = 0.0
    try:  # NVIDIA: the driver's own tool
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=0x08000000 if sys.platform == "win32" else 0)  # no console window
        best = max([int(x) / 1024 for x in out.stdout.split() if x.isdigit()] or [0])
    except Exception:
        pass
    if not best and sys.platform == "win32":  # any card: what Windows noted when its driver was installed
        try:
            import winreg

            cls = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, cls) as k:
                for i in range(winreg.QueryInfoKey(k)[0]):
                    try:
                        with winreg.OpenKey(k, winreg.EnumKey(k, i)) as card:
                            size, _ = winreg.QueryValueEx(card, "HardwareInformation.qwMemorySize")
                        best = max(best, int(size) / 2 ** 30)
                    except (OSError, ValueError, TypeError):
                        pass
        except OSError:
            pass
    _VRAM_GB = round(best, 1)
    return _VRAM_GB


def best_translator(cfg=None):
    """Qwen3 14B on graphics cards with more than 12 GB of video memory, Qwen3 8B on smaller ones. If the
    card can't be told this time, the size found before; failing that, whichever is downloaded."""
    gb = gpu_memory_gb() or (cfg or {}).get("vram_gb") or 0
    if gb:
        return "qwen3-14b" if gb > BIG_CARD_GB else "qwen3-8b"
    return next((k for k in ("qwen3-14b", "qwen3-8b") if model_ready(k)), "qwen3-8b")


def best_asr_model(cfg=None):
    """Which Qwen3-ASR listens. The 1.7B one mishears far less when speech is fast, mumbled or squeezed
    by a voice call (the 0.6B one writes 爸爸 for 宝宝, 矛盾 for "model"), and is as quick. It takes about
    2 GB more video memory, so it's for graphics cards with more than 12 GB, and not for Game mode,
    where that memory is the game's."""
    cfg = cfg or {}
    gb = gpu_memory_gb() or cfg.get("vram_gb") or 0
    return ASR_MODEL_BIG if gb > BIG_CARD_GB and not cfg.get("game_mode", True) else ASR_MODEL


def asr_models(cfg=None):
    """Every Qwen3-ASR this PC can end up using, so switching Game mode never waits for a download."""
    return list(dict.fromkeys([ASR_MODEL, best_asr_model(dict(cfg or {}, game_mode=False))]))


def translator_choices(cfg=None):
    """What the Translator list shows: the translator for this graphics card, or off."""
    best = best_translator(cfg)
    return {LLM_MODELS[best]["label"]: best, "Off": "off"}


def tidy_translators(cfg):
    """Deletes a half-finished download of the translator this graphics card doesn't use (it would never
    be finished). A translator that's fully downloaded is left alone."""
    if not gpu_memory_gb():
        return
    for key in ("qwen3-14b", "qwen3-8b"):
        part = os.path.join(MODELS_DIR, LLM_MODELS[key]["file"] + ".part")
        if key != best_translator(cfg) and os.path.exists(part):
            try:
                os.remove(part)
                log(f"Deleted the unfinished {LLM_MODELS[key]['label']} download (not used on this graphics card)")
            except OSError:
                pass

SHOW_MODES = {"Original + translation": "both", "Translation only": "english", "Original only": "original"}

# What the captions are translated into. (Scripts Tk can't lay out properly, like Arabic, are left out.)
TARGETS = [
    ("English", "en"), ("Chinese, Simplified (简体中文)", "zh"), ("Chinese, Traditional (繁體中文)", "zh-Hant"),
    ("Korean (한국어)", "ko"), ("Japanese (日本語)", "ja"), ("Spanish (Español)", "es"),
    ("French (Français)", "fr"), ("German (Deutsch)", "de"), ("Portuguese (Português)", "pt"),
    ("Italian (Italiano)", "it"), ("Russian (Русский)", "ru"), ("Vietnamese (Tiếng Việt)", "vi"),
    ("Thai", "th"), ("Indonesian (Bahasa Indonesia)", "id"), ("Filipino (Tagalog)", "tl"),
    ("Turkish (Türkçe)", "tr"),
]
TARGET_SHORT = {"en": "English", "zh": "Chinese", "zh-Hant": "Chinese", "ko": "Korean", "ja": "Japanese",
                "es": "Spanish", "fr": "French", "de": "German", "pt": "Portuguese", "it": "Italian",
                "ru": "Russian", "vi": "Vietnamese", "th": "Thai", "id": "Indonesian", "tl": "Filipino",
                "tr": "Turkish"}
# how the translator is told which language to write
TARGET_PROMPT_NAME = dict(TARGET_SHORT, **{
    "zh": "Simplified Chinese (everyday Mandarin as spoken in mainland China)",
    "zh-Hant": "Traditional Chinese (everyday Mandarin as spoken in Taiwan)",
    "tl": "Filipino (Tagalog)"})

LANGUAGES = [
    ("Auto-detect", ""), ("Chinese (Mandarin)", "zh"), ("Cantonese", "yue"), ("Korean", "ko"),
    ("Japanese", "ja"), ("English", "en"), ("Spanish", "es"), ("French", "fr"), ("German", "de"),
    ("Russian", "ru"), ("Portuguese", "pt"), ("Italian", "it"), ("Arabic", "ar"), ("Hindi", "hi"),
    ("Thai", "th"), ("Vietnamese", "vi"), ("Indonesian", "id"), ("Turkish", "tr"),
    ("Polish", "pl"), ("Dutch", "nl"), ("Ukrainian", "uk"), ("Tagalog", "tl"),
    ("Hebrew", "he"), ("Greek", "el"),
]
LANG_NAME = {code: name for name, code in LANGUAGES if code}
LANG_NAME["other"] = "Other language"  # Latin-script speech that isn't English, language not set
SENSEVOICE_LANGS = {"zh", "yue", "ko", "ja", "en"}
EAST_ASIAN = {"zh", "yue", "ja", "ko"}
LATIN_SCRIPT = {"en", "es", "fr", "de", "pt", "it", "id", "tr", "pl", "nl", "tl", "vi",
                "ms", "sv", "da", "fi", "cs", "ro", "hu"}


def spoken_label(code):
    """How a choice appears under Spoken language. English is always allowed next to the language
    picked, because people mix it in (English words in Mandarin, an English-speaking teammate...)."""
    if not code:
        return "Auto-detect"
    return "English only" if code == "en" else f"{LANG_NAME[code]} + English"


def allowed_languages(picked):
    """What speech can be recognised as: the language picked under Spoken language, plus English.
    None = any language (auto-detect)."""
    return {picked, "en"} if picked else None


# The languages of the last few dozen clear lines this run of LiveSubs has heard (for auto-detect)
HEARD_LANGUAGES = collections.deque(maxlen=40)


def note_language(text, lang):
    """Counts a finished line towards the languages being spoken, if it's long enough to be sure of
    (short lines are the ones that get the wrong language)."""
    cjk = len(re.findall(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text))
    words = len(re.findall(r"[^\W\d_\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]{2,}", text))
    if lang and lang != "other" and (cjk >= 6 or words >= 4):
        HEARD_LANGUAGES.append(lang)


def usual_languages():
    """The languages being spoken, most heard first: each one at least 2 of the recent clear lines and
    at least 15% of them, so a few early mistakes fade out."""
    heard = list(HEARD_LANGUAGES)  # (lines are added from two threads)
    return [c for c, n in collections.Counter(heard).most_common() if n >= 2 and n >= 0.15 * len(heard)]


def language_family(code):
    """Languages that get taken for one another: Mandarin, Cantonese, Japanese and Korean; English and
    the other European languages; Russian and Ukrainian."""
    return next((f for f in (EAST_ASIAN, LATIN_SCRIPT, {"ru", "uk"}) if code in f), {code})


def closest_expected(heard, expect, strict):
    """Without Qwen3-ASR's odds: a guess at what speech heard as `heard` (not expected) really was,
    or None to keep it as heard."""
    same = [c for c in expect if c in language_family(heard)]
    if same:  # e.g. Mandarin heard as Cantonese, Japanese or Korean, or English heard as German
        return same[0]
    return expect[0] if strict and expect else None


def name_odds(top, code):
    """Qwen3-ASR's log-odds for language `code` where it names the language: the best of the candidate
    tokens that are its name or the start of it (' Cant' for Cantonese). None if it isn't a candidate."""
    names = [n for n, c in QWEN3_LANGS.items() if c == code]
    best = None
    for t in top:
        piece = (t.get("token") or "").strip().lower()
        if piece and any(n == piece or (len(piece) >= 3 and n.startswith(piece)) for n in names):
            best = t["logprob"] if best is None else max(best, t["logprob"])
    return best


def fits_language(text, det, picked):
    """Could this line be in the picked Spoken language or English? Judged by its writing, so
    Chinese characters alone fit Mandarin, Cantonese and Japanese alike."""
    if not picked or not has_foreign_script(text):  # plain Latin letters: English at least
        return True
    lang = text_language(text, det or picked)
    if lang in (picked, "en"):
        return True
    if lang in ("zh", "yue"):
        return picked in ("zh", "yue", "ja")
    if lang in ("ru", "uk"):
        return picked in ("ru", "uk")
    return False

# Windows fonts that actually contain each script's characters.
SCRIPT_FONTS = {
    "ja": "Yu Gothic UI", "zh": "Microsoft YaHei UI", "yue": "Microsoft JhengHei UI",
    "ko": "Malgun Gothic", "th": "Leelawadee UI", "lo": "Leelawadee UI",
    "km": "Leelawadee UI", "hi": "Nirmala UI", "bn": "Nirmala UI", "ta": "Nirmala UI",
    "te": "Nirmala UI", "mr": "Nirmala UI", "gu": "Nirmala UI", "pa": "Nirmala UI",
    "ne": "Nirmala UI", "si": "Nirmala UI", "am": "Ebrima", "my": "Myanmar Text",
}

# Never shown as a line of their own: hesitation sounds, and the sign-offs speech models "hear" in
# near-silence / music / breathing (they learned from subtitled videos).
JUNK = {
    "thanks for watching!", "thank you for watching.", "thanks for watching.",
    "please subscribe.", "subtitles by the amara.org community",
    "ご視聴ありがとうございました", "시청해주셔서 감사합니다", "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目",
    "嗯", "啊", "呃", "唉", "嗯嗯", "음", "어", "아", "うん", "ん", "え", "あ",
    "uh", "um", "hmm", "ah", "mm",
}
# Real words that Whisper and SenseVoice also write for noise and silence, so from them they aren't
# shown. Qwen3-ASR doesn't make them up: from it they are what someone said.
NOISE_WORDS = {"thank you.", "you", "bye.", "yeah", "oh", "哦", "네"}

DEFAULTS = {
    "engine": "qwen3", "device": "auto", "translator": "qwen3-14b", "vram_gb": 0,
    "topic": "", "words": "", "word_list": None, "paste_target": None, "auto_update": True, "hide_english": False, "asr_v": 2,
    "language": "", "show": "both", "audio_device": "", "app_mode": "all", "apps": [],
    "font": 20, "opacity": 0.55, "width": 0.5, "hold": 7.0,
    "threshold": 0.008, "silence": 0.6, "max_seg": 8.0,
    "click_through": False, "autostart": True, "pos": None, "snip_key": "Ctrl+Alt+T",
    "history": 1, "speakers": True, "layout_v": 3,
    "game_mode": True, "target": "en", "both_ways": False, "save_audio": False,
    "usual_languages": [],  # languages of recent clear lines, so auto-detect knows them from the start
}

# Chat logs of this many sessions stay on disk (a session = each time LiveSubs is opened);
# older ones delete themselves.
KEEP_SESSIONS = 2

_ASR_REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
SV_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
SV_URL = f"{_ASR_REL}/{SV_NAME}.tar.bz2"
SV_DIR = os.path.join(MODELS_DIR, SV_NAME)
# full-precision SenseVoice: the GPU needs this one (the compact int8 model only runs well on a CPU)
SVF_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
SVF_URL = f"{_ASR_REL}/{SVF_NAME}.tar.bz2"
SVF_DIR = os.path.join(MODELS_DIR, SVF_NAME)
# Qwen3-ASR: second, more careful listen of each finished line (mixed languages, background noise)
Q3_NAME = "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
Q3_URL = f"{_ASR_REL}/{Q3_NAME}.tar.bz2"
Q3_DIR = os.path.join(MODELS_DIR, Q3_NAME)
# Silero VAD: tells speech apart from game sounds / music
VAD_URL = f"{_ASR_REL}/silero_vad.onnx"
VAD_PATH = os.path.join(MODELS_DIR, "silero_vad.onnx")

TRANSLATE_PROMPT = (
    "You are a professional subtitle translator for live conversations (voice calls between friends, "
    "couples and family) and for streams, shows and games. Translate the new line into English the way "
    "a native English speaker would actually say it in that situation - NOT word-for-word.\n"
    "Rules:\n"
    "- Match the register exactly: casual stays casual, rude stays rude, cute stays cute, "
    "formal stays formal. Use contractions and everyday spoken English.\n"
    "- Turn slang, internet slang and idioms into the natural English equivalent. Never translate "
    "an idiom or slang term literally.\n"
    "- Keep swearing and insults at the same strength - don't censor or soften them, and write swear words "
    "out in full, never with asterisks (never \"F***\"). Never add swearing the speaker didn't use "
    "(no \"the hell\", \"damn\" or \"fucking\" unless a swear word is in the line).\n"
    "- Say only what the line says. Don't add things, and keep who does what to whom exactly as said.\n"
    "- The viewer cannot read the original script: write the whole subtitle in English and never leave a "
    "character of the original in it. A word the speaker is talking about (what it means, how to say it) "
    "is given by its meaning, with its sound in Latin letters in quotes when the sound matters - "
    "\"niubi\" (awesome) - never in its own script, and never the sound alone.\n"
    "- The speaker often leaves out who is doing what: work it out from the earlier lines (the new line "
    "often carries on from the one before it) and say it the way English would. A remark about what was "
    "just said or shown is about \"it\" / \"that\", not \"you\".\n"
    "- The line comes from automatic speech recognition and may have wrong characters, "
    "homophones or missing words: translate what the speaker most likely MEANT.\n"
    "- Speakers often mix languages in one sentence (for example Mandarin with English words). "
    "Keep the English parts as they were said and blend everything into ONE natural English line.\n"
    "- If you are given two versions of the line from two speech recognizers, they heard the same "
    "audio and may each be partly wrong: work out what was really said from both, then translate that.\n"
    "- Use the earlier lines only as context (who's talking, what's going on). Keep names as names.\n"
    "- Keep it short and readable like a real subtitle.\n"
)
# What the translator needs to know about each spoken language. Only the one being spoken is sent, which
# leaves room for more of it (the translator holds 3,072 tokens: instructions, earlier lines and answer).
SPOKEN_NOTES = {
    "zh": (
        "\nAbout spoken Mandarin:\n"
        "- 我操 / 操 / 卧槽 / 我靠 on their own are an exclamation: \"Fuck!\", \"Holy shit!\" or \"What the fuck!\" - "
        "never softened to \"Oh man\", \"I swear\" or \"Oh my god\". 妈的 on its own is \"Damn!\" or \"Shit!\", "
        "and 你他妈的！ on its own is \"Fuck you!\". Never write \"Fucking!\" on its own.\n"
        "- 他妈 / 他妈的 / 特么 dropped into a sentence is swearing (\"fucking\", \"damn\"), not anyone's mother: "
        "never write \"his mom\" for it, and never leave it out: where the Mandarin swears, the English has "
        "a swear word too. It only adds force - the sentence means what it would mean without it, and it is "
        "not an insult aimed at the listener (你他妈不是吗？ is \"Aren't you one, for fuck's sake?\", "
        "你他妈会不会玩？ is \"Do you even fucking know how to play?\"). It is a "
        "mother only when the line is plainly about a parent (他妈妈来了, 他妈是医生, 他妈说...).\n"
        "- Count numbers carefully: 万 is ten thousand and 亿 is a hundred million, so 三万 is 30,000, "
        "十五万 is 150,000, 三百万 is 3 million. Never change the amount or leave it out (两千都嫌贵 is \"Even "
        "two thousand is too much\").\n"
        "- 就 before a verb usually means \"just\" (我就说… is \"I just said…\"), and a word the speaker is "
        "quoting stays a quote. Drop filler (啊 / 嘛 / 吧 / 哈, and 就是 / 那个 used as \"like\" / \"um\") but keep "
        "the feeling it adds.\n"
        "- The first person named does the action (你跟他说 is \"you tell him\"), and whoever comes right "
        "after 给 / 让 / 被 is the one doing it (我给你抱着 is \"you're holding me\").\n"
        "- Mandarin has no tenses: take the time from the earlier lines. Plans, \"if\" and \"after I...\" are "
        "about what WILL happen, not the past: 我吃完之后你都不亲我了 is \"After I eat it you won't even kiss "
        "me\".\n"
        "- Spoken 他 and 她 sound the same, so the speech recognizer often writes 他 for a woman: when the "
        "earlier lines are about a woman (妈, 我妈, 她, a girl), 他 / 他的 is \"she\" / \"her\".\n"
        "- The speech recognizer sometimes spells an English word the speaker said in Chinese characters "
        "that only sound like it (阿普赛 = upset, 杰勒斯 = jealous, 普瑞森特 = present, 维克特 = Victor). "
        "Characters that make no sense as Chinese but sound like an English word ARE that English word - "
        "all the more when the second speech recognizer heard English letters at that spot.\n"
        "- You may be given notes on phrases in the new line: they say how those phrases are meant in "
        "everyday speech. Go by them.\n"
        "\nExamples (literal -> how you should translate):\n"
        "你在搞什么鬼？  NOT \"What ghost are you doing?\" -> \"What the hell are you doing?\"\n"
        "我真是服了你了。  NOT \"I am really convinced by you.\" -> \"Unbelievable. You're something else.\"\n"
        "绝了！  NOT \"Extinct!\" -> \"That's insane!\"\n"
        "666  -> \"Nice!\"      yyds -> \"GOAT.\"      别装了 -> \"Quit acting.\"\n"
        "这个 bug 太离谱了，我直接 carry 全场。  -> \"This bug is ridiculous. I straight-up carried the whole game.\"\n"
        "今天 meeting 取消了，boss 说 next week 再约。  -> \"Today's meeting got cancelled. Boss says we'll reschedule next week.\"\n"
        "versions \"这个是平凡的 frequently\" / \"就是频繁的 frequent\"  -> \"This one means 'frequently'.\"\n"
        "versions \"你对阿普赛的定义是什么？\" / \"你对up的定义是？\"  -> \"What's your definition of 'upset'?\"\n"
    ),
    "ja": (
        "\nAbout spoken Japanese:\n"
        "- Count numbers carefully: 万 is ten thousand and 億 is a hundred million. Never change the amount.\n"
        "- Drop honorific noise that sounds unnatural in English (ね / よ) but keep the feeling it adds.\n"
        "- Katakana words are often English loanwords (ゲーム = game) or names: use the English word or the name.\n"
        "- If the line is only a word or two, translate just that (はい -> \"Yeah.\", おはよう -> "
        "\"Morning!\", 上手 -> \"You're good!\"). Don't fill in what it might mean from the earlier lines.\n"
        "\nExamples (literal -> how you should translate):\n"
        "マジでヤバいって！  NOT \"Seriously it is dangerous!\" -> \"Dude, this is seriously bad!\"\n"
        "うるさいな、黙ってろ。  -> \"Ugh, shut up already.\"      なんでやねん -> \"Oh, come on!\"\n"
    ),
    "ko": (
        "\nAbout spoken Korean:\n"
        "- Drop honorific noise that sounds unnatural in English (요 / 죠) but keep the feeling it adds.\n"
        "\nExamples (literal -> how you should translate):\n"
        "미쳤다 진짜  NOT \"Went crazy really\" -> \"That's insane, for real.\"\n"
        "아 진짜 짜증나  -> \"Ugh, so annoying.\"      대박 -> \"No way!\"      ㅋㅋㅋ -> \"lol\"\n"
    ),
}
SPOKEN_NOTES["yue"] = SPOKEN_NOTES["zh"]
TRANSLATE_PROMPT_ANY = (
    "You are a professional subtitle translator for streaming shows, anime, dramas, games and "
    "livestreams. Translate the new line into {name} the way a native speaker would actually say it "
    "in that situation - NOT word-for-word.\n"
    "Rules:\n"
    "- Match the register exactly: casual stays casual, rude stays rude, cute stays cute, "
    "formal stays formal. Use everyday spoken {short}.\n"
    "- Turn slang, internet slang and idioms into the natural {short} equivalent. Never translate "
    "an idiom or slang term literally.\n"
    "- Keep swearing and insults at the same strength - don't censor or soften them, and write swear words "
    "out in full, never with asterisks.\n"
    "- Count Chinese and Japanese numbers carefully: 万 is ten thousand and 亿 is a hundred million. Never "
    "change the amount.\n"
    "- Chinese, Japanese and Korean often leave out who is doing what: work it out from the earlier lines.\n"
    "- If a Japanese line is only a word or two, translate just that. Don't fill in what it might mean "
    "from the earlier lines.\n"
    "- The line comes from automatic speech recognition and may have wrong words, homophones or "
    "missing words: translate what the speaker most likely MEANT.\n"
    "- Speakers often mix languages in one sentence. Blend everything into ONE natural {short} line. "
    "Names, and game terms or callouts that {short}-speaking players normally say in English, can stay "
    "in English.\n"
    "- If you are given two versions of the line from two speech recognizers, they heard the same "
    "audio and may each be partly wrong: work out what was really said from both, then translate that.\n"
    "- Use the earlier lines only as context (who's talking, what's going on). Keep names as names.\n"
    "- Keep it short and readable like a real subtitle.\n"
)
TRANSLATE_EXTRA = {  # script rules and a few examples of the tone wanted
    "zh": "- Write Simplified Chinese characters only, with Chinese punctuation.\n"
          "\nExamples (literal -> how you should translate):\n"
          "What the hell are you doing?  NOT \"你在做什么地狱？\" -> \"你在搞什么鬼？\"\n"
          "That's insane!  -> \"绝了！\"      No way!  -> \"不是吧！\"      lol  -> \"哈哈哈\"\n"
          "Nice shot!  -> \"好枪！\"      I'm one shot, someone heal me.  -> \"我残血了，谁奶我一口。\"\n"
          "GG, we got thrown.  -> \"GG，这把被演了。\"      Bro, you're actually so bad.  -> \"兄弟，你是真的菜。\"\n",
    "zh-Hant": "- Write Traditional Chinese characters only (Taiwan usage), with Chinese punctuation.\n"
               "\nExamples (literal -> how you should translate):\n"
               "What the hell are you doing?  NOT \"你在做什麼地獄？\" -> \"你在搞什麼鬼？\"\n"
               "That's insane!  -> \"太扯了吧！\"      No way!  -> \"不會吧！\"      lol  -> \"笑死\"\n"
               "Nice shot!  -> \"漂亮！\"      I'm one shot, someone heal me.  -> \"我殘血，誰來補我一下。\"\n"
               "GG, we got thrown.  -> \"GG，這場被隊友雷了。\"      Bro, you're actually so bad.  -> \"兄弟，你真的很爛欸。\"\n",
    "ko": "- Match how the speaker talks: 반말 for casual speech, 존댓말 for polite speech.\n"
          "\nExamples (literal -> how you should translate):\n"
          "What the hell are you doing?  -> \"너 지금 뭐 하는 거야?\"      That's insane!  -> \"미쳤다!\"\n"
          "Nice shot!  -> \"나이스!\"      lol  -> \"ㅋㅋㅋ\"      GG, we got thrown.  -> \"GG, 이번 판 트롤 당했네.\"\n",
    "ja": "\nExamples (literal -> how you should translate):\n"
          "What the hell are you doing?  -> \"何やってんだよ？\"      That's insane!  -> \"ヤバすぎ！\"\n"
          "Nice shot!  -> \"ナイス！\"      lol  -> \"ｗｗｗ\"      GG, we got thrown.  -> \"GG、戦犯いたわ。\"\n",
}


def translation_prompt(target, spoken=None):
    """System prompt for translating speech (in the language `spoken`) into the caption language."""
    if target == "en":
        return TRANSLATE_PROMPT + SPOKEN_NOTES.get(spoken, "")
    name, short = TARGET_PROMPT_NAME.get(target, target), TARGET_SHORT.get(target, target)
    return TRANSLATE_PROMPT_ANY.format(name=name, short=short) + TRANSLATE_EXTRA.get(target, "")


def reply_format(target, fix):
    if target == "en":
        return FORMAT_FIX if fix else FORMAT_ENGLISH
    name = TARGET_PROMPT_NAME.get(target, target)
    if fix:
        return FORMAT_FIX.replace("ENGLISH: <the natural English subtitle>", f"TRANSLATION: <the natural {name} subtitle>")
    return f"\nReply with ONLY the {name} subtitle - no quotes, notes, labels, romanization or pinyin."


FORMAT_ENGLISH = "\nReply with ONLY the English subtitle - no quotes, notes, labels or romanization."
FORMAT_FIX = (
    "\nReply in exactly this format and nothing else:\n"
    "ENGLISH: <the natural English subtitle>\n"
    "FIXED: <the new line in its original language as it was most likely really said (worked out from "
    "both versions if there are two), with word spacing and obvious speech-recognition mistakes "
    "corrected; otherwise unchanged>"
)
FIX_LANGS = {"ko"}  # SenseVoice's Korean word spacing needs repairing; other languages don't

# Qwen3-VL's own text-spotting prompt (from Qwen's OCR cookbook); boxes come back on a 0-999 scale
SPOT_PROMPT = ("Spotting all the text in the image with line-level, and output in JSON format as "
               "[{'bbox_2d': [x1, y1, x2, y2], 'text_content': 'text'}, ...].")
SCREEN_TRANSLATE_PROMPT = (
    "You translate text read from a screenshot (game UI, menus, chat, subtitles, signs, manga) into natural "
    "English. Each numbered item is one line or label, possibly misread by OCR: translate what it most likely "
    "says. Keep buttons and labels short, keep names as names, and keep slang and tone (casual stays casual, "
    "rude stays rude). If an item is already English, repeat it unchanged.\n"
    "Reply with exactly one line per item, numbered the same way:\n1. <English>\n2. <English>\n"
    "No notes, no quotes, no extra lines."
)
VISION_MODEL = "qwen3-vl-8b"


def screen_prompt(target):
    if target == "en":
        return SCREEN_TRANSLATE_PROMPT
    name, short = TARGET_PROMPT_NAME.get(target, target), TARGET_SHORT.get(target, target)
    return (f"You translate text read from a screenshot (game UI, menus, chat, subtitles, signs, manga) into "
            f"natural {name}. Each numbered item is one line or label, possibly misread by OCR: translate what "
            "it most likely says. Keep buttons and labels short, keep names as names, and keep slang and tone "
            f"(casual stays casual, rude stays rude). If an item is already in {short}, repeat it unchanged.\n"
            "Reply with exactly one line per item, numbered the same way:\n1. <translation>\n2. <translation>\n"
            "No notes, no quotes, no extra lines.")

_line_ids = itertools.count(1)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


_log_lock = threading.Lock()
_fresh_logs = set()


def open_log(path, binary=False):
    """Opens a log for a helper program to write to. Like livesubs.log, each log starts empty the
    first time it's used in a run, so the logs never pile up."""
    with _log_lock:
        if path not in _fresh_logs:
            _fresh_logs.add(path)
            try:
                open(path, "w").close()
            except OSError:
                pass
    if binary:
        return open(path, "ab")
    return open(path, "a", encoding="utf-8", errors="replace")


BELOW_NORMAL = 0x4000  # BELOW_NORMAL_PRIORITY_CLASS


def set_priority(pid, low):
    """Game mode: let the game win any fight for the CPU."""
    if sys.platform != "win32":
        return
    try:
        import psutil

        psutil.Process(pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if low else psutil.NORMAL_PRIORITY_CLASS)
    except Exception as e:
        log("Couldn't change priority:", e)


def set_gpu_priority(proc=None, low=True):
    """Game mode: ask Windows to schedule this process's GPU work below the game's frames
    (D3DKMT scheduling priority class). proc=None means LiveSubs itself."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        fn = ctypes.WinDLL("gdi32").D3DKMTSetProcessSchedulingPriorityClass
        fn.argtypes = [wintypes.HANDLE, ctypes.c_int]
        fn.restype = ctypes.c_long
        if proc is None:
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            handle = k32.GetCurrentProcess()
        else:
            handle = int(proc._handle)
        status = fn(handle, 1 if low else 2)  # 1 = below normal, 2 = normal
        if status != 0:
            log(f"GPU priority unchanged (status 0x{status & 0xFFFFFFFF:08X})")
    except Exception as e:
        log("GPU priority not available:", e)


def load_settings():
    cfg = dict(DEFAULTS)
    saved = {}
    try:
        with open(SETTINGS_PATH, encoding="utf-8") as f:
            saved = json.load(f)
        cfg.update({k: v for k, v in saved.items() if k in DEFAULTS})
    except Exception:
        pass
    if cfg["engine"] not in ENGINES.values():
        cfg["engine"] = DEFAULTS["engine"]
    if gpu_memory_gb():
        cfg["vram_gb"] = gpu_memory_gb()  # remembered, in case it can't be told another time
    if cfg["translator"] != "off":  # on: whichever translator suits this graphics card
        cfg["translator"] = best_translator(cfg)
    if cfg.get("target") not in dict(TARGETS).values():
        cfg["target"] = "en"
    heard = cfg.get("usual_languages")
    cfg["usual_languages"] = ([c for c in heard if isinstance(c, str) and c in LANG_NAME][-40:]
                              if isinstance(heard, list) else [])
    # the Custom words list; older versions kept the words in one box: "Jett, 达芬奇 = Da Vinci"
    cfg["word_list"] = clean_word_list(cfg["word_list"] if isinstance(cfg.get("word_list"), list)
                                       else [list(e) for e in _word_entries(cfg.get("words"))])
    if saved and saved.get("asr_v", 1) < 2 and cfg["engine"] == "sensevoice":
        cfg["engine"] = "qwen3"  # one-time switch to the more accurate two-pass speech recognition
    cfg["asr_v"] = 2
    if saved and saved.get("layout_v", 1) < 2:  # older versions saved a much bigger caption box
        cfg.update(font=min(cfg["font"], 20), width=min(cfg["width"], 0.5),
                   history=min(cfg["history"], 2), layout_v=2)
    if saved and saved.get("layout_v", 1) < 3:  # one line at a time: the one before goes when a new one starts
        cfg["history"] = 1
    cfg["layout_v"] = 3
    return cfg


def save_settings(cfg):
    try:
        tmp = SETTINGS_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        os.replace(tmp, SETTINGS_PATH)
    except Exception as e:
        log("Could not save settings:", e)


def _bare(text):
    return re.sub(r"[\s。，、！？!?,.…~～\-·]+", "", text.lower())


_JUNK_BARE = {_bare(j) for j in JUNK}
_NOISE_WORDS_BARE = {_bare(j) for j in NOISE_WORDS}


def is_junk(text, noise_words=True):
    """noise_words=False: the speech model doesn't write "you" or "oh" for noise, so those are kept, and
    nor does it write a question mark for one: 嗯？ / 啊？ asked like a question is "Huh?", not a sound."""
    t = _bare(text)
    if not noise_words and t in ("嗯", "啊", "诶", "哈") and re.search(r"[？?]\s*$", text):
        return False
    return not t or t in _JUNK_BARE or (noise_words and t in _NOISE_WORDS_BARE)


_PUNCT = re.compile(r"[\s。，、！？!?,.…~～\-·:：;；\"'“”‘’()（）]+")
ENGLISH_COMMON = set(
    "the be to of and a in that have i it for not on with he as you do at this but his by from they we say "
    "her she or an will my one all would there their what so up out if about who get which go me when make "
    "can like time no just him know take people into year your good some could them see other than then now "
    "look only come its over think also back after use two how our work first well way even new want because "
    "any these give day most us is are was were am im dont thats yes yeah ok okay oh hey nice here let lets "
    "got going right wait why where did does has had been youre theyre cant wont didnt need help someone "
    "should gonna wanna really very much more guys guy bro dude thanks thank please sorry kill killed push "
    "enemy team game play shot round".split())
# short words that are also everyday Spanish/French/German/Italian/Portuguese - not evidence either way
AMBIGUOUS_WORDS = set("a i no me he in on to do so us an be die son come".split())
# everyday words of other Latin-script languages that English speech practically never contains
OTHER_COMMON = set(
    "que de la el y en es un una por para lo se su le les des du et est je tu il nous vous pas ne der das und "
    "ist nicht ich sie wir ein eine zu auf che di sono eu uma mas muy pero como esta este esto bien gracias "
    "hola ser tengo tiene donde cuando porque nada vamos eso oye mira pues vale oui merci avec dans sur mais "
    "cest jai suis fait veux sais rien allez ce cette qui quoi nein danke bitte sehr auch noch doch schon "
    "jetzt ciao andiamo bene grazie cosa questo isso tudo obrigado ik het niet een wat dat maar zijn mijn "
    "saya tidak apa ini itu yang aku kamu sudah hindi ko ang ng mga ako ikaw talaga naman".split())


def has_foreign_script(text):
    """True if the text contains letters that aren't Latin (Chinese, Korean, Japanese, Cyrillic, Arabic...)."""
    return any(ch.isalpha() and ord(ch) > 0x24F for ch in text)


def text_language(text, hint="en"):
    """Language of a line judged by what was actually written, with the recognizer's guess as a tie-break."""
    if re.search(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]", text):
        return "ko"
    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if re.search(r"[\u3400-\u9fff\uf900-\ufaff]", text):
        return hint if hint in ("yue", "ja") else "zh"  # Japanese can be all kanji (大丈夫, 了解)
    for pattern, code in ((r"[\u0400-\u04ff]", "uk" if hint == "uk" else "ru"), (r"[\u0600-\u06ff]", "ar"),
                          (r"[\u0e00-\u0e7f]", "th"), (r"[\u0590-\u05ff]", "he"), (r"[\u0370-\u03ff]", "el"),
                          (r"[\u0900-\u097f]", "hi"), (r"[\u1ea0-\u1ef9]", "vi")):
        if re.search(pattern, text):
            return code
    if has_foreign_script(text):
        return hint
    return hint if hint not in ("zh", "yue", "ja", "ko") else "en"


def looks_english(text):
    """Latin-script text counts as English unless there's evidence of another language
    (so game callouts and names like "Jett dash B main" stay English)."""
    if re.search(r"[\u00c0-\u024f¿¡]", text):
        return False  # accented letters: Spanish, French, German, Polish, Turkish, Vietnamese...
    words = [w.replace("'", "") for w in re.findall(r"[a-z']+", text.lower())]
    english = sum(w in ENGLISH_COMMON and w not in AMBIGUOUS_WORDS for w in words)
    other = sum(w in OTHER_COMMON for w in words)
    return other == 0 or english > other


def needs_translation(text, det, trust=False):
    """Decided from the text itself: a 'mostly English' tag on a mixed line must not skip the Chinese in it.
    trust=True: det is reliable (Whisper's guess, or a language the user picked), so follow it."""
    if has_foreign_script(text):
        return True
    if trust:
        return det != "en"
    words = re.findall(r"[A-Za-zÀ-ɏ']+", text)
    return len(words) >= 3 and not looks_english(text)


_HAN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
_KANA = re.compile(r"[\u3040-\u30ff]")
_HANGUL = re.compile(r"[\uac00-\ud7af]")
_SCRIPT_OF = {"ru": re.compile(r"[\u0400-\u04ff]"), "th": re.compile(r"[\u0e00-\u0e7f]")}


def in_language(text, lang, target, trust=False):
    """Is the line already in the caption language (so it's shown as it is, not translated)?
    lang: what the line was recognised as. A few words of English mixed in don't change the answer."""
    if target == "en":
        return not needs_translation(text, lang, trust)
    latin_words = len(re.findall(r"[A-Za-z\u00c0-\u024f']+", text))
    if target in ("zh", "zh-Hant"):
        if _KANA.search(text) or _HANGUL.search(text) or lang == "yue":
            return False  # Japanese, Korean - or Cantonese, which Mandarin speakers get translated
        han = len(_HAN.findall(text))
        return han > 0 and han >= latin_words
    if target == "ja":
        kana, han = len(_KANA.findall(text)), len(_HAN.findall(text))
        return (kana > 0 or (lang == "ja" and han > 0)) and not _HANGUL.search(text) and kana + han >= latin_words
    if target == "ko":
        hangul = len(_HANGUL.findall(text))
        return hangul > 0 and hangul >= latin_words
    if target in _SCRIPT_OF:
        letters = len(_SCRIPT_OF[target].findall(text))
        return letters > 0 and letters >= latin_words
    # Latin-script caption languages (Spanish, French, Vietnamese...): only the recogniser can tell
    non_latin = any(ch.isalpha() and ord(ch) > 0x24F and not 0x1E00 <= ord(ch) <= 0x1EFF for ch in text)
    return not non_latin and lang == target


def caption_target(text, lang, cfg, trust=False):
    """The language this line should be captioned in, or None if it's fine as it is.
    Both ways: lines already in the caption language get English captions instead."""
    target = cfg.get("target") or "en"
    if not in_language(text, lang, target, trust):
        return target
    if cfg.get("both_ways") and target != "en":
        return "en"
    return None


def runaway_text(text, seconds):
    """Speech models occasionally get stuck repeating themselves; such output can't be trusted.
    People repeat themselves too ("no, no, no, no, no, no - I mean..."), so a line only counts as
    stuck when the repeats are most of it, and there are more of them than anyone says in a row
    or than fit in the time."""
    t = _PUNCT.sub("", text).lower()
    m = re.search(r"(.{2,12}?)\1{4,}", t)
    if not m or len(m.group(0)) * 2 <= len(t):
        return False
    return len(m.group(0)) >= 8 * len(m.group(1)) or len(m.group(0)) > 8 + 12 * seconds


def _word_entries(raw):
    """The Custom words as typed: 'Jett, 达芬奇 = Da Vinci (a guy)' -> [('Jett', ''), ('达芬奇', 'Da Vinci (a guy)')].
    An entry may say what the word means after an = sign; at most 30 entries."""
    out, items, depth, cur = [], [], 0, ""
    for ch in raw or "":  # a comma inside brackets belongs to the meaning: "= Da Vinci (my friend, a guy)"
        depth += (ch in "(（") - (ch in ")）" and depth > 0)
        if ch in ",，;；\n" and not depth:
            items.append(cur)
            cur = ""
        else:
            cur += ch
    items.append(cur)
    for item in items:
        word, _, meaning = item.partition("=") if "=" in item else item.partition("＝")
        word, meaning = word.strip(), meaning.strip()[:80]
        if 0 < len(word) <= 30:
            out.append((word, meaning))
    return out[:30]


MAX_WORDS, WORD_LEN, MEANING_LEN = 30, 30, 200


def clean_word_list(items):
    """The Custom words list as saved: [[word, what it means], ...], tidied and capped."""
    out, seen = [], set()
    for item in items if isinstance(items, list) else []:
        if isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
            word = " ".join(item[0].split())[:WORD_LEN]
            meaning = " ".join(str(item[1] if len(item) > 1 and item[1] else "").split())[:MEANING_LEN]
            if word and word.lower() not in seen:
                seen.add(word.lower())
                out.append([word, meaning])
    return out[:MAX_WORDS]


def custom_words(cfg):
    """[(word, what it means or '')]: the Custom words list, or (older settings) the words typed in one box."""
    if isinstance(cfg.get("word_list"), list):
        return [tuple(e) for e in clean_word_list(cfg["word_list"])]
    return _word_entries(cfg.get("words"))


def parse_words(cfg):
    """['Jett', 'Sage', '达芬奇']: the words themselves, for the speech recognizer (meanings are for the
    translator only)."""
    return [w for w, _ in custom_words(cfg)]


def word_meanings(cfg):
    """{'达芬奇': 'Da Vinci (a guy)'}: the Custom words that say what they mean."""
    return {w: m for w, m in custom_words(cfg) if m}


def short_meaning(m, n=60):
    return m if len(m) <= n else m[:n - 1].rstrip() + "…"


def add_nvidia_dll_dirs():
    """Make DLLs from the pip packages nvidia-cublas-cu12 / nvidia-cudnn-cu12 findable."""
    if sys.platform != "win32":
        return
    import site

    roots = list(site.getsitepackages())
    try:
        roots.append(site.getusersitepackages())
    except Exception:
        pass
    for root in roots:
        base = os.path.join(root, "nvidia")
        if not os.path.isdir(base):
            continue
        for pkg in os.listdir(base):
            for sub in ("bin", "lib"):
                d = os.path.join(base, pkg, sub)
                if os.path.isdir(d):
                    try:
                        os.add_dll_directory(d)
                    except Exception:
                        pass
                    os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


add_nvidia_dll_dirs()


# --------------------------------------------------------------------------
# Audio capture (what your speakers/headphones are playing)
# --------------------------------------------------------------------------
def list_audio_devices():
    try:
        import pyaudiowpatch as pyaudio

        p = pyaudio.PyAudio()
        try:
            return [d["name"] for d in p.get_loopback_device_info_generator()]
        finally:
            p.terminate()
    except Exception as e:
        log("Could not list audio devices:", e)
        return []


class LoopbackCapture:
    def __init__(self, device_name=""):
        import pyaudiowpatch as pyaudio

        self.pa = pyaudio
        self.p = pyaudio.PyAudio()
        self.q = queue.Queue(maxsize=600)
        try:
            dev = self._find(device_name)
            self.name = dev["name"]
            self.sr = int(dev["defaultSampleRate"])
            self.ch = int(dev["maxInputChannels"])
            self.stream = self.p.open(
                format=pyaudio.paFloat32, channels=self.ch, rate=self.sr, input=True,
                input_device_index=dev["index"], frames_per_buffer=int(self.sr * 0.05),
                stream_callback=self._cb,
            )
        except Exception:
            self.p.terminate()
            raise

    def _find(self, name):
        loops = list(self.p.get_loopback_device_info_generator())
        if name:
            for lb in loops:
                if lb["name"] == name:
                    return lb
            log(f"Audio device '{name}' not found - using default speakers.")
        try:
            wasapi = self.p.get_host_api_info_by_type(self.pa.paWASAPI)
        except OSError:
            raise RuntimeError("WASAPI not available - LiveSubs needs Windows.")
        spk = self.p.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if spk.get("isLoopbackDevice"):
            return spk
        for lb in loops:
            if spk["name"] in lb["name"]:
                return lb
        raise RuntimeError(f"Can't listen to '{spk['name']}'. Pick another device under 'Listen to'.")

    def _cb(self, data, frames, info, status):
        a = np.frombuffer(data, dtype=np.float32)
        if self.ch > 1:
            a = a.reshape(-1, self.ch).mean(axis=1)
        try:
            self.q.put_nowait(a.copy())
        except queue.Full:
            pass
        return (None, self.pa.paContinue)

    def close(self):
        try:
            self.stream.stop_stream()
            self.stream.close()
        except Exception:
            pass
        try:
            self.p.terminate()
        except Exception:
            pass


# --------------------------------------------------------------------------
# Per-app audio (Windows 10 2004+ "process loopback")
# --------------------------------------------------------------------------
APP_MODES = {"All apps": "all", "All apps except...": "exclude", "Only these apps...": "include"}
APP_SR = 16000


def _app_key(name):
    name = (name or "").strip().lower()
    return name[:-4] if name.endswith(".exe") else name


def _com_init():
    try:
        import comtypes

        comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
    except Exception:
        pass  # already initialised on this thread


_PROC_FACTS = {}  # pid -> (start time, exe name, parent pids): none of these change while a program runs


def _proc_facts(pid, parents=False):
    """(exe name, parent pids) of a running program, or None if it's gone. Remembered per program:
    looking up one program's parents takes Windows a list of every program running (about 5 ms each),
    and this is asked every 2 seconds for as long as LiveSubs listens to chosen apps."""
    import psutil

    try:
        p = psutil.Process(pid)
        started = p.create_time()
        hit = _PROC_FACTS.get(pid)
        if not hit or hit[0] != started:  # a new program (Windows reuses process numbers)
            hit = (started, p.name(), None)
        if parents and hit[2] is None:
            hit = (started, hit[1], frozenset(q.pid for q in p.parents()))
        _PROC_FACTS[pid] = hit
        return hit[1], hit[2] or frozenset()
    except Exception:
        _PROC_FACTS.pop(pid, None)
        return None


def _session_pids():
    """Process numbers of the apps with an audio session on the default output, asked of Windows
    directly. (pycaw's own helper first reads every property of the sound device, about 17 ms a time.)"""
    import comtypes
    from pycaw.constants import CLSID_MMDeviceEnumerator
    from pycaw.pycaw import EDataFlow, ERole, IAudioSessionControl2, IAudioSessionManager2, IMMDeviceEnumerator

    devices = comtypes.CoCreateInstance(CLSID_MMDeviceEnumerator, IMMDeviceEnumerator,
                                        comtypes.CLSCTX_INPROC_SERVER)
    speakers = devices.GetDefaultAudioEndpoint(EDataFlow.eRender.value, ERole.eMultimedia.value)
    manager = speakers.Activate(IAudioSessionManager2._iid_, comtypes.CLSCTX_ALL, None)
    sessions = manager.QueryInterface(IAudioSessionManager2).GetSessionEnumerator()
    pids = set()
    for i in range(sessions.GetCount()):
        ctl = sessions.GetSession(i)
        if ctl is not None:
            pids.add(ctl.QueryInterface(IAudioSessionControl2).GetProcessId())
    pids.discard(0)  # Windows' own system sounds
    return pids


def audio_sessions():
    """{pid: exe name} for every app with an audio session on the default output."""
    try:
        pids = _session_pids()
    except Exception:  # (a pycaw that's laid out differently: its slower helper does the same job)
        from pycaw.pycaw import AudioUtilities

        pids = {s.ProcessId for s in AudioUtilities.GetAllSessions() if s.ProcessId}
    out = {}
    for pid in pids:
        facts = _proc_facts(pid)
        if facts:
            out[pid] = facts[0]
    return out


_SNAPSHOT = None


def _snapshot_tools():
    """Builds (once) the ctypes bindings for listing running programs."""
    global _SNAPSHOT
    if _SNAPSHOT:
        return _SNAPSHOT
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):  # PROCESSENTRY32W
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("pid", wintypes.DWORD),
                    ("heap", ctypes.c_void_p), ("module", wintypes.DWORD), ("threads", wintypes.DWORD),
                    ("parent", wintypes.DWORD), ("priority", ctypes.c_long), ("flags", wintypes.DWORD),
                    ("exe", wintypes.WCHAR * 260)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.Process32FirstW.argtypes = k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _SNAPSHOT = (k32, Entry, ctypes, wintypes.HANDLE(-1).value)
    return _SNAPSHOT


def running_programs():
    """{pid: exe name} of every program running, from one Windows snapshot (a few ms).
    Empty if Windows wouldn't give one."""
    out = {}
    try:
        k32, Entry, ctypes, invalid = _snapshot_tools()
        snap = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
        if not snap or snap == invalid:
            return out
        try:
            entry = Entry()
            entry.dwSize = ctypes.sizeof(entry)
            ref = ctypes.byref(entry)
            more = k32.Process32FirstW(snap, ref)
            while more:
                out[entry.pid] = entry.exe
                more = k32.Process32NextW(snap, ref)
        finally:
            k32.CloseHandle(snap)
    except Exception as e:
        log("Could not list running programs:", e)
    return out


def list_audio_apps():
    try:
        return sorted(set(audio_sessions().values()), key=str.lower)
    except Exception as e:
        log("Could not list audio apps:", e)
        return []


_PL = None


def _process_loopback():
    """Builds (once) the ctypes/comtypes bindings for process-loopback capture."""
    global _PL
    if _PL:
        return _PL
    import ctypes
    from ctypes import wintypes, POINTER, HRESULT
    import comtypes
    from comtypes import GUID, IUnknown, COMMETHOD, COMObject

    class IActivateAudioInterfaceAsyncOperation(IUnknown):
        _iid_ = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
        _methods_ = [COMMETHOD([], HRESULT, "GetActivateResult",
                               (["out"], POINTER(ctypes.c_long), "activateResult"),
                               (["out"], POINTER(POINTER(IUnknown)), "activatedInterface"))]

    class IActivateAudioInterfaceCompletionHandler(IUnknown):
        _iid_ = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
        _methods_ = [COMMETHOD([], HRESULT, "ActivateCompleted",
                               (["in"], POINTER(IActivateAudioInterfaceAsyncOperation), "activateOperation"))]

    class IAgileObject(IUnknown):  # without this, activation fails with E_ILLEGAL_METHOD_CALL
        _iid_ = GUID("{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}")
        _methods_ = []

    class WAVEFORMATEX(ctypes.Structure):
        _fields_ = [("wFormatTag", wintypes.WORD), ("nChannels", wintypes.WORD),
                    ("nSamplesPerSec", wintypes.DWORD), ("nAvgBytesPerSec", wintypes.DWORD),
                    ("nBlockAlign", wintypes.WORD), ("wBitsPerSample", wintypes.WORD),
                    ("cbSize", wintypes.WORD)]

    class IAudioClient(IUnknown):
        _iid_ = GUID("{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}")
        _methods_ = [
            COMMETHOD([], HRESULT, "Initialize", (["in"], wintypes.DWORD, "ShareMode"),
                      (["in"], wintypes.DWORD, "StreamFlags"), (["in"], ctypes.c_longlong, "BufferDuration"),
                      (["in"], ctypes.c_longlong, "Periodicity"), (["in"], POINTER(WAVEFORMATEX), "pFormat"),
                      (["in"], ctypes.c_void_p, "AudioSessionGuid")),
            COMMETHOD([], HRESULT, "GetBufferSize", (["out"], POINTER(ctypes.c_uint32), "n")),
            COMMETHOD([], HRESULT, "GetStreamLatency", (["out"], POINTER(ctypes.c_longlong), "l")),
            COMMETHOD([], HRESULT, "GetCurrentPadding", (["out"], POINTER(ctypes.c_uint32), "p")),
            COMMETHOD([], HRESULT, "IsFormatSupported", (["in"], wintypes.DWORD, "m"),
                      (["in"], POINTER(WAVEFORMATEX), "f"), (["out"], POINTER(POINTER(WAVEFORMATEX)), "c")),
            COMMETHOD([], HRESULT, "GetMixFormat", (["out"], POINTER(POINTER(WAVEFORMATEX)), "f")),
            COMMETHOD([], HRESULT, "GetDevicePeriod", (["out"], POINTER(ctypes.c_longlong), "d"),
                      (["out"], POINTER(ctypes.c_longlong), "m")),
            COMMETHOD([], HRESULT, "Start"),
            COMMETHOD([], HRESULT, "Stop"),
            COMMETHOD([], HRESULT, "Reset"),
            COMMETHOD([], HRESULT, "SetEventHandle", (["in"], wintypes.HANDLE, "h")),
            COMMETHOD([], HRESULT, "GetService", (["in"], POINTER(GUID), "riid"),
                      (["out"], POINTER(POINTER(IUnknown)), "ppv")),
        ]

    class IAudioCaptureClient(IUnknown):
        _iid_ = GUID("{C8ADBD64-E71E-48A0-A4DE-185C395CD317}")
        _methods_ = [
            COMMETHOD([], HRESULT, "GetBuffer", (["out"], POINTER(ctypes.c_void_p), "data"),
                      (["out"], POINTER(ctypes.c_uint32), "frames"), (["out"], POINTER(wintypes.DWORD), "flags"),
                      (["out"], POINTER(ctypes.c_ulonglong), "devpos"),
                      (["out"], POINTER(ctypes.c_ulonglong), "qpcpos")),
            COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], ctypes.c_uint32, "frames")),
            COMMETHOD([], HRESULT, "GetNextPacketSize", (["out"], POINTER(ctypes.c_uint32), "frames")),
        ]

    class LOOPBACK_PARAMS(ctypes.Structure):
        _fields_ = [("TargetProcessId", wintypes.DWORD), ("ProcessLoopbackMode", ctypes.c_int)]

    class ACTIVATION_PARAMS(ctypes.Structure):
        _fields_ = [("ActivationType", ctypes.c_int), ("ProcessLoopbackParams", LOOPBACK_PARAMS)]

    class BLOB(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.ULONG), ("pBlobData", ctypes.c_void_p)]

    class PROPVARIANT(ctypes.Structure):
        _fields_ = [("vt", ctypes.c_ushort), ("r1", ctypes.c_ushort), ("r2", ctypes.c_ushort),
                    ("r3", ctypes.c_ushort), ("blob", BLOB)]

    class Handler(COMObject):
        _com_interfaces_ = [IActivateAudioInterfaceCompletionHandler, IAgileObject]

        def __init__(self):
            super().__init__()
            self.done = threading.Event()

        def ActivateCompleted(self, activateOperation):
            self.done.set()
            return 0

    activate_fn = ctypes.WinDLL("Mmdevapi.dll").ActivateAudioInterfaceAsync
    activate_fn.restype = ctypes.c_long
    activate_fn.argtypes = [wintypes.LPCWSTR, POINTER(GUID), POINTER(PROPVARIANT),
                            POINTER(IActivateAudioInterfaceCompletionHandler),
                            POINTER(POINTER(IActivateAudioInterfaceAsyncOperation))]

    def open_client(pid):
        """Audio client capturing one process tree, as 16 kHz mono 16-bit PCM."""
        params = ACTIVATION_PARAMS(1, LOOPBACK_PARAMS(pid, 0))  # PROCESS_LOOPBACK, INCLUDE tree
        pv = PROPVARIANT()
        pv.vt = 65  # VT_BLOB
        pv.blob.cbSize = ctypes.sizeof(params)
        pv.blob.pBlobData = ctypes.cast(ctypes.pointer(params), ctypes.c_void_p)
        handler = Handler()
        op = POINTER(IActivateAudioInterfaceAsyncOperation)()
        hr = activate_fn("VAD\\Process_Loopback", ctypes.byref(IAudioClient._iid_), ctypes.byref(pv),
                         handler.QueryInterface(IActivateAudioInterfaceCompletionHandler), ctypes.byref(op))
        if hr < 0:
            raise OSError(f"ActivateAudioInterfaceAsync failed (0x{hr & 0xFFFFFFFF:08X}) - "
                          "per-app audio needs Windows 10 version 2004 or newer")
        if not handler.done.wait(5):
            raise TimeoutError("Windows didn't respond to the per-app audio request")
        hr2, unk = op.GetActivateResult()
        if hr2 < 0:
            raise OSError(f"Per-app audio activation failed (0x{hr2 & 0xFFFFFFFF:08X})")
        client = unk.QueryInterface(IAudioClient)
        fmt = WAVEFORMATEX(1, 1, APP_SR, APP_SR * 2, 2, 16, 0)
        # LOOPBACK | EVENTCALLBACK | AUTOCONVERTPCM | SRC_DEFAULT_QUALITY
        client.Initialize(0, 0x00020000 | 0x00040000 | 0x80000000 | 0x08000000, 2_000_000, 0,
                          ctypes.byref(fmt), None)
        capture = client.GetService(ctypes.byref(IAudioCaptureClient._iid_)).QueryInterface(IAudioCaptureClient)
        return client, capture

    _PL = {"open_client": open_client, "comtypes": comtypes}
    return _PL


class AppStream(threading.Thread):
    """Captures one app's audio into a small buffer."""

    def __init__(self, pid, name):
        super().__init__(daemon=True)
        self.pid, self.name = pid, name
        self.buf = collections.deque()
        self.size = 0
        self.lock = threading.Lock()
        self.stop_evt = threading.Event()
        self.failed = None

    def take(self, n):
        out = np.zeros(n, np.float32)
        with self.lock:
            # drop anything older than ~1 s so a stalled app can't add delay
            while self.size > APP_SR and self.buf:
                self.size -= len(self.buf.popleft())
            i = 0
            while i < n and self.buf:
                chunk = self.buf[0]
                k = min(n - i, len(chunk))
                out[i:i + k] = chunk[:k]
                i += k
                if k == len(chunk):
                    self.buf.popleft()
                else:
                    self.buf[0] = chunk[k:]
                self.size -= k
        return out

    def run(self):
        import ctypes
        from ctypes import wintypes

        _com_init()
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateEventW.restype = wintypes.HANDLE  # 64-bit handles: don't truncate
        kernel32.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        event = None
        try:
            client, capture = _process_loopback()["open_client"](self.pid)
            event = kernel32.CreateEventW(None, False, False, None)
            client.SetEventHandle(event)
            client.Start()
            log(f"Capturing app: {self.name} (pid {self.pid})")
            while not self.stop_evt.is_set():
                kernel32.WaitForSingleObject(event, 100)
                while True:
                    if not capture.GetNextPacketSize():
                        break
                    data, frames, flags, _, _ = capture.GetBuffer()
                    if frames:
                        if flags & 0x2 or not data:  # AUDCLNT_BUFFERFLAGS_SILENT
                            arr = np.zeros(frames, np.float32)
                        else:
                            raw = (ctypes.c_char * (frames * 2)).from_address(data)
                            arr = np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
                        with self.lock:
                            self.buf.append(arr)
                            self.size += len(arr)
                    capture.ReleaseBuffer(frames)
            client.Stop()
        except Exception as e:
            self.failed = str(e)
            log(f"App capture failed for {self.name}: {e}")
        finally:
            if event:
                kernel32.CloseHandle(event)

    def stop(self):
        self.stop_evt.set()


class AppMixCapture:
    """Listens to only the chosen apps (or every app except the chosen ones), mixed together.
    Same interface as LoopbackCapture: .name, .sr, .q, .close()."""

    def __init__(self, mode, apps, on_error=log):
        self.on_error = on_error
        self.failed = {}  # pid -> time it failed (don't retry for a while)
        if sys.platform != "win32":
            raise RuntimeError("Per-app audio needs Windows.")
        self.mode = mode
        self.apps = {_app_key(a) for a in apps}
        if mode == "include" and not self.apps:
            raise RuntimeError("No apps chosen. Open Home and select Choose apps.")
        listed = ", ".join(sorted(self.apps)) or "nothing"
        self.name = f"only {listed}" if mode == "include" else f"all apps except {listed}"
        self.sr = APP_SR
        self.q = queue.Queue(maxsize=600)
        self.streams = {}
        self.stop_evt = threading.Event()
        _process_loopback()  # fail early if this Windows can't do it
        threading.Thread(target=self._manage, daemon=True).start()
        threading.Thread(target=self._mix, daemon=True).start()

    def _wanted(self):
        """{pid: exe name} of the programs to capture. Each is captured together with its helper
        programs, so only the top one of a family is listed."""
        running = running_programs()
        if self.mode == "include" and running:
            # Every chosen app that's running, whether or not it's playing anything yet. Apps open and
            # close their sound output as they need it (Discord's does for videos and streams), and
            # an app only noticed once it's playing has already lost its first second or two.
            sessions = {}
            pids = {pid: name for pid, name in running.items() if _app_key(name) in self.apps}
        else:
            sessions = audio_sessions()
            pids = {pid: name for pid, name in sessions.items()
                    if (_app_key(name) in self.apps) == (self.mode == "include")}
        # For the same reason, a program that's being listened to stays listened to until it closes,
        # not just until it goes quiet.
        for pid, s in self.streams.items():
            still_there = _app_key(running.get(pid)) == _app_key(s.name) if running else pid in sessions
            if pid not in pids and not s.failed and still_there:
                pids[pid] = s.name
        pids.pop(os.getpid(), None)
        out = {}
        for pid, name in pids.items():
            facts = _proc_facts(pid, parents=True)
            if not (facts and facts[1] & pids.keys()):
                out[pid] = name
        for pid in set(_PROC_FACTS) - pids.keys() - sessions.keys():  # closed, or nothing to do with us
            _PROC_FACTS.pop(pid, None)
        return out

    def _manage(self):
        _com_init()
        while not self.stop_evt.is_set():
            try:
                wanted = self._wanted()
                now = time.monotonic()
                for pid in list(self.streams):
                    s = self.streams[pid]
                    if s.failed and not s.is_alive():
                        self.failed[pid] = now
                        self.on_error(f"Can't capture {s.name}: {s.failed}")
                    if pid not in wanted or (s.failed and not s.is_alive()):
                        s.stop()
                        del self.streams[pid]
                for pid, name in wanted.items():
                    if pid not in self.streams and now - self.failed.get(pid, -1e9) > 30:
                        s = AppStream(pid, name)
                        self.streams[pid] = s
                        s.start()
            except Exception as e:
                log("App audio scan failed:", e)
            self.stop_evt.wait(2.0)

    def _mix(self):
        block = APP_SR // 20  # 50 ms
        next_t = time.monotonic()
        while not self.stop_evt.is_set():
            next_t += 0.05
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()
            mix = np.zeros(block, np.float32)
            for s in list(self.streams.values()):
                mix += s.take(block)
            np.clip(mix, -1.0, 1.0, out=mix)
            try:
                self.q.put_nowait(mix)
            except queue.Full:
                pass

    def close(self):
        self.stop_evt.set()
        for s in list(self.streams.values()):
            s.stop()


def open_capture(cfg, on_error=log):
    mode = cfg.get("app_mode", "all")
    if mode == "all":
        return LoopbackCapture(cfg.get("audio_device", ""))
    return AppMixCapture(mode, cfg.get("apps", []), on_error)


# --------------------------------------------------------------------------
# Speech -> text engines
# --------------------------------------------------------------------------
def use_windows_certificates():
    """Check HTTPS certificates through Windows itself, the way browsers and pip do. On its own, Python only
    trusts the root certificates already saved on the PC, and Windows saves many of those only once a
    browser first needs one - so on a fresh PC, downloads from GitHub or Hugging Face could fail with
    CERTIFICATE_VERIFY_FAILED. This also trusts certificates that antivirus or a work/school network added."""
    import importlib

    for name in ("truststore", "pip._vendor.truststore"):  # pip ships its own copy as a fallback
        try:
            importlib.import_module(name).inject_into_ssl()
            return True
        except Exception:
            continue
    log("Couldn't use Windows' certificate checks; using Python's own.")
    return False


def certificate_error(e):
    import ssl

    reason = getattr(e, "reason", None)
    return (isinstance(e, ssl.SSLCertVerificationError) or isinstance(reason, ssl.SSLCertVerificationError)
            or "CERTIFICATE_VERIFY_FAILED" in str(e))


CERT_HELP = ("Couldn't confirm the download site's security certificate (CERTIFICATE_VERIFY_FAILED). "
             "This is usually antivirus that scans secure connections, or a school/work network. Try "
             "again with the antivirus' web/HTTPS scanning paused, or on another network.")


def download(url, dest, status, label, attempts=5):
    """Downloads with a progress %, and resumes from where it stopped if the connection drops."""
    tmp = dest + ".part"
    for attempt in range(attempts):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:  # server ignored the resume request: start over
                    have = 0
                total = int(r.headers.get("Content-Length") or 0) + have
                done, last = have, -1
                with open(tmp, "ab" if have else "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        done += len(chunk)
                        if total:
                            pct = done * 100 // total
                            if pct != last:
                                last = pct
                                size = f" ({done / 1e9:.1f} / {total / 1e9:.1f} GB)" if total > 2e8 else ""
                                status(f"Downloading {label}... {pct}%{size}")
            if total and os.path.getsize(tmp) < total:
                raise IOError("download ended early")
            os.replace(tmp, dest)
            return
        except urllib.error.HTTPError as e:
            if e.code == 416 and have:  # already have every byte
                os.replace(tmp, dest)
                return
            if attempt == attempts - 1:
                raise
        except Exception as e:
            if certificate_error(e):  # retrying won't help
                raise RuntimeError(CERT_HELP) from e
            if attempt == attempts - 1:
                raise
        status(f"Connection dropped - resuming {label}...")
        time.sleep(2 + attempt * 3)


def fetch_archive(url, name, wanted, status, label):
    """Download a model .tar.bz2 into models/ and unpack only the files we need."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    archive = os.path.join(MODELS_DIR, name + ".tar.bz2")
    download(url, archive, status, f"{label} (first time only)")
    status(f"Unpacking {label}...")
    with tarfile.open(archive, "r:bz2") as t:
        members = [m for m in t.getmembers() if wanted(m.name)]
        try:
            t.extractall(MODELS_DIR, members=members, filter="data")
        except TypeError:
            t.extractall(MODELS_DIR, members=members)
    os.remove(archive)


def ensure_sensevoice(status, full_precision=False):
    if full_precision:
        model, tokens = os.path.join(SVF_DIR, "model.onnx"), os.path.join(SVF_DIR, "tokens.txt")
        if not (os.path.exists(model) and os.path.exists(tokens)):
            fetch_archive(SVF_URL, SVF_NAME, lambda n: n.endswith(("/model.onnx", "/tokens.txt")),
                          status, "SenseVoice for the GPU")
        return model, tokens
    model, tokens = os.path.join(SV_DIR, "model.int8.onnx"), os.path.join(SV_DIR, "tokens.txt")
    if not (os.path.exists(model) and os.path.exists(tokens)):
        fetch_archive(SV_URL, SV_NAME, lambda n: n.endswith(("model.int8.onnx", "tokens.txt")),
                      status, "SenseVoice")
    return model, tokens


def ensure_qwen3asr(status):
    files = {"conv_frontend": os.path.join(Q3_DIR, "conv_frontend.onnx"),
             "encoder": os.path.join(Q3_DIR, "encoder.int8.onnx"),
             "decoder": os.path.join(Q3_DIR, "decoder.int8.onnx"),
             "tokenizer": os.path.join(Q3_DIR, "tokenizer")}
    need = list(files.values())[:3] + [os.path.join(Q3_DIR, "tokenizer", "vocab.json")]
    if not all(os.path.exists(f) for f in need):
        fetch_archive(Q3_URL, Q3_NAME, lambda n: n.endswith(".onnx") or "/tokenizer" in n,
                      status, "Qwen3-ASR (0.9 GB)")
    return files


def ensure_vad(status):
    if not os.path.exists(VAD_PATH):
        os.makedirs(MODELS_DIR, exist_ok=True)
        download(VAD_URL, VAD_PATH, status, "voice detector")
    return VAD_PATH


SV_GPU_CACHE = os.path.join(MODELS_DIR, "sensevoice-gpu-check.json")


def _console_python():
    """python.exe next to pythonw.exe (the GPU check needs a real stdout)."""
    exe = sys.executable
    alt = os.path.join(os.path.dirname(exe), "python.exe")
    return alt if exe.lower().endswith("pythonw.exe") and os.path.exists(alt) else exe


def sensevoice_gpu_ok(status=log):
    """Tests the GPU speech engine in a separate process, so a broken GPU setup can't crash LiveSubs.
    The answer is remembered until the speech engine is updated."""
    try:
        import sherpa_onnx

        version = getattr(sherpa_onnx, "__version__", "?")
    except Exception:
        return False
    if "cuda" not in version:  # the normal (CPU-only) build is installed
        return False
    try:
        with open(SV_GPU_CACHE, encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("version") == version and cached.get("model") == "full":
            return bool(cached.get("ok"))
    except Exception:
        pass
    ok, detail = False, ""
    try:
        ensure_sensevoice(status, full_precision=True)
        status("Testing the GPU speech engine (first time only)...")
        r = subprocess.run([_console_python(), os.path.abspath(__file__), "--probe-sv-gpu"],
                           capture_output=True, text=True, timeout=180, cwd=APP_DIR,
                           creationflags=0x08000000 if sys.platform == "win32" else 0)
        out = (r.stdout or "").strip().splitlines()
        res = json.loads(out[-1]) if out else {}
        detail = (r.stderr or "")[-1500:]
        fell_back = "fallback to cpu" in detail.lower() or "fall back to cpu" in detail.lower()
        ok = r.returncode == 0 and res.get("ok") and not fell_back
        log(f"SenseVoice GPU check: ok={ok} result={res} rc={r.returncode}")
        if not ok and detail:
            log("GPU check output:", detail)
    except Exception as e:
        log("SenseVoice GPU check failed:", e)
    try:
        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(SV_GPU_CACHE, "w", encoding="utf-8") as f:
            json.dump({"version": version, "model": "full", "ok": ok}, f)
    except Exception:
        pass
    return ok


def probe_sensevoice_gpu():
    """Child process for sensevoice_gpu_ok(): load on CUDA, decode, report timing."""
    import sherpa_onnx

    model, tokens = ensure_sensevoice(lambda s: None, full_precision=True)
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=model, tokens=tokens, num_threads=1, use_itn=True, language="auto", provider="cuda")
    audio = (np.random.default_rng(0).normal(0, 0.05, WHISPER_SR * 5)).astype(np.float32)
    times = []
    for _ in range(3):
        t0 = time.monotonic()
        st = rec.create_stream()
        st.accept_waveform(WHISPER_SR, audio)
        rec.decode_stream(st)
        times.append((time.monotonic() - t0) * 1000)
    print(json.dumps({"ok": True, "ms": round(min(times), 1)}), flush=True)


NON_SPEECH_EVENTS = {"BGM", "Applause", "Laughter", "Cry", "Sneeze", "Breath", "Cough"}


class SenseVoiceASR:
    kind = "sensevoice"
    name = "SenseVoice"
    live_step = 0.4
    refiner = None  # optional second, more careful recognizer (Qwen3-ASR)

    def __init__(self, status, game_mode=True, device="auto"):
        import sherpa_onnx

        self._so = sherpa_onnx
        self.cpu_model, self.tokens = ensure_sensevoice(status)
        # The GPU whenever it works: games like Valorant are held back by the processor, not the graphics card
        want_gpu = device in ("cuda", "auto")
        use_gpu = want_gpu and sensevoice_gpu_ok(status)
        if device == "cuda" and not use_gpu:
            status("GPU speech engine not available - using CPU (run LiveSubs.exe to add it)")
            log("SenseVoice: GPU requested but not available; using CPU")
        self.device = "cuda" if use_gpu else "cpu"
        status(f"Loading SenseVoice on {'GPU' if use_gpu else 'CPU'}...")
        # on the CPU, 2 threads is plenty for real-time speech; more just steals cores from the game
        self.threads = 2 if game_mode else max(2, min(8, (os.cpu_count() or 4) // 2))
        if use_gpu:
            model, _ = ensure_sensevoice(status, full_precision=True)
            self.rec = self._make(model, "auto", 1, "cuda")
        else:
            self.rec = self._make(self.cpu_model, "auto", self.threads, "cpu")
        self.forced = {}  # language -> recognizer told to expect that language
        self.lock = threading.Lock()  # a restart can briefly have two listeners using this model
        self.transcribe(np.zeros(WHISPER_SR, np.float32), "", True)  # warm-up

    def _make(self, model, language, threads, provider):
        return self._so.OfflineRecognizer.from_sense_voice(
            model=model, tokens=self.tokens, num_threads=threads, use_itn=True, language=language,
            provider=provider)

    def _decode(self, rec, audio16):
        s = rec.create_stream()
        s.accept_waveform(WHISPER_SR, audio16)
        rec.decode_stream(s)
        r = s.result
        lang = (r.lang or "").strip("<|>") or "zh"
        event = (getattr(r, "event", "") or "").strip("<|>")
        text = r.text.strip()
        if lang == "ja":
            text = close_japanese_spaces(text)
        letters = _PUNCT.sub("", text)
        if is_junk(text) or (event in NON_SPEECH_EVENTS and len(letters) < 4):
            text = ""  # music, laughter, a stray syllable...
        elif len(letters) <= 1 and len(audio16) > WHISPER_SR * 1.5:
            text = ""  # one character from 1.5+ seconds of sound is noise, not a word
        return text, lang

    def transcribe(self, audio16, language, final):
        """language: the 'Spoken language' setting ('' = auto). English is always allowed alongside it,
        so mixed speech works; any OTHER guess (e.g. Mandarin heard as Cantonese) is re-done as that language."""
        with self.lock:
            text, lang = self._decode(self.rec, audio16)
            if language in SENSEVOICE_LANGS and lang not in (language, "en"):
                if language not in self.forced:
                    self.forced = {language: self._make(self.cpu_model, language, self.threads, "cpu")}
                text, _ = self._decode(self.forced[language], audio16)
                lang = language
        return text, lang


class Qwen3Refiner:
    """Second listen with Qwen3-ASR: slower, but trained for mixed Mandarin/English and noisy audio."""

    def __init__(self, status, game_mode=True, words=()):
        import sherpa_onnx

        f = ensure_qwen3asr(status)
        status("Loading Qwen3-ASR...")
        self.words = list(words)
        self.rec = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=f["conv_frontend"], encoder=f["encoder"], decoder=f["decoder"],
            tokenizer=f["tokenizer"], num_threads=2 if game_mode else 4, max_new_tokens=128,
            hotwords=",".join(w.replace(",", " ") for w in self.words))
        self.lock = threading.Lock()
        self.transcribe(np.zeros(WHISPER_SR, np.float32))  # warm-up

    def transcribe(self, audio16):
        """Returns the text, or '' when there was no real speech or the result can't be trusted."""
        with self.lock:
            s = self.rec.create_stream()
            s.accept_waveform(WHISPER_SR, audio16[:WHISPER_SR * 30])
            self.rec.decode_stream(s)
            text = (s.result.text or "").strip()
        return trusted_asr_text(text, len(audio16) / WHISPER_SR)

    def refine(self, audio16, expect=None, strict=True):
        """Second-listen interface: (text, language code). This version can't be told which language
        to expect or say which one it heard, so the caller checks the writing instead."""
        return self.transcribe(audio16), ""


_JA_CHARS = "\u3000-\u303f\u3040-\u30ff\u3400-\u9fff\uff00-\uffef"


def close_japanese_spaces(text):
    """SenseVoice writes Japanese with a space between words (持ち主 と はぐれ た); Japanese has none.
    Spaces next to English words stay."""
    text = re.sub(f"(?<=[{_JA_CHARS}]) +(?=[{_JA_CHARS}0-9])", "", text)
    return re.sub(f"(?<=[0-9]) +(?=[{_JA_CHARS}])", "", text)


def speech_units(text):
    """Roughly how many syllables a line has, whatever it's written in: one for each Chinese character,
    kana or Korean block, and one for each group of vowels in a word written in Latin letters."""
    east = len(re.findall("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text))
    latin = sum(max(1, len(re.findall(r"[aeiouy]+", w.lower()))) for w in re.findall(r"[A-Za-z']+", text))
    return east + latin + len(re.findall(r"\d", text))


def trusted_asr_text(text, seconds):
    """Qwen3-ASR output, or '' when there was no real speech or it can't be trusted."""
    if text.lower() in ("language", "language none") or is_junk(text, noise_words=False) or runaway_text(
            text, seconds):
        return ""
    if len(text) > 40 + seconds * 25:  # far more text than anyone can say in that time
        return ""
    return text


# Qwen3-ASR names the language before the text: "language Chinese<asr_text>..."
QWEN3_LANGS = {
    "chinese": "zh", "mandarin": "zh", "cantonese": "yue", "english": "en", "japanese": "ja", "korean": "ko",
    "spanish": "es", "french": "fr", "german": "de", "russian": "ru", "portuguese": "pt", "italian": "it",
    "arabic": "ar", "hindi": "hi", "thai": "th", "vietnamese": "vi", "indonesian": "id", "turkish": "tr",
    "polish": "pl", "dutch": "nl", "greek": "el", "filipino": "tl", "tagalog": "tl", "ukrainian": "uk",
    "hebrew": "he", "malay": "ms", "swedish": "sv", "danish": "da", "finnish": "fi", "czech": "cs",
    "persian": "fa", "romanian": "ro", "hungarian": "hu", "macedonian": "mk",
}
# Qwen3-ASR can be told which language to write (not Ukrainian or Hebrew: it doesn't know them)
QWEN3_FORCE = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ja": "Japanese", "ko": "Korean", "es": "Spanish",
    "fr": "French", "de": "German", "ru": "Russian", "pt": "Portuguese", "it": "Italian", "ar": "Arabic",
    "hi": "Hindi", "th": "Thai", "vi": "Vietnamese", "id": "Indonesian", "tr": "Turkish", "pl": "Polish",
    "nl": "Dutch", "tl": "Filipino", "el": "Greek",
}


def parse_qwen3_asr(reply):
    """'language Chinese<asr_text>你好' -> ('你好', 'zh'). No speech -> ('', '')."""
    text = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S).strip()
    lang = ""
    m = re.match(r"language\s+([A-Za-z][A-Za-z \-]*?)\s*<asr_text>", text, flags=re.I)
    if m:
        name = m.group(1).strip().lower()
        lang = "" if name == "none" else QWEN3_LANGS.get(name, "")
        text = text[m.end():]
    elif "<asr_text>" in text:
        text = text.split("<asr_text>", 1)[1]
    elif re.fullmatch(r"language\s+\w+", text, flags=re.I):
        text = ""  # only a language tag: nothing was said
    text = text.replace("</asr_text>", "").strip()
    return text, lang


def plain_asr_text(reply):
    """Qwen3-ASR's reply when it was told the language: just the words."""
    text = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S)
    if "<asr_text>" in text:  # it named a language anyway
        text = text.split("<asr_text>", 1)[1]
    return text.replace("</asr_text>", "").strip()


def wav_base64(audio16):
    """16 kHz float audio -> base64 of a 16-bit mono WAV file (what llama-server takes as input_audio)."""
    import base64

    return base64.b64encode(wav_bytes(audio16)).decode()


def save_line_audio(audio16):
    """Saves one caption's sound to training/audio/ and returns its file name there (None if it can't)."""
    try:
        folder = os.path.join(TRAINING_DIR, "audio")
        os.makedirs(folder, exist_ok=True)
        name = time.strftime("%Y-%m-%d %H-%M-%S") + f" {int(time.time() * 1000) % 1000:03d}.wav"
        with open(os.path.join(folder, name), "wb") as f:
            f.write(wav_bytes(audio16))
        return name
    except Exception as ex:
        log("Couldn't save the line's audio:", ex)
        return None


def wav_bytes(audio16):
    """16 kHz float audio -> a 16-bit mono WAV file."""
    import io
    import wave

    pcm = (np.clip(audio16, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(WHISPER_SR)
        w.writeframes(pcm)
    return buf.getvalue()


class Qwen3GpuASR:
    """Qwen3-ASR on the graphics card (run by llama.cpp, like the translator). Valorant and most competitive
    games are held back by the processor, not the graphics card, so this is the only speech recognizer
    when the graphics card can run it: all the listening happens on the GPU and the processor is left
    to the game."""
    kind = "qwen3gpu"
    name = "Qwen3-ASR"
    device = "cuda"
    live_step = 0.4
    refiner = None
    # Outside Game mode, SenseVoice (on the processor) hears every line too: it writes the live text while
    # someone is still talking, and the translator gets its version of each finished line as well
    second = None

    def __init__(self, status, words=(), model=None):
        self.words = [w.replace(",", " ") for w in words]
        self.failures = 0
        for key in dict.fromkeys([model or ASR_MODEL, ASR_MODEL]):
            try:
                if not model_ready(key):
                    ensure_model(key, status)  # 1 GB (2.5 GB for the 1.7B one), first time only
                status("Loading Qwen3-ASR on the GPU...")
                ASR_HOST.use(key, status)
                self.model = key
                self.listen(np.zeros(WHISPER_SR, np.float32), raise_errors=True, quiet=True)  # warm-up: it answers
                break
            except Exception as e:
                if key == ASR_MODEL:
                    raise
                # couldn't be downloaded, or the video memory is full: the light one still listens
                log(f"{LLM_MODELS[key]['label']} unavailable ({e}), using the lighter Qwen3-ASR")
        if self.model == ASR_MODEL_BIG:
            self.name = "Qwen3-ASR 1.7B"

    # On auto-detect, speech heard as a language that isn't expected is kept only if Qwen3-ASR is at
    # least 100 times surer of it than of every expected language (log-odds difference)
    NEW_LANGUAGE_MARGIN = 4.6

    def listen(self, audio16, expect=None, strict=True, raise_errors=False, quiet=False, other=None):
        """(text, language code) - text is '' for no speech, noise or an untrustworthy result.
        expect: the languages the speech should be in (None = any). Speech heard as another one
        (Mandarin taken for Cantonese or Japanese, say) is listened to again, told which expected
        language to write: always when strict (a Spoken language was picked), and on auto-detect
        unless Qwen3-ASR is far surer of the language it heard, i.e. a new language really is spoken.
        quiet: live text, heard again every moment while someone talks - not worth a line in the log."""
        audio16 = audio16[:WHISPER_SR * 30]
        seconds = len(audio16) / WHISPER_SR
        max_tokens = int(min(400, 40 + 12 * seconds))
        messages = []
        if self.words:  # Qwen3-ASR reads the system text as context: these names/terms get heard right
            messages.append({"role": "system", "content": ", ".join(self.words)})
        messages.append({"role": "user", "content": [
            {"type": "input_audio", "input_audio": {"data": wav_base64(audio16), "format": "wav"}}]})
        def hear(msgs):
            text, lang = parse_qwen3_asr(self._ask(msgs, max_tokens))
            if expect and text and lang and lang not in expect:
                redo = self._recheck(msgs, expect, strict, lang)
                if redo:
                    # the reply starts the way Qwen3-ASR's own "language=" option makes it start
                    reply = self._ask(msgs + [{"role": "assistant",
                                               "content": f"language {QWEN3_FORCE[redo]}<asr_text>"}], max_tokens)
                    if not quiet:
                        log(f"  heard as {LANG_NAME.get(lang, lang)}, listened again as {LANG_NAME[redo]}")
                    text, lang = plain_asr_text(reply), redo
            return text, lang

        try:
            text, lang = hear(messages)
            # For a sound it can't make out, Qwen3-ASR sometimes writes out the Custom words it was given,
            # as they are or in the language being spoken ("Stanley, Labubu, Valorant." / "斯坦利，拉布布，
            # 《Valorant》。"). Asked again without the list, it writes what it heard.
            if self.words and trusted_asr_text(text, seconds):
                recited = self._recites_list(text)
                if recited or self._only_custom_words(text) or (
                        not quiet and seconds <= self.CHECK_WORDS_UP_TO and not self._agrees(text, other)):
                    # A finished short line, and any line that is nothing but Custom words, is also heard
                    # without the list. The list is there to spell what was said, not to add to it: its
                    # version is kept only if it isn't longer than what was heard without it.
                    plain, plain_lang = hear(messages[1:])
                    if recited or speech_units(text) > speech_units(trusted_asr_text(plain, seconds)) * 4 / 3:
                        if not quiet:
                            log(f"  with the Custom words {text[:60]!r}, without them {plain[:60]!r}: kept the second")
                        text, lang = plain, plain_lang
            self.failures = 0
        except Exception as e:
            if raise_errors:
                raise
            self.failures += 1
            log("Qwen3-ASR (GPU) failed:", e)
            if self.failures >= 3:  # e.g. the engine crashed: start it again on the next line
                ASR_HOST.stop()
                self.failures = 0
            return "", ""
        kept = trusted_asr_text(text, seconds)
        if text and not kept and not quiet:  # in the log, so a line that never showed can be traced
            log(f"  heard, not shown (a hesitation sound, or not believable): {text[:80]!r}")
        return kept, lang

    # Lines up to this many seconds are also heard without the Custom words (one more listen, about 0.1 s)
    CHECK_WORDS_UP_TO = 3.0

    def _agrees(self, text, other):
        """other() is how SenseVoice heard the line (it isn't given the Custom words). A line with none of
        the Custom words in it, and no longer than SenseVoice's, has nothing added by the list: it needn't
        be heard again without it."""
        if other is None:
            return False
        heard = other() or ""
        if not heard or any(_bare(w) and _bare(w) in _bare(text) for w in self.words):
            return False
        return speech_units(text) <= speech_units(heard) * 4 / 3

    def _recites_list(self, text):
        """Is the line the list of Custom words read out - as it was typed, or put into the language
        being spoken (as many items as the list, and about as long)?"""
        t = _bare(text)
        words = [_bare(w) for w in self.words if _bare(w)]
        if not t or len(words) < 2:
            return False
        if "".join(words) in t:
            return True
        items = [i for i in re.split(r"[，,、;；]", text) if _bare(i)]
        return len(items) == len(words) and abs(speech_units(text) - speech_units(" ".join(self.words))) <= 2

    def _only_custom_words(self, text):
        t = _bare(text)
        for w in sorted((_bare(w) for w in self.words if _bare(w)), key=len, reverse=True):
            t = t.replace(w, "")
        return not t

    def _ask(self, messages, max_tokens, **kw):
        """The reply as Qwen3-ASR writes it: 'language Chinese<asr_text>你好'."""
        res = ASR_HOST.chat(self.model, messages, max_tokens=max_tokens, temperature=0.0, timeout=30,
                            **dict(kw, full=True))
        if kw.get("full"):
            return res
        msg = res["choices"][0]["message"]
        text, tag = msg.get("content") or "", (msg.get("reasoning_content") or "").strip()
        # the 1.7B model's file has the engine hand back "language Chinese" apart from the words
        return f"{tag}<asr_text>{text}" if tag else text

    def _recheck(self, messages, expect, strict, heard):
        """The expected language to listen again as, or None to keep what was heard. Decided by
        Qwen3-ASR's own odds for each language, at the point where it names the language."""
        if strict and any(c not in QWEN3_FORCE for c in expect):
            return None  # it can't be told the language picked (Ukrainian, Hebrew), so leave it be
        choices = [c for c in expect if c in QWEN3_FORCE]
        if not strict:  # auto-detect: only a mix-up with a similar language is fixed
            choices = [c for c in choices if c in language_family(heard)]
        if not choices:
            return None
        try:
            res = self._ask(messages + [{"role": "assistant", "content": "language"}], 1,
                            extra={"logprobs": True, "top_logprobs": 20}, full=True)
            top = res["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        except Exception as e:
            log("Qwen3-ASR's language odds unavailable:", e)
            top = None
        if not top:
            guess = closest_expected(heard, choices, strict)
            return guess if guess in QWEN3_FORCE else None
        odds = {c: name_odds(top, c) for c in choices}
        odds = {c: lp for c, lp in odds.items() if lp is not None}
        if not odds:  # none of the expected languages is even in the running
            return closest_expected(heard, choices, True) if strict else None
        best = max(odds, key=odds.get)
        if strict:
            return best
        sure = max(t["logprob"] for t in top)  # the language it heard is its first choice
        return None if sure - odds[best] >= self.NEW_LANGUAGE_MARGIN else best

    def transcribe(self, audio16, language="", final=True, expect=None, strict=True, other=None):
        """Speech-model interface. final=False is live text for a line that's still being spoken.
        other: a function giving how SenseVoice heard the same line. Returns (text, language code)."""
        text, lang = self.listen(audio16, expect, strict, quiet=not final, other=other)
        return text, lang or text_language(text, "en")


class SpeechGate:
    """Is someone talking right now? Uses the Silero voice detector, so game sound effects and
    constant background noise don't count as speech (a loudness check can't tell them apart)."""

    def __init__(self, status=log):
        import sherpa_onnx

        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = ensure_vad(status)
        cfg.silero_vad.threshold = 0.5
        cfg.silero_vad.min_silence_duration = 0.1
        cfg.silero_vad.min_speech_duration = 0.1
        cfg.sample_rate = WHISPER_SR
        self.model = sherpa_onnx.VadModel.create(cfg)
        self.win = self.model.window_size()
        self.lock = threading.Lock()
        self.reset(WHISPER_SR)

    def reset(self, sr):
        """sr: sample rate of the audio that will be fed in."""
        with self.lock:
            self._reset(sr)

    def _reset(self, sr):
        self.model.reset()
        g = gcd(sr, WHISPER_SR)
        self.up, self.down = WHISPER_SR // g, sr // g
        # resample in a streaming way: keep a little audio either side so chunk edges don't click
        self.ctx = self.down * max(1, 441 // self.down) if self.down > 1 else 0
        self.hist = np.zeros(2 * self.ctx, np.float32)
        self.tail = np.zeros(0, np.float32)

    def _to16k(self, chunk):
        if self.down == 1 and self.up == 1:
            return chunk
        x = np.concatenate([self.hist, chunk])
        y = resample_poly(x, self.up, self.down).astype(np.float32)
        lo = self.ctx * self.up // self.down
        hi = (len(x) - self.ctx) * self.up // self.down
        self.hist = x[-2 * self.ctx:]
        return y[lo:hi]

    def feed(self, chunk):
        """True if any part of this chunk is speech."""
        with self.lock:
            x = np.concatenate([self.tail, self._to16k(chunk)])
            speech, i = False, 0
            while i + self.win <= len(x):
                if self.model.is_speech(x[i:i + self.win]):
                    speech = True
                i += self.win
            self.tail = x[i:]
        return speech


class WhisperASR:
    kind = "whisper"
    live_step = 0.8

    def __init__(self, size, device, status):
        from faster_whisper import WhisperModel
        from faster_whisper.utils import download_model
        import ctranslate2

        if device == "auto":
            try:
                device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                device = "cpu"
        try:  # use the copy already on disk; no internet check
            path = download_model(size, local_files_only=True)
        except Exception:
            status(f"Downloading Whisper {size} (first time only)...")
            path = download_model(size)

        last = None
        for dev in (["cuda", "cpu"] if device == "cuda" else ["cpu"]):
            try:
                status(f"Loading Whisper {size} on {'GPU' if dev == 'cuda' else 'CPU'}...")
                self.model = WhisperModel(path, device=dev, compute_type="float16" if dev == "cuda" else "int8")
                self.device, self.name = dev, f"Whisper {size}"
                self.transcribe(np.zeros(WHISPER_SR, np.float32), "en", False)  # loads GPU libraries now
                return
            except Exception as e:
                last = e
                log(f"Whisper {size} on {dev} failed: {e}")
                if dev == "cuda":
                    status("GPU failed - using CPU instead...")
        raise last

    def _run(self, audio16, task, language, final):
        segs, info = self.model.transcribe(
            audio16, task=task, language=language or None, beam_size=5 if final else 1,
            vad_filter=True, condition_on_previous_text=False, without_timestamps=True,
        )
        text = " ".join(s.text.strip() for s in segs).strip()
        return ("" if is_junk(text) else text), info.language, info

    def transcribe(self, audio16, language, final, expect=None):
        """language: the Spoken language picked. The speech can be that or English: Whisper decides
        which, and has to pick one of the two if it heard something else. On auto-detect (language
        ''), expect lists the languages usually heard: a similar one is kept only if Whisper is
        100 times surer of it than of each of them (Mandarin taken for Cantonese, say)."""
        if language == "en":
            return self._run(audio16, "transcribe", "en", final)[:2]
        text, lang, info = self._run(audio16, "transcribe", "", final)
        allowed = allowed_languages(language)
        expected = allowed or {c for c in (expect or ()) if c in language_family(lang)}
        if expected and lang not in expected:
            odds = dict(getattr(info, "all_language_probs", None) or [])
            best = max(sorted(expected), key=lambda c: odds.get(c, 0.0))
            if allowed or odds.get(lang, 1.0) < 100 * odds.get(best, 0.0):
                text, lang, _ = self._run(audio16, "transcribe", best, final)
        return text, lang

    def translate(self, audio16, language):
        return self._run(audio16, "translate", language, True)[0]


def check_speech_package():
    """A setup closed halfway through its packages step can leave sherpa-onnx (the voice detector, speaker
    colours and SenseVoice) without the engine library it needs. Loading it then closes LiveSubs on the
    spot with nothing on screen, so say what's wrong instead."""
    if sys.platform != "win32":
        return
    try:
        import importlib.util

        spec = importlib.util.find_spec("sherpa_onnx")  # (finds it without loading it)
        lib = os.path.join(os.path.dirname(spec.origin), "lib")
    except Exception:
        return
    if os.path.isdir(lib) and not os.path.exists(os.path.join(lib, "onnxruntime.dll")):
        raise RuntimeError("A speech package is damaged (a setup was interrupted). "
                           "Close LiveSubs and run LiveSubs.exe - it repairs it.")


def load_asr(engine, device, status, game_mode=True, words=(), asr_model=None):
    check_speech_package()
    gpu = None
    if engine == "qwen3" and device != "cpu":
        try:
            gpu = Qwen3GpuASR(status, words, asr_model)
        except Exception as e:
            log("Qwen3-ASR on the GPU unavailable, using the CPU version:", traceback.format_exc())
            status(f"Qwen3-ASR couldn't use the GPU ({str(e)[:60]}) - using the CPU")
    if gpu is not None:
        # Every caption is Qwen3-ASR's version from the first time it shows. In Game mode it is the only
        # recognizer, entirely on the GPU, so the processor - what Valorant and most competitive games
        # are short of - is left to the game.
        if not game_mode:
            # Outside Game mode SenseVoice, which is very good at Mandarin, hears every line as well, on
            # the processor: the translator gets both versions and works out what was really said from
            # them, and SenseVoice writes the live text, so the graphics card is free for the translator.
            try:
                gpu.second = SenseVoiceASR(status, False, "cpu")
                gpu.name += " + SenseVoice"
            except Exception:
                log("SenseVoice unavailable, Qwen3-ASR only:", traceback.format_exc())
        return gpu
    ASR_HOST.stop()  # not needed (CPU chosen, other engine, or it failed): free its video memory
    if engine in ("sensevoice", "qwen3"):
        asr = SenseVoiceASR(status, game_mode, device)
        if engine == "qwen3":
            try:
                asr.refiner = Qwen3Refiner(status, game_mode, words)
                asr.name = "Qwen3-ASR + SenseVoice"
            except Exception as e:
                log("Qwen3-ASR unavailable, using SenseVoice only:", traceback.format_exc())
                asr.name = "SenseVoice (Qwen3-ASR failed - see log)"
                status(f"Qwen3-ASR couldn't load ({str(e)[:80]}) - using SenseVoice only")
        return asr
    return WhisperASR(engine.split("-", 1)[1], device, status)


# --------------------------------------------------------------------------
# Japanese: ReazonSpeech, trained on 35,000 hours of Japanese TV. Far better at Japanese words than
# the general models; about 160 MB, and a fraction of a second on the CPU per line. It's
# downloaded the first time Japanese is picked or keeps coming up.
# --------------------------------------------------------------------------
JA_URL = "https://huggingface.co/csukuangfj/reazonspeech-k2-v2/resolve/main"
JA_DIR = os.path.join(MODELS_DIR, "reazonspeech-k2-v2")
JA_FILES = ["encoder-epoch-99-avg-1.int8.onnx", "decoder-epoch-99-avg-1.int8.onnx",
            "joiner-epoch-99-avg-1.int8.onnx", "tokens.txt"]


def ensure_japanese(status):
    os.makedirs(JA_DIR, exist_ok=True)
    for f in JA_FILES:
        path = os.path.join(JA_DIR, f)
        if not os.path.exists(path):
            download(f"{JA_URL}/{f}", path, status, "Japanese speech model (first time only, 160 MB)")
    return JA_DIR


class JapaneseASR:
    """Listens to Japanese lines a second time. Loaded in the background on first use."""

    def __init__(self):
        self.rec = None
        self.lock = threading.Lock()
        self.started = False

    def prepare(self, status):
        if self.started:
            return
        self.started = True  # once per run, even if it fails

        def work():
            try:
                d = ensure_japanese(status)
                import sherpa_onnx
                rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                    encoder=os.path.join(d, JA_FILES[0]), decoder=os.path.join(d, JA_FILES[1]),
                    joiner=os.path.join(d, JA_FILES[2]), tokens=os.path.join(d, JA_FILES[3]),
                    num_threads=2, provider="cpu")
                self.rec = rec
                self.listen(np.zeros(WHISPER_SR // 2, np.float32))  # warm-up
                log("Japanese speech model ready")  # (not shown: it only matters once Japanese is heard)
            except Exception as e:
                self.rec = None
                log("Japanese speech model unavailable:", traceback.format_exc())
                status(f"Japanese speech model couldn't load ({str(e)[:60]})")

        threading.Thread(target=work, daemon=True).start()

    def listen(self, audio16):
        """The Japanese words, or '' (not loaded yet, or no speech)."""
        rec = self.rec
        if rec is None:
            return ""
        with self.lock:
            s = rec.create_stream()
            s.accept_waveform(WHISPER_SR, audio16)
            rec.decode_stream(s)
            text = (s.result.text or "").strip()
        return trusted_asr_text(text, len(audio16) / WHISPER_SR)


JAPANESE = JapaneseASR()


# --------------------------------------------------------------------------
# Who's speaking (voice fingerprints, ~30 ms per line on the CPU)
# --------------------------------------------------------------------------
SPK_FILE = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
SPK_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{SPK_FILE}"
SPEAKER_COLORS = ["#7fd1ff", "#ffb86b", "#9be38a", "#ff8fc8", "#c9a2ff", "#ffe066"]


def ensure_speaker_model(status):
    path = os.path.join(MODELS_DIR, SPK_FILE)
    if not os.path.exists(path):
        os.makedirs(MODELS_DIR, exist_ok=True)
        download(SPK_URL, path, status, "speaker model (first time only)")
    return path


class SpeakerTracker:
    """Groups lines by voice: same voice -> same speaker number."""
    SAME = 0.5        # similarity above this = same person
    MIN_SECONDS = 0.8  # shorter clips are too short to tell voices apart reliably

    def __init__(self, status):
        import sherpa_onnx

        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=ensure_speaker_model(status), num_threads=2)
        self.ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.centroids, self.counts, self.last = [], [], None

    def identify(self, audio16):
        """Returns a speaker number (0, 1, 2...) or None if unsure."""
        try:
            with self.lock:
                if len(audio16) < WHISPER_SR * self.MIN_SECONDS:
                    return None
                s = self.ex.create_stream()
                s.accept_waveform(WHISPER_SR, audio16)
                s.input_finished()
                e = np.asarray(self.ex.compute(s), np.float32)
                e /= np.linalg.norm(e) + 1e-9
                sims = [float(c @ e) for c in self.centroids]
                best = int(np.argmax(sims)) if sims else -1
                if best >= 0 and (sims[best] >= self.SAME or len(self.centroids) >= len(SPEAKER_COLORS)):
                    n = self.counts[best] = min(self.counts[best] + 1, 20)
                    c = self.centroids[best] * (n - 1) + e
                    self.centroids[best] = c / (np.linalg.norm(c) + 1e-9)
                else:
                    self.centroids.append(e)
                    self.counts.append(1)
                    best = len(self.centroids) - 1
                self.last = best
                return best
        except Exception as ex:
            log("Speaker check failed:", ex)
            return None


# --------------------------------------------------------------------------
# Local AI engine (llama.cpp, bundled in the LiveSubs folder - no separate app)
# --------------------------------------------------------------------------
LLAMA_TAG = "b12017"
_REL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
LLAMA_DIR = os.path.join(MODELS_DIR, "llama")
# Tried in order. Each is pinned to its GPU device so it can never silently fall back to the CPU.
LLAMA_BUILDS = [
    ("cuda", "CUDA0", [f"{_REL}/llama-{LLAMA_TAG}-bin-win-cuda-13.4-x64.zip",
                       f"{_REL}/cudart-llama-bin-win-cuda-13.4-x64.zip"]),
    ("vulkan", "Vulkan0", [f"{_REL}/llama-{LLAMA_TAG}-bin-win-vulkan-x64.zip"]),
]
LLM_MODELS = {
    "qwen3-14b": {"label": "Qwen3 14B", "repo": "Qwen/Qwen3-14B-GGUF",
                  "file": "Qwen3-14B-Q4_K_M.gguf", "size": "9 GB"},
    "qwen3-8b": {"label": "Qwen3 8B", "repo": "Qwen/Qwen3-8B-GGUF",
                 "file": "Qwen3-8B-Q4_K_M.gguf", "size": "5 GB"},
    "qwen3-vl-8b": {"label": "Qwen3-VL 8B", "repo": "Qwen/Qwen3-VL-8B-Instruct-GGUF",
                    "file": "Qwen3VL-8B-Instruct-Q4_K_M.gguf",
                    "mmproj": "mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf", "size": "6 GB"},
    # speech recognition on the GPU: the same Qwen3-ASR, run by llama.cpp instead of on the CPU
    "qwen3-asr-0.6b": {"label": "Qwen3-ASR (GPU)", "repo": "ggml-org/Qwen3-ASR-0.6B-GGUF",
                       "file": "Qwen3-ASR-0.6B-Q8_0.gguf", "mmproj": "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf",
                       "mmproj_label": "audio reader", "size": "1 GB", "ctx": 2048},
    "qwen3-asr-1.7b": {"label": "Qwen3-ASR 1.7B", "repo": "ggml-org/Qwen3-ASR-1.7B-GGUF",
                       "file": "Qwen3-ASR-1.7B-Q8_0.gguf", "mmproj": "mmproj-Qwen3-ASR-1.7B-Q8_0.gguf",
                       "mmproj_label": "audio reader", "size": "2.5 GB", "ctx": 2048},
}
ASR_MODEL = "qwen3-asr-0.6b"      # the light one: every graphics card can run it next to a translator
ASR_MODEL_BIG = "qwen3-asr-1.7b"  # mishears far less; about 2 GB more video memory (see best_asr_model)
LLM_LOG = os.path.join(APP_DIR, "ai-engine.log")


def llama_exe(backend):
    return os.path.join(LLAMA_DIR, backend, "llama-server.exe")


def has_nvidia_gpu():
    if sys.platform == "win32":
        return os.path.exists(os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvcuda.dll"))
    import shutil

    return shutil.which("nvidia-smi") is not None


def ensure_llama_builds(status, backends=None):
    """Downloads the AI engine. By default only the build this PC needs: CUDA for NVIDIA graphics cards
    (590 MB), Vulkan for others (40 MB). The other one is fetched later only if that one fails."""
    import zipfile

    if backends is None:
        backends = ["cuda"] if has_nvidia_gpu() else ["vulkan"]
    for backend, _dev, urls in LLAMA_BUILDS:
        if backend not in backends or os.path.exists(llama_exe(backend)):
            continue
        dest = os.path.join(LLAMA_DIR, backend)
        os.makedirs(dest, exist_ok=True)
        for url in urls:
            zpath = os.path.join(LLAMA_DIR, url.rsplit("/", 1)[1])
            download(url, zpath, status, f"AI engine ({backend})")
            with zipfile.ZipFile(zpath) as z:
                z.extractall(dest)
            os.remove(zpath)


def model_files(key):
    m = LLM_MODELS[key]
    return [m["file"]] + ([m["mmproj"]] if m.get("mmproj") else [])


def model_ready(key):
    return all(os.path.exists(os.path.join(MODELS_DIR, f)) for f in model_files(key))


def ensure_model(key, status):
    m = LLM_MODELS[key]
    os.makedirs(MODELS_DIR, exist_ok=True)
    for f in model_files(key):
        path = os.path.join(MODELS_DIR, f)
        if not os.path.exists(path):
            label = m["label"] + (f" ({m.get('mmproj_label', 'image reader')})" if f.startswith("mmproj") else "")
            download(f"https://huggingface.co/{m['repo']}/resolve/main/{f}", path, status, label)


def _free_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_JOB = None


def _kill_with_us(proc):
    """Windows job object: the AI engine is closed automatically if LiveSubs exits or crashes."""
    global _JOB
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class EXTENDED(ctypes.Structure):
            _fields_ = [("Basic", BASIC), ("IoInfo", ctypes.c_uint64 * 6),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        if not _JOB:
            job = k32.CreateJobObjectW(None, None)
            info = EXTENDED()
            info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            _JOB = job
        k32.AssignProcessToJobObject(_JOB, int(proc._handle))
    except Exception as e:
        log("Couldn't tie the AI engine to LiveSubs:", e)


class LlamaHost:
    """Runs one hidden llama-server at a time and swaps models when asked for a different one."""

    def __init__(self):
        self.proc = None
        self.key = None
        self.port = None
        self.backend = None  # remembered once one works
        self.lock = threading.RLock()
        self.game_mode = True
        self.loaded = False  # the engine has its model on the graphics card and is answering
        self.lean = True  # thread- and memory-saving options; turned off automatically if this engine build rejects them

    def running(self, key=None):
        return self.proc is not None and self.proc.poll() is None and (key is None or key == self.key)

    def use(self, key, status=log):
        with self.lock:
            if self.running(key):
                return
            self.stop()
            label = LLM_MODELS[key]["label"]
            if not model_ready(key):
                raise RuntimeError(f"{label} isn't downloaded - run LiveSubs.exe in the LiveSubs folder.")
            builds = sorted(LLAMA_BUILDS, key=lambda b: b[0] != self.backend)
            errors = []
            for backend, device, _urls in builds:
                exe = llama_exe(backend)
                if not os.path.exists(exe):
                    if not errors:
                        continue  # only needed if the build we have fails
                    try:
                        ensure_llama_builds(status, [backend])
                    except Exception as e:
                        errors.append(f"{backend}: couldn't download it ({e})")
                        continue
                status(f"Loading {label} on the GPU...")
                try:
                    try:
                        self._start(exe, device, key)
                    except Exception as first:
                        if not self.lean or not self._rejected_option():
                            raise
                        log(f"Engine didn't accept the thread and memory options ({first}); retrying without them")
                        self.stop()
                        self.lean = False
                        self._start(exe, device, key)
                    self.backend = backend
                    log(f"AI engine ready: {label} via {backend}")
                    return
                except Exception as e:
                    errors.append(f"{backend}: {e}")
                    log(f"AI engine ({backend}) failed: {e}")
                    self.stop()
            if not errors:
                raise RuntimeError("AI engine isn't downloaded - run LiveSubs.exe in the LiveSubs folder.")
            raise RuntimeError("AI engine couldn't use the GPU (" + "; ".join(errors) + ")")

    def _start(self, exe, device, key):
        m = LLM_MODELS[key]
        port = _free_port()
        # Subtitle prompts top out around 2,700 tokens (Mandarin notes, phrase notes, longest topic, 30 custom words,
        # long lines, the answer), so 3,072 is enough and leaves ~160 MB more video memory for the game
        # than 4,096 did.
        ctx = str(m.get("ctx") or (8192 if m.get("mmproj") else 3072))
        args = [exe, "-m", os.path.join(MODELS_DIR, m["file"]), "--host", "127.0.0.1", "--port", str(port),
                "-dev", device, "-ngl", "all", "-c", ctx, "-np", "1", "--no-webui",
                "--reasoning-budget", "0"]
        if m.get("mmproj"):
            args += ["--mmproj", os.path.join(MODELS_DIR, m["mmproj"])]
        else:
            args += ["-ub", "256"]  # smaller working buffers on the GPU; prompts are short anyway
        if self.lean:
            # everything runs on the GPU, so the CPU side only needs a couple of threads,
            # and --poll 0 stops them spinning at 100% while waiting
            args += ["-t", "2", "-tb", "2", "--poll", "0"]
            # Ordinary memory (RAM), which a game needs too. The engine keeps old requests to answer
            # repeats faster - up to 8 GB each for speech and translation - but every line here is new,
            # so that was 8 GB of RAM for nothing. And once the model is on the graphics card, its
            # file doesn't need to stay in RAM as well.
            args += ["--cache-ram", "0", "--load-mode", "none"]
        logf = open_log(LLM_LOG, binary=True)
        logf.write(f"\n===== {time.ctime()} {' '.join(args)}\n".encode())
        logf.flush()
        flags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
        if sys.platform == "win32" and self.game_mode:
            flags |= BELOW_NORMAL
        self.loaded = False
        self.proc = subprocess.Popen(args, cwd=os.path.dirname(exe), stdout=logf, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, creationflags=flags)
        logf.close()
        _kill_with_us(self.proc)
        self.port, self.key = port, key
        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"stopped with code {self.proc.returncode} (details in ai-engine.log)")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        # Only now: Windows refuses to set a program's GPU priority until the
                        # program has started using the graphics card.
                        self.loaded = True
                        if self.game_mode:
                            set_gpu_priority(self.proc, True)
                        return
            except Exception:
                pass  # 503 while the model is still loading
            time.sleep(0.4)
        raise TimeoutError("took too long to load")

    @staticmethod
    def _rejected_option():
        try:
            with open(LLM_LOG, "rb") as f:
                f.seek(max(0, os.path.getsize(LLM_LOG) - 4000))
                tail = f.read().decode("utf-8", "replace").lower()
            return any(w in tail for w in ("invalid argument", "unknown argument", "error: unrecognized"))
        except Exception:
            return False

    def set_game_mode(self, on):
        self.game_mode = on
        if self.running():
            set_priority(self.proc.pid, on)
            if self.loaded:  # (an engine that's still loading gets it when it's ready)
                set_gpu_priority(self.proc, on)

    def chat(self, key, messages, max_tokens=300, temperature=0.2, timeout=60, status=log, on_text=None,
             extra=None, full=False):
        """on_text(text_so_far) is called as the reply streams in, if given. A last message from the
        assistant is the start of the reply, which the model carries on from. extra: more request
        fields; full=True returns the whole response rather than just the text."""
        with self.lock:
            self.use(key, status)
            body = {
                "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                "chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": True,
                "stream": on_text is not None,
            }
            body.update(extra or {})
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                         data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if on_text is None:
                    res = json.loads(r.read().decode())
                    return res if full else res["choices"][0]["message"].get("content") or ""
                acc = ""
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        delta = json.loads(data)["choices"][0].get("delta", {}).get("content") or ""
                    except Exception:
                        continue
                    if delta:
                        acc += delta
                        on_text(acc)
                return acc

    def stop(self):
        with self.lock:
            p, self.proc, self.key = self.proc, None, None
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(5)
                except Exception:
                    p.kill()


HOST = LlamaHost()      # translator (and the screenshot reader, swapped in when needed)
ASR_HOST = LlamaHost()  # speech recognition on the GPU; stays loaded next to the translator


def _unquote(text):
    text = text.strip()
    if len(text) > 1 and text[0] in "\"'“「" and text[-1] in "\"'”」":
        text = text[1:-1].strip()
    return text


def parse_translation(text, original, alt=None):
    """Returns (fixed_original, translation). Handles 'ENGLISH:/TRANSLATION:/FIXED:' replies and plain replies.
    alt: a second recognizer's version of the line, which the fixed line may be based on instead."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    eng_m = re.search(r"(?:ENGLISH|TRANSLATION):\s*(.*?)\s*(?=\n\s*FIXED:|$)", text, flags=re.S | re.I)
    fix_m = re.search(r"FIXED:\s*(.*?)\s*(?=\n\s*(?:ENGLISH|TRANSLATION):|$)", text, flags=re.S | re.I)
    if eng_m:
        eng = eng_m.group(1)
    elif fix_m:  # only a FIXED line came back
        eng = text[:fix_m.start()]
    else:
        eng = text
    eng = _unquote(eng.strip().split("\n\n")[0])
    fixed = _unquote(fix_m.group(1).strip().split("\n")[0]) if fix_m else ""
    # Only accept the "fix" if it's a light touch-up of one of the versions, never a rewrite.
    def close(v):
        return abs(len(fixed.replace(" ", "")) - len(v.replace(" ", ""))) <= max(3, len(v) // 4)

    if not fixed or not (close(original) or (alt and close(alt))):
        fixed = original
    return fixed, eng


_BLEEPED = re.compile(r"\b([FfSsBb])\*{1,4}([a-z']*)")


def uncensor(text):
    """Swear words the translator wrote with asterisks anyway (F***, f***ing, s**t, b***h), written out:
    swearing is kept as it was said."""
    def full(m):
        first, rest = m.group(1), m.group(2)
        base = {"f": "uck", "s": "hit", "b": "itch"}[first.lower()]
        if first.lower() == "s" and rest.startswith("ty"):
            return first + "hitty" + rest[2:]
        for k in range(len(rest), 0, -1):  # letters after the stars that are the end of the word itself
            if base.endswith(rest[:k]):
                rest = rest[k:]
                break
        return first + base + rest
    return _BLEEPED.sub(full, text)


def english_so_far(text):
    """The translation part of a reply that's still streaming in."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S).lstrip()
    if "ENGLISH:".startswith(text.upper()) or "TRANSLATION:".startswith(text.upper()):
        return ""  # the label itself is still arriving
    text = re.sub(r"^(?:ENGLISH|TRANSLATION):\s*", "", text, flags=re.I).lstrip("\"'“「")
    text = re.split(r"\n\s*F(?:I(?:X(?:E(?:D(?::)?)?)?)?)?\s*$|\n\s*FIXED:", text, flags=re.I)[0]
    return _unquote(text.strip().split("\n\n")[0]) if text.strip() else ""


def parse_spots(reply):
    """[{'box': [x1, y1, x2, y2] as the model wrote them, 'text': str}] from Qwen3-VL's text-spotting reply.
    Copes with code fences, single quotes and replies cut off part-way."""
    import ast

    text = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S)
    text = re.sub(r"```(?:json)?", "", text)
    data = None
    m = re.search(r"\[.*\]", text, flags=re.S)
    if m:
        for loader in (json.loads, ast.literal_eval):
            try:
                data = loader(m.group(0))
                break
            except Exception:
                pass
    if not isinstance(data, list):  # damaged or cut-off list: keep every complete entry
        data = []
        for obj in re.finditer(r"\{[^{}]*\}", text):
            for loader in (json.loads, ast.literal_eval):
                try:
                    data.append(loader(obj.group(0)))
                    break
                except Exception:
                    pass
    out = []
    for d in data:
        if not isinstance(d, dict):
            continue
        box = d.get("bbox_2d") or d.get("bbox")
        t = " ".join(str(d.get("text_content") or d.get("text") or "").split())
        if not t or not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = (float(v) for v in box)
        except (TypeError, ValueError):
            continue
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if x2 > x1 and y2 > y1 and x1 >= 0 and y1 >= 0:
            out.append({"box": (x1, y1, x2, y2), "text": t})
    return out


def parse_numbered(reply, n):
    """'1. ...\n2. ...' -> list of n strings ('' where an item is missing)."""
    text = re.sub(r"<think>.*?</think>", "", reply or "", flags=re.S)
    found = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)\s*[.)、:：]\s*(.*)", line)
        if m:
            i = int(m.group(1))
            if 1 <= i <= n and i not in found:
                found[i] = _unquote(m.group(2).strip())
    return [found.get(i, "") for i in range(1, n + 1)]


def clearly_english(text):
    """Latin-only text with real English words in it: leave it on the screenshot as it is."""
    if has_foreign_script(text) or re.search(r"[\u00c0-\u024f¿¡]", text):
        return False
    words = [w.replace("'", "") for w in re.findall(r"[a-z']+", text.lower())]
    return any(w in ENGLISH_COMMON and w not in AMBIGUOUS_WORDS for w in words) and looks_english(text)


_CN_DIGITS = dict(zip("零〇一二两三四五六七八九", (0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9)))
# An amount written with Chinese units (三万, 十五万, 1.5万, 两千五): it starts with a digit (or 十), so 千万
# ("by all means"), 万一 ("in case") and 百分之 aren't taken for amounts.
_CN_NUMBER = re.compile(r"(?:[0-9]+(?:\.\d+)?|[零〇一二两三四五六七八九十])[零〇一二两三四五六七八九十百千万亿0-9]*")


def chinese_number(text):
    """'三万' -> 30000, '十五万' -> 150000, '两千五' -> 2500, '1.5万' -> 15000. None if it isn't one amount
    (two digits in a row, as in 两三万: 'twenty or thirty thousand')."""
    total = wan = section = 0
    num, last_unit, after_unit = None, None, False
    for tok in re.findall(r"[0-9]+(?:\.\d+)?|.", text):
        if tok[0].isdigit() or tok in _CN_DIGITS:
            if tok in ("零", "〇"):
                after_unit = False  # 一千零五: the 零 only holds a place
                continue
            if num is not None:
                return None
            num = float(tok) if tok[0].isdigit() else _CN_DIGITS[tok]
        elif tok in ("十", "百", "千"):
            unit = {"十": 10, "百": 100, "千": 1000}[tok]
            section += (1 if num is None else num) * unit
            num, last_unit, after_unit = None, unit, True
        elif tok == "万":
            wan = (section + (num or 0)) * 10 ** 4 or 10 ** 4
            section, num, last_unit, after_unit = 0, None, 10 ** 4, True
        elif tok == "亿":
            total = (total + wan + section + (num or 0)) * 10 ** 8 or 10 ** 8
            wan = section = 0
            num, last_unit, after_unit = None, 10 ** 8, True
        else:
            return None
    if num is not None and after_unit and last_unit and last_unit >= 100:
        num *= last_unit // 10  # 三万五 is 35,000 and 两千五 is 2,500: the unit after the last digit is left out
    value = total + wan + section + (num or 0)
    return int(value) if value == int(value) else value


def number_notes(text):
    """'这个三万，那个两千五' -> ['三万 = 30,000', '两千五 = 2,500']: amounts with Chinese units, worked out here
    because the translator sometimes gets them wrong (三万 as 'three thousand')."""
    notes = []
    for m in _CN_NUMBER.finditer(text):
        word = m.group(0)
        if not re.search("[百千万亿]", word):
            continue
        value = chinese_number(word)
        if value and not any(n.startswith(word + " = ") for n in notes):
            notes.append(f"{word} = {value:,}")
    return notes


_SWEARING = re.compile("操你妈|他妈的|他妈|你妈的|你妈|(?<![我妈])妈的|特么")
# 他妈 that can only be swearing: right after 我 / 你 / 真 and the like, or 他妈的 said on its own
_SWEARS = re.compile("特么|(?<=[我你真就太都还又也才这那是])他妈(?!妈)|他妈的(?=[，。！？,.!? ]|$)"
                     "|他妈看[了得]?我(?=[头眼都想就真])")
_WOMAN = re.compile("我妈|妈妈|她|姐|妹|女朋友|女生|女的|老婆|奶奶|外婆|阿姨|闺蜜")
_MAN = re.compile("爸|哥|弟|男朋友|男生|男的|老公|爷爷|外公|叔")


def probably_she(text, context):
    """Is 他 in this Mandarin line most likely a woman? Speech recognition writes 他 for 他 and 她 alike
    (they sound the same); when the lines before it talk about a woman and no man, it's her. 他妈 and
    friends are swearing, not people, and don't count. Nor does talk of someone's parents (他妈妈, 我们俩的
    妈妈): the mothers are women, but the 他 whose mom it is can be anyone."""
    if not re.search("他", _SWEARING.sub("", text)) or re.search("他的?(?:妈妈|爸爸?|爹|父母|家人)", text):
        return False
    before = _SWEARING.sub("", " ".join(context or []))
    return bool(_WOMAN.search(before)) and not _MAN.search(before + _SWEARING.sub("", text))


_ABOUT_ME = re.compile("(?:嗯|呃|啊|哎|那|你)*((?:还|又|不|有没有|是不是|会不会)?"
                       "(?:想|爱|喜欢|记得|在乎|要|恨|怪|等|理|爱不爱|想不想|喜不喜欢)我)(们|妈)")


def probably_me(text, context):
    """想我吗 ("miss me?") is often heard as 想我们 ("miss us") or 想我妈 ("miss my mom"): they sound
    alike at the end of a line. For a short line that's only that, gives what was most likely said
    (e.g. 想我), unless the lines before it are about mom (then 想我妈 can be real)."""
    m = _ABOUT_ME.fullmatch(_PUNCT.sub("", text))
    if not m:
        return None
    if m.group(2) == "妈" and re.search("妈", _SWEARING.sub("", " ".join(context or []))):
        return None
    return m.group(1)


# How everyday spoken Mandarin is meant, phrase by phrase. Only the notes for phrases that are in the line
# being translated are sent, right next to that line: a small model heeds a note there far better than one
# more rule in a long list, and the instructions stay short. Each entry: (the phrase, a note on it) or
# (the phrase, unless the line also has this, a note on it).
_CLAUSE = "(?:^|[，。！？!?,.…])[\\s哦啊哎呃嗯唉诶]*"  # the start of the line or of a clause, past any "oh" / "uh"
_LEAD = "^[\\s哦啊哎呃嗯唉诶，,]*"
PHRASEBOOK = [(re.compile(e[0]), re.compile(e[1]) if len(e) == 3 else None, e[-1]) for e in (
    ("我操|卧槽|" + _CLAUSE + "操[！!，,]",
     "我操 / 卧槽 is \"Fuck!\" / \"Holy shit!\" - not softened to \"Oh man\", \"I swear\" or \"Oh my god\"."),
    ("我靠", "我靠 is \"Damn!\" / \"Holy crap!\" - not \"Oh my god\" or \"What the hell\"."),
    (_LEAD + "你?他妈的?[！!。]*$",
     "你他妈的！ on its own is \"Fuck you!\" / \"Damn it!\" - never \"Fucking!\"."),
    ("(?<!是)不是[^，。！？!?,]{1,25}吗",
     "不是…吗？ is a question that expects \"yes\" (\"Didn't you...?\" / \"Aren't you...?\" / \"Isn't it...?\"): "
     "你不是给他看了吗？ is \"Didn't you show him?\" (he did see it), 你不是要上班吗？ is \"Don't you have "
     "work?\" (you do), 你不是说要来吗？ is \"Didn't you say you'd come?\""),
    (_CLAUSE + "不是(?:啊|呀|吧)?[，,]|不是他妈",
     "不是 at the start is the speaker objecting or cutting in: \"No, wait\" / \"Hold on\" (不是他妈 is \"Wait, "
     "what the fuck\") - not \"it isn't\" / \"isn't that\"."),
    (_CLAUSE + "那(?=我|你|他|她|咱|完了|没|不|要是|如果|万一|怎么|为啥|为什么|行|好吧|算了|就|也|还|带)",
     "那 at the start is \"Then...\" / \"So...\", never \"That's...\": 那我也要 is \"Then I want one too\", "
     "那完了 is \"I'm screwed then\", 那我要是忘了呢？ is \"So what if I forget?\""),
    (_LEAD + "(?:对[，,]?)?就是(?:就是)?(?:啊|呀|嘛)?[。！!]*$",
     "就是 on its own is agreeing: \"Exactly.\" / \"Yeah, that's it.\" - not \"Like\" or \"I mean\"."),
    (_LEAD + "(?:我)?忘了(?:吧|啊|呀)?[。！!]*$",
     "忘了 on its own is \"I forgot.\" - not \"Forget it\" (that is 算了)."),
    (_LEAD + "是(?:的|啊|呀)?[。！!]*$",
     "是 / 是的 / 是啊 on its own is a reply: \"Yeah.\" / \"Yes.\" / \"Right.\" - not \"It is.\""),
    (_LEAD + "是吗[？?。！!]*$", "是吗？ on its own is \"Really?\" / \"Is that so?\""),
    (_LEAD + "就是(?!说|[就是啊呀嘛。！!，,…\\s]*$)",
     "就是 at the start is filler (\"I mean\" / \"like\"), usually best left out - never \"That's exactly\" / "
     "\"That's when\"."),
    (_LEAD + "(?:那个什么|那个啥|那叫什么|那什么)",
     "那个什么 / 那个啥 at the start is the speaker searching for words (\"um, what was it...\"), not a "
     "question about a thing: 那个什么是他们不来了吗？ is \"Um, what was it... did they decide not to come?\""),
    # 呢？ and then something that isn't a question itself (然后呢？你发现啥了？ really is two questions)
    ("呢[？?](?=\\s*[^\\s？?][^？?]*$)|[A-Za-z一-龥]呢[，,]",
     "呢 in the middle of the line is only a pause (\"so...\" / \"and then...\" / \"as for...\") that leads "
     "into the rest of the line, even where the speech recognizer put ？ after it: 那所以呢？我们先来看第一个 "
     "is \"So, let's look at the first one.\", 然后呢？需要先登录 is \"And then you need to log in first.\", "
     "person呢，就是人 is \"'Person' just means people.\" Never \"So what?\" / \"Then what?\"."),
    (_CLAUSE + "我?对(?:啊|呀)", "对啊 is \"Yeah\" / \"Right\" (agreeing), never \"I'm right\"."),
    (_CLAUSE + "没事", "没事 is \"It's okay\" / \"It's nothing\" / \"Never mind\"."),
    ("你好[，,]?(?:变态|可爱|坏|讨厌|烦|骚|色|帅|美|漂亮|凶|笨|傻|蠢|呆|萌|搞笑|温柔|厉害|棒|香|甜|狠|过分|幼稚|"
     "无聊|奇怪|贪心|大方|小气|黏人|粘人|乖|皮|好看|聪明|恶心|牛|酷|性感|涩|闷骚|敷衍|冷漠|高冷)",
     "你好 + a describing word is \"You're so ...\" (好 means \"so\") - not the greeting \"hello\", even "
     "where the speech recognizer put a comma in it."),
    ("(?<![很好太真挺多么这那更最不够])快(?:点儿?)?(?:练|看|去|来|说|走|吃|睡|跑|发|给我|回|起床|开|想|找|写|做|"
     "帮|选|讲|接|出来|进来|上来|下来|试|过来|亲|抱|叫|答应|告诉|道歉|闭嘴|滚)",
     "快 + a verb is an order: \"Hurry up and ...\" / \"Go ...\", never \"fast\"."),
    ("(?<![吃买煎煮炒加来要有打下拿])个(?:蛋蛋?|屁|锤子|毛线?|鸡巴)(?![一-龥]?[糕挞卷壳黄白])",
     "X个蛋 / X个屁 scoffs at X: \"X, my ass\" (上班个屁 is \"Work, my ass\"). It is not an insult aimed at "
     "the listener."),
    ("(?:你|要你|用你|关你)管我|管得着", "你管我 is \"None of your business\" / \"What's it to you?\""),
    ("又不是(?:没|不)", "又不是没… is \"It's not like I haven't / didn't ...\"."),
    ("就当(?!时|天|年|场|初)", "就当… is \"Let's just say ...\" / \"Just pretend ...\" (就当我暗恋你吧 is \"Fine, let's "
     "just say I have a crush on you\")."),
    ("(?:咋|怎么|为啥|干嘛)又?突然", "咋突然… / 怎么突然… asks why: \"Why ... all of a sudden?\""),
    ("得(?:着|了|住|下|起)(?:啊|呀)[？?]",
     "…得着啊？ / …得了啊？ said like this is disbelief, a question that expects \"no\": 这我睡得着啊？ is "
     "\"How am I supposed to sleep through this?\""),
    ("(?:给|让|被)(?:你|他|她|我|人家|别人)(?:抱|亲|摸|牵|背|喂|骗|骂|欺负|哄|宠|养|管)",
     "Whoever comes right after 给 / 让 / 被 is the one doing it: 我给你抱着 is \"you're holding me\", "
     "让你亲 is \"let you kiss me\"."),
    ("让(?:你|我|他|她)(?:跟|和)(?:你|我|他|她)",
     "让A跟B…: A is the one who does it, with B (让你跟他玩 is \"let you play with him\", never \"let him "
     "play with you\")."),
    ("当成?是?你?我在",
     "当成我在… is \"take it as ME doing ...\" - the speaker is the one doing it (当成我在跟你flirt is "
     "\"take it as me flirting with you\")."),
    ("比(?:我|你|他|她)(?:早|晚|大|小|高|矮|多|少|快|慢|强|弱|好|差|久|远|近)",
     "A比B晚 / 早 / 大…: A is the later / earlier / older one (他比我晚一天 is \"he's a day later than me\")."),
    ("想我(?:吗|嘛|没|了没|了吗)|想不想我|想没想我|有没有想我",
     "想我吗 / 想我没有 / 想不想我 asks whether the LISTENER misses the speaker: \"Do you miss me?\" / \"Did "
     "you miss me?\" - never \"I missed you\" (that is 我想你)."),
    ("了[，,]\\s*又?怕",
     "V了，怕… is \"I'm afraid ... if I V\" - it hasn't happened yet (我问了，怕你生气 is \"I'm afraid you'll "
     "be mad if I ask\")."),
    ("究竟|到底", "究竟 / 到底 is \"exactly\" / \"really\" / \"on earth\" (究竟在哪里？ is \"Where exactly is it?\") - "
     "it is not swearing."),
    (_LEAD + "(?:这是?|那是?)?啥(?:啊|呀|玩意儿?|东西)?[？?！!。]*$",
     "啥 is plain \"what\" (这啥？ is \"What's this?\") - it is not swearing."),
    ("不打了|还打吗|还打不|打完了|打不打|开始打|刚打完|再打一?(?:把|局|会)|打几(?:把|局)|打了一?(?:把|局)", "电话",
     "打 with nothing after it is most likely playing (a game, a match): 不打了 is \"stopped playing\", 还打吗 "
     "is \"Still playing?\". It is a phone call only with 电话."),
    ("卡了|很卡|好卡|卡住了|卡顿|麦卡|有点卡|太卡", "银行卡|卡片|刷卡|饭卡|房卡|卡里|张卡",
     "卡 here is about the call or the game: lagging / froze / cut out (你卡了 is \"You're lagging\", 麦卡了 is "
     "\"your mic cut out\")."),
    ("喊麦", "台上|舞台|直播|主播|歌|演出|表演",
     "喊麦 in a conversation is slang for yelling or shouting (raising your voice): 又开始喊麦了 is \"You're "
     "yelling again\" - not rapping."),
    ("^(?=.*(?:台上|舞台|直播|主播|歌|演出|表演)).*喊麦", "喊麦 about a performer is MCing / hyping up a crowd."),
    ("头大|头都大", "头大 is about something being a headache to deal with (看得我头大 is \"it's giving me a "
     "headache\") - not the size of a head."),
    ("骚(?!扰)", "牢骚",
     "骚 said about a person between friends or partners means flirty, cheeky or naughty - never "
     "\"annoying\", \"sassy\" or \"sly\"."),
    ("[没不]把.{1,4}放在?心上",
     "没把你放(在)心上: the person being talked about doesn't care about the listener or isn't taking them "
     "seriously (感觉没把你放心上 is \"Feels like he doesn't really care about you\")."),
)]
PHRASE_NOTES_MAX = 5
# slang and names a small model gets wrong: (as heard, what it is)
GLOSSARY = [(re.compile(w), g) for w, g in (
    ("暗恋", "have a (secret) crush on"), ("损友", "friends who roast each other"),
    ("撩", "hit on / flirt with"), ("包养", "be someone's sugar daddy / sugar mama"),
    ("病娇", "obsessively possessive (yandere)"), ("撤回", "unsend (a message)"), ("吃醋", "be jealous"),
    ("[暧曖暖]昧对象", "someone you're flirting with / seeing casually"), ("精神出轨", "emotional cheating"),
    ("妇女之[友忧]", "a \"ladies' friend\" (a guy who is friends with lots of girls)"),
    ("任意门", "the Anywhere Door (from Doraemon)"), ("拉布布", "Labubu (the toy)"),
    ("犯贱", "being a tease / asking for it"), ("乐在其中", "enjoying it"),
    ("变态", "a perv / pervy (teasing, between partners)"),
    ("(?<=[是个像])勺子", "a dummy (dialect for 傻子)"), ("贼(?=[小大好多快慢难香臭贵])", "super"),
)]


def phrase_notes(text):
    """The notes on everyday phrases that are in this Mandarin line, for the translator."""
    notes = []
    for phrase, unless, note in PHRASEBOOK:
        if len(notes) < PHRASE_NOTES_MAX and phrase.search(text) and not (unless and unless.search(text)):
            notes.append(note)
    words = [f"{m.group(0)} = {gloss}" for m, gloss in ((w.search(text), g) for w, g in GLOSSARY) if m]
    if words:
        notes.append("Words: " + "; ".join(words[:6]) + ".")
    return notes


# Chinese, Japanese or Korean writing: an English subtitle may have none of it (the viewer can't read it)
_CJK = re.compile("[぀-ヿ㐀-䶿一-鿿가-힯]")


_HEARD = object()  # in the translator's queue: a line to remember, not to translate


class _Superseded(Exception):
    """A preview translation stopped part-way: a finished line needs the translator now."""


def alt_worth_giving(text, alt):
    """Is the second listener's version close enough to the line to help the translator? On calls it
    often mishears short or quiet lines as something else entirely (再下 as 谢谢, 不 as "Yes", 北山 as
    记得没有), and the translator then goes with the wrong one. So it's only given when the line is long
    enough to tell, is in the same script, and the two mostly agree."""
    import difflib

    a, b = _PUNCT.sub("", text).lower(), _PUNCT.sub("", alt or "").lower()
    if len(a) < 5 or not b or bool(_CJK.search(a)) != bool(_CJK.search(b)):
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= 0.5


# A Chinese line that stops on one of these was cut off part-way through a sentence (a pause for breath,
# or the line running too long): the speaker carries on in the next line.
_UNFINISHED = re.compile(r"(然后|就是|比较|因为|但是|可是|如果|所以|还是|而且|或者|的话|跟|和|把|被|呃)[。，,.、…]*$")


def looks_unfinished(text, lang):
    return lang in ("zh", "yue") and len(_PUNCT.sub("", text)) >= 6 and bool(_UNFINISHED.search(text.strip()))


def short_reply(text, lang):
    """A line of only a word or two in Chinese, Japanese or Korean (对, 好的, 是吗, 忘了)."""
    return lang in ("zh", "yue", "ja", "ko") and 0 < len(_CJK.findall(text)) <= 4 and not re.search(
        r"[A-Za-z]{2,}", text)


def _same_words(text):
    """A line as the translator sees it: the same with or without a full stop or comma at the end."""
    return text.strip().rstrip("。.，,、 ")


class Translator(threading.Thread):
    """Translates in the background so subtitles never wait on it.
    Finished lines come first; when idle it previews the line still being spoken."""

    def __init__(self, cfg, out):
        super().__init__(daemon=True)
        self.cfg, self.out = cfg, out
        self.inbox = queue.Queue()
        self.history = collections.deque(maxlen=4)  # the last lines said, translated or not
        self.ready_model = None  # model name once loaded on the GPU
        self.error = None
        self.plock = threading.Lock()
        self.preview_slot = None           # (utt_id, text, lang) - newest partial only
        self.previewed = {}                # utt_id -> text length last previewed
        self.finished = collections.deque(maxlen=20)
        # Previews of lines whose last words were already heard: when the finished line turns out to be
        # those same words, after the same earlier lines, its translation is ready at once.
        self.ready = collections.OrderedDict()
        self.cut_lines = collections.deque(maxlen=20)  # lines cut off while the person was still talking
        self.open_line = None  # (the cut-off line, its subtitle): the next line carries on from it

    def mark_cut(self, line_id):
        self.cut_lines.append(line_id)

    def _key(self, text, lang, target):
        return _same_words(text), lang, target, tuple(self.history)

    def _waiting_line(self):
        """The finished line next in the queue: (key, can it use a preview), or None when there is none."""
        with self.inbox.mutex:
            if not self.inbox.queue:
                return None
            _, text, lang, alt, fix, target = self.inbox.queue[0]
        plain = not alt and not ((lang in FIX_LANGS) if fix is None else fix)
        return self._key(text, lang, target), plain

    def prepare(self, status=log):
        """Load the translation model onto the GPU (call from a thread). Returns an error or None."""
        model = self.cfg["translator"]
        self.ready_model = None
        if model == "off":
            return None
        try:
            if not model_ready(model):
                ensure_model(model, status)  # e.g. moved to a different graphics card
            HOST.use(model, status)
            self.translate_text("你好", "zh", [])  # warm-up
            self.ready_model, self.error = model, None
            return None
        except Exception as e:
            self.error = str(e)
            log(traceback.format_exc())
            return self.error

    def _messages(self, text, lang, context, fix, alt=None, target="en", again=None, cut=False, carries=None):
        """again: what to add when asking a second time because the first answer wasn't usable.
        cut: the line stops part-way through a sentence. carries: the subtitle of the line before, which
        stopped part-way; this line carries on from it."""
        if cut:  # the speech recognizer ends every piece with a full stop, even half a sentence
            text = re.sub(r"[。.！!]+$", "", text.strip())
        system = translation_prompt(target, lang)
        topic = (self.cfg.get("topic") or "").strip()
        words = parse_words(self.cfg)
        if topic:
            system += f"\nWhat the viewer is watching (use it to make sense of unclear words): {topic[:300]}\n"
        meanings = word_meanings(self.cfg)
        if words:  # meanings cut short here; a word said in the line gets its whole meaning below
            system += ("Names and terms that come up here (if a word sounds like one of these, it probably is; "
                       "keep them as written, or as the viewer says they mean): "
                       + "; ".join(f"{w} = {short_meaning(meanings[w])}" if w in meanings else w for w in words)
                       + "\n")
        # a very long earlier line is only context: its ending is enough, and the request stays small
        ctx = "\n".join(c if len(c) <= 90 else "…" + c[-90:] for c in context) if context else "(none)"
        mixed =" mixed with English" if lang != "en" and re.search(r"[A-Za-z]{2,}", text) else ""
        user = f"Earlier lines:\n{ctx}\n\nNew line ({LANG_NAME.get(lang, lang)}{mixed}):\n{text}"
        if alt:
            user += f"\n\nA second speech recognizer heard the same line as:\n{alt}"
        notes = number_notes(text) if lang in ("zh", "yue", "ja") else []
        if notes:
            user += "\n\nAmounts said in the new line (worked out for you; keep them in the subtitle): " + "; ".join(notes)
        me = probably_me(text, context) if lang in ("zh", "yue") else None
        if me:
            user += (f"\n\nSpoken 吗 (\"ma\", a question) at the end of a line is often written down as 们 or 妈: "
                     f"the new line is most likely {me}吗？, asking about the speaker (\"me?\"), not about \"us\" "
                     "or \"my mom\".")
        if lang in ("zh", "yue") and _SWEARS.search(text):
            user += ("\n\nThe new line swears (他妈 / 特么 here is \"fucking\" / \"damn\", nobody's mother): the "
                     "English subtitle has a swear word too.")
        if lang in ("zh", "yue") and probably_she(text, context):
            user += ("\n\nThe earlier lines are about a woman, and spoken 他 and 她 sound the same: 他 / 他的 in the "
                     "new line is most likely \"she\" / \"her\".")
        phrases = phrase_notes(text) if lang in ("zh", "yue") and target == "en" else []
        # the viewer's own word list says what these mean: right next to the line, where it's heeded best
        phrases = [f"{w} means {m} (from the viewer's own word list)." for w, m in meanings.items()
                   if w.lower() in text.lower() or (alt and w.lower() in alt.lower())][:4] + phrases
        if phrases:
            user += ("\n\nNotes on phrases in the new line (how they are meant in everyday speech):\n"
                     + "\n".join("- " + n for n in phrases))
        if carries:
            user += (f"\n\nThe new line carries straight on from the last earlier line, which stopped part-way "
                     f"through a sentence and is already on screen as: \"{carries}\"\nTranslate only the new "
                     "line, so it reads on from that subtitle (start it with \"...\") - don't repeat what's "
                     "already on screen.")
        if short_reply(text, lang) and not carries and not cut:
            user += ("\n\nThe new line is only a word or two: a quick reply or reaction. Translate just those "
                     "words, about as short as they were said. Don't add who, what or why from the earlier lines, "
                     "and don't make it into a longer sentence.")
        if cut:
            user += ("\n\nThe speaker hasn't finished: the new line stops part-way through a sentence, and the "
                     "rest comes in the next line. Translate only what is here and end the subtitle with "
                     "\"...\" where it breaks off. Don't finish the sentence or guess how it ends.")
        if again:
            user += "\n\n" + again
        return [{"role": "system", "content": system + reply_format(target, fix)},
                {"role": "user", "content": user + "\n/no_think"}]

    def translate_text(self, text, lang, context, on_english=None, fix=None, alt=None, target="en", cut=False,
                       carries=None):
        """Returns (fixed_original, translation into `target`). on_english(text) gets it as it streams in."""
        fix = (lang in FIX_LANGS) if fix is None else fix
        last = [""]

        def stream(acc):
            eng = english_so_far(acc)
            if target == "en":
                eng = uncensor(eng)
                if _CJK.search(eng):  # a word left untranslated: it's put right before anything is shown
                    return
            if eng and eng != last[0]:
                last[0] = eng
                on_english(eng)

        reply = HOST.chat(self.cfg["translator"], self._messages(text, lang, context, fix, alt, target,
                                                                 cut=cut, carries=carries),
                          max_tokens=250 if fix else 120, temperature=0.3, timeout=60,
                          on_text=stream if on_english else None)
        fixed, eng = parse_translation(reply, text, alt)
        if target == "en" and eng and _CJK.search(eng):
            fixed, eng = self._all_english(fixed, eng, text, lang, context, fix, alt,
                                           stream if on_english else None, cut, carries)
        if target == "en" and eng:  # an exclamation (他妈的！) that came out as half a sentence
            eng = re.sub(r"(^|[.!?]\s+)Fucking([!.])(?=\s|$)", r"\1Fuck\2", eng)
        return fixed, (uncensor(eng) if target == "en" and eng else eng)

    def _all_english(self, fixed, eng, text, lang, context, fix, alt, on_text, cut=False, carries=None):
        """The viewer can't read the original script, so none of it may stay in an English subtitle.
        Asks for the line once more; then puts each word still left into English by itself; and a
        character that even then is left is taken out."""
        left = lambda s: list(dict.fromkeys(re.findall(f"{_CJK.pattern}+", s)))
        try:
            reply = HOST.chat(self.cfg["translator"], self._messages(
                text, lang, context, fix, alt, target="en",
                again=f"The viewer can't read {' / '.join(left(eng))[:40]}: write the whole subtitle in "
                      "English. A word the speaker is talking about is given by its meaning (with its sound "
                      "in Latin letters in quotes if the sound matters), never in its own script.",
                cut=cut, carries=carries),
                max_tokens=250 if fix else 120, temperature=0.3, timeout=60, on_text=on_text)
            again_fixed, again_eng = parse_translation(reply, text, alt)
            if again_eng and len("".join(left(again_eng))) < len("".join(left(eng))):
                fixed, eng = again_fixed, again_eng
        except _Superseded:  # only a preview, and a finished line is waiting
            raise
        except Exception as e:
            log("Asking for an all-English subtitle failed:", e)
        for word in left(eng)[:4]:
            known = next((g for w, g in GLOSSARY if w.search(word)), None)
            if known:  # slang the model doesn't know: its meaning is in the list
                eng = eng.replace(word, f" {re.split(' / | [(]', known)[0]} ")
                continue
            try:
                said = HOST.chat(self.cfg["translator"], [
                    {"role": "system", "content": "You put one word or phrase from a conversation into English. "
                     "Reply with ONLY the English for it (a few words at most) - no quotes, no notes, and "
                     "nothing in the original script."},
                    {"role": "user", "content": f"The line: {text}\nThe word: {word}\n/no_think"}],
                    max_tokens=20, temperature=0.0, timeout=20)
            except Exception as e:
                log("Putting a leftover word into English failed:", e)
                continue
            said = (said or "").strip().strip("\"'“”‘’.。").strip()
            if said and not _CJK.search(said):
                eng = eng.replace(word, f" {said} ")
        eng = _CJK.sub("", eng)
        eng = re.sub(r"\s+([,.!?])", r"\1", re.sub(r"\s{2,}", " ", eng)).strip()
        return fixed, (eng if re.search("[A-Za-z0-9]", eng) else "…")

    def submit(self, line_id, text, lang, alt=None, fix=None, target="en"):
        """alt: how a second recognizer heard the line. fix: also ask for a corrected original.
        target: the language to caption it in."""
        self.finished.append(line_id)
        with self.plock:
            if self.preview_slot and self.preview_slot[0] == line_id:
                self.preview_slot = None
        self.inbox.put((line_id, text, lang, alt, fix, target))

    def note(self, text, lang=None, spk=None):
        """A line that isn't being translated (it's already in the caption language) was said: the
        translator still gets it as one of the earlier lines, in the order things were said."""
        if self.ready_model and text:
            self.inbox.put((_HEARD, text, lang, None, False, None))

    def preview(self, utt_id, text, lang, target="en"):
        """Offer a still-being-spoken line for a quick early translation."""
        if not self.ready_model or utt_id in self.finished:
            return
        if len(text) - self.previewed.get(utt_id, 0) < 3:  # wait until it's grown a bit
            return
        with self.plock:
            self.preview_slot = (utt_id, text, lang, target)

    def _do_preview(self):
        with self.plock:
            item, self.preview_slot = self.preview_slot, None
        if not item or not self.ready_model:
            return
        utt_id, text, lang, target = item
        if utt_id in self.finished:
            return
        self.previewed[utt_id] = len(text)
        if len(self.previewed) > 50:
            self.previewed.pop(next(iter(self.previewed)))
        key = self._key(text, lang, target)

        def give_way(_):
            # A finished line is waiting: it doesn't wait for this preview, unless it is these very words
            # (then this translation is its translation, and is nearly done).
            waiting = self._waiting_line()
            if waiting and waiting != (key, True):
                raise _Superseded

        try:
            _, eng = self.translate_text(text, lang, list(self.history), on_english=give_way, fix=False,
                                         target=target)
        except _Superseded:
            return
        except Exception as e:
            log("Preview translation failed:", e)
            return
        if eng:
            self.ready[key] = eng
            while len(self.ready) > 8:
                self.ready.popitem(last=False)
            if utt_id not in self.finished:
                self.out.put(("live_eng", utt_id, eng))

    def run(self):
        while True:
            try:
                line_id, text, lang, alt, fix, target = self.inbox.get(timeout=0.05)
            except queue.Empty:
                self._do_preview()
                continue
            if line_id is None:
                return
            if line_id is _HEARD:  # a line that needs no translating: the next ones may follow on from it
                self.history.append(text)
                continue
            fixed = text
            try:
                if not self.ready_model or self.ready_model != self.cfg["translator"]:
                    continue
                t0 = time.monotonic()
                cut = line_id in self.cut_lines or looks_unfinished(text, lang)
                carries = None
                if self.open_line and self.history and self.history[-1] == self.open_line[0]:
                    carries = self.open_line[1]  # nothing else was said in between
                self.open_line = None
                plain = not alt and not ((lang in FIX_LANGS) if fix is None else fix) and not cut and not carries
                early = self.ready.pop(self._key(text, lang, target), None) if plain else None
                if early:  # these words were translated while they were being said
                    eng = early
                    log(f"  -> {fixed} | {eng}  (translated while it was being said)")
                else:
                    fixed, eng = self.translate_text(
                        text, lang, list(self.history), fix=fix, alt=alt, target=target, cut=cut,
                        carries=carries, on_english=lambda e: self.out.put(("translating", line_id, e)))
                    log(f"  -> {fixed} | {eng}  ({(time.monotonic() - t0) * 1000:.0f} ms)")
                if eng:
                    self.out.put(("translated", line_id, eng, fixed))
                    if cut:
                        self.open_line = (fixed, eng)
            except Exception as e:
                log("Translation failed:", e)
            finally:
                self.history.append(fixed)


# --------------------------------------------------------------------------
# Listening loop
# --------------------------------------------------------------------------
class Listener(threading.Thread):
    MAX_SEG = 10.0     # seconds: a line longer than this is split at its most recent pause
    MIN_SPEECH = 0.25  # seconds of detected voice a line needs to count at all
    # Qwen3-ASR hears a click or blip as nothing, so with it a line can be as short as a one-syllable
    # answer ("对", "好", "yeah"), which is only 0.1-0.2 s of detected voice.
    MIN_SPEECH_QWEN3 = 0.1

    def __init__(self, asr, translator, cfg, out_q, speakers=None, gate=None):
        super().__init__(daemon=True)
        self.asr, self.translator, self.cfg, self.out = asr, translator, cfg, out_q
        self.speakers = speakers
        self.gate = gate    # voice detector (None = fall back to a loudness check)
        self.utt_id = None  # id of the line being spoken right now
        self.refine_q = queue.Queue()
        self.stop_evt = threading.Event()

    def stop(self):
        self.stop_evt.set()

    def run(self):
        cap = None
        try:
            cap = open_capture(self.cfg, on_error=lambda e: self.out.put(("error", e)))
            log(f"Listening to: {cap.name} @ {cap.sr} Hz")
            self.out.put(("listening", cap.name))
            self._want_japanese()  # ready for the first line, if Japanese is picked or usual
            if getattr(self.asr, "refiner", None):
                threading.Thread(target=self._refine_loop, daemon=True).start()
            self.loop(cap.q, cap.sr)
        except Exception as e:
            log(traceback.format_exc())
            self.out.put(("error", str(e)))
        finally:
            if cap:
                cap.close()
            self.out.put(("stopped", self))

    # ---- language setting ----
    def language(self, kind=None):
        """The language hint for the speech model: the Spoken language picked. On auto-detect,
        SenseVoice gets the Chinese/Japanese/Korean language usually heard, if there's just one, so a
        line it takes for another of those (Mandarin taken for Cantonese) is read again as that one."""
        kind = kind or self.asr.kind
        lang = self.cfg.get("language") or ""
        if not lang and kind == "sensevoice":
            usual = [c for c in self.expected()[0] if c in EAST_ASIAN]
            lang = usual[0] if len(usual) == 1 else ""
        if kind == "sensevoice" and lang not in SENSEVOICE_LANGS:
            return ""
        return lang

    def _second(self):
        """SenseVoice next to Qwen3-ASR (outside Game mode), if it can hear the language being spoken."""
        second = getattr(self.asr, "second", None)
        lang = self.cfg.get("language") or ""
        return second if second and (not lang or lang in SENSEVOICE_LANGS) else None

    def _second_version(self, sv, audio16):
        """SenseVoice's version of a finished line, for the translator - or '' if it heard no words, or
        heard a language the speech isn't in."""
        try:
            text, det = sv.transcribe(audio16, self.language("sensevoice"), True)
        except Exception:
            log(traceback.format_exc())
            return ""
        expect, strict = self.expected()
        if not text or (strict and not fits_language(text, det, expect[0])):
            return ""
        if not strict and expect and text_language(text, det) in EAST_ASIAN and text_language(text, det) not in expect:
            return ""
        return text

    def expected(self):
        """(languages, strict): what speech should be in. A picked Spoken language allows only it and
        English (strict). Auto-detect expects the languages this run has been hearing (none at first);
        others get through when the second listen is sure of them."""
        picked = self.cfg.get("language") or ""
        if picked:
            return ([picked, "en"] if picked != "en" else ["en"]), True
        return usual_languages(), False

    def _transcribe(self, audio16, final, other=None):
        if self.asr.kind == "qwen3gpu":
            expect, strict = self.expected()
            return self.asr.transcribe(audio16, final=final, expect=expect, strict=strict, other=other)
        if self.asr.kind == "whisper":
            return self.asr.transcribe(audio16, self.language(), final, expect=self.expected()[0])
        return self.asr.transcribe(audio16, self.language(), final)

    def _quick_ok(self, text, det):
        """Can a line be shown as it was first heard? Not if it's in a language the speech isn't
        expected in (SenseVoice guesses from the first second or so, and often takes Mandarin for
        Cantonese): the second listen decides. With nothing to check it with, it's shown on
        auto-detect, and dropped when a Spoken language was picked."""
        expect, strict = self.expected()
        if strict:
            return fits_language(text, det, expect[0])
        if not expect or getattr(self.asr, "refiner", None) is None:
            return True
        lang = text_language(text, det)
        return lang not in EAST_ASIAN or lang in expect

    def fast_pass_ok(self):
        """SenseVoice only knows 5 languages; for others (Spanish, French...) only Qwen3-ASR is used."""
        lang = self.cfg.get("language") or ""
        return self.asr.kind != "sensevoice" or not lang or lang in SENSEVOICE_LANGS

    # ---- finished lines ----
    def finish_line(self, audio16, cut=False):
        line_id, self.utt_id = self.utt_id or next(_line_ids), None
        if cut:
            self.translator.mark_cut(line_id)
        refiner = getattr(self.asr, "refiner", None)
        second, heard = self._second(), {}
        if second:  # SenseVoice listens on the processor while Qwen3-ASR listens on the graphics card
            other = threading.Thread(target=lambda: heard.update(text=self._second_version(second, audio16)),
                                     daemon=True)
            other.start()
        t0 = time.monotonic()

        def sense_voice():  # (waits for it: it's quicker than Qwen3-ASR, so it's nearly always done)
            other.join(5)
            return heard.get("text")

        if self.fast_pass_ok():
            text, det = self._transcribe(audio16, True, sense_voice if second else None)
        else:
            text, det = "", self.cfg.get("language") or "en"
        if second:
            other.join(5)
        alt = heard.get("text") or None
        self._heard_ms = (time.monotonic() - t0) * 1000
        # A line in a language the speech isn't expected in isn't shown: the second listen decides.
        # (Even when told the language, SenseVoice writes Japanese or Korean when it's sure enough.)
        unfit = bool(text) and not self._quick_ok(text, det)
        if unfit:
            log(f"  not in the languages expected, not shown yet: {text!r}")
            text = ""
        if not text and not refiner:
            self.out.put(("dropped", line_id))
            return
        spk = self.speakers.identify(audio16) if self.speakers and self.cfg.get("speakers", True) else None
        if not refiner:
            self._publish("final", line_id, text, det, spk, audio16, alt=alt)
            return
        if unfit:
            self.refine_q.put((line_id, audio16, "", det, spk, False))
            return
        # Two-pass: show the quick version now if it looks like real speech, then let Qwen3-ASR
        # re-listen in the background and correct (or remove) it.
        lang, to = self._classify(text, det)
        if self.cfg.get("game_mode", True) and self.fast_pass_ok():
            if not text:  # SenseVoice heard no words: game sounds, not speech
                self.out.put(("dropped", line_id))
                return
            if det == "en" and to is None:  # plain English, captions in English: SenseVoice is reliable here
                self._publish("final", line_id, text, det, spk, audio16)
                return
        shown = len(_PUNCT.sub("", text)) >= 3 and not (self.cfg.get("hide_english") and to is None)
        if shown:
            self.out.put(("final", line_id, text, lang, self._wants_translation(to), spk, True))
        self.refine_q.put((line_id, audio16, text, det, spk, shown))

    def _trusted_language(self):
        """A language the user picked that SenseVoice can't recognise itself (Spanish, French...)."""
        lang = self.cfg.get("language") or ""
        return lang if lang and lang not in SENSEVOICE_LANGS else None

    def _classify(self, text, det):
        """(language label, language to caption it in - None if it's fine as it is),
        judged from what was actually said."""
        if self.asr.kind == "whisper":
            return det, caption_target(text, det, self.cfg, trust=True)
        picked = self.cfg.get("language") or ""
        trusted = self._trusted_language()
        trust = bool(trusted)
        lang = text_language(text, det if picked and det in (picked, "en") else (trusted or det))
        if lang == "en" and needs_translation(text, "en"):
            if not picked:
                lang = "other"  # Latin letters but not English (Spanish, French...) with no language picked
            elif picked in LATIN_SCRIPT:
                lang = picked  # not English, so the other language picked
            else:
                trust = True  # of the two languages picked, only English is written in these letters
        return lang, caption_target(text, lang, self.cfg, trust=trust)

    def _wants_translation(self, to):
        if to is None or self.cfg["show"] == "original":
            return False
        # without the AI translator, Whisper can still translate - but only into English
        return bool(self.translator.ready_model) or (self.asr.kind == "whisper" and to == "en")

    def _refine_loop(self):
        while not self.stop_evt.is_set():
            try:
                line_id, audio16, quick, det, spk, shown = self.refine_q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                if self.refine_q.qsize() >= 2 and quick:
                    text = quick  # falling behind: skip the slow second listen for this line
                else:
                    t0 = time.monotonic()
                    expect, strict = self.expected()
                    text, heard = self.asr.refiner.refine(audio16, expect, strict)
                    log(f"  second listen ({(time.monotonic() - t0) * 1000:.0f} ms): {text!r}  (quick: {quick!r})")
                    if strict and text and not fits_language(text, heard or det, expect[0]):
                        log("  second listen is in a language that wasn't picked: keeping the quick version")
                        text = quick
                    elif heard:
                        det = heard
                    elif text and det not in expect and text_language(text, det) in ("zh", "yue"):
                        # the CPU second listen can't say which language it heard, and Chinese
                        # characters look the same either way: go with the Chinese language expected
                        det = next((c for c in expect if c in ("zh", "yue")), det)
            except Exception:
                log(traceback.format_exc())
                text = quick
            if not text:  # Qwen3-ASR heard no real speech: it was noise/music
                self.out.put(("retract" if shown else "dropped", line_id))
                continue
            self._publish("refined", line_id, text, det, spk, audio16, alt=quick)

    def _publish(self, kind, line_id, text, det, spk, audio16, alt=None):
        whisper = self.asr.kind == "whisper"
        lang, to = self._classify(text, det)
        if lang == "ja":
            text, alt, lang, to = self._japanese(text, alt, lang, to, audio16)
        if self.cfg.get("hide_english") and to is None:
            self.out.put(("retract", line_id))
            if kind == "final":
                self.translator.note(text, lang, spk)
            return
        wanted = self._wants_translation(to)
        extra = {"alt": alt} if alt else {}
        if self.cfg.get("save_audio") and audio16 is not None and len(audio16):
            saved = getattr(self, "_saved_audio", None)
            if saved is None or saved[0] != line_id:  # the same line heard again keeps its first file
                self._saved_audio = saved = (line_id, save_line_audio(audio16))
            if saved[1]:
                extra["audio"] = saved[1]
        self.out.put((kind, line_id, text, lang, wanted, spk, False, extra))
        heard_ms, self._heard_ms = getattr(self, "_heard_ms", None), None
        log(f"[{lang}] (speaker {spk}) {text}" + (f"  (heard in {heard_ms:.0f} ms)" if heard_ms else ""))
        if not self.cfg.get("language"):  # only auto-detect learns the usual languages
            note_language(text, lang)
        if not wanted:
            if kind == "final":
                self.translator.note(text, lang, spk)
            return
        if self.translator.ready_model:
            differs = alt and _PUNCT.sub("", alt).lower() != _PUNCT.sub("", text).lower()
            if differs:
                log(f"  the other listener heard: {alt}")
            # two different Japanese versions: the translator also writes out what was really said,
            # which then replaces the line shown, so the original always matches the translation
            fix = (lang in FIX_LANGS and kind != "refined" and self.asr.kind == "sensevoice") or (
                lang == "ja" and bool(differs))
            if differs and lang != "ja" and not alt_worth_giving(text, alt):
                differs = False  # too far off to help: the translator would only be led astray by it
            self.translator.submit(line_id, text, lang, alt=alt if differs else None, target=to, fix=fix)
        elif whisper:  # no AI translator: fall back to Whisper's own (English only)
            eng = self.asr.translate(audio16, det)
            if eng:
                self.out.put(("translated", line_id, eng, text))

    def _want_japanese(self):
        """Gets the Japanese speech model going if Japanese is picked, or keeps coming up on auto-detect."""
        picked = self.cfg.get("language") or ""
        if picked == "ja" or (not picked and "ja" in usual_languages()):
            JAPANESE.prepare(lambda s: self.out.put(("status", s)))

    def _japanese(self, text, alt, lang, to, audio16):
        """A Japanese line is also heard by the Japanese speech model, which gets Japanese words right
        more often - but on a short or unclear line it can write just a syllable or two. The fuller of
        the two versions is shown first; the translator gets both, and its corrected line replaces it."""
        self._want_japanese()
        other = JAPANESE.listen(audio16) if audio16 is not None else ""
        if not other or not has_foreign_script(other):
            return text, alt, lang, to
        log(f"  Japanese speech model: {other!r}")
        if len(_PUNCT.sub("", other)) >= 0.75 * len(_PUNCT.sub("", text)):
            text, other = other, text
        lang2, to2 = self._classify(text, "ja")
        return text, other, lang2, to2

    # ---- audio loop ----
    @staticmethod
    def _cut_index(chunks, sr):
        """Where to split a line that has run too long while the person is still talking: the longest
        pause in its later part (a breath between phrases, not a gap inside a word; the later one if two
        are as long), or failing that the quietest moment of the last few seconds."""
        n = len(chunks)
        best, longest, run = None, 0, 0
        for i in range(int(n * 0.4) + 1, n):
            run = 0 if chunks[i][1] else run + 1
            if run and run >= longest:
                best, longest = i + 1, run
        if best is not None:
            return best
        tail = max(1, int(3.0 * sr / max(1, len(chunks[-1][0]))))
        lo = max(1, n - tail)
        energies = [float(np.mean(ch * ch)) for ch, _ in chunks[lo:]]
        return lo + int(np.argmin(energies)) + 1

    def loop(self, q, sr):
        g = gcd(sr, WHISPER_SR)
        up, down = WHISPER_SR // g, sr // g
        gate = self.gate
        if gate:
            gate.reset(sr)
        preroll = int(sr * 0.3)
        st = {"chunks": [], "voiced": False, "quiet": 0, "end_quiet": 0}  # chunks: [(samples, is_speech)]
        last_run = 0.0

        def to16k(parts):
            return resample_poly(np.concatenate(parts), up, down).astype(np.float32)

        def end_line(ended):
            chunks = st["chunks"]
            if ended:
                seg, rest = chunks, []
            else:
                k = self._cut_index(chunks, sr)
                seg, rest = chunks[:k], chunks[k:]
            voice = sum(len(ch) for ch, sp in seg if sp) / sr
            st["chunks"] = rest
            st["voiced"] = any(sp for _, sp in rest)
            st["quiet"] = 0
            if voice < (self.MIN_SPEECH_QWEN3 if self.asr.kind == "qwen3gpu" else self.MIN_SPEECH):  # a click or blip
                if self.utt_id is not None:
                    self.out.put(("dropped", self.utt_id))
                    self.utt_id = None
                return
            parts = [ch for ch, _ in seg]
            if ended:  # drop most of the trailing silence, keep a short tail
                extra = st["end_quiet"] - int(0.25 * sr)
                while extra > 0 and len(parts) > 1 and len(parts[-1]) <= extra:
                    extra -= len(parts.pop())
            self.finish_line(to16k(parts), cut=not ended)

        while not self.stop_evt.is_set():
            c = self.cfg
            try:
                chunk = q.get(timeout=0.1)
            except queue.Empty:
                chunk = None
            while chunk is not None:
                if gate:
                    try:
                        speech = gate.feed(chunk)
                    except Exception:
                        log(traceback.format_exc())
                        gate = None  # voice detector broke: use the loudness check from here on
                        speech = False
                if not gate:
                    speech = float(np.sqrt(np.mean(chunk * chunk))) > c["threshold"]
                st["chunks"].append((chunk, speech))
                if speech:
                    st["voiced"], st["quiet"] = True, 0
                elif st["voiced"]:
                    st["quiet"] += len(chunk)
                    if st["quiet"] / sr >= c["silence"]:  # they stopped talking: the line is finished
                        st["end_quiet"] = st["quiet"]
                        end_line(True)
                try:
                    chunk = q.get_nowait()
                except queue.Empty:
                    chunk = None

            chunks = st["chunks"]
            n = sum(len(ch) for ch, _ in chunks)
            if not st["voiced"]:
                while len(chunks) > 1 and n - len(chunks[0][0]) >= preroll:  # keep a short lead-in only
                    n -= len(chunks.pop(0)[0])
                continue

            if n / sr >= max(c["max_seg"], self.MAX_SEG):
                end_line(False)
                continue

            if c.get("game_mode", True):
                # Game mode: no live text. Re-transcribing the growing sentence every half second
                # was most of LiveSubs' CPU use while people talked; each line is now decoded once.
                continue
            now = time.monotonic()
            live = self._second()  # SenseVoice writes the live text when it's there (on the processor)
            step = (live or self.asr).live_step
            if now - last_run < step or not self.fast_pass_ok():
                continue
            if live:
                try:
                    text, det = live.transcribe(to16k([ch for ch, _ in chunks]), self.language("sensevoice"), False)
                except Exception:
                    log(traceback.format_exc())
                    text, det = "", ""
            else:
                text, det = self._transcribe(to16k([ch for ch, _ in chunks]), False)
            # a speech model that takes a while over each listen writes the live text less often,
            # so the end of the line is never kept waiting behind it
            last_run = now + max(0.0, 2 * (time.monotonic() - now) - step)
            if text and self._quick_ok(text, det):
                lang, to = self._classify(text, det)
                if self.cfg.get("hide_english") and to is None:
                    continue  # don't flash up a line that's going to be hidden anyway
                if self.utt_id is None:
                    self.utt_id = next(_line_ids)
                self.out.put(("partial", text, lang, self.utt_id))
                if not self.cfg.get("game_mode", True) and self.cfg["show"] != "original" and to:
                    self.translator.preview(self.utt_id, text, lang, to)


# --------------------------------------------------------------------------
# Game-safe windows: never take focus, so fullscreen games don't minimise / tab out
# --------------------------------------------------------------------------
_U32 = None


def _user32():
    global _U32
    if _U32 is None:
        import ctypes
        from ctypes import wintypes

        u = ctypes.WinDLL("user32", use_last_error=True)
        u.GetParent.restype = wintypes.HWND
        u.GetParent.argtypes = [wintypes.HWND]
        u.GetWindowLongW.restype = wintypes.LONG
        u.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
        u.SetWindowLongW.restype = wintypes.LONG
        u.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.LONG]
        u.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, wintypes.UINT]
        u.GetForegroundWindow.restype = wintypes.HWND
        u.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        u.SetForegroundWindow.argtypes = [wintypes.HWND]
        u.AllowSetForegroundWindow.argtypes = [wintypes.DWORD]
        u.IsWindow.argtypes = [wintypes.HWND]
        u.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        u.IsWindowVisible.argtypes = u.IsIconic.argtypes = [wintypes.HWND]
        u.SetLayeredWindowAttributes.argtypes = [wintypes.HWND, wintypes.DWORD, wintypes.BYTE, wintypes.DWORD]
        _U32 = u
    return _U32


def _hwnd(win):
    win.update_idletasks()
    return _user32().GetParent(win.winfo_id())


SWP_FLAGS = 0x0001 | 0x0002 | 0x0010 | 0x0200  # NOSIZE | NOMOVE | NOACTIVATE | NOOWNERZORDER


def keep_on_top(*wins):
    """Put windows above everything WITHOUT activating them (Tk's -topmost activates).
    With several windows, the last one ends up on top."""
    for win in wins:
        if sys.platform != "win32":
            win.attributes("-topmost", True)
            win.lift()
            continue
        try:
            _user32().SetWindowPos(_hwnd(win), -1, 0, 0, 0, 0, SWP_FLAGS)  # -1 = HWND_TOPMOST
        except Exception as e:
            log("keep_on_top failed:", e)


def own_window_in_front():
    """The LiveSubs window being used right now (control panel, history...), or None."""
    if sys.platform != "win32":
        return None
    try:
        from ctypes import byref, wintypes

        u = _user32()
        fg = u.GetForegroundWindow()
        if not fg:
            return None
        pid = wintypes.DWORD()
        u.GetWindowThreadProcessId(fg, byref(pid))
        return fg if pid.value == os.getpid() else None
    except Exception:
        return None


def keep_under(front, *wins):
    """Puts windows just under `front` (no longer above everything), without activating them.
    With several windows, the last one ends up highest."""
    after = front
    for win in reversed(wins):
        try:
            hwnd = _hwnd(win)
            _user32().SetWindowPos(hwnd, after, 0, 0, 0, 0, SWP_FLAGS)
            after = hwnd
        except Exception as e:
            log("keep_under failed:", e)


def bring_to_front(win):
    """Puts a window above the other normal windows (not above everything), without activating it."""
    if sys.platform != "win32":
        win.lift()
        return
    try:
        _user32().SetWindowPos(_hwnd(win), 0, 0, 0, 0, 0, SWP_FLAGS)  # 0 = HWND_TOP
    except Exception as e:
        log("bring_to_front failed:", e)


SW_HIDE, SW_SHOWNOACTIVATE = 0, 4


def show_window(win, visible):
    """Show or hide a window without activating it (Tk's deiconify would pull focus from the game).
    A hidden window costs nothing; one that's merely transparent still makes Windows blend it over the game."""
    if sys.platform != "win32":
        (win.deiconify if visible else win.withdraw)()
        return
    try:
        _user32().ShowWindow(_hwnd(win), SW_SHOWNOACTIVATE if visible else SW_HIDE)
    except Exception as e:
        log("ShowWindow failed:", e)


def hide_from_screen(wins):
    """Takes the windows that are showing off the screen without closing or minimising them, so they
    aren't in a screenshot. Returns the ones it hid, for put_back_on_screen(). A minimised window isn't
    in the way, and is left as it is."""
    hidden = []
    for win in wins:
        try:
            if sys.platform != "win32":
                if win.state() == "normal":
                    win.withdraw()
                    hidden.append(win)
                continue
            u, hwnd = _user32(), _hwnd(win)
            if u.IsWindowVisible(hwnd) and not u.IsIconic(hwnd):
                u.ShowWindow(hwnd, SW_HIDE)
                hidden.append(win)
        except Exception as e:
            log("Could not hide a window:", e)
    return hidden


def put_back_on_screen(wins):
    for win in wins:
        try:
            if win.winfo_exists():
                show_window(win, True)
        except Exception as e:
            log("Could not show a window again:", e)


def game_safe(win, click_through=False, on_top=True):
    """No focus, no taskbar button, not in Alt+Tab; optionally lets clicks pass through.
    on_top=False: other windows can go over it (Alt+Tab, opening another window)."""
    if sys.platform != "win32":
        win.attributes("-topmost", on_top)
        return
    try:
        u, hwnd = _user32(), _hwnd(win)
        style = u.GetWindowLongW(hwnd, -20)  # GWL_EXSTYLE
        style |= 0x80000 | 0x80 | 0x08000000  # LAYERED | TOOLWINDOW | NOACTIVATE
        style &= ~0x40000                     # not APPWINDOW
        style = (style | 0x20) if click_through else (style & ~0x20)  # TRANSPARENT = click-through
        u.SetWindowLongW(hwnd, -20, style)
        # -1 / -2: above everything or not; + FRAMECHANGED
        u.SetWindowPos(hwnd, -1 if on_top else -2, 0, 0, 0, 0, SWP_FLAGS | 0x0020)
    except Exception as e:
        log("Window setup failed:", e)


def set_window_alpha(win, alpha, transparent=None):
    """How solid a window is (0-1). On Windows this must follow game_safe(): a window made layered isn't
    drawn reliably until its layered attributes are set."""
    if sys.platform != "win32":
        win.attributes("-alpha", alpha)
        return
    try:
        key, flags = 0, 0x2  # LWA_ALPHA
        if transparent:
            r, g, b = _rgb(transparent)
            key, flags = r | (g << 8) | (b << 16), flags | 0x1  # LWA_COLORKEY
        _user32().SetLayeredWindowAttributes(_hwnd(win), key, max(0, min(255, round(alpha * 255))), flags)
    except Exception as e:
        log("Window transparency failed:", e)


# --------------------------------------------------------------------------
# One LiveSubs at a time: a second copy would load the AI models a second time, which is more than the
# graphics card holds, and everything slows down.
# --------------------------------------------------------------------------
ONE_AT_A_TIME = "Local\\LiveSubs.OneAtATime"  # ("Local": one per person signed in to the PC)


class OnlyOne:
    """The first LiveSubs holds a Windows mutex for as long as it runs (Windows lets go of it by itself
    if LiveSubs crashes). A LiveSubs opened after it finds the mutex taken, asks the first one to show its
    window, and closes again before loading anything."""

    def __init__(self, name=None):
        self.first, self._mutex, self._show = True, None, None
        if sys.platform != "win32":
            return
        import ctypes
        from ctypes import wintypes

        name = name or ONE_AT_A_TIME
        k = self._k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateMutexW.restype = k.CreateEventW.restype = wintypes.HANDLE
        k.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        k.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k.WaitForSingleObject.restype = wintypes.DWORD
        k.SetEvent.argtypes = [wintypes.HANDLE]
        try:
            self._show = k.CreateEventW(None, False, False, name + ".Show")  # (opens it if it's there already)
            self._mutex = k.CreateMutexW(None, True, name)
            if self._mutex and ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS: someone else made it
                try:
                    _user32().AllowSetForegroundWindow(0xFFFFFFFF)  # let the first one come to the front
                except Exception:
                    pass
                if self._show:
                    k.SetEvent(self._show)
                # Still running after a moment: leave it to that one. If it was just closing (or had been
                # ended), the mutex comes free and this LiveSubs is the one that runs.
                self.first = k.WaitForSingleObject(self._mutex, 2500) in (0, 0x80)
        except Exception as e:  # never a reason not to start
            log("Couldn't check whether LiveSubs is already running:", e)

    def opened_again(self):
        """Has someone opened LiveSubs again since this was last asked?"""
        return bool(self.first and self._show and self._k.WaitForSingleObject(self._show, 0) == 0)


def bring_to_front(win):
    """Un-minimise a window and put it in front."""
    try:
        if win.state() == "iconic":
            win.deiconify()
        win.lift()
        if sys.platform == "win32":
            _user32().SetForegroundWindow(_hwnd(win))
    except Exception as e:
        log("Could not bring the window to the front:", e)


def foreground_window():
    if sys.platform != "win32":
        return None
    try:
        return _user32().GetForegroundWindow()
    except Exception:
        return None


def give_focus_back(hwnd):
    """Return keyboard focus to the game after the screenshot picker used it."""
    if sys.platform != "win32" or not hwnd:
        return
    try:
        if _user32().IsWindow(hwnd):
            _user32().SetForegroundWindow(hwnd)
    except Exception:
        pass


class Overlay:
    """Shows the last few finished lines (older ones dimmed) plus the line being spoken now."""

    def __init__(self, root, cfg, on_change):
        import tkinter as tk

        self.tk = tk
        self.cfg, self.on_change = cfg, on_change
        # Two layers, so the Background slider fades only the box and never the text:
        #   back - the dark box; the slider sets how see-through it is
        #   win  - the text, always fully solid; its own background colour is made see-through
        self.back = b = tk.Toplevel(root)
        b.overrideredirect(True)
        b.configure(bg=TEXT_KEY)
        self.plate = tk.Label(b, bg=TEXT_KEY, bd=0, highlightthickness=0, padx=0, pady=0)
        self.plate.place(x=0, y=0, relwidth=1, relheight=1)
        self.plate_size = None
        self.win = w = tk.Toplevel(root)
        w.overrideredirect(True)
        self.text_bg = BG
        if sys.platform == "win32":
            try:
                w.attributes("-transparentcolor", TEXT_KEY)
                self.text_bg = TEXT_KEY
            except Exception as e:
                log("See-through text layer unavailable:", e)
        w.configure(bg=self.text_bg)
        self.body = tk.Frame(w, bg=self.text_bg)
        self.dpi = max(1, w.winfo_fpixels("1i") / 96)
        self.inset = round(20 * self.dpi)
        self.body.pack(fill="both", padx=self.inset, pady=round(12 * self.dpi))
        self.shown = None  # are the layers on screen right now

        self.faded = self.user_hidden = False
        self.paused = False  # off screen for a screenshot, whatever is said meanwhile
        self.last_activity = self._last_top = time.monotonic()
        self._under = None  # the LiveSubs window the captions are kept under while it's being used
        self.lines = []      # finished lines: dicts {id, orig, lang, eng, needs, spk}
        self.spk_seen = set()  # speaker tags only appear once 2+ different voices have been heard
        self.live = None     # line being spoken right now: {orig, lang}
        self.status_text = None
        self._place_default()

        self.menu = tk.Menu(w, tearoff=0)
        self.menu.add_command(label="Lock in place   (Ctrl+Alt+L)", command=lambda: self.on_lock(True))
        self.menu.add_command(label="Clear", command=self.clear)
        self.menu.add_command(label="Reset position", command=self.reset_position)
        self.on_lock = lambda locked: None  # set by the App
        self._bind(w)
        self._bind(b)  # clicks between the letters land on the back layer

        self.apply()
        self.status("Starting...")

    def _bind(self, widget):
        widget.bind("<ButtonPress-1>", self._drag_start)
        widget.bind("<B1-Motion>", self._drag_move)
        widget.bind("<ButtonRelease-1>", lambda e: self._moved())
        widget.bind("<MouseWheel>", self._wheel)
        widget.bind("<Button-3>", lambda e: self.menu.tk_popup(e.x_root, e.y_root))

    # ---- settings / placement ----
    def _place_default(self):
        sw, sh = self.win.winfo_screenwidth(), self.win.winfo_screenheight()
        pos = self.cfg.get("pos")
        if pos:
            self.cx, self.bottom = int(pos[0]), int(pos[1])
        else:
            self.cx, self.bottom = sw // 2, sh - int(sh * 0.08)

    def reset_position(self):
        self.cfg["pos"] = None
        self._place_default()
        self.layout()
        self.on_change()

    def apply(self):
        c = self.cfg
        self.w = int(self.win.winfo_screenwidth() * c["width"])
        self._update_layers()
        self._redraw()

    def _font(self, lang, big, scale=1.0):
        size = max(10, int(self.cfg["font"] * scale))
        family = SCRIPT_FONTS.get(lang, "Calibri")
        return (family, size, "bold") if big else (family, max(9, int(size * 0.72)))

    def _update_layers(self):
        """Box see-through as set by the slider, text always solid. Both are taken off screen
        completely while nobody's talking or when hidden, so nothing sits over the game."""
        opacity = max(0.0, min(1.0, float(self.cfg["opacity"])))
        visible = not (self.faded or self.user_hidden or self.paused)
        locked = self.cfg["click_through"]
        game_safe(self.back, click_through=locked)
        game_safe(self.win, click_through=locked)  # its see-through text background is set by Tk
        set_window_alpha(self.back, opacity, TEXT_KEY)
        show_window(self.back, visible and opacity > 0.02)
        show_window(self.win, visible)
        if visible and not self.shown:
            keep_on_top(self.back, self.win)
        self.shown = visible

    def hide_now(self):
        """Take both layers off screen right away so they're not in a screenshot. They stay off, even
        if someone speaks, until show_again()."""
        self.paused = True
        show_window(self.back, False)
        show_window(self.win, False)
        self.shown = False

    def show_again(self):
        self.paused = False
        self.apply()

    def layout(self):
        """Box hugs the text (up to the max width) and stays anchored at its bottom-centre point."""
        self.win.update_idletasks()
        h = self.win.winfo_reqheight()
        w = min(self.w, max(120, self.win.winfo_reqwidth()))
        geometry = f"{w}x{h}+{self.cx - w // 2}+{self.bottom - h}"
        self.win.geometry(geometry)
        self.back.geometry(geometry)
        if self.plate_size != (w, h):
            from PIL import ImageTk

            # Only the plate fades. The text and speaker badges stay at full opacity.
            image = rounded_image(w, h, round(18 * self.dpi), BG, "#626d96", max(1, round(self.dpi)),
                                  ("#111a35", "#201b3a"))
            # Windows colour keys are binary. Drop faint antialiasing pixels outside the rim.
            image.putalpha(image.getchannel("A").point(lambda a: 255 if a >= 128 else 0))
            self.plate.image = ImageTk.PhotoImage(image)
            self.plate.configure(image=self.plate.image)
            self.plate_size = (w, h)

    def set_visible(self, visible):
        self.user_hidden = not visible
        self.apply()

    # ---- content ----
    def _caption_row(self, lines, gap=0, marker=None):
        """Group an utterance and its translation beside one speaker number."""
        row = self.tk.Frame(self.body, bg=self.text_bg)
        row.pack(fill="x", pady=(gap, 0))
        available = self.w - 2 * self.inset
        if marker:
            from PIL import ImageTk

            speaker, colour = marker
            side = round(self.dpi * min(42, max(24, self.cfg["font"] * 1.35)))
            pad = round(12 * self.dpi)
            badge = ImageTk.PhotoImage(rounded_image(side, side, side // 3, colour))
            tag = self.tk.Label(row, text=str(speaker + 1), image=badge, compound="center", bd=0,
                                font=("Calibri", max(10, round(side / self.dpi * .48)), "bold"),
                                fg=BG, bg=self.text_bg, padx=0, pady=0)
            tag.image = badge
            tag.pack(side="left", anchor="n", padx=(0, pad), pady=(2, 0))
            available -= side + pad
        body = self.tk.Frame(row, bg=self.text_bg)
        body.pack(side="left", fill="x", expand=True)
        for text, font, colour in lines:
            label = self.tk.Label(body, text=text, font=font, fg=colour, bg=self.text_bg, bd=0,
                                  padx=0, pady=0, wraplength=max(40, available - 4),
                                  anchor="w" if marker else "center", justify="left" if marker else "center")
            label.pack(fill="x")

    @staticmethod
    def _blend(color, amount):
        """Mix a colour toward the background (amount 0 = unchanged, 1 = background)."""
        c = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
        g = [int(BG[i:i + 2], 16) for i in (1, 3, 5)]
        return "#" + "".join(f"{round(x + (y - x) * amount):02x}" for x, y in zip(c, g))

    def _draw_line(self, ln, state, first):
        """state: 'old' (dimmed), 'new' (latest finished line) or 'live' (being spoken)."""
        orig, lang, needs = ln["orig"], ln["lang"], ln.get("needs", True)
        eng, final_eng = ln.get("eng"), ln.get("done", False)
        scale = 0.82 if state == "old" else 1.0
        gap = 0 if first else round(self.dpi * max(9, self.cfg["font"] * 0.55))
        show = self.cfg["show"]

        # colours: each voice gets its own colour once 2+ voices have been heard
        spk = ln.get("spk")
        voice = (SPEAKER_COLORS[spk % len(SPEAKER_COLORS)]
                 if spk is not None and len(self.spk_seen) > 1 and self.cfg.get("speakers", True) else None)
        main = "#ffffff"
        sub = voice or "#bcd5ff"
        if state == "live":
            main, sub = "#f1ecff", "#cfbfff"
        elif state == "old":
            main, sub = self._blend(main, .21), self._blend(sub, .13)
        eng_col = self._blend(main, .15) if eng and not final_eng else main
        marker = (spk, sub) if voice else None

        to = self._script_of(eng)
        if show == "original" or (not needs and not eng):
            lines = [(orig, self._font(lang, True, scale), main)]
        elif show == "english":
            lines = ([(eng, self._font(to, True, scale), eng_col)] if eng else
                     [(orig, self._font(lang, False, scale), sub)])
        else:
            lines = [(orig, self._font(lang, False, scale), sub),
                     (eng or "…", self._font(to, True, scale), eng_col if eng else "#adb7da")]
        self._caption_row(lines, gap, marker)

    def _script_of(self, text):
        """Font language for a translation: English, or e.g. Chinese when captioning into Chinese."""
        if not text:
            return "en"
        to = text_language(text, "en")
        if to == "zh" and self.cfg.get("target") == "zh-Hant":
            to = "yue"  # Traditional characters: Microsoft JhengHei
        return to

    def _redraw(self):
        """Batch updates: at most ~8 redraws a second (streaming text can arrive every few ms)."""
        if getattr(self, "_redraw_job", None):
            return
        wait = max(0, int((0.12 - (time.monotonic() - getattr(self, "_last_draw", 0))) * 1000))
        self._redraw_job = self.win.after(wait, self._draw_now)

    def _current(self):
        """The finished lines that belong on screen: not the ones that were there when the captions last
        went away. Those are from an earlier moment of the conversation and don't come back."""
        return [ln for ln in self.lines if not ln.get("gone")]

    def _signature(self):
        keep = int(self.cfg.get("history", 2))
        lines = tuple((ln["id"], ln["orig"], ln.get("eng"), ln.get("done"), ln.get("spk"))
                      for ln in self._current()[-keep:])
        live = self.live and (self.live.get("orig"), self.live.get("eng"))
        look = (self.cfg["font"], self.cfg["show"], self.w, keep, self.cfg.get("speakers"), len(self.spk_seen) > 1)
        return (self.status_text, lines, live, look)

    def _draw_now(self):
        self._redraw_job = None
        self._last_draw = time.monotonic()
        sig = self._signature()
        if sig == getattr(self, "_last_sig", None):
            return  # nothing visible changed - skip the repaint
        self._last_sig = sig
        for wdg in self.body.winfo_children():
            wdg.destroy()
        if self.status_text:
            text, color = self.status_text
            self._caption_row([(text, self._font("en", True), color)])
        else:
            # The line being spoken comes on top of the finished lines: when someone carries on their
            # sentence after a pause, the part before it stays up (dimmed) until the new part is finished.
            keep = max(1, int(self.cfg.get("history", 3)))
            shown = self._current()[-keep:]
            for i, ln in enumerate(shown):
                state = "new" if (i == len(shown) - 1 and not self.live) else "old"
                self._draw_line(ln, state, i == 0)
            if self.live:
                self._draw_line(self.live, "live", not shown)
        self.layout()

    def status(self, text, color="#9ad0ff"):
        self.status_text = (text, color)
        self.lines, self.live = [], None
        self._redraw()
        self._activity()

    def partial(self, text, lang, utt_id=None):
        self.status_text = None
        if self.live and self.live.get("id") == utt_id:
            self.live.update(orig=text, lang=lang)
        else:
            self.live = {"id": utt_id, "orig": text, "lang": lang, "eng": None, "needs": True}
        self._redraw()
        self._activity()

    def live_english(self, utt_id, eng):
        """Early translation of the line still being spoken."""
        if self.live and self.live.get("id") == utt_id:
            self.live["eng"] = eng
            self._redraw()

    def _find(self, line_id):
        return next((ln for ln in reversed(self.lines) if ln["id"] == line_id), None)

    def final(self, line_id, orig, lang, needs_english, spk=None):
        self.status_text = None
        early = self.live.get("eng") if self.live and self.live.get("id") == line_id else None
        if self.live and self.live.get("id") == line_id:
            self.live = None
        if spk is not None:
            self.spk_seen.add(spk)
        self.lines.append({"id": line_id, "orig": orig, "lang": lang, "eng": early if needs_english else None,
                           "done": False, "needs": needs_english, "spk": spk})
        self.lines.sort(key=lambda ln: ln["id"])  # a line confirmed late still goes in its spoken place
        del self.lines[:-8]
        self._redraw()
        self._activity()

    def refined(self, line_id, orig, lang, needs_english, spk=None):
        """The second, more careful listen came back: correct the line (or add it if it wasn't shown yet)."""
        ln = self._find(line_id)
        if not ln:
            return self.final(line_id, orig, lang, needs_english, spk)
        ln.update(orig=orig, lang=lang, needs=needs_english)
        if not needs_english:
            ln["eng"] = None
        if ln.get("gone"):
            return
        self._redraw()
        self._activity()

    def retract(self, line_id):
        """It turned out not to be speech (or the line is hidden): take it off the screen."""
        if self.live and self.live.get("id") == line_id:
            self.live = None
        self.lines = [ln for ln in self.lines if ln["id"] != line_id]
        self._redraw()

    def dropped(self, line_id):
        if self.live and self.live.get("id") == line_id:
            self.live = None
            self._redraw()

    def translating(self, line_id, eng):
        """English streaming in for a finished line."""
        ln = self._find(line_id)
        if ln and not ln["done"]:
            ln["eng"] = eng
            self._redraw()

    def translated(self, line_id, eng, fixed):
        ln = self._find(line_id)  # can land after the next line started - still shown
        if ln:
            ln.update(eng=eng, orig=fixed or ln["orig"], done=True)
            if ln.get("gone"):
                return
            self._redraw()
            self._activity()

    def clear(self):
        self.status_text = None
        self.lines, self.live = [], None
        self.spk_seen = set()
        self._redraw()

    def stopped(self):
        """Remove the overlay immediately, preserving the user's visibility preference."""
        self.clear()
        self.faded = True
        self._update_layers()

    def _activity(self):
        self.last_activity = time.monotonic()
        if self.faded:
            self.faded = False
            if getattr(self, "_redraw_job", None):  # draw the new line before the box is back on screen,
                self.win.after_cancel(self._redraw_job)  # so the old ones are never seen again
            self._draw_now()
            self._update_layers()

    def _time_on_screen(self):
        """How long the captions stay up after the last thing was said: long enough to read the newest
        line (about 12 letters, or 5 Chinese, Japanese or Korean characters, a second), at least 3
        seconds, and never more than the Hold setting (0 = they never go away)."""
        hold = float(self.cfg["hold"])
        current = self._current()
        if hold <= 0 or self.live or self.status_text or not current:
            return hold
        ln = current[-1]
        # the translation is what's read (what was said sits above it, small)
        text = ln["orig"] if self.cfg["show"] == "original" or not ln.get("eng") else ln["eng"]
        wide = len(re.findall("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text))
        return min(hold, max(3.0, 1.5 + (len(text) - wide) / 12 + wide / 5))

    def tick(self, listening):
        now = time.monotonic()
        hold = self._time_on_screen()
        # Nothing left to show (live text for a sound that turned out not to be words): no empty box
        empty = not (self.status_text or self.live or self._current())
        if not self.faded and (empty or (listening and hold > 0 and now - self.last_activity > hold)):
            self.faded = True
            self._update_layers()  # nobody's talking: take the captions off screen
            for ln in self.lines:  # ...for good: whoever speaks next starts with an empty box
                ln["gone"] = True
            self.live = None
            self._redraw()
        if self.shown:
            mine = own_window_in_front()
            if mine:  # using LiveSubs (history, settings): the captions go behind it
                if mine != self._under:
                    self._under = mine
                    keep_under(mine, self.back, self.win)
            elif self._under or now - self._last_top > 2:
                self._under, self._last_top = None, now
                keep_on_top(self.back, self.win)  # stay above games/videos without stealing focus

    # ---- mouse ----
    def flash(self, text, color="#9ad0ff"):
        """Show a short notice (e.g. 'Captions locked') then go back to the captions."""
        saved = self.status_text
        self.status_text = (text, color)
        self._redraw()
        self._activity()

        def back():
            if self.status_text == (text, color):
                self.status_text = saved
                self._redraw()

        self.win.after(1800, back)

    def _drag_start(self, e):
        self._drag = None if self.cfg["click_through"] else (e.x_root, e.y_root, self.cx, self.bottom)

    def _drag_move(self, e):
        if not getattr(self, "_drag", None):
            return  # locked
        x0, y0, cx0, b0 = self._drag
        self.cx, self.bottom = cx0 + e.x_root - x0, b0 + e.y_root - y0
        self.layout()

    def _moved(self):
        if not getattr(self, "_drag", None):
            return
        self.cfg["pos"] = [self.cx, self.bottom]
        self.on_change()

    def _wheel(self, e):
        if self.cfg["click_through"]:
            return
        self.cfg["font"] = max(10, min(72, self.cfg["font"] + (2 if e.delta > 0 else -2)))
        self.apply()
        self.on_change()


# --------------------------------------------------------------------------
# Screenshot -> translate
# --------------------------------------------------------------------------
HOTKEY_LABEL = "Ctrl+Alt+T"       # drag a box to translate (changed on the Home page; kept in settings)
HOTKEY_LOCK_LABEL = "Ctrl+Alt+L"  # lock / unlock the captions
HOTKEY_HIDE_LABEL = "Ctrl+Alt+H"  # hide / show the captions


_HOTKEY_THREAD = [0]  # id of the thread that owns the hotkeys (Windows)
WM_ESC_HOTKEY = 0x8001  # WM_APP + 1: turn the Esc hotkey on (wParam 1) or off (0)
WM_SET_KEY = 0x8002     # WM_APP + 2: use another key for dragging a box (wParam = modifiers, lParam = key)
ESC_ID = 5
KEY_MODS = {"Ctrl": 0x2, "Alt": 0x1, "Shift": 0x4, "Win": 0x8}


def parse_key(label):
    """'Ctrl+Alt+T' -> (modifiers, virtual key) for Windows, or None if it isn't a key LiveSubs can use."""
    parts = [x.strip() for x in (label or "").split("+") if x.strip()]
    if not parts:
        return None
    *mods, key = parts
    if any(m not in KEY_MODS for m in mods) or len(set(mods)) != len(mods):
        return None
    k = key.upper()
    if len(k) == 1 and (k.isascii() and k.isalnum()):
        vk = ord(k)
    elif re.fullmatch(r"F([1-9]|1[0-9]|2[0-4])", k):
        vk = 0x6F + int(k[1:])  # F1 = 0x70
    else:
        return None
    if not mods and not k.startswith("F"):
        return None  # a letter on its own would stop it being typed anywhere
    m = 0
    for x in mods:
        m |= KEY_MODS[x]
    return m, vk


def start_hotkey(callback):
    """Global hotkeys that work inside games. Calls callback("region"), callback("lock") etc. from a thread;
    callback("key_ok") or callback("key_taken") says whether the drag-a-box key could be used."""
    if sys.platform != "win32":
        return

    def run():
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        mods = 0x2 | 0x1 | 0x4000  # MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
        keys = {3: ("lock", "L", HOTKEY_LOCK_LABEL), 4: ("hide", "H", HOTKEY_HIDE_LABEL)}
        for hid, (_kind, key, label) in keys.items():
            if not user32.RegisterHotKey(None, hid, mods, ord(key)):
                log(f"Couldn't register {label} (another app is using it).")
        keys[1] = ("region", None, None)
        box = parse_key(HOTKEY_LABEL) or parse_key("Ctrl+Alt+T")
        ok = user32.RegisterHotKey(None, 1, box[0] | 0x4000, box[1])
        if not ok:
            log(f"Couldn't register {HOTKEY_LABEL} (another app is using it).")
        callback("key_ok" if ok else "key_taken")
        _HOTKEY_THREAD[0] = ctypes.windll.kernel32.GetCurrentThreadId()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312:  # WM_HOTKEY
                if msg.wParam == ESC_ID:
                    callback("escape")
                elif msg.wParam in keys:
                    callback(keys[msg.wParam][0])
            elif msg.message == WM_SET_KEY:
                user32.UnregisterHotKey(None, 1)
                if user32.RegisterHotKey(None, 1, int(msg.wParam) | 0x4000, int(msg.lParam)):
                    box = (int(msg.wParam), int(msg.lParam))
                    callback("key_ok")
                else:  # taken by another app: keep the old one
                    user32.RegisterHotKey(None, 1, box[0] | 0x4000, box[1])
                    callback("key_taken")
            elif msg.message == WM_ESC_HOTKEY:
                if msg.wParam:
                    user32.RegisterHotKey(None, ESC_ID, 0x4000, 0x1B)  # VK_ESCAPE, no modifiers
                else:
                    user32.UnregisterHotKey(None, ESC_ID)

    threading.Thread(target=run, daemon=True).start()


def set_box_hotkey(label):
    """Asks the hotkey thread to use another key for dragging a box. The answer comes back as
    "key_ok" or "key_taken". False if it couldn't even be asked."""
    key = parse_key(label)
    if sys.platform != "win32" or not _HOTKEY_THREAD[0] or not key:
        return False
    import ctypes

    return bool(ctypes.windll.user32.PostThreadMessageW(_HOTKEY_THREAD[0], WM_SET_KEY, key[0], key[1]))


def set_escape_hotkey(on):
    """Esc closes a translated screenshot while one is showing; the rest of the time the game keeps Esc."""
    if sys.platform != "win32" or not _HOTKEY_THREAD[0]:
        return
    try:
        import ctypes

        ctypes.windll.user32.PostThreadMessageW(_HOTKEY_THREAD[0], WM_ESC_HOTKEY, 1 if on else 0, 0)
    except Exception as e:
        log("Esc hotkey unavailable:", e)


def script_font(text):
    if re.search(r"[가-힯ᄀ-ᇿ]", text):
        return "Malgun Gothic"
    if re.search(r"[぀-ヿ]", text):
        return "Yu Gothic UI"
    if re.search(r"[一-鿿]", text):
        return "Microsoft YaHei UI"
    if re.search(r"[฀-๿]", text):
        return "Leelawadee UI"
    if re.search(r"[ऀ-ॿ]", text):
        return "Nirmala UI"
    return "Segoe UI"


def grab_screen():
    from PIL import ImageGrab

    if sys.platform == "win32":
        return ImageGrab.grab()
    return ImageGrab.grab(xdisplay=os.environ.get("DISPLAY"))


class Snipper:
    """Freezes the screen and lets you drag a box around the text to translate."""

    def __init__(self, root, on_done):
        import tkinter as tk
        from PIL import ImageEnhance, ImageTk

        self.on_done = on_done
        self.shot = grab_screen()
        self.win = w = tk.Toplevel(root)
        w.overrideredirect(True)
        w.attributes("-topmost", True)
        sw, sh = self.shot.size
        w.geometry(f"{sw}x{sh}+0+0")
        self.photo = ImageTk.PhotoImage(ImageEnhance.Brightness(self.shot).enhance(0.55))
        self.c = tk.Canvas(w, width=sw, height=sh, highlightthickness=0, cursor="crosshair")
        self.c.pack()
        self.c.create_image(0, 0, image=self.photo, anchor="nw")
        self.c.create_text(sw // 2, 40, text="Drag a box around the text to translate  ·  Esc to cancel",
                           fill="white", font=("Segoe UI", 16, "bold"))
        self.rect = None
        self.c.bind("<ButtonPress-1>", self._start)
        self.c.bind("<B1-Motion>", self._move)
        self.c.bind("<ButtonRelease-1>", self._end)
        w.bind("<Escape>", lambda e: self.close())
        w.bind("<Button-3>", lambda e: self.close())
        w.focus_force()

    def _start(self, e):
        self.x0, self.y0 = e.x, e.y
        self.rect = self.c.create_rectangle(e.x, e.y, e.x, e.y, outline="#4aa3ff", width=2)

    def _move(self, e):
        if self.rect:
            self.c.coords(self.rect, self.x0, self.y0, e.x, e.y)

    def _end(self, e):
        x1, y1, x2, y2 = min(self.x0, e.x), min(self.y0, e.y), max(self.x0, e.x), max(self.y0, e.y)
        if x2 - x1 > 8 and y2 - y1 > 8:
            self.on_done(self.shot.crop((x1, y1, x2, y2)), (x1, y1, x2, y2))
        self.close()

    def close(self):
        self.win.destroy()


class Cancelled(Exception):
    pass


class ScreenJob:
    """One screenshot being translated. origin = where the image sits on screen."""

    def __init__(self, image, origin):
        self.image, self.origin = image, origin
        self.cancelled = False

    def check(self, *_):
        if self.cancelled:
            raise Cancelled()


VISION_MIN_PIXELS = 1024 * 32 * 32  # Qwen3-VL places text boxes reliably from ~1,000 image tokens up
VISION_MAX_PIXELS = 1600 * 32 * 32  # ~1700x960: small game text stays readable, video memory stays modest


def vision_image(image):
    """The screenshot scaled into the size range Qwen3-VL reads best. Returns (data URI, (width, height))."""
    import base64
    import io

    from PIL import Image

    w, h = image.size
    area = w * h
    scale = 1.0
    if area > VISION_MAX_PIXELS:
        scale = (VISION_MAX_PIXELS / area) ** 0.5
    elif area < VISION_MIN_PIXELS:
        scale = min(8.0, (VISION_MIN_PIXELS / area) ** 0.5)  # small boxes: enlarge the text
    if scale != 1.0:
        image = image.resize((max(32, round(w * scale)), max(32, round(h * scale))),
                             Image.LANCZOS if scale < 1 else Image.BICUBIC)
    png = io.BytesIO()
    image.convert("RGB").save(png, "PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(png.getvalue()).decode(), image.size


def spot_text(job, status=log):
    """Every line of text in the screenshot: [{'box': (x1, y1, x2, y2) in screenshot pixels, 'text': str}]."""
    if not model_ready(VISION_MODEL):  # only needed when the text reader isn't available
        ensure_model(VISION_MODEL, status)
        job.check()
    W, H = job.image.size
    uri, (sent_w, sent_h) = vision_image(job.image)
    found = [0]

    def progress(so_far):
        job.check()
        n = so_far.count("bbox_2d")
        if n != found[0]:
            found[0] = n
            status(f"Reading text... {n} found")

    status("Reading text...")
    reply = HOST.chat(VISION_MODEL, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": uri}},
        {"type": "text", "text": SPOT_PROMPT},
    ]}], max_tokens=4000, temperature=0.1, timeout=240, status=status, on_text=progress)
    job.check()
    raw = parse_spots(reply)
    # Qwen3-VL gives positions on a 0-999 scale; fall back to pixels of the image it was sent if it didn't
    relative = all(max(s["box"]) <= 1000 for s in raw)
    sx, sy = (999, 999) if relative else (sent_w, sent_h)
    spots, seen = [], set()
    for s in raw:
        x1, y1, x2, y2 = s["box"]
        box = tuple(round(min(1.0, max(0.0, v / d)) * size)
                    for v, d, size in ((x1, sx, W), (y1, sy, H), (x2, sx, W), (y2, sy, H)))
        key = (s["text"], tuple(v // 8 for v in box))
        if box[2] - box[0] < 3 or box[3] - box[1] < 3 or key in seen:  # empty or repeated entries
            continue
        seen.add(key)
        spots.append({"box": box, "text": s["text"]})
    return spots


_NO_SPACES = re.compile(r"[　-〿぀-ヿ㐀-鿿豈-﫿＀-￯]")  # Chinese/Japanese
_SENTENCE_END = tuple("。！？!?…:：")


def _runs_on(prev, line):
    """Is `line` the next line of the same sentence as `prev` (a wrapped paragraph or two-line subtitle)?
    Kept strict so menus, lists, chat messages and bilingual subtitles stay separate."""
    ax1, ay1, ax2, ay2 = prev["box"]
    bx1, by1, bx2, by2 = line["box"]
    ha, hb = ay2 - ay1, by2 - by1
    h = (ha + hb) / 2
    a, b = prev["text"].rstrip(), line["text"].strip()
    return (max(ha, hb) <= 1.35 * min(ha, hb)                    # same text size
            and -0.25 * h <= by1 - ay2 <= 0.6 * h                 # directly underneath
            and (abs(bx1 - ax1) <= 1.2 * h or abs((bx1 + bx2) - (ax1 + ax2)) <= 3 * h)  # left- or centre-aligned
            and ax2 - ax1 >= 6 * h                                # a full line, not a short label
            and not a.endswith(_SENTENCE_END)
            and not re.match(r"\s*(\[[^\]]{1,24}\]|\S{1,24}[:：])", b)  # "[Team] name:" starts a new chat message
            and has_foreign_script(a) == has_foreign_script(b)
            and looks_english(a) == looks_english(b))  # never a foreign line + its English subtitle


def group_lines(spots):
    """Lines -> blocks to translate as one: [{'lines': [...], 'text': str, 'box': (x1, y1, x2, y2)}]."""
    blocks = []
    for s in spots:
        b = blocks[-1] if blocks else None
        if b and _runs_on(b["lines"][-1], s):
            glue = "" if _NO_SPACES.match(b["text"][-1]) and _NO_SPACES.match(s["text"][0]) else " "
            b["lines"].append(s)
            b["text"] += glue + s["text"]
            b["box"] = tuple(f(p, q) for f, p, q in zip((min, min, max, max), b["box"], s["box"]))
        else:
            blocks.append({"lines": [s], "text": s["text"], "box": s["box"]})
    return blocks


def screen_needs_translation(text, target="en"):
    if not re.search(r"[^\W\d_]", text):  # no letters: numbers, times, scores, symbols
        return False
    if target == "en":
        return not clearly_english(text)
    return not in_language(text, "", target)


def _same_text(a, b):
    def norm(s):
        return re.sub(r"[\W_]+", "", s.lower())

    return norm(a) == norm(b)


# ---- fast text reader: PaddleOCR models (via RapidOCR) on the CPU, in a helper process ----
OCR_LOG = os.path.join(APP_DIR, "text-reader.log")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")


def _ink_width(text):
    """Roughly how many character-heights wide a line of text is."""
    w = 0.0
    for ch in text:
        if re.match(r"[\u1100-\u11ff\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]", ch):
            w += 1.0
        elif ch.isspace() or ch in ".,:;!?'\"|[](){}-":
            w += 0.3
        else:
            w += 0.55
    return w


def _ocr_lines(engine, korean, img):
    """[[x1, y1, x2, y2, text, score], ...] for every line of text in an RGB array."""
    res = engine(img)
    out = []
    boxes = res.boxes if res.boxes is not None else []
    for box, text, score in zip(boxes, res.txts or (), res.scores or ()):
        xs, ys = [float(p[0]) for p in box], [float(p[1]) for p in box]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        text, score = " ".join(str(text).split()), float(score)
        # letters the main model doesn't know (Hangul) come back missing: far too little text for the box
        short = _ink_width(text) * max(1.0, y2 - y1) < 0.5 * (x2 - x1)
        if korean is not None and (score < 0.6 or short):
            crop = img[max(0, int(y1) - 2):int(y2) + 2, max(0, int(x1) - 2):int(x2) + 2]
            try:
                r = korean(crop, use_det=False, use_cls=False, use_rec=True)
            except Exception as e:
                print("Korean text reader failed:", e, file=sys.stderr, flush=True)
                r, korean = None, None
            if r is not None and r.txts:
                ktext, kscore = " ".join(str(r.txts[0]).split()), float(r.scores[0])
                if _HANGUL_RE.search(ktext) and kscore >= 0.5 and (kscore > score or short):
                    text, score = ktext, kscore
        if text and score >= 0.5:
            out.append([round(x1), round(y1), round(x2), round(y2), text, round(score, 3)])
    return out


def ocr_server():
    """--ocr-server: reads text off screenshots for the app (one JSON request per line on stdin). It's a
    separate process so its ONNX runtime never meets the copy the speech models use."""
    replies = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr  # whatever the libraries print goes to the log, not into the replies

    def send(obj):
        replies.write(json.dumps(obj, ensure_ascii=True) + "\n")
        replies.flush()

    try:
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

        base = {"Global.log_level": "error", "Global.text_score": 0.0, "Global.max_side_len": 4096,
                "Det.limit_type": "max", "Det.limit_side_len": 2560,  # only ever shrink (4K screens)
                "EngineConfig.onnxruntime.intra_op_num_threads": max(1, min(4, (os.cpu_count() or 4) // 2)),
                "EngineConfig.onnxruntime.inter_op_num_threads": 1}
        engine = RapidOCR(params=base)  # Chinese, English, Japanese and Latin-script languages
    except Exception as e:
        send({"ready": False, "error": f"{type(e).__name__}: {e}"})
        return
    korean = {}

    def load_korean():  # Hangul needs its own small model, downloaded once by RapidOCR
        try:
            reader = RapidOCR(params=dict(base, **{
                "Rec.lang_type": LangRec.KOREAN, "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE}))
            reader(np.full((48, 160, 3), 255, np.uint8), use_det=False, use_cls=False, use_rec=True)  # loads it
            korean["engine"] = reader
        except Exception as e:
            korean["error"] = f"{type(e).__name__}: {e}"
            print("Korean text reader unavailable:", korean["error"], file=sys.stderr, flush=True)

    loader = threading.Thread(target=load_korean, daemon=True)
    loader.start()
    send({"ready": True})
    for line in sys.stdin:
        try:
            req = json.loads(line)
        except ValueError:
            continue
        if req.get("cmd") == "quit":
            break
        if req.get("cmd") == "prepare":
            loader.join(timeout=600)
            send({"id": req.get("id"), "korean": "engine" in korean, "korean_error": korean.get("error")})
            continue
        try:
            t0 = time.monotonic()
            lines = _ocr_lines(engine, korean.get("engine"), np.load(req["path"]))
            send({"id": req.get("id"), "lines": lines, "ms": int((time.monotonic() - t0) * 1000)})
        except Exception as e:
            send({"id": req.get("id"), "error": f"{type(e).__name__}: {e}"})


class TextReader:
    """Reads text off screenshots in a helper process, on the CPU - about half a second, and nothing has to
    be swapped into video memory: the translating is then done by the model already loaded for captions."""

    def __init__(self):
        self.proc = None
        self.replies = queue.Queue()
        self.lock = threading.Lock()
        self.n = 0

    @staticmethod
    def installed():
        import importlib.util

        try:
            return all(importlib.util.find_spec(m) for m in ("rapidocr", "onnxruntime"))
        except Exception:
            return False

    def _pump(self, pipe, out):
        for raw in iter(pipe.readline, b""):
            out.put(raw)
        out.put(None)

    def _get(self, timeout):
        while True:
            raw = self.replies.get(timeout=timeout)
            if raw is None:
                self.proc = None
                raise RuntimeError("the text reader stopped (details in text-reader.log)")
            try:
                return json.loads(raw)
            except ValueError:
                continue  # not one of its replies

    def _start(self):
        if self.proc is not None and self.proc.poll() is None:
            return
        exe = sys.executable
        console = os.path.join(os.path.dirname(exe), "python.exe")
        if os.path.basename(exe).lower() == "pythonw.exe" and os.path.exists(console):
            exe = console  # pipes are dependable with the console Python (no window is shown)
        err = open_log(OCR_LOG)
        self.replies = queue.Queue()
        self.proc = subprocess.Popen([exe, os.path.abspath(__file__), "--ocr-server"], cwd=APP_DIR,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                     creationflags=0x08000000 if sys.platform == "win32" else 0)
        err.close()
        _kill_with_us(self.proc)
        threading.Thread(target=self._pump, args=(self.proc.stdout, self.replies), daemon=True).start()
        hello = self._get(timeout=180)
        if not hello.get("ready"):
            self.stop()
            raise RuntimeError(hello.get("error") or "the text reader didn't start")

    def start(self):
        with self.lock:
            self._start()

    def request(self, payload, timeout=60):
        with self.lock:
            self._start()
            self.n += 1
            payload = dict(payload, id=self.n)
            self.proc.stdin.write((json.dumps(payload) + "\n").encode())
            self.proc.stdin.flush()
            while True:
                msg = self._get(timeout)
                if msg.get("id") == payload["id"]:
                    break
        if msg.get("error"):
            raise RuntimeError(msg["error"])
        return msg

    def read(self, image):
        """[{'box': (x1, y1, x2, y2), 'text': str}] for every line of text in a PIL image."""
        import tempfile

        path = os.path.join(tempfile.gettempdir(), f"livesubs-screenshot-{os.getpid()}.npy")
        np.save(path, np.asarray(image.convert("RGB")))
        try:
            msg = self.request({"path": path})
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
        log(f"Text reader: {len(msg['lines'])} lines in {msg.get('ms')} ms")
        return [{"box": tuple(ln[:4]), "text": ln[4]} for ln in msg["lines"]]

    def stop(self):
        proc, self.proc = self.proc, None
        if proc is not None and proc.poll() is None:
            try:
                proc.stdin.write(b'{"cmd": "quit"}\n')
                proc.stdin.flush()
                proc.wait(timeout=3)
            except Exception:
                proc.kill()


TEXT_READER = TextReader()


def loaded_model(cfg):
    """The AI model already on the GPU (so screenshot text is translated without swapping anything in)."""
    if HOST.running():
        return HOST.key
    if cfg["translator"] != "off":
        return cfg["translator"]
    # captions aren't being translated: use any model that's already downloaded, else the one for this card
    best = best_translator(cfg)
    return next((k for k in (best, "qwen3-14b", "qwen3-8b", VISION_MODEL) if model_ready(k)), best)


def translate_screen_text(texts, cfg, job, status=log, model=VISION_MODEL):
    prompt = screen_prompt(cfg.get("target") or "en")
    topic, words = (cfg.get("topic") or "").strip(), parse_words(cfg)
    if topic:
        prompt += f"\nWhat's on screen: {topic}"
    if words:
        meanings = word_meanings(cfg)
        prompt += "\nNames and terms that may appear: " + "; ".join(
            f"{w} ({short_meaning(meanings[w])})" if w in meanings else w for w in words)
    items = "\n".join(f"{i}. {' '.join(t.split())}" for i, t in enumerate(texts, 1))
    status(f"Translating {len(texts)} line{'' if len(texts) == 1 else 's'}...")
    reply = HOST.chat(model, [{"role": "system", "content": prompt}, {"role": "user", "content": items}],
                      max_tokens=min(3000, 100 + 80 * len(texts)), temperature=0.2, timeout=180,
                      status=status, on_text=job.check)
    job.check()
    return parse_numbered(reply, len(texts))


PASTE_LIMIT = 6000  # characters translated at once on the Translate page


def translate_pasted(text, cfg, target, job, on_text, status=log, source=None):
    """Translates text pasted on the Translate page into the target language, with the model already
    loaded for captions. on_text(translation so far) is called as it comes in. Returns the translation."""
    name, short = TARGET_PROMPT_NAME.get(target, target), TARGET_SHORT.get(target, target)
    prompt = (f"You translate text the user pasted into natural {name}. Translate the meaning, the way a "
              "native speaker would say it. Keep names as names, and keep slang and tone (casual stays casual, "
              "rude stays rude, swearing stays swearing). Keep the same paragraphs, line breaks and lists. "
              f"Anything already in {short} stays as it is. Reply with only the translation: no notes, "
              "no quotes, no explanations.")
    if source:
        prompt += f"\nThe source language is {TARGET_PROMPT_NAME[source]}."
    topic, words = (cfg.get("topic") or "").strip(), parse_words(cfg)
    if topic:
        prompt += f"\nWhat it's likely about: {topic}"
    if words:
        meanings = word_meanings(cfg)
        prompt += "\nNames and terms that may appear: " + "; ".join(
            f"{w} ({short_meaning(meanings[w])})" if w in meanings else w for w in words)
    model = loaded_model(cfg)
    if not model_ready(model):
        ensure_model(model, status)
    job.check()
    status("Translating...")

    def got(so_far):
        job.check()
        on_text(_clean_pasted(so_far))

    reply = HOST.chat(model, [{"role": "system", "content": prompt}, {"role": "user", "content": text}],
                      max_tokens=min(6000, 200 + 3 * len(text)), temperature=0.2, timeout=300,
                      status=status, on_text=got)
    job.check()
    return _clean_pasted(reply), model


def _clean_pasted(reply):
    reply = re.sub(r"(?s)^\s*<think>.*?(</think>|$)", "", reply)
    return reply.strip()


def read_screenshot(job, cfg, status=log):
    """Finds the text in job.image and translates whatever isn't in the caption language.
    Returns the text blocks; the ones that got an 'eng' (translation) are painted over.
    Fast way: the text reader finds the text and the model already loaded for captions translates it.
    Fallback: Qwen3-VL reads the text (swapped into video memory for it)."""
    spots, model = None, VISION_MODEL
    if TextReader.installed():
        try:
            status("Reading text...")
            spots, model = TEXT_READER.read(job.image), loaded_model(cfg)
        except Exception as e:
            log("Fast text reader failed, using Qwen3-VL instead:", e)
    job.check()
    if spots is None:
        spots = spot_text(job, status)
    blocks = group_lines(spots)
    target = cfg.get("target") or "en"
    todo = [b for b in blocks if screen_needs_translation(b["text"], target)]
    if todo and not model_ready(model):
        ensure_model(model, status)  # e.g. the translator was switched off and nothing is downloaded
        job.check()
    if todo:
        for b, eng in zip(todo, translate_screen_text([b["text"] for b in todo], cfg, job, status, model)):
            if eng and not _same_text(eng, b["text"]):
                b["eng"] = eng
    return blocks


# ---- painting the English onto the screenshot ----
_FONTS = {}


def paint_font(size, text="", prefer=""):
    """Font for the translation painted onto screenshots. prefer="zh-Hant": Traditional Chinese glyphs."""
    if prefer == "zh-Hant" and _HAN.search(text) and not re.search(r"[가-힯぀-ヿ]", text):
        kind, files = "hant", ["msjh.ttc", "msyh.ttc", "NotoSansCJK-Medium.ttc", "NotoSansCJK-Regular.ttc"]
    elif re.search(r"[가-힯]", text):
        kind, files = "ko", ["malgun.ttf", "NotoSansCJK-Medium.ttc", "NotoSansCJK-Regular.ttc"]
    elif re.search(r"[぀-ヿ]", text):
        kind, files = "ja", ["YuGothM.ttc", "meiryo.ttc", "NotoSansCJK-Medium.ttc", "NotoSansCJK-Regular.ttc"]
    elif has_foreign_script(text):
        kind, files = "cjk", ["msyh.ttc", "NotoSansCJK-Medium.ttc", "NotoSansCJK-Regular.ttc"]
    else:
        kind, files = "latin", []
    files = files + ["seguisb.ttf", "segoeui.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"]
    key = (kind, size)
    if key not in _FONTS:
        from PIL import ImageFont

        font = None
        for name in files:
            try:
                font = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        if font is None:
            try:
                font = ImageFont.load_default(size)
            except TypeError:  # Pillow older than 10.1
                font = ImageFont.load_default()
        _FONTS[key] = font
    return _FONTS[key]


def _luminance(c):
    def lin(v):
        v = float(v) / 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(v) for v in c[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a, b):
    lo, hi = sorted((_luminance(a), _luminance(b)))
    return (hi + 0.05) / (lo + 0.05)


def _box_colours(px, box):
    """(background at the top, background at the bottom, text colour) of a box in the screenshot."""
    import numpy as np

    H, W = px.shape[:2]
    x1, y1, x2, y2 = box
    m = 3
    X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
    top = px[Y1:max(Y1 + 1, y1), X1:X2].reshape(-1, 3)
    bottom = px[min(y2, Y2 - 1):Y2, X1:X2].reshape(-1, 3)
    sides = np.concatenate([px[Y1:Y2, X1:max(X1 + 1, x1)].reshape(-1, 3),
                            px[Y1:Y2, min(x2, X2 - 1):X2].reshape(-1, 3)])
    bg = np.median(np.concatenate([top, bottom, sides]), axis=0)
    bg_top = np.median(top, axis=0) if len(top) else bg
    bg_bottom = np.median(bottom, axis=0) if len(bottom) else bg
    if np.abs(bg_top - bg_bottom).sum() < 24:  # flat background
        bg_top = bg_bottom = bg
    inner = px[y1:y2, x1:x2].reshape(-1, 3).astype(float)
    fg = None
    if len(inner):
        dist = np.abs(inner - bg).sum(axis=1)
        if dist.max() > 60:  # the strokes of the letters: the pixels furthest from the background colour
            fg = np.median(inner[dist >= 0.6 * dist.max()], axis=0)
    if fg is None or _contrast(fg, bg) < 3.0:  # keep it readable
        fg = (255, 255, 255) if _contrast((255, 255, 255), bg) >= _contrast((16, 16, 16), bg) else (16, 16, 16)
    return tuple(int(v) for v in bg_top), tuple(int(v) for v in bg_bottom), tuple(int(v) for v in fg)


_CJK_CHAR = "\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"
_WRAP_PIECE = re.compile(f"[{_CJK_CHAR}][，。、！？；：」』）】》〉…,.!?;:)\\]]*|[^{_CJK_CHAR}]+")


def _wrap_units(text):
    """(piece, space before it). Chinese/Japanese can break between any two characters, other text only
    at spaces; closing punctuation stays with the character before it."""
    return [(piece, i > 0 and j == 0)
            for i, word in enumerate(text.split()) for j, piece in enumerate(_WRAP_PIECE.findall(word))]


def _wrap(draw, text, font, width, force=False):
    """Greedy word wrap; force=True also splits words too long for a line on their own."""
    lines, cur = [], ""
    for word, space in _wrap_units(text):
        trial = (cur + (" " if space else "") + word) if cur else word
        if not cur or draw.textlength(trial, font=font) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = word
        while force and len(cur) > 1 and draw.textlength(cur, font=font) > width:
            k = len(cur) - 1
            while k > 1 and draw.textlength(cur[:k], font=font) > width:
                k -= 1
            lines.append(cur[:k])
            cur = cur[k:]
    if cur:
        lines.append(cur)
    return lines or [""]


def _fit(draw, text, box, line_h, n_lines, centred, W, H, prefer=""):
    """The biggest readable font for the English in the box. Text may spill sideways a little (to the right,
    or both ways for centred text) rather than become tiny; if nothing fits, the box grows downward.
    Returns (font, size, lines, line height, painted box)."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    s_hi = int(max(10, min(72, line_h * 0.8)))
    s_lo = int(max(10, min(s_hi, line_h * 0.5)))
    best = None
    for grow in ((1.0, 1.35, 1.7) if n_lines == 1 else (1.0, 1.15)):
        width = min(W - 4, bw * grow)
        for size in range(s_hi, s_lo - 1, -1):
            font = paint_font(size, text, prefer)
            lines = _wrap(draw, text, font, width)
            if (max(draw.textlength(ln, font=font) for ln in lines) <= width
                    and len(lines) * size * 1.2 <= bh * 1.08 + 2):
                # bigger text is better; spilling sideways or onto extra lines is worse
                score = size / line_h - (grow - 1) * 0.35 - max(0, len(lines) - n_lines) * 0.25
                if best is None or score > best[0]:
                    best = (score, size, lines)
                break
    if best:
        _, size, lines = best
    else:
        size = s_lo
        lines = _wrap(draw, text, paint_font(size, text, prefer), min(W - 4, bw * (1.7 if n_lines == 1 else 1.0)),
                      force=True)
    font, lh = paint_font(size, text, prefer), size * 1.2
    need_w = max(draw.textlength(ln, font=font) for ln in lines) + 2 * max(2, size * 0.25)
    if need_w > bw:
        left = (x1 + x2) / 2 - need_w / 2 if centred else x1
        left = max(0, min(W - need_w, left))
        x1, x2 = int(left), int(min(W, left + need_w + 1))
    need_h = len(lines) * lh + size * 0.3
    if need_h > bh:  # lengthen downward (or upward at the bottom edge)
        y2 = int(min(H, y1 + need_h + 1))
        y1 = int(max(0, y2 - need_h - 1))
    return font, size, lines, lh, (x1, y1, x2, y2)


def paint_translation(image, blocks, target="en"):
    """The screenshot with each translated block drawn over its original text, like Google Lens."""
    import numpy as np
    from PIL import Image, ImageDraw

    base = image.convert("RGB")
    px = np.asarray(base).copy()  # colours always come from the untouched screenshot
    out = base.copy()
    W, H = out.size
    draw = ImageDraw.Draw(out)
    todo = []
    for b in blocks:
        if not b.get("eng"):
            continue
        x1, y1, x2, y2 = b["box"]
        line_h = sum(ln["box"][3] - ln["box"][1] for ln in b["lines"]) / len(b["lines"])
        pad = max(2, round(line_h * 0.12))
        box = (max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad))
        top, bottom, fg = _box_colours(px, b["box"])
        centred = abs((x1 + x2) / 2 - W / 2) < W * 0.1  # subtitles, titles, dialog buttons
        font, size, lines, lh, rect = _fit(draw, b["eng"], box, line_h, len(b["lines"]), centred, W, H, target)
        todo.append((rect, top, bottom, fg, font, size, lines, lh, centred))
    # every background first, then all the text, so a box that grew never hides a neighbour's English
    for (x1, y1, x2, y2), top, bottom, *_ in todo:
        w, h = x2 - x1, y2 - y1
        if w < 1 or h < 1:
            continue
        t = np.linspace(0.0, 1.0, h)[:, None]
        rows = np.array(top, float)[None, :] * (1 - t) + np.array(bottom, float)[None, :] * t
        patch = Image.fromarray(np.repeat(rows[:, None, :], w, axis=1).round().astype(np.uint8), "RGB")
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), radius=max(1, min(6, h // 4)), fill=255)
        out.paste(patch, (x1, y1), mask)
    for (x1, y1, x2, y2), _top, _bottom, fg, font, size, lines, lh, centred in todo:
        y = y1 + ((y2 - y1) - len(lines) * lh) / 2 + lh / 2
        for ln in lines:
            if centred:
                x, anchor = (x1 + x2) / 2, "mm"
            else:
                x, anchor = x1 + max(2, size * 0.25), "lm"
            try:
                draw.text((x, y), ln, font=font, fill=fg, anchor=anchor)
            except ValueError:  # bitmap fallback font without anchor support
                draw.text((x1 + 2, y - size / 2), ln, font=font, fill=fg)
            y += lh
    return out


ACCENT = "#4aa3ff"
PANEL = "#161a20"


class LensView:
    """The screenshot shown back exactly where it was taken, with the English painted over the original
    text. Click it, press Esc or press the hotkey again to close it; right-click copies the English."""
    BORDER = 2
    STRIP = 24

    def __init__(self, root, on_close):
        import tkinter as tk

        self.root, self.on_close = root, on_close
        self.win = w = tk.Toplevel(root)
        w.overrideredirect(True)
        w.configure(bg=ACCENT)
        self.c = tk.Canvas(w, highlightthickness=0, bd=0, bg=PANEL, cursor="hand2")
        self.c.pack()
        self.c.bind("<ButtonRelease-1>", lambda e: self.close())
        self.c.bind("<Button-3>", lambda e: self.copy())
        self.is_open = False
        self.photo = None
        self.english = ""
        self.hint = None
        # created once and hidden, so showing it later never takes focus from the game. Not kept above
        # everything: switching to another window (Alt+Tab, the history) puts that window over it.
        w.geometry("1x1+-200+-200")
        game_safe(w, on_top=False)
        set_window_alpha(w, 1.0)
        show_window(w, False)

    def show(self, image, origin, hint, english=""):
        from PIL import ImageTk

        c = self.c
        c.delete("all")
        self.photo = ImageTk.PhotoImage(image)
        self.english = english
        iw, ih = image.size
        x, y = origin
        b = self.BORDER
        cw, ch = max(iw, 290), ih + self.STRIP  # wide enough for the hint underneath
        above = y + ih + b + self.STRIP > self.root.winfo_screenheight()  # no room underneath
        img_y = self.STRIP if above else 0
        self.strip_y = 0 if above else ih
        gy = y - b - (self.STRIP if above else 0)
        c.config(width=cw, height=ch)
        c.create_image(0, img_y, image=self.photo, anchor="nw")
        c.pack_configure(padx=b, pady=b)
        self.hint = None
        self.set_hint(hint)
        self.win.geometry(f"{cw + 2 * b}x{ch + 2 * b}+{x - b}+{gy}")
        if not self.is_open:
            show_window(self.win, True)
            bring_to_front(self.win)
            self.is_open = True

    def set_hint(self, text):
        c = self.c
        if self.hint is None:  # a strip under (or over) the picked box
            sy = self.strip_y
            c.create_rectangle(0, sy, int(c["width"]), sy + self.STRIP, fill=PANEL, outline="")
            self.hint = c.create_text(7, sy + self.STRIP // 2, anchor="w", fill="#cfd6e0", font=("Segoe UI", 9))
        c.itemconfigure(self.hint, text=text)

    def copy(self):
        if self.english:
            self.root.clipboard_clear()
            self.root.clipboard_append(self.english)
            self.set_hint("Copied the translation  ·  click to close")

    def close(self):
        if self.is_open:
            self.is_open = False
            show_window(self.win, False)
            self.c.delete("all")
            self.photo = None
            self.on_close()


class Toast:
    """A small note at the top of the screen ("Reading text..."). Never takes focus or clicks."""

    def __init__(self, root):
        import tkinter as tk

        self.root = root
        self.win = w = tk.Toplevel(root)
        w.overrideredirect(True)
        w.configure(bg=ACCENT)
        self.label = tk.Label(w, bg=PANEL, fg="white", font=("Segoe UI", 11, "bold"), padx=16, pady=7)
        self.label.pack(padx=1, pady=1)
        self.visible = False
        self.hide_at = None
        w.geometry("1x1+-200+-200")
        game_safe(w, click_through=True)
        set_window_alpha(w, 0.94)
        show_window(w, False)

    def show(self, text, seconds=None, color="white"):
        self.label.config(text=text, fg=color)
        self.win.update_idletasks()
        ww, wh = self.win.winfo_reqwidth(), self.win.winfo_reqheight()
        self.win.geometry(f"{ww}x{wh}+{(self.root.winfo_screenwidth() - ww) // 2}+24")
        if not self.visible:
            show_window(self.win, True)
            keep_on_top(self.win)
            self.visible = True
        self.hide_at = time.monotonic() + seconds if seconds else None

    def hide(self):
        if self.visible:
            show_window(self.win, False)
            self.visible = False
        self.hide_at = None

    def tick(self):
        if self.hide_at is not None and time.monotonic() > self.hide_at:
            self.hide()


# --------------------------------------------------------------------------
# History / chat log
# --------------------------------------------------------------------------
def format_entry(e):
    """One entry as plain text (used for the .txt log, copy and export)."""
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(e["t"]))
    if e["kind"] == "screen":
        who = "Screenshot"
    else:
        who = f"Speaker {e['spk'] + 1}" if e.get("spk") is not None else "Speaker"
        who += f" · {LANG_NAME.get(e.get('lang'), e.get('lang') or '?')}"
    out = f"[{when}] {who}\n  {e.get('orig') or ''}\n"
    if e.get("eng"):
        out += f"  → {e['eng']}\n"
    return out


def list_sessions():
    """Saved sessions, newest first."""
    try:
        names = [f[:-6] for f in os.listdir(HISTORY_DIR) if f.endswith(".jsonl")]
    except FileNotFoundError:
        return []
    return sorted(names, reverse=True)


SESSION_NAME = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}-\d{2}-\d{2}$")


def saved_sessions():
    """Every session with a chat log on disk (.jsonl and/or .txt), newest first. Only LiveSubs'
    own file names count, so nothing else in the folder is ever touched."""
    try:
        files = os.listdir(HISTORY_DIR)
    except OSError:
        return []
    names = {os.path.splitext(f)[0] for f in files if f.endswith((".jsonl", ".txt"))}
    return sorted((n for n in names if SESSION_NAME.match(n)), reverse=True)


def delete_sessions(names):
    for name in names:
        for ext in (".jsonl", ".txt"):
            try:
                os.remove(os.path.join(HISTORY_DIR, name + ext))
            except FileNotFoundError:
                pass
            except OSError as e:
                log("Couldn't delete an old chat log:", e)


def load_session(name):
    out = []
    try:
        with open(os.path.join(HISTORY_DIR, name + ".jsonl"), encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    except FileNotFoundError:
        pass
    return sorted(out, key=lambda e: e["t"])


class History:
    """Keeps every finished line and screenshot translation, and writes them to history/ (one pair
    of files per session). Only the last 2 sessions stay on disk: older chat logs delete themselves."""
    WAIT_FOR_ENGLISH = 20  # seconds to wait for a translation before logging without one

    def __init__(self, cfg):
        self.cfg = cfg
        self.session = time.strftime("%Y-%m-%d %H-%M-%S")
        self.entries = []
        self.pending = {}     # line_id -> entry still waiting for its English
        self.listeners = []   # called with the full entry list whenever it changes
        self.on_disk = False  # this session's log has been started
        self.clean_up()

    def clean_up(self):
        """Deletes the chat logs older than the last KEEP_SESSIONS sessions. This session only counts
        once something from it is saved, so the one before stays readable until then."""
        names = saved_sessions()
        keep = KEEP_SESSIONS - (1 if self.session in names else 0)
        old = [n for n in names if n != self.session][keep:]
        if old:
            delete_sessions(old)
            log(f"Deleted {len(old)} old chat log{'s' if len(old) != 1 else ''}")

    def _write(self, e):
        try:
            os.makedirs(HISTORY_DIR, exist_ok=True)
            base = os.path.join(HISTORY_DIR, self.session)
            with open(base + ".jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
            with open(base + ".txt", "a", encoding="utf-8") as f:
                f.write(format_entry(e) + "\n")
        except Exception as ex:
            log("Couldn't save history:", ex)
            return
        if e.get("audio"):
            try:
                with open(os.path.join(TRAINING_DIR, "lines.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps({k: e.get(k) for k in ("audio", "t", "spk", "lang", "heard", "other_heard",
                                                              "orig", "eng")}, ensure_ascii=False) + "\n")
            except Exception as ex:
                log("Couldn't save the line for training:", ex)
        if not self.on_disk:
            self.on_disk = True
            self.clean_up()  # this session is now one of the kept ones

    def _commit(self, e):
        self.entries.append(e)
        if len(self.entries) > 1 and self.entries[-2]["t"] > e["t"]:
            self.entries.sort(key=lambda x: x["t"])
        self._write(e)
        for fn in list(self.listeners):
            try:
                fn(self.entries)
            except Exception:
                log(traceback.format_exc())

    def line(self, line_id, orig, lang, needs_english, spk, extra=None):
        e = {"kind": "speech", "t": time.time(), "spk": spk, "lang": lang, "orig": orig, "eng": None}
        if extra and extra.get("audio"):  # what's needed to teach the AI: the sound, and both hearings
            e["audio"], e["heard"], e["other_heard"] = extra["audio"], orig, extra.get("alt")
        if needs_english:
            self.pending[line_id] = e
        else:
            self._commit(e)

    def translated(self, line_id, eng, fixed):
        e = self.pending.pop(line_id, None)
        if e:
            e["eng"], e["orig"] = eng, fixed or e["orig"]
            self._commit(e)

    def screenshot(self, orig, eng):
        if eng or orig:
            self._commit({"kind": "screen", "t": time.time(), "spk": None, "lang": None,
                          "orig": orig if orig != "(none)" else "", "eng": eng})

    def tick(self):
        now = time.time()
        for lid, e in list(self.pending.items()):
            if now - e["t"] > self.WAIT_FOR_ENGLISH:
                self._commit(self.pending.pop(lid))

    def flush(self):
        for lid in list(self.pending):
            self._commit(self.pending.pop(lid))


class HistoryWindow:
    """Browse, search, copy and export the chat log."""
    THIS = "This session"

    def __init__(self, root, history, cfg, icon=None):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.history, self.cfg = tk, history, cfg
        self.win = w = tk.Toplevel(root)
        w.title("LiveSubs  ·  Chat history")
        w.geometry("760x620")
        w.minsize(480, 300)
        if icon:
            try:
                w.iconbitmap(icon)
            except Exception:
                pass
        themed_window(w)

        ttk.Label(w, text="Chat history", font=("Trebuchet MS", 18, "bold")).pack(anchor="w", padx=16, pady=(14, 0))
        top = ttk.Frame(w, padding=(16, 12, 16, 14))
        top.pack(fill="x")
        ttk.Label(top, text="Session", style="Muted.TLabel").pack(side="left")
        self.session_cb = ttk.Combobox(top, state="readonly", width=22)
        self.session_cb.pack(side="left", padx=(6, 12))
        self.session_cb.bind("<<ComboboxSelected>>", lambda e: self.reload())
        ttk.Label(top, text="Search", style="Muted.TLabel").pack(side="left")
        self.search = tk.StringVar()
        ent = ttk.Entry(top, textvariable=self.search)
        ent.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.search.trace_add("write", lambda *a: self.render())

        mid = ttk.Frame(w, padding=(14, 0, 14, 0))
        mid.pack(fill="both", expand=True)
        self.text = tk.Text(mid, relief="flat", wrap="word", padx=16, pady=12, spacing1=2, font=("Calibri", 13),
                            cursor="arrow", highlightthickness=1)
        sb = ttk.Scrollbar(mid, command=self.text.yview, style="Thin.Vertical.TScrollbar")
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y", padx=(6, 0))
        self.text.pack(side="left", fill="both", expand=True)
        self.text.tag_configure("time", font=("Consolas", 9))
        self.text.tag_configure("who", font=("Calibri", 11, "bold"))
        self.text.tag_configure("eng", font=("Calibri", 13, "bold"), lmargin1=14, lmargin2=14, spacing3=10)
        self.text.tag_configure("screen", font=("Calibri", 11, "bold"))
        for i in range(len(SPEAKER_COLORS)):
            self.text.tag_configure(f"spk{i}", font=("Calibri", 11, "bold"))
        self._paint()
        # read-only, but text can still be selected and copied
        self.text.bind("<Key>", lambda e: None if (e.state & 0x4 and e.keysym.lower() in ("c", "a")) else "break")

        bot = ttk.Frame(w, padding=14)
        bot.pack(fill="x", side="bottom", before=mid)  # stays visible when the window is made small
        ttk.Button(bot, text="Export...", command=self.export).pack(side="right")

        self.entries, self.shown, self.sessions = [], [], None
        self.history.listeners.append(self._live)
        w.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_sessions()
        self.reload()

    def _paint(self):
        """The log's colours."""
        self.orig_colour = "#b8ddff"
        t = self.text
        t.configure(bg=UI["card"], fg=UI["text"], insertbackground=UI["text"], highlightbackground=UI["border"],
                    highlightcolor=UI["border"], selectbackground=UI["accent"], selectforeground="#ffffff")
        t.tag_configure("time", foreground=UI["faint"])
        t.tag_configure("who", foreground=UI["muted"])
        t.tag_configure("eng", foreground=UI["text"])
        t.tag_configure("screen", foreground="#d8baff")
        t.tag_configure("hit", background="#695114")
        for i, colour in enumerate(SPEAKER_COLORS):
            t.tag_configure(f"spk{i}", foreground=colour)

    # ---- data ----
    def refresh_sessions(self):
        """Updates the session list. Returns True if the session being shown was deleted
        (it switches back to this session)."""
        names = [self.THIS] + [s for s in list_sessions() if s != self.history.session]
        if names != self.sessions:
            self.sessions = names
            self.session_cb.config(values=names)
        if self.session_cb.get() not in names:
            self.session_cb.set(self.THIS)
            return True
        return False

    def reload(self):
        sel = self.session_cb.get()
        self.entries = list(self.history.entries) if sel == self.THIS else load_session(sel)
        self.render(scroll_end=True)

    def _live(self, entries):
        if self.refresh_sessions():  # an old log just deleted itself while it was being read
            self.reload()
        elif self.session_cb.get() == self.THIS:
            self.entries = list(entries)
            at_end = self.text.yview()[1] > 0.98
            self.render(scroll_end=at_end)

    def _filtered(self):
        q = self.search.get().strip().lower()
        if not q:
            return self.entries
        return [e for e in self.entries
                if q in (e.get("orig") or "").lower() or q in (e.get("eng") or "").lower()]

    # ---- drawing ----
    def render(self, scroll_end=False):
        t = self.text
        y = t.yview()[0]
        t.delete("1.0", "end")
        self.shown = self._filtered()
        multi = len({e.get("spk") for e in self.entries if e.get("spk") is not None}) > 1
        last_day = None
        for e in self.shown:
            day = time.strftime("%A %d %B %Y", time.localtime(e["t"]))
            if day != last_day:
                t.insert("end", f"{day}\n", "time")
                last_day = day
            t.insert("end", time.strftime("%H:%M:%S", time.localtime(e["t"])) + "  ", "time")
            if e["kind"] == "screen":
                t.insert("end", "SCREENSHOT\n", "screen")
            else:
                spk = e.get("spk")
                tag = f"spk{spk % len(SPEAKER_COLORS)}" if (multi and spk is not None) else "who"
                who = f"SPEAKER {spk + 1} · " if spk is not None else ""
                t.insert("end", f"{who}{LANG_NAME.get(e.get('lang'), e.get('lang') or '').upper()}\n", tag)
            if e.get("orig"):
                otag = f"orig_{e.get('lang') or 'x'}"
                t.tag_configure(otag, foreground=self.orig_colour, lmargin1=14, lmargin2=14,
                                font=(SCRIPT_FONTS.get(e.get("lang"), script_font(e["orig"])), 11))
                t.insert("end", e["orig"] + "\n", (otag,) if e.get("eng") else (otag, "eng"))
            if e.get("eng"):
                tags = ("eng",)
                if has_foreign_script(e["eng"]):  # e.g. captions translated into Chinese
                    family = script_font(e["eng"])
                    t.tag_configure(f"eng_{family}", font=(family, 12, "bold"))
                    tags = ("eng", f"eng_{family}")
                t.insert("end", e["eng"] + "\n", tags)
        q = self.search.get().strip()
        if q:
            start = "1.0"
            while True:
                pos = t.search(q, start, stopindex="end", nocase=True)
                if not pos:
                    break
                end = f"{pos}+{len(q)}c"
                t.tag_add("hit", pos, end)
                start = end
        if not self.entries:
            t.insert("end", "Nothing here yet - translated lines show up as they happen.", "time")
        if scroll_end:
            t.see("end")
        else:
            t.yview_moveto(y)

    # ---- buttons ----
    def _as_text(self):
        return "\n".join(format_entry(e) for e in self.shown)

    def export(self):
        from tkinter import filedialog

        name = self.session_cb.get()
        default = (self.history.session if name == self.THIS else name) + ".txt"
        path = filedialog.asksaveasfilename(parent=self.win, defaultextension=".txt", initialfile=default,
                                            filetypes=[("Text file", "*.txt"), ("All files", "*.*")])
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self._as_text())

    def show(self):
        self.win.deiconify()
        self.win.lift()
        if self.refresh_sessions():
            self.reload()

    def close(self):
        if self._live in self.history.listeners:
            self.history.listeners.remove(self._live)
        self.win.destroy()


# --------------------------------------------------------------------------
# Updating by itself: the newest release is fetched in the background and put in place the next time
# LiveSubs opens (or straight away, with "Restart to update"). Only the program's own files change:
# the AI models, settings, chat logs and saved sounds aren't in the download, so they're never touched.
# Each release on GitHub has update.json (its version, and the size and SHA-256 of LiveSubs.zip),
# LiveSubs.zip (the program's files) and LiveSubs.exe (to install it). See setup/make_release.py.
# --------------------------------------------------------------------------
VERSION = "1.3.0"  # set by the release workflow (.github/workflows/release.yml)
UPDATE_REPO = "ssw236/LiveSubs"
UPDATE_DIR = os.path.join(APP_DIR, "update")
UPDATE_INFO = f"https://github.com/{UPDATE_REPO}/releases/latest/download/update.json"
UPDATE_ZIP = "https://github.com/" + UPDATE_REPO + "/releases/download/v{version}/LiveSubs.zip"


def _update_path(*parts):
    return os.path.join(UPDATE_DIR, *parts)


def update_blocked():
    """Why this folder isn't updated by LiveSubs itself, or ''."""
    if os.path.isdir(os.path.join(APP_DIR, ".git")):
        return "This folder is kept up to date with git"
    return ""


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(path + ".tmp", path)


def _file_hash(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def version_tuple(v):
    """'1.4.0' or 'v1.4.0' -> (1, 4, 0), for comparing versions."""
    return tuple(int(x) for x in re.findall(r"\d+", str(v))[:3]) or (0,)


def newest_release(timeout=10):
    """What the newest release's update.json says: its version and its LiveSubs.zip's size and SHA-256."""
    req = urllib.request.Request(UPDATE_INFO, headers={"User-Agent": "LiveSubs-updater"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        info = json.loads(r.read(100_000).decode("utf-8-sig"))
    z = info.get("zip") or {}
    if not re.fullmatch(r"\d+\.\d+\.\d+", str(info.get("version", ""))) \
            or not re.fullmatch(r"[0-9a-f]{64}", str(z.get("sha256", ""))):
        raise RuntimeError("the release's update.json wasn't as expected")
    return info


def check_for_update():
    """Looks for a newer release and, if there is one, downloads the files that changed and keeps them
    ready in the update folder. Returns 'up to date', 'ready' or a reason it couldn't check."""
    import hashlib
    import shutil
    import zipfile

    why = update_blocked()
    if why:
        return why
    info = newest_release()
    new = info["version"]
    if version_tuple(new) <= version_tuple(VERSION):
        return "up to date"
    if _read_json(_update_path("ready.json")).get("version") == new:
        return "ready"
    staged = _update_path("staged")
    shutil.rmtree(staged, ignore_errors=True)
    try:
        os.remove(_update_path("ready.json"))
    except OSError:
        pass
    os.makedirs(UPDATE_DIR, exist_ok=True)
    zpath = _update_path("download.zip")
    download(UPDATE_ZIP.format(version=new), zpath, lambda s: None, "the update")
    changed = []
    try:
        if os.path.getsize(zpath) != int(info["zip"].get("size", -1)) or _file_hash(zpath) != info["zip"]["sha256"]:
            raise RuntimeError("the download didn't match the release - it'll be tried again later")
        with zipfile.ZipFile(zpath) as z:
            for item in z.infolist():
                name = item.filename.replace("\\", "/")
                if item.is_dir() or "/" not in name:
                    continue
                rel = name.split("/", 1)[1]  # inside "LiveSubs/"
                parts = rel.split("/")
                if not rel or rel.startswith("/") or ".." in parts or ":" in rel:
                    continue  # never anything outside the LiveSubs folder
                data = z.read(item)
                mine = os.path.join(APP_DIR, *parts)
                if os.path.isfile(mine) and _file_hash(mine) == hashlib.sha256(data).hexdigest():
                    continue
                out = os.path.join(staged, *parts)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with open(out, "wb") as f:
                    f.write(data)
                changed.append(rel)
    finally:
        try:
            os.remove(zpath)
        except OSError:
            pass
    if not changed:  # the files are already the newest ones
        shutil.rmtree(staged, ignore_errors=True)
        return "up to date"
    _write_json(_update_path("ready.json"), {"version": new, "files": changed,
                                             "setup": "requirements.txt" in changed,
                                             "when": time.strftime("%Y-%m-%d %H:%M")})
    log(f"Updater: version {new}: {len(changed)} changed file(s) downloaded ({', '.join(changed[:6])}); "
        "used next time LiveSubs opens")
    return "ready"


def update_ready():
    return bool(_read_json(_update_path("ready.json")).get("files")) and not update_blocked()


def apply_update():
    """Puts a downloaded update in place. Returns 'restart', 'setup' (new parts to install first) or ''."""
    import shutil

    ready = _read_json(_update_path("ready.json"))
    if not ready.get("files") or update_blocked():
        return ""
    staged = _update_path("staged")
    failed = []
    for rel in ready["files"]:
        src, dst = os.path.join(staged, *rel.split("/")), os.path.join(APP_DIR, *rel.split("/"))
        if not os.path.isfile(src):
            continue
        try:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst + ".new")
            os.replace(dst + ".new", dst)
        except OSError as e:
            failed.append(rel)
            log(f"Updater: couldn't replace {rel}: {e}")
            try:
                os.remove(dst + ".new")
            except OSError:
                pass
    if failed:  # tried again next time
        return ""
    try:
        os.remove(_update_path("ready.json"))
    except OSError:
        pass
    shutil.rmtree(staged, ignore_errors=True)
    log(f"Updater: {len(ready['files'])} file(s) updated")
    return "setup" if ready.get("setup") else "restart"


def restart_livesubs(how="restart"):
    """Opens LiveSubs again (this copy then closes). 'setup': LiveSubs.exe installs the new parts first."""
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    exe = os.path.join(APP_DIR, "LiveSubs.exe")
    if how == "setup" and os.path.isfile(exe):
        log("Updater: this version needs new parts, so setup runs now")
        subprocess.Popen([exe, "--setup-only"], cwd=APP_DIR, creationflags=flags)
        return
    log("Updater: restarting into the new version")
    subprocess.Popen([sys.executable, os.path.abspath(sys.argv[0])] + sys.argv[1:], cwd=APP_DIR)


# --------------------------------------------------------------------------
# Shared surface, text and control colours
# --------------------------------------------------------------------------
THEMES = {
    "twilight": {
        "bg": "#10142c", "rail": (12, 17, 40, 156), "card": "#191e38", "card2": "#2a3152",
        "field": "#181e39", "border": "#465077", "divider": (206, 222, 255, 37),
        "text": "#fafaff", "muted": "#d1d9f5", "faint": "#b4bedf",
        "accent": "#525be2", "accent_hi": "#737afa", "accent_text": "#c5ceff",
        "primary": "#5963ee", "primary_hi": "#6975ff", "ink": "#ffffff",
        "hover": "#3a4166", "off": "#545d80", "off_knob": "#e2e6fa",
        "dis": "#414966",
        "card_fill": (17, 22, 48, 140), "card_edge": (220, 230, 255, 55),
        "nav_pick": (126, 132, 255, 74), "nav_hover": (204, 214, 255, 26),
        "head": ((20, 25, 58, 170), (32, 26, 74, 65)), "scroll": "#48527a", "scroll_hi": "#64709a",
        "wave": ("#96e4ff", "#acccff", "#c3bcff", "#e8baff"),
        "live": "#5ce4af", "dark_title": 1,
    },
}
UI = dict(THEMES["twilight"], name="twilight")


def use_theme(name="twilight"):
    """Sets the colours every window is drawn with."""
    UI.clear()
    UI.update(THEMES[name])
    UI["name"] = name
    return name


UI_FONT, UI_BOLD = ("Calibri", 12), ("Calibri", 12, "bold")
UI_SMALL, UI_H2 = ("Calibri", 11), ("Calibri", 14, "bold")
UI_TITLE = ("Trebuchet MS", 21, "bold")


def themed_window(win):
    """Title bar (Windows 10/11) and background in the theme's colours; returns the background colour."""
    win.configure(bg=UI["bg"])
    if sys.platform == "win32":
        try:
            import ctypes

            win.update_idletasks()
            hwnd = ctypes.windll.user32.GetParent(win.winfo_id()) or int(win.wm_frame(), 16)
            on = ctypes.c_int(UI["dark_title"])
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(on), 4)
            for attr, colour in ((35, UI["bg"]), (34, UI["bg"]), (36, UI["text"])):  # CAPTION, BORDER, TEXT colours
                cr, cg, cb = _rgb(colour)
                ref = ctypes.c_uint(cr | (cg << 8) | (cb << 16))
                ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(ref), 4)
            # NOSIZE | NOMOVE | NOZORDER | NOACTIVATE | FRAMECHANGED: draw the title bar again now
            ctypes.windll.user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020)
        except Exception:
            pass
    return UI["bg"]


def setup_theme(root):
    """Styles for every ttk widget, in the current colours. Call again to recolour them."""
    from tkinter import ttk

    bg = themed_window(root)
    s = ttk.Style(root)
    s.theme_use("clam")
    c = UI
    root.option_add("*TCombobox*Listbox.background", c["card2"])
    root.option_add("*TCombobox*Listbox.foreground", c["text"])
    root.option_add("*TCombobox*Listbox.selectBackground", c["accent"])
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
    root.option_add("*TCombobox*Listbox.font", UI_FONT)
    root.option_add("*TCombobox*Listbox.relief", "flat")
    root.option_add("*TCombobox*Listbox.borderWidth", 0)
    edges = dict(bordercolor=c["border"], lightcolor=c["border"], darkcolor=c["border"])
    s.configure(".", background=bg, foreground=c["text"], font=UI_FONT, troughcolor=c["field"],
                focuscolor=c["accent"], selectbackground=c["accent"], selectforeground="#ffffff",
                insertcolor=c["text"], **edges)
    s.configure("TFrame", background=bg)
    s.configure("Card.TFrame", background=c["card"], relief="solid", borderwidth=1, **edges)
    s.configure("Plain.TFrame", background=c["card"], borderwidth=0)
    for name, back in (("", bg), ("Card.", c["card"])):
        s.configure(f"{name}TLabel", background=back, foreground=c["text"])
        s.configure(f"{name}Muted.TLabel", background=back, foreground=c["muted"])
        s.configure(f"{name}Faint.TLabel", background=back, foreground=c["faint"], font=UI_SMALL)
        s.configure(f"{name}TCheckbutton", background=back, foreground=c["text"],
                    indicatorbackground=c["field"], indicatorforeground="#ffffff", indicatormargin=(0, 0, 8, 0),
                    upperbordercolor=c["border"], lowerbordercolor=c["border"])
        s.map(f"{name}TCheckbutton", background=[("active", back)],
              indicatorbackground=[("selected", c["accent"]), ("active", c["hover"])],
              foreground=[("disabled", c["faint"])])
    s.configure("TButton", background=c["card2"], foreground=c["text"], padding=(12, 6), relief="flat", **edges)
    s.map("TButton", background=[("disabled", c["card"]), ("pressed", c["accent"]), ("active", c["hover"])],
          foreground=[("disabled", c["faint"])])
    s.configure("Primary.TButton", background=c["accent"], foreground="#ffffff", bordercolor=c["accent"],
                lightcolor=c["accent"], darkcolor=c["accent"])
    s.map("Primary.TButton", background=[("pressed", c["accent"]), ("active", c["accent_hi"])])
    field = dict(fieldbackground=c["field"], foreground=c["text"], background=c["card2"],
                 arrowcolor=c["muted"], insertcolor=c["text"], padding=(8, 5), **edges)
    s.configure("TCombobox", **field)
    s.configure("TCombobox", background=c["field"], arrowsize=13)
    s.configure("TEntry", **field)
    # inside the rounded fields the panel draws: no box of their own
    flat = dict(bordercolor=c["field"], lightcolor=c["field"], darkcolor=c["field"], background=c["field"],
                fieldbackground=c["field"], foreground=c["text"], arrowcolor=c["muted"], insertcolor=c["text"],
                padding=(4, 2), arrowsize=13)
    s.configure("Field.TCombobox", **flat)
    s.configure("Field.TEntry", **flat)
    s.map("Field.TEntry", bordercolor=[("focus", c["field"])], lightcolor=[("focus", c["field"])],
          darkcolor=[("focus", c["field"])])
    s.map("Field.TCombobox", bordercolor=[("focus", c["field"])], lightcolor=[("focus", c["field"])],
          darkcolor=[("focus", c["field"])])
    for name in ("TCombobox", "Field.TCombobox"):
        s.map(name, fieldbackground=[("disabled", c["field"] if name.startswith("Field") else c["card"]),
                                     ("readonly", c["field"])],
              foreground=[("disabled", c["faint"])],
              background=[("active", c["field"] if name.startswith("Field") else c["hover"])],
              selectbackground=[("readonly", c["field"])], selectforeground=[("readonly", c["text"])],
              arrowcolor=[("disabled", c["faint"]), ("active", c["text"])])
    s.configure("TScrollbar", background=c["card2"], troughcolor=c["card"], arrowcolor=c["muted"], **edges)
    s.configure("Treeview", background=c["field"], fieldbackground=c["field"], foreground=c["text"],
                rowheight=28, borderwidth=0)
    s.map("Treeview", background=[("selected", c["accent"])], foreground=[("selected", "#ffffff")])
    s.configure("Treeview.Heading", background=c["card2"], foreground=c["muted"], relief="flat",
                font=UI_BOLD, padding=(6, 5))
    s.map("Treeview.Heading", background=[("active", c["hover"])])
    s.configure("Field.Treeview", background=c["field"], fieldbackground=c["field"], foreground=c["text"],
                rowheight=30, borderwidth=0, bordercolor=c["field"], lightcolor=c["field"], darkcolor=c["field"])
    s.configure("Field.Treeview.Heading", background=c["field"], foreground=c["faint"], relief="flat",
                font=UI_SMALL, padding=(6, 4), bordercolor=c["field"], lightcolor=c["field"], darkcolor=c["field"])
    s.map("Field.Treeview.Heading", background=[("active", c["field"])])
    s.layout("Field.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
    s.layout("Thin.Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
        ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
    s.configure("Thin.Vertical.TScrollbar", troughcolor=c["field"], background=c["scroll"], arrowsize=8,
                bordercolor=c["field"], lightcolor=c["scroll"], darkcolor=c["scroll"], gripcount=0)
    s.map("Thin.Vertical.TScrollbar", background=[("active", c["scroll_hi"])])
    s.configure("TLabelframe", background=c["card"], relief="solid", borderwidth=1, **edges)
    s.configure("TLabelframe.Label", background=c["card"], foreground=c["muted"], font=UI_BOLD)
    s.configure("TSeparator", background=c["border"])
    return bg


def text_box(parent, **kw):
    """A multi-line text box in the dark style."""
    import tkinter as tk

    return tk.Text(parent, bg=UI["field"], fg=UI["text"], insertbackground=UI["text"], relief="flat",
                   highlightthickness=1, highlightbackground=UI["border"], highlightcolor=UI["accent"],
                   selectbackground=UI["accent"], font=UI_FONT, padx=6, pady=4, **kw)


def _rgb(color):
    color = color.lstrip("#")
    return tuple(int(color[i:i + 2], 16) for i in (0, 2, 4))


def _rgba(color):
    return (*_rgb(color), 255) if isinstance(color, str) else tuple(color)


def _round_masks(w, h, r, line):
    """The shape of a rounded box and its outline ring, as greyscale masks with smooth corners. Only a small
    box is drawn (4x bigger, then shrunk); its straight middle is stretched to size, so big boxes are quick."""
    from PIL import Image, ImageDraw

    k = 4
    r = max(0, min(r, w // 2, h // 2))

    def draw(bw, bh):
        shape, ring = Image.new("L", (bw * k, bh * k), 0), Image.new("L", (bw * k, bh * k), 0)
        box = (0, 0, bw * k - 1, bh * k - 1)
        ImageDraw.Draw(shape).rounded_rectangle(box, r * k, fill=255)
        if line:
            ImageDraw.Draw(ring).rounded_rectangle(box, r * k, outline=255, width=line * k)
        return shape.resize((bw, bh), Image.LANCZOS), ring.resize((bw, bh), Image.LANCZOS)

    c = max(r, line) + 4  # the corner part, kept as drawn
    n = 2 * c + 2
    if w < n or h < n:
        return draw(w, h)

    def stretch(small):
        out = Image.new("L", (w, h), small.getpixel((n // 2, n // 2)))
        near = Image.NEAREST
        out.paste(small.crop((c, 0, n - c, c)).resize((w - 2 * c, c), near), (c, 0))
        out.paste(small.crop((c, n - c, n - c, n)).resize((w - 2 * c, c), near), (c, h - c))
        out.paste(small.crop((0, c, c, n - c)).resize((c, h - 2 * c), near), (0, c))
        out.paste(small.crop((n - c, c, n, n - c)).resize((c, h - 2 * c), near), (w - c, c))
        for sx, sy, dx, dy in ((0, 0, 0, 0), (n - c, 0, w - c, 0), (0, n - c, 0, h - c), (n - c, n - c, w - c, h - c)):
            out.paste(small.crop((sx, sy, sx + c, sy + c)), (dx, dy))
        return out

    shape, ring = draw(n, n)
    return stretch(shape), stretch(ring)


def rounded_image(w, h, r, fill, outline=None, line=1, gradient=None):
    """A smooth-edged rounded box as a PIL image. fill/outline: '#rrggbb' or (r, g, b, a);
    gradient: (left colour, right colour) instead of fill."""
    from PIL import Image, ImageChops

    w, h = max(1, int(w)), max(1, int(h))
    shape, ring = _round_masks(w, h, int(r), line if outline else 0)
    if gradient:
        ramp = Image.linear_gradient("L").transpose(Image.ROTATE_90).resize((w, h))
        body = Image.composite(Image.new("RGBA", (w, h), _rgba(gradient[1])),
                               Image.new("RGBA", (w, h), _rgba(gradient[0])), ramp)
    else:
        body = Image.new("RGBA", (w, h), _rgba(fill))
    body.putalpha(ImageChops.multiply(body.getchannel("A"), shape))
    if outline:
        oc = _rgba(outline)
        edge = Image.new("RGBA", (w, h), oc)
        edge.putalpha(ImageChops.multiply(ring, Image.new("L", (w, h), oc[3])))
        body = Image.alpha_composite(body, edge)
    return body


def _smooth(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def backdrop_image(w, h):
    """The window's background: a drawn landscape - mountains under a starry sky with a crescent moon."""
    import random

    from PIL import Image, ImageDraw, ImageFilter

    rnd = random.Random(11)
    # Limit the working arrays on high-DPI screens. Controls still use native pixels.
    size = w, h
    scale = min(1.0, 1640 / w, 1120 / h)
    w, h = max(2, round(w * scale)), max(2, round(h * scale))
    S = min(w, h) / 664
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = xx / w, yy / h
    # Violet twilight over the pass, with cooler light at the western edge.
    img = np.empty((h, w, 3), np.float32)
    img[:] = _rgb("#090f2a")
    img += np.exp(-((y - .37) / .24) ** 2)[..., None] * np.array([62, 64, 125], np.float32)
    img += np.exp(-((x - .72) / .27) ** 2 - ((y - .32) / .13) ** 2)[..., None] * np.array([100, 33, 48], np.float32)
    img += np.exp(-((x - .2) / .26) ** 2 - ((y - .23) / .19) ** 2)[..., None] * np.array([3, 43, 60], np.float32)
    del x, y

    def over(colour, alpha, box=None):
        """Lays a colour over the picture, as strong as alpha (0-1, an array the size of box)."""
        c = np.array(_rgb(colour) if isinstance(colour, str) else colour, np.float32)
        x0, y0, x1, y1 = box or (0, 0, w, h)
        a = alpha[..., None] if np.ndim(alpha) else alpha
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + c * a

    def window(cx, cy, r):
        x0, y0 = max(0, int(cx - r)), max(0, int(cy - r))
        x1, y1 = min(w, int(cx + r) + 2), min(h, int(cy + r) + 2)
        return (x0, y0, x1, y1), xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy

    ox, oy = 0.564 * w, 0.06 * h
    # a faint band of the Milky Way, across from bottom left to top right
    band = np.abs((yy / h - 0.40) + (xx / w) * 0.44) / 0.16
    noise = Image.fromarray(np.random.default_rng(11).integers(0, 256, (56, 84), dtype=np.uint8))
    noise = noise.filter(ImageFilter.GaussianBlur(2))
    cloudy = np.array(noise.resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(6 * S)),
                      np.float32) / 255
    cloudy = (cloudy - cloudy.min()) / max(1e-6, np.ptp(cloudy))
    over("#7c6fd6", np.exp(-band ** 2) * (0.10 + 0.16 * cloudy) * _smooth(0.75, 0.2, yy / h))
    # stars: soft points, a few with rays; more of them higher up
    for _ in range(370):
        x, y = rnd.random() * w, (rnd.random() ** 1.6) * h * 0.66
        if (0.24 * w < x < 0.44 * w and y < 0.12 * h) or math.hypot(x - ox, y - oy) < 21 * S:
            continue
        big = rnd.random() < 0.06
        s = (0.34 + rnd.random() * 0.49) * (1.6 if big else 1.0) * max(1.0, S)
        b = (0.35 + rnd.random() * 0.55) * (1.0 if big else 0.85) * (1 - 0.6 * y / (h * 0.66))
        tint = rnd.choice(("#ffffff", "#ffffff", "#dfe6ff", "#fff1dc", "#e6dcff"))
        if (x > .63 * w and .03 * h < y < .105 * h) or (x < .49 * w and y > .13 * h):
            continue
        r = 14 * S if big else 4 * s
        box, dx, dy = window(x, y, r)
        a = b * np.exp(-(dx * dx + dy * dy) / (2 * s * s))
        if big:  # a little sparkle
            a += 0.35 * b * np.exp(-np.abs(dx) / (4.5 * S)) * np.exp(-dy * dy / 0.35)
            a += 0.35 * b * np.exp(-np.abs(dy) / (4.5 * S)) * np.exp(-dx * dx / 0.35)
            a += 0.18 * b * np.exp(-(dx * dx + dy * dy) / (2 * (3.2 * s) ** 2))
        over(tint, np.clip(a, 0, 1), box)
    # the moon: a halo, then a crescent with the rest of it just showing
    R = 13 * S
    box, dx, dy = window(ox, oy, R * 9)
    d = np.sqrt(dx * dx + dy * dy)
    over("#8c82ff", 0.22 * np.exp(-np.maximum(0, d - R) / (2.2 * R)) * _smooth(R * 9, R * 3, d), box)
    over("#cfc8ff", 0.18 * np.exp(-np.maximum(0, d - R) / (0.7 * R)), box)
    disc = _smooth(R + 0.7, R - 0.7, d)
    over("#aeb3e6", 0.16 * disc, box)  # the dark part, faintly lit
    sx, sy = dx - 0.42 * R, dy + 0.2 * R  # the shadow that makes the crescent
    shadow = _smooth(R * 0.92 - 0.8, R * 0.92 + 0.8, np.sqrt(sx * sx + sy * sy))
    shade = 0.88 + 0.12 * _smooth(-R, R, -dx - dy)  # a touch brighter towards the lit edge
    over("#f6f3ff", disc * shadow * shade, box)
    sky = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").convert("RGBA")

    del img, cloudy, band, xx, yy

    # Six overlapping ridges. The pass sits behind the waveform on Home.
    layers = (
        ("#7974be", (.37, .25, .35, .29, .40, .32, .19, .34, .28, .36, .26)),
        ("#494f95", (.35, .44, .30, .40, .35, .31, .36, .39, .34, .29, .38)),
        ("#2d3878", (.49, .34, .44, .51, .38, .48, .42, .52, .43, .37, .29)),
        ("#232859", (.45, .57, .54, .45, .59, .66, .53, .49, .62, .50, .47)),
        ("#151c41", (.73, .59, .60, .73, .67, .75, .79, .65, .64, .72, .58)),
        ("#0b1129", (.76, .83, .89, .85, .79, .88, .95, .89, .82, .85, .74)),
    )
    xs = np.linspace(0, 1, w * 2)
    for i, (colour, peaks) in enumerate(layers):
        knots = np.linspace(0, 1, len(peaks))
        knots[1:-1] += [rnd.uniform(-.03, .03) for _ in peaks[1:-1]]
        ridge = np.interp(xs, knots, peaks)
        for n in (40, 100, 230, 520):
            noise = [rnd.uniform(-1, 1) for _ in range(n)]
            ridge += np.interp(xs, np.linspace(0, 1, n), noise) * .65 / n
        mask = Image.new("L", (w * 2, h * 2))
        pts = list(zip(range(w * 2), (ridge * (h * 2)).astype(int).tolist()))
        draw = ImageDraw.Draw(mask)
        draw.polygon(pts + [(w * 2, h * 2), (0, h * 2)], fill=255)
        if i >= 4:
            # A distant tree line breaks up the two nearest silhouettes.
            for x, y in pts[::3]:
                tree = rnd.uniform(4, 21) * S * (i - 3)
                for level in (0, .25, .5):
                    radius = (.09 + .14 * level) * tree
                    base = y - tree * (.5 - level)
                    draw.polygon([(x, base - tree / 2), (x - radius, base + 2), (x + radius, base + 2)], fill=255)
        mask = mask.resize((w, h), Image.LANCZOS)
        # Mist in the valley and a thin illuminated edge on the moonlit slopes.
        mist = _smooth(min(peaks), max(peaks) + .05, np.linspace(0, 1, h)) * (1 - i / 5)
        shades = np.array(_rgb(colour)) + mist[:, None] * np.array([39, 38, 68])
        hill = Image.fromarray(shades.astype(np.uint8)[:, None, :]).resize((w, h))
        if i < 3:
            # A shifted silhouette reveals the ridgeline without vertical bands.
            shift = round(S * (10 - i * 2))
            shadow = Image.new("L", (w, h), 255)
            centre = round(ox)
            shadow.paste(mask.crop((shift, 0, centre + shift, h)), (0, 0))
            shadow.paste(mask.crop((centre - shift, 0, w - shift, h)), (centre, 0))
            glow = shadow.filter(ImageFilter.GaussianBlur(1.3 * S)).point(lambda v: (255 - v) // 4)
            hill.paste("#dfd7ff", (0, 0, w, h), glow)
        sky.paste(hill, (0, 0), mask)
    return sky.resize(size, Image.LANCZOS) if size != sky.size else sky


PANELS = []  # every Panel on screen, so new colours can be put on all of them at once
_ROLES = ("text", "muted", "faint", "accent")


def _icon_font():
    import tkinter.font as tkfont

    names = set(tkfont.families())
    return next((f for f in ("Segoe Fluent Icons", "Segoe MDL2 Assets") if f in names), "Segoe UI Symbol")


class Panel:
    """A window drawn on one canvas: a background of cards and fields, with text and
    controls on top. It can hold pages, only one shown at a time, and can take new colours in place.
    Sizes are given at 100% and grown for the screen's scaling."""

    def __init__(self, root):
        import tkinter as tk
        import tkinter.font as tkfont

        self.tk, self.tkfont = tk, tkfont
        self.S = max(1.0, root.winfo_fpixels("1i") / 96.0)
        self.c = tk.Canvas(root, highlightthickness=0, bd=0, bg=UI["bg"])
        self.shapes = []   # on the background: (page, kind, x, y, w, h, radius, fill, edge, gradient) - colour keys
        self.texts = []    # (canvas item, colour key or None)
        self.combos = []
        self.photos = []
        self._fonts = {}
        self._heading_shadows = []
        self._backs = {}   # (theme, page) -> background picture
        self.group = None  # the page being built (None: on every page)
        self.pages, self.page, self.on_page = [], None, None
        self.size = (1, 1)
        self.bg = None
        PANELS.append(self)
        self.c.bind("<Destroy>", lambda e: e.widget is self.c and self in PANELS and PANELS.remove(self))

    def p(self, v):
        return int(round(v * self.S))

    def photo(self, pil):
        from PIL import ImageTk

        ph = ImageTk.PhotoImage(pil)
        self.photos.append(ph)
        return ph

    def font(self, spec):
        if spec not in self._fonts:
            self._fonts[spec] = self.tkfont.Font(font=spec)
        return self._fonts[spec]

    def fit(self, text, spec, width):
        """text, cut short with … so it fits in `width` (at 100%)."""
        f, limit = self.font(spec), self.p(width)
        if f.measure(text) <= limit:
            return text
        while text and f.measure(text + "…") > limit:
            text = text[:-1]
        return text.rstrip() + "…"

    def text(self, x, y, text="", var=None, font=UI_FONT, fill=None, anchor="w", width=None, fit=None):
        role = "text" if fill is None else next((k for k in _ROLES if UI.get(k) == fill), None)
        item = self.c.create_text(self.p(x), self.p(y), text=text, font=font, fill=fill or UI["text"],
                                  anchor=anchor, width=self.p(width) if width else 0)
        self.texts.append((item, role))
        if var is not None:
            def update(*_):
                t = var.get()
                try:
                    self.c.itemconfig(item, text=self.fit(t, font, fit) if fit else t)
                except Exception:  # the window was closed
                    pass
            var.trace_add("write", update)
            update()
        return item

    def height(self, item):
        box = self.c.bbox(item)
        return (box[3] - box[1]) / self.S if box else 0

    def right(self, item):
        """Where a text ends, at 100%."""
        return self.c.bbox(item)[2] / self.S

    # ---- what goes on the background picture ----
    def card(self, x, y, w, h, gradient=None):
        self.shapes.append((self.group, 0, x, y, w, h, 18, "card_fill", "card_edge", "head" if gradient else None))

    def field(self, x, y, w, h=34):
        self.shapes.append((self.group, 1, x, y, w, h, 8, "field", "border", None))

    def line(self, x, y, w):
        self.shapes.append((self.group, 1, x, y, w, 1, 0, "divider", None, None))

    def tile(self, x, y, s, glyph, size=12, colour=None):
        self.text(x + s / 2, y + s / 2, glyph, font=(_icon_font(), size),
                  fill=colour or (UI["accent_text"] if size > 12 else UI["muted"]), anchor="center")

    def chip(self, x, y, text):
        """A small key name in a box, like Ctrl+Alt+T; x is where it ends. Returns where it starts."""
        f = ("Calibri", 10, "bold")
        w = self.font(f).measure(text) / self.S + 16
        self.shapes.append((self.group, 1, x - w, y - 11, w, 22, 6, "field", "border", None))
        self.text(x - w / 2, y, text, font=f, fill=UI["muted"], anchor="center")
        return x - w

    def hitbox(self, x, y, w, h, tag):
        """An invisible area that takes clicks (an empty canvas rectangle only takes them on its edge)."""
        from PIL import Image

        item = self.c.create_image(self.p(x), self.p(y), anchor="nw", tags=tag,
                                   image=self.photo(Image.new("RGBA", (max(1, self.p(w)), max(1, self.p(h))))))
        self.c.tag_lower(item)
        return item

    # ---- real widgets placed on the canvas ----
    def place(self, widget, x, y, w, h):
        self.c.create_window(self.p(x), self.p(y), window=widget, anchor="nw", width=self.p(w), height=self.p(h))

    def combobox(self, parent, x, y, w, values, extra_list_width=0):
        ttk = __import__("tkinter.ttk", fromlist=["ttk"])
        self.field(x, y, w)
        style = "Field.TCombobox"
        if extra_list_width:  # the list that drops down is wider than the box, for long choices
            style = f"Wide{extra_list_width}.Field.TCombobox"
            ttk.Style().configure(style, postoffset=(0, 0, self.p(extra_list_width), 0))
        cb = ttk.Combobox(parent, values=values, state="readonly", style=style, font=UI_FONT)
        self.place(cb, x + 5, y + 4, w - 8, 26)
        self.combos.append(cb)
        return cb

    def entry(self, parent, x, y, w, var):
        ttk = __import__("tkinter.ttk", fromlist=["ttk"])
        self.field(x, y, w)
        e = ttk.Entry(parent, textvariable=var, style="Field.TEntry", font=UI_FONT)
        self.place(e, x + 7, y + 4, w - 14, 26)
        return e

    # ---- pages ----
    def begin_page(self, name):
        self.group = name
        self.pages.append(name)
        items = self.c.find_all()
        self._mark = items[-1] if items else 0

    def end_page(self):
        tag = f"page:{self.group}"
        for item in self.c.find_all():
            if item > self._mark:
                self.c.addtag_withtag(tag, item)
        self.group = None

    def show_page(self, name):
        if self.page == name:
            return
        for pg in self.pages:
            self.c.itemconfigure(f"page:{pg}", state="normal" if pg == name else "hidden")
        self.page = name
        self._draw_back()
        if self.on_page:
            self.on_page(name)

    # ---- drawing the background ----
    def _render(self, page, pal):
        """The background picture for one page, in the colours `pal` (PIL; can run off the main thread)."""
        from PIL import Image, ImageChops

        im = self._scene.copy()
        # Fade the scenery just behind headings that sit outside a glass pane.
        for group, x, y, width in self._heading_shadows:
            if group == page:
                from PIL import ImageFilter
                pad = self.p(24)
                shade = Image.new("RGBA", (self.p(width) + 2 * pad, 3 * pad))
                shade.paste((6, 9, 35, 185), (pad, pad, pad + self.p(width), 2 * pad))
                im.alpha_composite(shade.filter(ImageFilter.GaussianBlur(self.p(9))),
                                   (self.p(x) - pad, self.p(y) - 3 * pad // 2))
        shapes = sorted((s for s in self.shapes if s[0] in (None, page)), key=lambda s: s[1])  # cards, then fields
        col = lambda v: pal[v] if isinstance(v, str) and v in pal else v  # noqa: E731 - a colour key, or a colour
        for _pg, kind, x, y, w, h, r, fill, edge, grad in shapes:
            bw, bh = self.p(x + w) - self.p(x), self.p(y + h) - self.p(y)
            box = rounded_image(bw, bh, self.p(r), col(fill), col(edge), max(1, self.p(1)), col(grad))
            at = self.p(x), self.p(y)
            if kind == 0:
                # Blur the landscape beneath the pane, leaving the edges and foreground sharp.
                region = (*at, at[0] + bw, at[1] + bh)
                mask, ring = _round_masks(bw, bh, self.p(r), max(1, self.p(1)))
                if not grad:
                    im.paste(self._frost.crop(region), at, mask)
                if r:
                    # A thin highlight fades out along the rim, like light from above.
                    ramp = Image.linear_gradient("L").resize((bw, bh))
                    sheen = Image.new("RGBA", (bw, bh), (214, 224, 255, 0))
                    shine = ramp.point(lambda a: int(14 * (1 - a / 255) ** 3))
                    rim = ramp.point(lambda a: int(57 * (1 - a / 255) ** 2))
                    sheen.putalpha(ImageChops.add(ImageChops.multiply(mask, shine), ImageChops.multiply(ring, rim)))
                    box.alpha_composite(sheen)
            im.alpha_composite(box, at)
        return im.convert("RGB")

    def _draw_back(self):
        key = (UI["name"], self.page)
        if key not in self._backs:
            self._backs[key] = self.photo(self._render(self.page, UI))
        self.c.itemconfig(self.bg, image=self._backs[key])

    def _draw_later(self):
        """Draws the other pages' backgrounds while nothing else is happening, so switching page is instant."""
        import threading

        todo = [(name, pg) for name in THEMES for pg in (self.pages or [None]) if (name, pg) not in self._backs]
        done = []

        def work():
            for name, pg in todo:
                pal = dict(THEMES[name], name=name)
                try:
                    done.append(((name, pg), self._render(pg, pal)))
                except Exception as e:
                    log("Couldn't draw a background:", e)

        def collect():
            try:
                while done:
                    key, im = done.pop(0)
                    self._backs.setdefault(key, self.photo(im))
                if worker.is_alive():
                    self.c.after(150, collect)
            except Exception:  # the window was closed
                pass

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        self.c.after(150, collect)

    def finish(self, w, h, page=None):
        """Puts the background under everything and sizes the window. With pages, shows `page` (or the first)."""
        from PIL import Image, ImageFilter

        self.size = (self.p(w), self.p(h))
        # Generate once per window. Page changes reuse the exact same landscape and blur.
        self._scene = backdrop_image(*self.size) if self.pages else Image.new("RGBA", self.size, UI["bg"])
        self._frost = self._scene.filter(ImageFilter.GaussianBlur(self.p(9))) if self.pages else self._scene
        self.bg = self.c.create_image(0, 0, anchor="nw")
        self.c.tag_lower(self.bg)
        self.c.config(width=self.size[0], height=self.size[1])
        self.c.pack()
        if self.pages:
            self.show_page(page or self.pages[0])
        else:
            self._draw_back()
        self._draw_later()

class Drawn:
    """A control drawn on a Panel from small pictures, each made once."""

    def __init__(self, panel):
        self.pn = panel
        self._pics = {}

    def pic(self, key, make):
        k = key
        if k not in self._pics:
            self._pics[k] = self.pn.photo(make())
        return self._pics[k]


class PillButton(Drawn):
    """A rounded button drawn on a Panel. config(text=..., state=...) like a ttk button."""

    def __init__(self, panel, x, y, w, h, text, command, accent=False, font=None):
        super().__init__(panel)
        self.command, self.accent = command, accent
        self.state, self.hover = "normal", False
        self.w, self.h = w, h
        c = panel.c
        self.tag = f"pill{id(self)}"
        self.bg = c.create_image(panel.p(x), panel.p(y), anchor="nw", tags=self.tag)
        self.label = c.create_text(panel.p(x + w / 2), panel.p(y + h / 2), text=text,
                                   font=font or (("Calibri", 13, "bold") if accent else UI_FONT), tags=self.tag)
        c.tag_bind(self.tag, "<Enter>", lambda e: self._hover(True))
        c.tag_bind(self.tag, "<Leave>", lambda e: self._hover(False))
        c.tag_bind(self.tag, "<ButtonRelease-1>", lambda e: self.state == "normal" and self.command())
        self._draw()

    def _hover(self, on):
        self.hover = on
        self.pn.c.config(cursor="hand2" if on and self.state == "normal" else "")
        self._draw()

    def _draw(self):
        i = 2 if self.state == "disabled" else (1 if self.hover else 0)
        p = self.pn.p

        def surface():
            edge = (233, 239, 255, 65)
            if self.accent and i != 2:
                gradient = (UI["primary_hi"], "#8659eb") if self.hover else (UI["primary"], "#7848df")
                return rounded_image(p(self.w), p(self.h), p(12), None, edge, max(1, p(1)), gradient)
            fills = ((182, 198, 255, 35), (190, 208, 255, 60), (110, 119, 154, 28))
            return rounded_image(p(self.w), p(self.h), p(11), fills[i], edge, max(1, p(1)))

        self.pn.c.itemconfig(self.bg, image=self.pic(i, surface))
        fg = UI["ink"] if self.accent else UI["text"]
        self.pn.c.itemconfig(self.label, fill=UI["faint"] if self.state == "disabled" else fg)

    def config(self, text=None, state=None, **_):
        if text is not None:
            self.pn.c.itemconfig(self.label, text=text)
        if state is not None:
            self.state = "disabled" if state == "disabled" else "normal"
        self._draw()

    configure = config


class Toggle(Drawn):
    """A setting row: its name (and a short note under it) on the left, an on/off switch on the right.
    Follows its BooleanVar. h: the row's height (taller if the note needs two lines)."""

    def __init__(self, panel, x, y, w, var, command, text, hint=None, h=52):
        super().__init__(panel)
        self.var, self.command, self.state = var, command, "normal"
        c, p = panel.c, panel.p
        sw, sh = 40, 22
        self.tag = f"tog{id(self)}"
        room = w - sw - 18
        self.label = panel.text(x, y, text, anchor="nw", width=room)
        c.itemconfig(self.label, tags=self.tag)
        block = panel.height(self.label)
        self.hint = None
        if hint:
            self.hint = panel.text(x, y, hint, font=UI_SMALL, fill=UI["faint"], anchor="nw", width=room)
            block += 2 + panel.height(self.hint)
        h = max(h, block + 20)
        top = y + (h - block) / 2
        c.coords(self.label, p(x), p(top))
        if self.hint:
            c.coords(self.hint, p(x), p(top + panel.height(self.label) + 2))
        self.bottom = y + h
        self.x0, self.y0, self.sw, self.sh = x + w - sw, y + (h - sh) / 2, sw, sh
        self.track = c.create_image(p(self.x0), p(self.y0), anchor="nw", tags=self.tag)
        self.knob = c.create_image(0, 0, anchor="nw", tags=self.tag)
        self.hit = panel.hitbox(x, y, w, h, self.tag)  # the whole row can be clicked
        c.tag_bind(self.tag, "<ButtonRelease-1>", self._click)
        c.tag_bind(self.tag, "<Enter>", lambda e: c.config(cursor="hand2" if self.state == "normal" else ""))
        c.tag_bind(self.tag, "<Leave>", lambda e: c.config(cursor=""))
        var.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _click(self, _e):
        if self.state == "normal":
            self.var.set(not self.var.get())
            if self.command:
                self.command()

    def _draw(self):
        on, p = bool(self.var.get()), self.pn.p
        key = "dis" if self.state == "disabled" else ("on" if on else "off")
        sw, sh = self.sw, self.sh
        color = {"on": UI["accent_hi"], "off": UI["off"], "dis": UI["dis"]}[key]
        knob = UI["ink"] if on else UI["off_knob"]
        try:
            self.pn.c.itemconfig(self.track, image=self.pic(key, lambda: rounded_image(p(sw), p(sh), p(sh / 2), color)))
            self.pn.c.coords(self.knob, p(self.x0 + (sw - sh + 3 if on else 3)), p(self.y0 + 3))
            self.pn.c.itemconfig(self.knob, image=self.pic(f"knob{on}", lambda: rounded_image(p(sh - 6), p(sh - 6),
                                                                                              p((sh - 6) / 2), knob)))
            self.pn.c.itemconfig(self.label, fill=UI["faint"] if self.state == "disabled" else UI["text"])
        except Exception:  # the window was closed
            pass

    def config(self, text=None, state=None, **_):
        if text is not None:
            self.pn.c.itemconfig(self.label, text=text)
        if state is not None:
            self.state = "disabled" if state == "disabled" else "normal"
        self._draw()

    configure = config


class Slider(Drawn):
    """A slider drawn on a Panel, with its value at the right. Follows its DoubleVar."""

    def __init__(self, panel, x, y, w, var, lo, hi, command, show=lambda v: f"{v:.0f}"):
        super().__init__(panel)
        self.var, self.lo, self.hi, self.command, self.show = var, lo, hi, command, show
        c, p = panel.c, panel.p
        self.x0, self.x1, self.y = x + 8, x + w - 52, y + 17
        self.tag = f"sl{id(self)}"
        self.rail = c.create_image(p(self.x0), p(self.y - 2), anchor="nw", tags=self.tag)
        self.fill = c.create_image(p(self.x0), p(self.y - 2), anchor="nw", tags=self.tag)
        self.knob = c.create_image(0, 0, anchor="center", tags=self.tag)
        self.value = panel.text(x + w, self.y, "", fill=UI["muted"], anchor="e")
        # a taller invisible strip, so the slider is easy to grab
        self.hit = panel.hitbox(self.x0 - 8, self.y - 12, self.x1 - self.x0 + 16, 24, self.tag)
        c.tag_bind(self.tag, "<Button-1>", self._drag)
        c.tag_bind(self.tag, "<B1-Motion>", self._drag)
        c.tag_bind(self.tag, "<Enter>", lambda e: c.config(cursor="hand2"))
        c.tag_bind(self.tag, "<Leave>", lambda e: c.config(cursor=""))
        var.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _drag(self, e):
        f = (self.pn.c.canvasx(e.x) / self.pn.S - self.x0) / (self.x1 - self.x0)
        v = self.lo + max(0.0, min(1.0, f)) * (self.hi - self.lo)
        self.var.set(v)
        self.command(v)

    def _draw(self):
        p = self.pn.p
        try:
            v = float(self.var.get())
        except Exception:
            return
        f = max(0.0, min(1.0, (v - self.lo) / ((self.hi - self.lo) or 1)))
        kx = self.x0 + f * (self.x1 - self.x0)
        width, tw = max(2, p(kx - self.x0)), p(self.x1 - self.x0)
        c = self.pn.c
        c.itemconfig(self.rail, image=self.pic("rail", lambda: rounded_image(tw, max(2, p(4)), p(2), UI["off"])))
        c.itemconfig(self.fill, image=self.pic(width, lambda: rounded_image(width, max(2, p(4)), p(2), UI["wave"][1])))
        c.itemconfig(self.knob, image=self.pic("knob", lambda: rounded_image(p(16), p(16), p(8), "#ffffff",
                                                                             UI["accent"], max(1, p(2)))))
        c.coords(self.knob, p(kx), p(self.y))
        c.itemconfig(self.value, text=self.show(v))


class NavItem(Drawn):
    """A page in the side bar: an icon and a name; the picked one is highlighted."""

    def __init__(self, panel, x, y, w, h, icon, text, command):
        super().__init__(panel)
        c, p = panel.c, panel.p
        self.w, self.h, self.picked, self.hover = w, h, False, False
        self.tag = f"nav{id(self)}"
        panel.hitbox(x, y, w, h, self.tag)
        self.bg = c.create_image(p(x), p(y), anchor="nw", tags=self.tag)
        self.bar = c.create_image(p(x), p(y + h / 2), anchor="w", tags=self.tag)
        self.icon = c.create_text(p(x + 18), p(y + h / 2), text=icon, font=(_icon_font(), 12), anchor="w",
                                  tags=self.tag)
        self.label = c.create_text(p(x + 46), p(y + h / 2), text=text, font=UI_FONT, anchor="w", tags=self.tag)
        c.tag_bind(self.tag, "<Enter>", lambda e: self._hover(True))
        c.tag_bind(self.tag, "<Leave>", lambda e: self._hover(False))
        c.tag_bind(self.tag, "<ButtonRelease-1>", lambda e: command())
        self._draw()

    def _hover(self, on):
        self.hover = on
        self.pn.c.config(cursor="hand2" if on and not self.picked else "")
        self._draw()

    def set(self, picked):
        self.picked = picked
        self._draw()

    def _draw(self):
        c, p = self.pn.c, self.pn.p
        look = "pick" if self.picked else ("hover" if self.hover else None)
        if look:
            color = UI["nav_pick"] if self.picked else UI["nav_hover"]
            c.itemconfig(self.bg, state="normal",
                         image=self.pic(look, lambda: rounded_image(p(self.w), p(self.h), p(9), color)))
        else:
            c.itemconfig(self.bg, state="hidden")
        c.itemconfig(self.bar, state="normal" if self.picked else "hidden",
                     image=self.pic("bar", lambda: rounded_image(p(3), p(18), p(1.5), UI["wave"][1])))
        c.itemconfig(self.icon, fill=UI["accent_text"] if self.picked else UI["muted"])
        c.itemconfig(self.label, fill=UI["accent_text"] if self.picked else UI["muted"],
                     font=UI_BOLD if self.picked else UI_FONT)


class Wave(Drawn):
    """A small sound wave; step(True) moves it, step(False) lays it flat."""
    BARS, FRAMES = 37, 36

    def __init__(self, panel, x, y):
        super().__init__(panel)
        self.item = panel.c.create_image(panel.p(x), panel.p(y), anchor="w")
        self.frame = None
        self.i = 0
        self._draw()

    def _make(self, frame):
        from PIL import Image

        p, n, bw, gap = self.pn.p, self.BARS, 3, 3
        im = Image.new("RGBA", (p(n * bw + (n - 1) * gap), p(68)), (0, 0, 0, 0))
        phase = 2 * math.pi * (frame or 0) / self.FRAMES
        for j in range(n):
            envelope = math.sin(math.pi * (j + 1) / (n + 1)) ** 1.4
            amplitude = abs(math.sin(j * 0.39 + phase) * math.cos(j * 1.29 - phase))
            h = 4 if frame is None else 5 + 58 * envelope * (0.12 + 0.88 * amplitude)
            colour = "#949bd4" if frame is None else UI["wave"][j * 4 // n]
            bar = rounded_image(p(bw), max(p(3), p(h)), p(bw / 2), colour)
            im.alpha_composite(bar, (p(j * (bw + gap)), (im.height - bar.height) // 2))
        return im

    def _draw(self):
        f = self.frame
        self.pn.c.itemconfig(self.item, image=self.pic(("wave", f), lambda: self._make(f)))

    def step(self, live):
        if live:
            self.i = (self.i + 1) % self.FRAMES
            self.frame = self.i
        elif self.frame is None:
            return
        else:
            self.frame = None
        self._draw()


class Dot:
    """A status dot on a Panel; config(fg=colour) like the label it replaces."""

    def __init__(self, panel, x, y, color="#d9a400"):
        p = panel.p
        self.pn = panel
        self.item = panel.c.create_oval(p(x - 3.5), p(y - 3.5), p(x + 3.5), p(y + 3.5), fill=color, outline="")

    def config(self, fg=None, **_):
        if fg:
            self.pn.c.itemconfig(self.item, fill=fg)

    configure = config


class Dots:
    """The same status shown by more than one dot."""

    def __init__(self, *dots):
        self.dots = dots
        self.item = dots[0].item

    def config(self, **kw):
        for d in self.dots:
            d.config(**kw)

    configure = config


# --------------------------------------------------------------------------
# Control panel
# --------------------------------------------------------------------------
class App:
    def __init__(self, only_one=None):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.only_one = only_one
        self.cfg = load_settings()
        tidy_translators(self.cfg)
        HEARD_LANGUAGES.extend(self.cfg["usual_languages"])
        self.q = queue.Queue()
        self.asr = None
        self.speakers = None
        self.gate = None
        self.listener = None
        self.loading = self.reload_pending = False
        self.want_listen = bool(self.cfg["autostart"])
        self.translator = Translator(self.cfg, self.q)
        self.translator.start()
        self.history = History(self.cfg)
        self.history_win = None
        HOST.set_game_mode(bool(self.cfg.get("game_mode", True)))
        self.tr_loading = False

        self.root = tk.Tk()
        self.root.report_callback_exception = lambda *a: log("".join(traceback.format_exception(*a)))
        self.overlay = Overlay(self.root, self.cfg, self.settings_changed)
        self.lens = LensView(self.root, self._lens_closed)  # translated screenshots
        self.toast = Toast(self.root)
        self.shot_job = None  # screenshot being read/translated right now
        self.build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        if update_blocked():
            self.update_checked(update_blocked())
        elif update_ready():
            self.update_checked("ready")
        elif self.cfg.get("auto_update", True):
            self.root.after(3000, self.check_updates_now)  # once the window is up
        self.load_asr()
        self.load_translator()
        global HOTKEY_LABEL
        if parse_key(self.cfg.get("snip_key")):
            HOTKEY_LABEL = self.cfg["snip_key"]
        self.key_btn.config(text=HOTKEY_LABEL)
        start_hotkey(lambda kind: self.q.put(("screenshot", kind)))
        self.apply_game_mode()
        self.root.after(50, self.poll)
        self.root.after(8000, self._warm_text_reader)

    def _warm_text_reader(self):
        """Start the screenshot text reader in the background, so the first screenshot is quick too."""
        def warm():
            try:
                TEXT_READER.start()
                log("Screenshot text reader ready")
            except Exception as e:
                log("Screenshot text reader unavailable (Qwen3-VL will read screenshots):", e)

        if TextReader.installed():
            threading.Thread(target=warm, daemon=True).start()

    # ---- UI ----
    PAGES = [("home", "", "Home"), ("translate", "\ue8c1", "Translate"), ("captions", "", "Captions"), ("sound", "", "Call setup"),
             ("ai", "", "AI"), ("settings", "", "Settings")]

    def build_ui(self):
        tk, c, r = self.tk, self.cfg, self.root
        r.title("LiveSubs")
        r.resizable(False, False)
        if os.path.exists(ICON_PATH):
            try:
                r.iconbitmap(default=ICON_PATH)
            except Exception:
                pass
        use_theme()
        setup_theme(r)
        pn = self.panel = Panel(r)
        cv = pn.c
        # Shared dimensions for the navigation rail and page content
        W, H, M, GAP = 980, 664, 16, 16
        SB = 212
        X = M + SB + GAP          # where the page starts
        CW = W - X - M            # how wide it is
        PAD = 20
        INNER = CW - 2 * PAD
        ROW, CTRL = 50, 280       # row height; width of the control on the right of a row
        TILE = 22

        # Navigation stays in place as the main page changes.
        rail = X - 24
        pn.shapes.append((None, 0, 6, 9, rail - 6, H - 18, 20, "rail", "card_edge", None))
        for i, h in enumerate((10, 21, 32, 17, 24, 10)):
            pn.shapes.append((None, 1, 24 + i * 5, 44 - h / 2, 3, h, 1, "accent_text", None, None))
        pn.text(66, 43, "LiveSubs", font=("Trebuchet MS", 17, "bold"))
        self.nav = {}
        y = 102
        pn.text(26, y - 20, "WORKSPACE", font=("Calibri", 10, "bold"), fill=UI["faint"])
        for key, icon, name in self.PAGES:
            if key == "captions":
                self.history_link = NavItem(pn, 14, y, rail - 28, 44, "", "Chat history", self.open_history)
                y += 100
                pn.text(26, y - 20, "PREFERENCES", font=("Calibri", 10, "bold"), fill=UI["faint"])
            self.nav[key] = NavItem(pn, 14, y, rail - 28, 44, icon, name, lambda k=key: pn.show_page(k))
            y += 48
        pn.line(22, H - 116, rail - 44)
        side_dot = Dot(pn, 28, H - 90)
        self.status_var = tk.StringVar(value="Starting…")
        pn.text(42, H - 90, var=self.status_var, font=UI_BOLD, fill=UI["muted"], fit=rail - 56)
        self.side_start = PillButton(pn, 20, H - 68, rail - 40, 42, "Start captions", self.toggle_listen)

        self.model_var = tk.StringVar()
        model_label = pn.text(26, H - 58, var=self.model_var, font=UI_SMALL, fill=UI["faint"], fit=rail - 48)

        def picked(name):
            cv.itemconfig(model_label, state="normal" if name == "home" else "hidden")
            cv.itemconfig(self.side_start.tag, state="hidden" if name == "home" else "normal")
            for k, item in self.nav.items():
                item.set(k == name)
        pn.on_page = picked

        # ---- the pages ----
        class Page:
            """A page with a title and grouped settings."""

            def __init__(page, key, title=None, about=None, ic=None):
                pn.begin_page(key)
                page.y = M
                if title:
                    tx = X + 4
                    if ic:
                        pn.tile(X + 2, M + 8, 52, ic, size=20)
                        tx = X + 70
                    pn.text(tx, M + 22, title, font=UI_TITLE)
                    pn.text(tx, M + 52, about, fill=UI["muted"])
                    page.y = M + 76
                page.top = None

            def group(page, title):
                page.close()
                width = pn.font(UI_BOLD).measure(title) / pn.S
                pn._heading_shadows.append((pn.group, X - 6, page.y + 13, width + 20))
                pn.text(X + 4, page.y + 13, title, font=UI_BOLD, fill=UI["text"])
                page.top = page.y + 28
                page.y = page.top + 6
                page.rows = 0

            def close(page):
                if page.top is not None:
                    page.y += 6
                    pn.card(X, page.top, CW, page.y - page.top)
                    page.y += 8
                    page.top = None

            def end(page):
                page.close()
                pn.end_page()

            def _next(page, indent):
                if page.rows:
                    pn.line(X + PAD + indent, page.y, INNER - indent)
                page.rows += 1

            def _icon(page, ic, y, h):
                if not ic:
                    return 0
                pn.tile(X + PAD, y + (h - TILE) / 2, TILE, ic)
                return TILE + 14

            def label(page, text, note=None, note_var=None, ctrl=CTRL, h=ROW, ic=None):
                """A row's name (and a note under it); returns (where its control goes, row top, row height)."""
                page._next(TILE + 14 if ic else 0)
                off = page._icon(ic, page.y, h)
                room = INNER - ctrl - 16 - off
                if note or note_var is not None:
                    pn.text(X + PAD + off, page.y + h / 2 - 9, text, fit=room)
                    pn.text(X + PAD + off, page.y + h / 2 + 10, note or "", var=note_var, font=UI_SMALL,
                            fill=UI["faint"], fit=room)
                else:
                    pn.text(X + PAD + off, page.y + h / 2, text, fit=room)
                y = page.y
                page.y += h
                return X + PAD + INNER - ctrl, y, h

            def select(page, text, values, note=None, w=CTRL, extra=0, ic=None):
                x0, y, h = page.label(text, note, ctrl=w, ic=ic)
                return pn.combobox(cv, x0, y + (h - 34) / 2, w, values, extra)

            def button(page, text, note, label, command, w=120, note_var=None, keys=None, ic=None):
                x0, y, h = page.label(text, note, note_var=note_var, ctrl=w + (130 if keys else 0), ic=ic)
                if keys:
                    pn.chip(x0 + 118, y + h / 2, keys)
                return PillButton(pn, X + PAD + INNER - w, y + (h - 34) / 2, w, 34, label, command)

            def toggle(page, var, command, text, note=None, ic=None):
                off = TILE + 14 if ic else 0
                page._next(off)
                y = page.y
                t = Toggle(pn, X + PAD + off, y, INNER - off, var, command, text, note, h=ROW)
                page._icon(ic, y, t.bottom - y)
                page.y = t.bottom
                return t

            def slider(page, text, var, lo, hi, command, show, ic=None):
                x0, y, h = page.label(text, ic=ic)
                Slider(pn, x0 - 8, y + h / 2 - 17, CTRL + 8, var, lo, hi, command, show)

        pg = Page("home")
        pn.text(X, 43, "Live captions", font=UI_TITLE)
        self.vis_btn = PillButton(pn, X + CW - 332, 23, 144, 42, "Hide captions", self.toggle_visible)
        self.start_btn = PillButton(pn, X + CW - 176, 23, 176, 42, "Start captions", self.toggle_listen,
                                    accent=True)
        pn.card(X, 86, CW, 122, gradient=True)
        hx = X + 24
        self.dot = Dots(Dot(pn, hx + 4, 123), side_dot)
        pn.text(hx + 19, 121, var=self.status_var, font=("Trebuchet MS", 18, "bold"), fit=390)
        self.hear_var = tk.StringVar()
        pn.text(hx, 154, var=self.hear_var, font=UI_FONT, fill=UI["muted"], fit=420)
        self.tr_dot = Dot(pn, hx + 4, 181)
        self.tr_var = tk.StringVar(value="Starting translator…")
        pn.text(hx + 18, 180, var=self.tr_var, fill=UI["muted"], font=UI_SMALL, fit=420)
        self.wave = Wave(pn, X + CW - 252, 147)

        col = (CW - 16) // 2
        right = X + col + 16
        field_w = col - 2 * PAD

        def section(x, y, h, glyph, label, colour):
            pn.card(x, y, col, h)
            pn.tile(x + PAD, y + 16, 22, glyph, size=14, colour=colour)
            pn.text(x + PAD + 33, y + 26, label, font=UI_H2)

        section(X, 226, 252, "", "Audio source", "#88baff")
        section(right, 226, 252, "", "Languages", "#c5a2ff")
        left, rx = X + PAD, right + PAD
        for x, y, label in ((left, 292, "Listen to"), (rx, 292, "Spoken language"), (rx, 358, "Captions in")):
            pn.text(x, y, label, font=UI_SMALL, fill=UI["muted"])
        self.appmode_cb = pn.combobox(cv, left, 307, field_w, list(APP_MODES))
        self.appmode_cb.bind("<<ComboboxSelected>>", lambda e: self.app_mode_changed())
        self.apps_var = tk.StringVar()
        pn.text(left, 369, var=self.apps_var, fill=UI["muted"], fit=field_w)
        PillButton(pn, left, 417, field_w, 40, "Choose apps", self.pick_apps, font=UI_BOLD)
        self.lang_cb = pn.combobox(cv, rx, 307, field_w, [spoken_label(code) for _, code in LANGUAGES])
        self.lang_cb.set(spoken_label(c["language"] if c["language"] in dict(LANGUAGES).values() else ""))
        self.lang_cb.bind("<<ComboboxSelected>>", lambda e: self.simple_changed())
        self.target_cb = pn.combobox(cv, rx, 373, field_w, [n for n, _ in TARGETS])
        self.target_cb.set(next((n for n, code in TARGETS if code == c["target"]), "English"))
        self.target_cb.bind("<<ComboboxSelected>>", lambda e: self.target_changed())
        self.both_var = tk.BooleanVar(value=c["both_ways"])
        self.both_cb = Toggle(pn, rx, 416, field_w, self.both_var, self.target_changed, "Both ways", h=44)

        section(X, 496, 144, "", "Chat history", "#60e3c5")
        section(right, 496, 144, "", "Screen translation", "#ff95c5")
        pn.text(left, 554, "Search or export conversations", fill=UI["muted"])
        pn.text(rx, 554, "Select an area to translate", fill=UI["muted"])
        PillButton(pn, left, 582, field_w, 38, "Open history", self.open_history, font=UI_BOLD)
        self.key_btn = PillButton(pn, rx, 582, 138, 38, HOTKEY_LABEL, self.pick_box_key, font=UI_SMALL)
        PillButton(pn, rx + 148, 582, field_w - 148, 38, "Translate", self.start_snip, font=UI_BOLD)
        pg.end()

        # Translate: paste text, read it in your language
        pg = Page("translate", "Translate text", "Paste or type text and read it in your language.",
                  ic="\ue8c1")
        BOX = 328

        def text_box(x, y, w, h, **kw):
            pn.field(x, y, w, h)
            t = tk.Text(cv, wrap="word", bg=UI["field"], fg=UI["text"], insertbackground=UI["text"], relief="flat",
                        highlightthickness=0, borderwidth=0, font=("Calibri", 13), selectbackground=UI["accent"],
                        selectforeground="#ffffff", undo=True, padx=2, pady=2, **kw)
            pn.place(t, x + 10, y + 8, w - 20, h - 16)
            return t

        pn.card(X, 108, CW, 530)
        names = [name for name, _ in TARGETS]
        pn.text(left, 137, "From", font=UI_BOLD)
        pn.text(X + CW - PAD - 292, 137, "To", font=UI_BOLD)
        self.paste_from = pn.combobox(cv, left, 158, 292, ["Auto-detect"] + names)
        self.paste_from.current(0)
        self.swap_btn = PillButton(pn, X + CW / 2 - 24, 158, 48, 34, "⇄", self.swap_pasted,
                                   font=("Segoe UI Symbol", 16))
        self.paste_cb = pn.combobox(cv, X + CW - PAD - 292, 158, 292, names)
        code = c.get("paste_target") or c["target"]
        self.paste_cb.set(next((n for n, k in TARGETS if k == code), "English"))
        self.paste_cb.bind("<<ComboboxSelected>>", lambda e: self.paste_target_changed())
        self.paste_in = text_box(left, 210, col - PAD, BOX)
        self.paste_in.bind("<Control-Return>", lambda e: (self.translate_pasted(), "break")[1])
        self.paste_out = text_box(right, 210, col - PAD, BOX)
        self.paste_out.config(state="disabled")
        PillButton(pn, left, 552, 90, 38, "Clear", self.clear_pasted)
        self.paste_btn = PillButton(pn, X + col - 144, 552, 144, 38, "Translate", self.translate_pasted,
                                    accent=True, font=UI_BOLD)
        self.paste_copy = PillButton(pn, X + CW - PAD - 110, 552, 110, 38, "Copy", self.copy_pasted)
        self.paste_var = tk.StringVar(value="Ctrl+Enter  ·  Translate text")
        pn.text(left, 613, var=self.paste_var, font=UI_SMALL, fill=UI["muted"], fit=INNER)
        pg.end()

        # Captions
        pg = Page("captions", "Captions", "How the captions look and behave on screen.", ic="")
        pg.group("Look")
        self.show_cb = pg.select("Show", list(SHOW_MODES), ic="")
        self.show_cb.set({v: k2 for k2, v in SHOW_MODES.items()}.get(c["show"], "Original + translation"))
        self.show_cb.bind("<<ComboboxSelected>>", lambda e: self.simple_changed())

        def slider(text, key, lo, hi, cast, show, ic):
            var = tk.DoubleVar(value=c[key])
            pg.slider(text, var, lo, hi, lambda v: self.look_changed(key, cast(v)), show, ic=ic)
            return var

        self.font_var = slider("Text size", "font", 10, 48, int, lambda v: f"{int(v)}", "")
        slider("Background opacity", "opacity", 0.0, 1.0, float, lambda v: f"{round(v * 100)}%",  # 0 = no box
               "")
        slider("Max width", "width", 0.25, 1.0, float, lambda v: f"{round(v * 100)}%", "")
        slider("Lines on screen", "history", 1, 4, lambda v: int(round(v)), lambda v: f"{int(round(v))}",
               "")
        pg.group("Behaviour")
        self.spk_var = tk.BooleanVar(value=c["speakers"])
        pg.toggle(self.spk_var, lambda: self.look_changed("speakers", self.spk_var.get()), "Label different speakers",
                  ic="")
        self.hide_en_var = tk.BooleanVar(value=c["hide_english"])
        pg.toggle(self.hide_en_var, lambda: self.look_changed("hide_english", self.hide_en_var.get()),
                  "Hide lines that don't need translating", ic="")
        x0, y, h = pg.label("Lock captions", f"Locked: clicks go through to what's behind  ·  {HOTKEY_LOCK_LABEL}",
                            ctrl=120, ic="")
        self.lock_btn = PillButton(pn, x0, y + (h - 34) / 2, 120, 34,
                                   "Unlock" if c["click_through"] else "Lock",
                                   lambda: self.set_locked(not self.cfg["click_through"]))
        self.overlay.on_lock = self.set_locked
        x0, y, h = pg.label("Captions on screen",
                            f"Drag them to move them  ·  {HOTKEY_HIDE_LABEL} hides or shows them", ctrl=248, ic="")
        self.caption_vis_btn = PillButton(pn, x0, y + (h - 34) / 2, 120, 34, "Hide captions", self.toggle_visible)
        PillButton(pn, x0 + 128, y + (h - 34) / 2, 120, 34, "Reset place", self.overlay.reset_position)
        pg.end()

        # Call setup
        pg = Page("sound", "Call setup", "Choose an output device and help LiveSubs recognize names and terms.", ic="")
        pg.group("Listening")
        x0, y, h = pg.label("Output device", "Where the call's sound comes out", ic="")
        self.audio_cb = pn.combobox(cv, x0, y + (h - 34) / 2, CTRL - 42, [])
        self.audio_cb.bind("<<ComboboxSelected>>", lambda e: self.audio_changed())
        PillButton(pn, x0 + CTRL - 34, y + (h - 34) / 2, 34, 34, "↻", self.refresh_audio)
        self.refresh_audio()
        pg.group("Conversation")
        self.topic_var = tk.StringVar(value=c["topic"])
        x0, y, h = pg.label("Topic", "What the call is about", ic="")
        te = pn.entry(cv, x0, y + (h - 34) / 2, CTRL, self.topic_var)
        te.bind("<FocusOut>", lambda e: self.hints_changed())
        te.bind("<Return>", lambda e: self.hints_changed())
        self.words_var = tk.StringVar()
        pg.button("Custom words", None, "Edit list...", self.edit_words, note_var=self.words_var,
                  ic="")
        self._sync_words_label()

        pg.end()

        # AI
        pg = Page("ai", "AI", "The models that hear and translate.", ic="")
        pg.group("Models")
        self.engine_cb = pg.select("Speech model", list(ENGINES), "Best accuracy for mixed languages",
                                   w=CTRL + 84, ic="")
        self.engine_cb.set({v: k2 for k2, v in ENGINES.items()}[c["engine"]])
        self.engine_cb.bind("<<ComboboxSelected>>", lambda e: self.engine_changed())
        self.dev_cb = pg.select("Runs on", list(DEVICES), ic="")
        self.dev_cb.set({v: k2 for k2, v in DEVICES.items()}.get(c["device"], "Auto"))
        self.dev_cb.bind("<<ComboboxSelected>>", lambda e: self.engine_changed())
        choices = translator_choices(c)
        self.tr_cb = pg.select("Translator", list(choices), ic="")
        self.tr_cb.set({v: k2 for k2, v in choices.items()}.get(c["translator"], next(iter(choices))))
        self.tr_cb.bind("<<ComboboxSelected>>", lambda e: self.translator_changed())
        pg.group("Speed")
        self.game_var = tk.BooleanVar(value=c["game_mode"])
        pg.toggle(self.game_var, self.game_mode_changed, "Game mode",
                  "Smoother games; each caption shows when its line ends", ic="")
        pg.end()

        # Settings
        pg = Page("settings", "Settings", "Start-up and updates.", ic="")
        pg.group("General")
        self.auto_var = tk.BooleanVar(value=c["autostart"])
        pg.toggle(self.auto_var, self.simple_changed, "Start captions when LiveSubs opens", ic="")
        self.save_audio_var = tk.BooleanVar(value=c["save_audio"])
        pg.toggle(self.save_audio_var, lambda: self.look_changed("save_audio", self.save_audio_var.get()),
                  "Save each line's sound and text", "To teach the AI later. Only with everyone's OK.",
                  ic="")
        pg.group("Updates")
        self.auto_update_var = tk.BooleanVar(value=c.get("auto_update", True))
        pg.toggle(self.auto_update_var, self.auto_update_changed, "Update by itself when LiveSubs opens",
                  ic="")
        self.update_var = tk.StringVar(value=getattr(self, "_update_text", ""))
        self.update_btn = pg.button(f"Version {VERSION}", None, "Check now", self.check_updates_now, w=150,
                                    note_var=self.update_var, ic="")
        pg.end()

        pn.finish(W, H, "home")
        self._sync_device_box()
        self._sync_app_widgets()
        self._sync_target_widgets()
        self._wave_tick()

    def _wave_tick(self):
        """Moves the sound wave on the Home page while subtitles are on (only while it can be seen)."""
        try:
            if not self.root.winfo_exists():
                return
            live = (getattr(self, "listener", None) is not None and self.panel.page == "home" and self.root.state() == "normal")
            self.wave.step(live)
            self.root.after(140 if live else 500, self._wave_tick)
        except Exception:
            pass

    def _sync_target_widgets(self):
        target = self.cfg.get("target") or "en"
        if target == "en":
            self.both_cb.config(text="Both ways", state="disabled")
        else:  # e.g. English speech -> Chinese captions, and Chinese speech -> English captions
            self.both_cb.config(text=f"Both ways ({TARGET_SHORT[target]} → English)", state="normal")

    def target_changed(self):
        self.cfg["target"] = dict(TARGETS)[self.target_cb.get()]
        self.cfg["both_ways"] = bool(self.both_var.get())
        save_settings(self.cfg)
        self._sync_target_widgets()  # new lines use it straight away

    def _sync_device_box(self):
        self.dev_cb.config(state="readonly")  # every speech model can run on the GPU now

    def _sync_app_widgets(self):
        mode = self.cfg["app_mode"]
        apps = ", ".join(self.cfg["apps"]) or "none chosen"
        self.appmode_cb.set(next(label for label, value in APP_MODES.items() if value == mode))
        self.audio_cb.config(state="readonly" if mode == "all" else "disabled")
        self.apps_var.set({"all": "Everything your PC plays",
                           "exclude": f"Ignoring: {apps}",
                           "include": f"Only: {apps}"}[mode])

    def app_mode_changed(self):
        mode = APP_MODES[self.appmode_cb.get()]
        if mode != "all" and not self.cfg["apps"]:
            self._sync_app_widgets()
            self.pick_apps(mode=mode)
            return
        self.cfg["app_mode"] = mode
        save_settings(self.cfg)
        self._sync_app_widgets()
        self.restart_listening()

    def restart_listening(self):
        if self.listener:
            self.stop_listening()
            self.start_listening()

    def pick_apps(self, ticked=None, where=None, mode=None):
        """ticked: {app: on/off} kept when the list is made again (Refresh, Add)."""
        tk = self.tk
        d = tk.Toplevel(self.root)
        d.title("Choose apps")
        d.transient(self.root)
        d.resizable(False, False)
        if where:
            d.geometry(where)
        themed_window(d)  # after transient(), which makes the window over again
        d.grab_set()
        pn = Panel(d)
        W, M, PAD = 440, 16, 22
        inner = W - 2 * M - 2 * PAD
        mode = mode or ("exclude" if self.cfg["app_mode"] == "exclude" else "include")
        verb = "ignore" if mode == "exclude" else "listen to exclusively"
        pn.text(M + 4, M + 18, f"Apps to {verb}", font=("Trebuchet MS", 16, "bold"))
        info = pn.text(M + 4, M + 40, "Apps show up here once they've played sound. Open the app first, then "
                       "press Refresh.", fill=UI["muted"], anchor="nw", width=W - 2 * M - 8)
        top = M + 40 + pn.height(info) + 16
        chosen = {_app_key(a) for a in self.cfg["apps"]} if ticked is None else {k for k, v in ticked.items() if v}
        names = {_app_key(n): n for n in list_audio_apps()}
        for a in list(self.cfg["apps"]) + list(ticked or {}):
            names.setdefault(_app_key(a), a)
        checks = {}
        y = top + 12
        if not names:
            pn.text(M + PAD, y + 10, "No apps are playing sound right now.", fill=UI["faint"])
            y += 34
        for i, (key, name) in enumerate(sorted(names.items(), key=lambda kv: kv[1].lower())):
            if i:
                pn.line(M + PAD, y, inner)
            checks[key] = tk.BooleanVar(value=key in chosen)
            y = Toggle(pn, M + PAD, y, inner, checks[key], None, name, h=44).bottom
        y += 14
        add_var = tk.StringVar()
        entry = pn.entry(pn.c, M + PAD, y, inner - 92, add_var)
        pn.text(M + PAD + 2, y + 44, "e.g. spotify.exe, chrome.exe, discord.exe", font=UI_SMALL, fill=UI["faint"])

        def again(extra=None):
            keep = {k: v.get() for k, v in checks.items()}
            if extra:
                keep[_app_key(extra)] = True
            where = f"+{d.winfo_x()}+{d.winfo_y()}"
            d.grab_release()
            d.destroy()
            self.pick_apps(keep, where, mode)

        def add_app(_e=None):
            name = add_var.get().strip()
            if name:
                again(name)

        PillButton(pn, M + PAD + inner - 84, y, 84, 34, "Add", add_app)
        entry.bind("<Return>", add_app)
        pn.card(M, top, W - 2 * M, y + 34 + 32 - top)

        def save():
            self.cfg["apps"] = sorted(k for k, v in checks.items() if v.get())
            self.cfg["app_mode"] = mode if self.cfg["apps"] else "all"
            save_settings(self.cfg)
            self._sync_app_widgets()
            d.grab_release()
            d.destroy()
            self.restart_listening()

        y += 34 + 32 + 14
        PillButton(pn, M, y, 110, 38, "Refresh", again)
        PillButton(pn, W - M - 120, y, 120, 38, "Save", save, accent=True)
        d.bind("<Escape>", lambda e: d.destroy())
        pn.finish(W, y + 38 + M)

    # ---- screenshot translate ----
    def open_history(self):
        if self.history_win and self.history_win.win.winfo_exists():
            self.history_win.show()
        else:
            self.history_win = HistoryWindow(self.root, self.history, self.cfg,
                                             ICON_PATH if os.path.exists(ICON_PATH) else None)

    def _translate_image(self, image, origin):
        """Reads the text in the screenshot, translates it and shows the screenshot again with the English
        painted over the original text. A picked box shows straight away and fills in when ready."""
        job = ScreenJob(image, origin)
        self.shot_job = job
        self.lens.show(image, origin, "Translating...   (click or Esc to cancel)")
        set_escape_hotkey(True)

        def work():
            try:
                t0 = time.monotonic()
                blocks = read_screenshot(job, self.cfg, status=lambda m: self.q.put(("screen_status", job, m)))
                done = [b for b in blocks if b.get("eng")]
                picture = paint_translation(image, blocks, self.cfg.get("target") or "en") if done else None
                log(f"Screenshot: {len(blocks)} text blocks, {len(done)} translated "
                    f"({time.monotonic() - t0:.1f}s)")
                self.q.put(("screen_result", job, blocks, picture, None))
            except Cancelled:
                log("Screenshot translation cancelled")
            except Exception as e:
                log(traceback.format_exc())
                self.q.put(("screen_result", job, None, None, str(e)))
            # put the subtitle translator back on the GPU so the next line isn't delayed
            # (unless another screenshot has already started)
            tr = self.cfg["translator"]
            if (tr not in ("off", VISION_MODEL) and self.translator.ready_model
                    and self.shot_job in (None, job)):
                try:
                    HOST.use(tr)
                except Exception as e:
                    log("Couldn't reload translator:", e)

        threading.Thread(target=work, daemon=True).start()

    def show_screen_result(self, job, blocks, picture, err):
        if job is not self.shot_job:
            return  # closed / cancelled meanwhile
        self.shot_job = None
        if err:
            self.lens.close()
            self.toast.show(f"Couldn't translate the screenshot: {err}", 8, "#ff8f8f")
            return
        done = [b for b in blocks if b.get("eng")]
        if not done:
            self.lens.close()
            short = TARGET_SHORT.get(self.cfg.get("target") or "en", "English")
            self.toast.show(f"Nothing to translate - it's all {short} already" if blocks else "No text found", 3)
            return
        english = "\n".join(b["eng"] for b in done)
        self.history.screenshot("\n".join(b["text"] for b in done), english)
        self.toast.hide()
        self.lens.show(picture, job.origin, "Click or Esc to close  ·  right-click copies", english)
        set_escape_hotkey(True)

    def _lens_closed(self):
        set_escape_hotkey(False)
        if self.shot_job is not None:  # closed before the translation was ready
            self.shot_job.cancelled = True
            self.shot_job = None

    def close_screen_translation(self):
        """Closes the translated screenshot, or cancels one in progress. False if there was none."""
        busy = self.shot_job is not None or self.lens.is_open
        if self.shot_job is not None:
            self.shot_job.cancelled = True
            self.shot_job = None
        self.lens.close()
        self.toast.hide()
        return busy

    def _hide_for_shot(self):
        """Take all of LiveSubs off the screen - captions, this control panel, the history window - so
        the screenshot shows what's behind them. _show_after_shot() puts them back."""
        self.close_screen_translation()  # e.g. the button was used while a translated screenshot was showing
        self.overlay.hide_now()
        wins = [self.root]
        if self.history_win and self.history_win.win.winfo_exists():
            wins.append(self.history_win.win)
        self._hidden_for_shot = hide_from_screen(wins)
        self.root.update()
        time.sleep(0.06)  # Windows takes a moment to draw the screen without them

    def _show_after_shot(self):
        self.overlay.show_again()
        put_back_on_screen(getattr(self, "_hidden_for_shot", []))
        self._hidden_for_shot = []

    def start_snip(self):
        if getattr(self, "_snipping", False):
            return
        self._snipping = True
        game = foreground_window()  # remember the game so it gets focus back afterwards
        self._hide_for_shot()

        def finish(*args):
            if not self._snipping:
                return
            self._snipping = False
            self._show_after_shot()
            self.root.after(30, lambda: give_focus_back(game))
            if args:
                image, box = args
                self._translate_image(image, box[:2])

        try:
            snip = Snipper(self.root, finish)
            snip.win.bind("<Destroy>", lambda e: e.widget is snip.win and finish())
        except Exception as e:
            log(traceback.format_exc())
            finish()
            self.set_status(f"Screenshot failed: {e}", "#d9534f")

    def set_status(self, text, color):
        self.status_var.set(text)
        self.dot.config(fg=color)

    def set_tr_status(self, text, color):
        self.tr_var.set(text)
        self.tr_dot.config(fg=color)

    def refresh_audio(self):
        names = [DEFAULT_AUDIO] + list_audio_devices()
        self.audio_cb.config(values=names)
        cur = self.cfg["audio_device"]
        self.audio_cb.set(cur if cur in names else DEFAULT_AUDIO)

    # ---- setting changes ----
    def settings_changed(self):
        save_settings(self.cfg)
        try:
            self.font_var.set(self.cfg["font"])
        except Exception:
            pass

    def simple_changed(self):
        self.cfg["language"] = {spoken_label(code): code for _, code in LANGUAGES}.get(self.lang_cb.get(), "")
        self.cfg["show"] = SHOW_MODES.get(self.show_cb.get(), "both")
        self.cfg["autostart"] = bool(self.auto_var.get())
        save_settings(self.cfg)
        self.overlay.apply()
        lang = self.cfg["language"]
        if self.cfg["engine"] == "sensevoice" and lang and lang not in SENSEVOICE_LANGS:
            self.set_status(f"SenseVoice can't do {LANG_NAME[lang]} - pick Best accuracy or Whisper", "#d9534f")

    def look_changed(self, key, value):
        self.cfg[key] = value
        self.overlay.apply()
        save_settings(self.cfg)

    def audio_changed(self):
        sel = self.audio_cb.get()
        self.cfg["audio_device"] = "" if sel == DEFAULT_AUDIO else sel
        save_settings(self.cfg)
        self.restart_listening()

    def hints_changed(self):
        topic = self.topic_var.get().strip()
        if topic != self.cfg["topic"]:
            self.cfg["topic"] = topic
            save_settings(self.cfg)

    def _sync_words_label(self):
        words = parse_words(self.cfg)
        if not words:
            text = "(none yet)"
        else:
            text = ", ".join(words[:4]) + (f" and {len(words) - 4} more" if len(words) > 4 else "")
            text = text if len(text) <= 44 else text[:43] + "…"
        self.words_var.set(text)

    def words_changed(self, items):
        """items: the edited list, [[word, meaning], ...]. The translator uses it from the next line on."""
        self.cfg["word_list"] = clean_word_list(items)
        self.cfg["words"] = ""  # the old one-box list: the list above replaces it
        save_settings(self.cfg)
        self._sync_words_label()

    def edit_words(self):
        tk, ttk = self.tk, self.ttk
        if getattr(self, "_words_win", None) and self._words_win.winfo_exists():
            self._words_win.deiconify()
            self._words_win.lift()
            return
        d = self._words_win = tk.Toplevel(self.root)
        d.title("Custom words")
        d.transient(self.root)
        d.resizable(False, False)
        if os.path.exists(ICON_PATH):
            try:
                d.iconbitmap(ICON_PATH)
            except Exception:
                pass
        themed_window(d)  # after transient(), which makes the window over again
        pn = Panel(d)
        cv = pn.c
        W, M, PAD = 660, 16, 22
        inner = W - 2 * M - 2 * PAD
        pn.text(M + 4, M + 18, "Custom words", font=("Trebuchet MS", 16, "bold"))
        info = pn.text(M + 4, M + 40, (
            "Names and words that come up in your calls. The speech AI listens out for them, so they get written "
            "down right. Say what a word means or who someone is, and the translator uses that too. "
            f"Up to {MAX_WORDS} words."), fill=UI["muted"], anchor="nw", width=W - 2 * M - 8)
        top = M + 40 + pn.height(info) + 16

        # the list
        y = top + 20
        list_h = 250
        pn.field(M + PAD, y, inner, list_h)
        tree = ttk.Treeview(cv, columns=("word", "meaning"), show="headings", selectmode="browse",
                            style="Field.Treeview")
        tree.heading("word", text="Word or name", anchor="w")
        tree.heading("meaning", text="What it means / who it is", anchor="w")
        tree.column("word", width=pn.p(150), stretch=False)
        tree.column("meaning", width=pn.p(inner - 190))
        sb = ttk.Scrollbar(cv, orient="vertical", command=tree.yview, style="Thin.Vertical.TScrollbar")
        tree.configure(yscrollcommand=sb.set)
        pn.place(tree, M + PAD + 6, y + 6, inner - 28, list_h - 12)
        pn.place(sb, M + PAD + inner - 18, y + 8, 10, list_h - 16)
        y += list_h + 20
        pn.card(M, top, W - 2 * M, y - top)

        # the form
        top2 = y + 14
        pn.text(M + PAD, top2 + 28, "Add or change a word", font=UI_H2)
        y = top2 + 54
        LW = 116
        pn.text(M + PAD, y + 17, "Word or name", fill=UI["muted"])
        word_var = tk.StringVar()
        word_e = pn.entry(cv, M + PAD + LW, y, inner - LW, word_var)
        y += 44
        pn.text(M + PAD, y + 17, "What it means", fill=UI["muted"])
        pn.field(M + PAD + LW, y, inner - LW, 70)
        mean_t = tk.Text(cv, height=3, wrap="word", bg=UI["field"], fg=UI["text"], insertbackground=UI["text"],
                         relief="flat", highlightthickness=0, borderwidth=0, font=UI_FONT,
                         selectbackground=UI["accent"])
        pn.place(mean_t, M + PAD + LW + 8, y + 6, inner - LW - 16, 58)
        y += 70 + 8
        pn.text(M + PAD + LW + 2, y + 6, "e.g. who someone is (a guy or a woman), a nickname, a place, a work word",
                font=UI_SMALL, fill=UI["faint"])
        note_var = tk.StringVar()
        pn.text(M + PAD + LW + 2, y + 26, var=note_var, fill="#ff969d")
        y += 44
        bw = 96
        new_btn_x = M + PAD
        y_btn = y
        pn.card(M, top2, W - 2 * M, y + 34 + 20 - top2)
        y_done = y + 34 + 20 + 14

        class _Note:  # note.config(text=...) as before
            @staticmethod
            def config(text=""):
                note_var.set(text)

        note = _Note()

        items = [list(e) for e in custom_words(self.cfg)]

        def fill(select=None):
            tree.delete(*tree.get_children())
            for i, (w, m) in enumerate(items):
                tree.insert("", "end", iid=str(i), values=(w, m))
            if select is not None and 0 <= select < len(items):
                tree.selection_set(str(select))
                tree.see(str(select))

        def clear_form():
            tree.selection_remove(tree.selection())
            word_e.delete(0, "end")
            mean_t.delete("1.0", "end")
            note.config(text="")
            word_e.focus_set()

        def picked(_e=None):
            sel = tree.selection()
            if not sel:
                return
            w, m = items[int(sel[0])]
            word_e.delete(0, "end")
            word_e.insert(0, w)
            mean_t.delete("1.0", "end")
            mean_t.insert("1.0", m)
            note.config(text="")

        def save_word(_e=None):
            w = " ".join(word_e.get().split())
            m = " ".join(mean_t.get("1.0", "end").split())
            if not w:
                note.config(text="Type the word or name first.")
                return "break"
            if len(w) > WORD_LEN:
                note.config(text=f"That's too long for one word (at most {WORD_LEN} letters).")
                return "break"
            if len(m) > MEANING_LEN:
                note.config(text=f"Please keep the meaning shorter (at most {MEANING_LEN} letters).")
                return "break"
            sel = tree.selection()
            same = next((i for i, (x, _) in enumerate(items) if x.lower() == w.lower()), None)
            if sel:
                i = int(sel[0])
                if same is not None and same != i:
                    note.config(text=f"\"{w}\" is already in the list.")
                    return "break"
                items[i] = [w, m]
            elif same is not None:
                i = same
                items[i] = [w, m]  # typed again: its meaning is updated
            else:
                if len(items) >= MAX_WORDS:
                    note.config(text=f"The list is full ({MAX_WORDS} words). Remove one first.")
                    return "break"
                items.append([w, m])
                i = len(items) - 1
            self.words_changed(items)
            fill()
            tree.see(str(i))
            clear_form()
            return "break"

        def remove():
            sel = tree.selection()
            if not sel:
                note.config(text="Click a word in the list first.")
                return
            i = int(sel[0])
            del items[i]
            self.words_changed(items)
            fill()
            clear_form()  # nothing picked: what's typed next is a new word, not a change to another one

        heard_before = parse_words(self.cfg)

        def close():
            d.destroy()
            # Qwen3-ASR takes its word list when it loads: reloaded once, after all the changes
            if parse_words(self.cfg) != heard_before and self.cfg["engine"] == "qwen3":
                self.load_asr()

        PillButton(pn, new_btn_x, y_btn, bw, 34, "New", clear_form)
        PillButton(pn, new_btn_x + bw + 8, y_btn, bw, 34, "Remove", remove)
        PillButton(pn, M + PAD + inner - 130, y_btn, 130, 34, "Save word", save_word, accent=True,
                   font=UI_BOLD)
        PillButton(pn, W - M - 120, y_done, 120, 38, "Done", close, accent=True)
        pn.finish(W, y_done + 38 + M)

        tree.bind("<<TreeviewSelect>>", picked)
        tree.bind("<Delete>", lambda e: remove())
        word_e.bind("<Return>", lambda e: save_word())
        mean_t.bind("<Return>", save_word)  # Enter saves the word; the meaning is one short note
        d.bind("<Escape>", lambda e: close())
        d.protocol("WM_DELETE_WINDOW", close)
        fill()
        word_e.focus_set()

    def engine_changed(self):
        self.cfg["engine"] = ENGINES[self.engine_cb.get()]
        self.cfg["device"] = DEVICES.get(self.dev_cb.get(), "auto")
        self._sync_device_box()
        save_settings(self.cfg)
        self.load_asr()

    def translator_changed(self):
        self.cfg["translator"] = translator_choices(self.cfg)[self.tr_cb.get()]
        save_settings(self.cfg)
        self.load_translator()

    # ---- updates ----
    def auto_update_changed(self):
        self.cfg["auto_update"] = bool(self.auto_update_var.get())
        save_settings(self.cfg)
        if self.cfg["auto_update"]:
            self.check_updates_now()

    def check_updates_now(self):
        if self.update_btn.state == "disabled":
            return
        if update_ready():
            return self.restart_to_update()
        why = update_blocked()
        if why:
            self.update_checked(why)
            return
        self.update_var.set("Looking for a newer version...")
        self.update_btn.config(state="disabled")

        def work():
            try:
                result = check_for_update()
            except Exception as e:
                log("Updater: couldn't check:", e)
                result = "offline"
            self.q.put(("update", result))

        threading.Thread(target=work, daemon=True).start()

    def update_checked(self, result):
        new = _read_json(_update_path("ready.json")).get("version")
        texts = {"up to date": "You're up to date.",
                 "ready": f"Version {new} is ready." if new else "A new version is ready.",
                 "offline": "Couldn't check right now.",
                 "This folder is kept up to date with git": "Updated with git here."}
        text = texts.get(result, result)
        self._update_text = text
        self.update_var.set(text)
        if result == "ready":
            self.update_btn.config(text="Restart to update", state="normal")
            self.toast.show(f"LiveSubs {new or 'update'} is ready. It's used next time LiveSubs opens.")
        else:
            self.update_btn.config(text="Check now", state="disabled" if update_blocked() else "normal")

    def restart_to_update(self):
        self.restart_how = "update"
        self.quit()

    # ---- loading ----
    def load_asr(self):
        if self.loading:
            self.reload_pending = True
            return
        if self.listener:
            self.want_listen = True
            self.stop_listening()
        self.loading = True
        self.model_var.set("Loading speech model…")
        self._sync_listen_buttons()
        self.asr = None
        engine, dev = self.cfg["engine"], self.cfg["device"]
        self.set_status("Loading speech model...", "#d9a400")
        if self.want_listen:
            self.overlay.status("Loading...")
        else:
            self.ready_status()

        def work():
            try:
                say = lambda s: self.q.put(("status", s))  # noqa: E731
                asr = load_asr(engine, dev, status=say, game_mode=self.cfg.get("game_mode", True),
                               words=parse_words(self.cfg), asr_model=best_asr_model(self.cfg))
                if not self.gate:
                    try:
                        self.gate = SpeechGate(say)
                    except Exception as e:
                        log("Voice detector unavailable, using loudness instead:", e)
                if not self.speakers:
                    try:
                        self.speakers = SpeakerTracker(status=lambda s: self.q.put(("status", s)))
                    except Exception as e:
                        log("Speaker labels unavailable:", e)
                self.q.put(("loaded", asr))
            except Exception as e:
                log(traceback.format_exc())
                self.q.put(("load_error", str(e)))

        threading.Thread(target=work, daemon=True).start()

    def load_translator(self):
        if self.tr_loading:
            return
        model = self.cfg["translator"]
        if model == "off":
            self.translator.ready_model = None
            threading.Thread(target=HOST.stop, daemon=True).start()  # free the GPU
            self.set_tr_status("Translator off", "#9a9a9a")
            return
        self.tr_loading = True
        self.set_tr_status(f"Loading translator ({model})...", "#d9a400")

        def work():
            err = self.translator.prepare(status=lambda m: self.q.put(("tr_status", m)))
            self.q.put(("tr_ready", model, err))

        threading.Thread(target=work, daemon=True).start()

    # ---- listening ----
    def _sync_listen_buttons(self):
        active = self.listener or (self.loading and self.want_listen)
        for button in (self.start_btn, self.side_start):
            button.config(text="Stop captions" if active else "Start captions")

    def start_listening(self):
        self.want_listen = True
        if not self.asr or self.listener:
            return
        if self.speakers:
            self.speakers.reset()
        self.audio_error = None
        self.listener = Listener(self.asr, self.translator, self.cfg, self.q, self.speakers, self.gate)
        self.listener.start()
        self.set_status("Starting…", "#e9bb65")
        self.hear_var.set("Connecting to audio…")
        self._sync_listen_buttons()

    def stop_listening(self):
        if self.listener:
            self.listener.stop()
            self.listener = None
        self._sync_listen_buttons()

    def toggle_listen(self):
        if self.loading:
            self.want_listen = not self.want_listen
            self._sync_listen_buttons()
            if self.want_listen:
                self.set_status("Starting…", "#e9bb65")
            else:
                self.ready_status()
            return
        if self.listener:
            self.want_listen = False
            self.stop_listening()
            self.ready_status()
        else:
            self.start_listening()

    def apply_game_mode(self):
        on = bool(self.cfg.get("game_mode", True))
        set_priority(os.getpid(), on)
        set_gpu_priority(None, on)
        HOST.set_game_mode(on)
        ASR_HOST.set_game_mode(on)

    def game_mode_changed(self):
        self.cfg["game_mode"] = bool(self.game_var.get())
        save_settings(self.cfg)
        self.apply_game_mode()
        if self.cfg["engine"] in ("sensevoice", "qwen3"):
            self.load_asr()  # speech on the processor uses fewer of its cores in Game mode

    def set_locked(self, locked):
        """Locked = can't be dragged or resized, and clicks go straight through to the game."""
        self.cfg["click_through"] = bool(locked)
        self.lock_btn.config(text="Unlock" if locked else "Lock")
        save_settings(self.cfg)
        self.overlay.apply()
        self.overlay.flash(f"Captions locked  ·  {HOTKEY_LOCK_LABEL} to unlock" if locked
                           else "Captions unlocked  ·  drag to move, scroll to resize")

    def toggle_visible(self):
        show = self.overlay.user_hidden
        self.overlay.set_visible(show)
        for button in (self.vis_btn, self.caption_vis_btn):
            button.config(text="Hide captions" if show else "Show captions")

    # ---- the Translate page ----
    def swap_pasted(self):
        """Reverse a completed translation only while it still matches the input and direction."""
        if getattr(self, "paste_job", None):
            return
        text = self.paste_in.get("1.0", "end").strip()
        source, target = self.paste_from.get(), self.paste_cb.get()
        if source == "Auto-detect":
            # Script alone cannot reliably distinguish Latin-script languages.
            code = text_language(text, hint="")
            source = next((name for name, k in TARGETS if k == code), None)
            if not code and re.search("[a-zA-Z]", text) and looks_english(text):
                source = "English"
            if not source or source == target:
                self.paste_var.set("Choose the original language on the left first, then swap.")
                self.paste_from.focus_set()
                return
        if source == target:
            self.paste_var.set("Choose two different languages to swap.")
            return
        result = self.paste_out.get("1.0", "end").strip()
        pair = getattr(self, "paste_pair", None)
        if result and pair in ((text, self.paste_from.get(), target), (text, "Auto-detect", target)):
            self.paste_in.replace("1.0", "end", result)
            self._set_pasted(text)
            self.paste_pair = (result, target, source)
        else:
            self._set_pasted("")
            self.paste_pair = None
        self.paste_from.set(target)
        self.paste_cb.set(source)
        self.paste_target_changed()
        self.paste_var.set("Languages swapped. Press Ctrl+Enter to translate.")

    def _paste_busy(self, busy):
        self.paste_btn.config(text="Stop" if busy else "Translate")
        self.swap_btn.config(state="disabled" if busy else "normal")
        for combo in (self.paste_from, self.paste_cb):
            combo.config(state="disabled" if busy else "readonly")

    def paste_target_changed(self):
        self.cfg["paste_target"] = next((k for n, k in TARGETS if n == self.paste_cb.get()), "en")
        save_settings(self.cfg)

    def _set_pasted(self, text):
        t = self.paste_out
        t.config(state="normal")
        t.delete("1.0", "end")
        t.insert("1.0", text)
        t.config(state="disabled")

    def translate_pasted(self):
        """Translates what's in the box. Clicking again while it's going stops it."""
        job = getattr(self, "paste_job", None)
        if job is not None:
            job.cancelled = True
            self.paste_job = None
            self._paste_busy(False)
            self.paste_var.set("Stopped.")
            return
        text = self.paste_in.get("1.0", "end").strip()
        if not text:
            self.paste_var.set("Paste or type some text first.")
            return
        cut = len(text) > PASTE_LIMIT
        text = text[:PASTE_LIMIT]
        target = next((k for n, k in TARGETS if n == self.paste_cb.get()), "en")
        job = ScreenJob(None, (0, 0))
        self.paste_job = job
        self._paste_busy(True)
        source = dict(TARGETS).get(self.paste_from.get())
        self.paste_pair = None
        job.pair = None if cut else (text, self.paste_from.get(), self.paste_cb.get())
        self._set_pasted("")
        self.paste_var.set("Translating...")

        def work():
            try:
                eng, model = translate_pasted(
                    text, self.cfg, target, job, lambda so_far: self.q.put(("paste_text", job, so_far)),
                    status=lambda m: self.q.put(("paste_status", job, m)), source=source)
                note = f"Translated by {LLM_MODELS.get(model, {}).get('label', model)}"
                if cut:
                    note += f"  ·  only the first {PASTE_LIMIT:,} characters"
                self.q.put(("paste_done", job, eng, note, None))
            except Cancelled:
                pass
            except Exception as e:
                log(traceback.format_exc())
                self.q.put(("paste_done", job, None, None, str(e)))

        threading.Thread(target=work, daemon=True).start()

    def paste_message(self, kind, job, *rest):
        if job is not getattr(self, "paste_job", None):
            return  # stopped or cleared meanwhile
        if kind == "paste_text":
            self._set_pasted(rest[0])
        elif kind == "paste_status":
            self.paste_var.set(rest[0])
        else:
            text, note, err = rest
            self.paste_job = None
            self._paste_busy(False)
            if err:
                self.paste_var.set(f"Couldn't translate: {err}")
            else:
                self.paste_pair = job.pair
                self._set_pasted(text)
                self.paste_var.set(note)

    def clear_pasted(self):
        if getattr(self, "paste_job", None) is not None:
            self.paste_job.cancelled = True
            self.paste_job = None
            self._paste_busy(False)
        self.paste_pair = None
        self.paste_in.delete("1.0", "end")
        self._set_pasted("")
        self.paste_var.set("Ctrl+Enter  ·  Translate text")
        self.paste_in.focus_set()

    def copy_pasted(self):
        text = self.paste_out.get("1.0", "end").strip()
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.paste_var.set("Copied the translation.")

    # ---- the drag-a-box key ----
    def pick_box_key(self):
        """The key button waits for the new keys; Esc or a click elsewhere leaves it as it was."""
        if getattr(self, "_key_wait", None):
            return self._end_key_wait()
        self.key_btn.config(text="Press keys...")
        self._key_wait = self.root.bind("<KeyPress>", self._key_pressed, add="+")
        self._key_click = self.root.bind("<Button-1>", lambda e: self.root.after(1, self._end_key_wait), add="+")
        self.root.focus_force()

    def _end_key_wait(self, label=None):
        if getattr(self, "_key_wait", None):
            self.root.unbind("<KeyPress>", self._key_wait)
            self.root.unbind("<Button-1>", self._key_click)
            self._key_wait = None
        self.key_btn.config(text=label or HOTKEY_LABEL)

    def _key_pressed(self, e):
        name = e.keysym
        if name == "Escape":
            return self._end_key_wait()
        if name.split("_")[0] in ("Control", "Alt", "Shift", "Win", "Super", "Meta", "Caps"):
            return  # still holding the keys that go with it
        mods = [m for m, bit in (("Ctrl", 0x4), ("Alt", 0x20000), ("Shift", 0x1)) if e.state & bit]
        key = name.upper() if len(name) == 1 else name
        label = "+".join(mods + [key])
        if label in (HOTKEY_LOCK_LABEL, HOTKEY_HIDE_LABEL):
            self.toast.show(f"{label} already locks or hides the captions - pick another", 4, "#ff8f8f")
            return
        if not parse_key(label):
            self.toast.show("Use Ctrl, Alt or Shift with a letter or number, or an F key", 4, "#ff8f8f")
            return
        self._end_key_wait(label)
        self._key_asked = label
        if not set_box_hotkey(label):
            self.box_key_answer(True)  # no hotkeys here (not Windows): just keep it

    def box_key_answer(self, ok):
        """The hotkey thread's answer: the new key works, or another app already uses it."""
        global HOTKEY_LABEL
        asked = getattr(self, "_key_asked", None)
        self._key_asked = None
        if ok and asked:
            HOTKEY_LABEL = asked
            self.cfg["snip_key"] = asked
            save_settings(self.cfg)
            self.toast.show(f"{asked} now translates part of the screen", 3)
        elif not ok:
            self.toast.show(f"{asked or HOTKEY_LABEL} is used by another app - click the key on the Home page "
                            "to pick another", 6, "#ff8f8f")
        self.key_btn.config(text=HOTKEY_LABEL)

    def ready_status(self):
        if self.asr:
            dev = "GPU" if self.asr.device == "cuda" else "CPU"
            self.model_var.set(f"{self.asr.name} · {dev}")
        if self.listener:
            self.set_status("Listening", UI["live"])
            self.hear_var.set("Waiting for speech…")
        else:
            self.set_status("Stopped", UI["faint"])
            self.hear_var.set("Start captions to listen to your audio.")
            self.overlay.stopped()

    # ---- main loop ----
    def poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "update":
                    self.update_checked(msg[1])
                elif kind == "status" and self.want_listen:
                    self.set_status(msg[1], "#d9a400")
                    self.overlay.status(msg[1])
                elif kind == "loaded":
                    self.loading = False
                    if self.reload_pending:
                        self.reload_pending = False
                        self.load_asr()
                        continue
                    self.asr = msg[1]
                    log(f"Speech model ready: {self.asr.name} on {self.asr.device}")
                    if self.want_listen:
                        self.overlay.status("Starting...")
                        self.start_listening()
                    self.ready_status()
                elif kind == "load_error":
                    self.loading = False
                    self._sync_listen_buttons()
                    self.model_var.set("See livesubs.log")
                    self.set_status("Speech model failed", "#f18e82")
                    if self.want_listen:
                        self.overlay.status(f"Error: {msg[1]}", "#ff7b7b")
                    else:
                        self.overlay.stopped()
                elif kind == "tr_ready":
                    self.tr_loading = False
                    model, err = msg[1], msg[2]
                    if model != self.cfg["translator"]:
                        self.load_translator()  # changed while loading
                    elif err:
                        self.set_tr_status(err, "#d9534f")
                    else:
                        engine = "GPU" + (" · Vulkan" if HOST.backend == "vulkan" else "")
                        self.set_tr_status(f"Translator ready · {LLM_MODELS[model]['label']} ({engine})", UI["live"])
                elif kind == "tr_status":
                    self.set_tr_status(msg[1], "#d9a400")
                elif kind == "listening" and self.listener:
                    self.ready_status()
                    self.overlay.status("Listening...")
                elif kind == "partial" and self.listener:
                    self.overlay.partial(msg[1], msg[2], msg[3])
                    self.hear_var.set(f"Hearing: {LANG_NAME.get(msg[2], msg[2])}")
                elif kind in ("final", "refined"):
                    _lid, _orig, _lang, _needs, _spk, _pending = msg[1:7]
                    if self.listener and kind == "final":
                        self.overlay.final(_lid, _orig, _lang, _needs, _spk)
                    elif self.listener:
                        self.overlay.refined(_lid, _orig, _lang, _needs, _spk)
                    if not _pending:  # log once the text is settled (after the second listen, if any)
                        self.history.line(_lid, _orig, _lang, _needs, _spk, msg[7] if len(msg) > 7 else None)
                    if self.listener:
                        self.hear_var.set(f"Hearing: {LANG_NAME.get(_lang, _lang)}")
                elif kind == "retract":
                    self.overlay.retract(msg[1])
                elif kind == "translated":
                    self.overlay.translated(msg[1], msg[2], msg[3])
                    self.history.translated(msg[1], msg[2], msg[3])
                elif kind == "translating":
                    self.overlay.translating(msg[1], msg[2])
                elif kind == "live_eng":
                    self.overlay.live_english(msg[1], msg[2])
                elif kind == "dropped":
                    self.overlay.dropped(msg[1])
                elif kind == "screenshot":
                    if msg[1] in ("region", "escape"):
                        # the same hotkey (or Esc) closes a translated screenshot, or cancels one in progress
                        if not self.close_screen_translation() and msg[1] != "escape":
                            self.start_snip()
                    elif msg[1] in ("key_ok", "key_taken"):
                        self.box_key_answer(msg[1] == "key_ok")
                    elif msg[1] == "lock":
                        self.set_locked(not self.cfg["click_through"])
                    elif msg[1] == "hide":
                        self.toggle_visible()
                elif kind == "screen_status":
                    job, text = msg[1:]
                    if job is self.shot_job and self.lens.is_open:
                        self.lens.set_hint(text)
                elif kind == "screen_result":
                    self.show_screen_result(*msg[1:])
                elif kind in ("paste_text", "paste_status", "paste_done"):
                    self.paste_message(*msg)
                elif kind == "error" and self.listener:
                    self.audio_error = f"Audio error: {msg[1]}"
                    self.set_status(self.audio_error, "#f18e82")
                    self.overlay.status(f"Error: {msg[1]}", "#ff7b7b")
                elif kind == "stopped":
                    if msg[1] is self.listener:
                        self.listener = None
                        self.want_listen = False
                        self._sync_listen_buttons()
                        if self.audio_error:
                            self.hear_var.set(self.audio_error)
                            self.set_status("Stopped", "#f18e82")
                            self.overlay.stopped()
                        else:
                            self.ready_status()
        except queue.Empty:
            pass
        self.overlay.tick(self.listener is not None)
        self.toast.tick()
        self.history.tick()
        if self.only_one and self.only_one.opened_again() and not getattr(self, "_hidden_for_shot", None):
            log("LiveSubs was opened again: showing this one instead of starting a second")
            bring_to_front(self.root)
        self.root.after(50, self.poll)

    def quit(self):
        lst = self.listener
        self.stop_listening()
        self.cfg["usual_languages"] = list(HEARD_LANGUAGES)
        save_settings(self.cfg)
        if lst:
            lst.join(timeout=1.5)
        self.history.flush()
        HOST.stop()  # close the AI engines and free the GPU memory
        ASR_HOST.stop()
        TEXT_READER.stop()
        self.root.destroy()
        if getattr(self, "restart_how", ""):
            try:
                how = apply_update() if self.restart_how == "update" else self.restart_how
                restart_livesubs(how or "restart")
            except Exception:
                log("Updater:", traceback.format_exc())
        os._exit(0)

    def run(self):
        self.root.mainloop()


# --------------------------------------------------------------------------
# Setup helpers (used by LiveSubs.exe)
# --------------------------------------------------------------------------
def prepare():
    cfg = load_settings()

    def say(s):
        print("       " + s, flush=True)

    save_settings(cfg)  # (the translator for this graphics card, picked when the settings were loaded)
    tidy_translators(cfg)
    gb = gpu_memory_gb()
    if cfg["translator"] != "off":
        say(f"Translator: {LLM_MODELS[cfg['translator']]['label']}"
            + (f" (graphics card with {gb:.0f} GB of video memory)" if gb else ""))
    ensure_llama_builds(say)
    say("AI engine downloaded.")
    # Only what the default setup uses. Qwen3-VL (screenshots without the text reader) and the CPU copy of
    # Qwen3-ASR (no usable GPU) download by themselves if they're ever needed.
    keys = asr_models(cfg) + ([cfg["translator"]] if cfg["translator"] != "off" else [])
    for key in keys:
        ensure_model(key, say)
    ensure_sensevoice(say)  # small: the stand-in if the graphics card can't run Qwen3-ASR
    say("AI models downloaded.")

    try:
        asr = load_asr(cfg["engine"], cfg["device"], say, cfg.get("game_mode", True), parse_words(cfg),
                       best_asr_model(cfg))
        say(f"Speech model ready: {asr.name} ({'GPU' if asr.device == 'cuda' else 'CPU'})")
        if asr.kind == "qwen3gpu":
            t0 = time.monotonic()
            asr.listen(np.zeros(WHISPER_SR * 3, np.float32))
            say(f"Speech recognition on the GPU: {(time.monotonic() - t0) * 1000:.0f} ms per line")
        SpeechGate(say)
        say("Voice detector ready.")
        SpeakerTracker(say)
        say("Speaker model ready.")

        if cfg["translator"] != "off":
            tr = Translator(cfg, queue.Queue())
            err = tr.prepare(say)
            if err:
                raise SystemExit("       " + err)
            say(f"Translator running on the GPU ({HOST.backend}).")
            for line, lang in (("今天天气真不错，我们出去走走吧。", "zh"),
                               ("조 금만 생각 을 하 면서 살 면 훨씬 편할 거야.", "ko")):
                t0 = time.monotonic()
                fixed, out = tr.translate_text(line, lang, [])
                say(f"Test: {fixed} -> {out}  ({(time.monotonic() - t0) * 1000:.0f} ms)")

        if TextReader.installed():
            try:
                msg = TEXT_READER.request({"cmd": "prepare"}, timeout=900)  # also fetches the Korean reader
                say("Screenshot text reader ready" + ("" if msg.get("korean") else
                    f" (Korean text unavailable: {msg.get('korean_error')})"))
            except Exception as e:  # screenshots still work: Qwen3-VL reads them instead (slower)
                say(f"Screenshot text reader unavailable ({e}) - Qwen3-VL will read screenshots instead.")
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (520, 180), (24, 28, 36))  # a small game menu in Chinese
        draw = ImageDraw.Draw(img)
        draw.text((40, 30), "开始游戏", font=paint_font(44, "开始游戏"), fill="white")
        draw.text((40, 105), "设置", font=paint_font(44, "设置"), fill=(255, 210, 90))
        t0 = time.monotonic()
        blocks = read_screenshot(ScreenJob(img, (0, 0)), cfg, say)
        paint_translation(img, blocks)
        found = ", ".join(f"{b['text']} -> {b.get('eng') or '(kept)'}" for b in blocks) or "no text"
        say(f"Screenshot test: {found}  ({time.monotonic() - t0:.1f} s)")
    finally:
        HOST.stop()
        ASR_HOST.stop()
        TEXT_READER.stop()


def install_shortcuts():
    pyw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    if not os.path.exists(pyw):
        pyw = sys.executable
    script = os.path.abspath(__file__)
    icon = ICON_PATH if os.path.exists(ICON_PATH) else pyw

    def q(s):
        return s.replace("'", "''")

    ps = f"""
$ws = New-Object -ComObject WScript.Shell
foreach ($dir in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {{
  $s = $ws.CreateShortcut((Join-Path $dir 'LiveSubs.lnk'))
  $s.TargetPath = '{q(pyw)}'
  $s.Arguments = '"{q(script)}"'
  $s.WorkingDirectory = '{q(APP_DIR)}'
  $s.IconLocation = '{q(icon)}'
  $s.Description = 'Live translated subtitles'
  $s.Save()
}}
"""
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps], check=True)
    print("       Shortcuts created on your Desktop and in the Start menu.")


def main():
    use_windows_certificates()
    if "--probe-sv-gpu" in sys.argv:
        return probe_sensevoice_gpu()
    if "--ocr-server" in sys.argv:
        return ocr_server()
    if "--prepare" in sys.argv:
        return prepare()
    if "--install-shortcuts" in sys.argv:
        return install_shortcuts()

    if sys.platform == "win32":
        try:  # crisp text on high-DPI screens
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    only_one = OnlyOne()
    if not only_one.first:
        return  # LiveSubs is already running, and has been asked to show its window
    if _read_json(SETTINGS_PATH).get("auto_update", True):
        try:  # an update downloaded last time: put it in place and open the new version instead
            how = apply_update()
            if how:
                restart_livesubs(how)
                return
        except Exception:
            log("Updater:", traceback.format_exc())
    App(only_one).run()


if __name__ == "__main__":
    main()
