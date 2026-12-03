# LiveSubs

Live subtitles and translation for anything your PC plays: voice calls, streams, videos.
Everything runs on your own PC. Nothing you hear is sent to an online service.

![The caption box showing a Mandarin line and its English translation, one colour per speaker](images/captions.png)

*A call in mixed Mandarin and English: each voice has its own colour, with the translation under what was said.*

## What it does

- **Live captions over any app.** A small box shows what was said and its translation. It stays on top of
  whatever you're watching without stealing focus.
- **Translation that reads naturally.** It translates for meaning, so slang, tone and swearing carry over
  instead of coming out word for word.
- **Mixed languages.** It's made for people who switch languages mid-sentence, e.g. Mandarin with English or
  Japanese with English. It understands Mandarin, Cantonese, Japanese, Korean, English and many more.
- **Captions in your language.** English by default, or Chinese, Korean, Japanese, Spanish, French and
  others. *Both ways* translates in both directions at once, e.g. English speech into Chinese and Chinese
  speech into English.
- **Speaker colours.** Different voices get their own colour and number.
- **Choose what it listens to.** Everything, everything except some apps (e.g. Spotify), or only the apps
  you pick (e.g. only Discord).
- **Translate text on screen.** Press a hotkey and the translation is painted over the foreign text, right
  where it was. It works on menus, chat, signs and video subtitles.
- **History.** A searchable log of every translated line.

## Requirements

- Windows 10 (version 2004 or newer) or Windows 11
- A graphics card with 8 GB or more of video memory. NVIDIA cards work best; others may work.
- About 14 GB of free disk space (7 GB on graphics cards with 12 GB or less, which get smaller AI models)

## Install

1. Download **[LiveSubs.exe](https://github.com/ssw236/LiveSubs/raw/main/LiveSubs.exe)** and run it.
2. Press Enter to use the folder it suggests, or type a different one. It downloads LiveSubs and sets
   everything up, including Python if you don't have it, and downloads the AI models that suit your
   graphics card. If it's interrupted, run it again and it continues where it stopped.
3. Open **LiveSubs** from the Desktop shortcut. Once it's set up, running LiveSubs.exe again simply opens
   LiveSubs too.

LiveSubs.exe is new and isn't signed, so Windows may show a "Windows protected your PC" box. Click
**More info**, then **Run anyway**.

## Update

Double-click **Update LiveSubs.bat** in your LiveSubs folder, then close LiveSubs and open it again. It
downloads the newest version and replaces only the program's own files. Your AI models, settings and chat
logs stay exactly as they are.

If your folder has no *Update LiveSubs.bat* (it was added later), download **LiveSubs.exe**, put it in your
LiveSubs folder and run it there. It updates that folder and keeps your models, settings and chat logs.

## Using it

![The LiveSubs control panel](images/control-panel.png)

Subtitles start by themselves when the app opens. Drag the caption box to move it, scroll on it to resize
the text, and right-click it for options. The box shows the newest line, stays up just long enough to read
it, and goes away until someone speaks again. To keep earlier lines on screen too, raise **Lines on screen**.
Only one LiveSubs runs at a time: if it's already open, opening it again just brings its window back up.

| Keys | Action |
| --- | --- |
| `Ctrl+Alt+Y` | Translate the whole screen |
| `Ctrl+Alt+T` | Drag a box around text to translate |
| `Ctrl+Alt+L` | Lock / unlock the captions (locked = clicks pass through) |
| `Ctrl+Alt+H` | Hide / show the captions |

A translated screenshot appears where it was taken. Click it or press `Esc` to close it, and right-click
it to copy the translation. LiveSubs takes its own windows off the screen while the screenshot is made, so
you can translate what's behind them.

Settings worth knowing:

- **Spoken language:** *Auto-detect* learns which languages it's hearing. If you know them, pick them, e.g.
  *Chinese (Mandarin) + English*, and speech is only ever written as those.
- **Topic:** say what you're listening to, e.g. *"Weekly call with friends, Mandarin and English"*.
- **Custom words:** names and terms to expect, separated by commas, e.g. *"Mei, Jun, Da'an Park"*.
- **Captions in:** the language you want to read. Tick **Both ways** to translate in both directions.
- **Background:** fades the box behind the text. Set it to 0 for text with no box.

If an app runs fullscreen, set it to **Windowed Fullscreen** (borderless). Exclusive fullscreen doesn't let
any window appear on top.

## History

![The history window listing each line with its speaker, language and translation](images/history.png)

**History & chat log** shows every translated line and screenshot. Search it, or **Export** it to a text
file. Only the last 2 sessions are kept; older chat logs delete themselves.

## Your files

Everything stays in the LiveSubs folder: the AI models (`models/`), your settings (`settings.json`), your
chat logs (`history/`) and logs for troubleshooting (`*.log`).

## Built with

Speech is heard by [SenseVoice](https://github.com/FunAudioLLM/SenseVoice),
[Qwen3-ASR](https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF) and
[ReazonSpeech](https://huggingface.co/csukuangfj/reazonspeech-k2-v2) (Japanese), run by
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), or by
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). [Silero VAD](https://github.com/snakers4/silero-vad)
spots when someone is talking and [3D-Speaker](https://github.com/modelscope/3D-Speaker) tells voices apart.
Translation is
[Qwen3](https://huggingface.co/Qwen/Qwen3-14B-GGUF) on [llama.cpp](https://github.com/ggml-org/llama.cpp).
Text on screen is read by [RapidOCR](https://github.com/RapidAI/RapidOCR) with
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) models, or
[Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF). Audio capture uses
[PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch) and [pycaw](https://github.com/AndreMiras/pycaw).

The AI models are downloaded from their publishers and each one has its own license.

## License

MIT - see [LICENSE](LICENSE).
