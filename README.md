# LiveSubs

Live subtitles and translation for anything your PC plays: voice calls, streams and videos.
Everything runs on your own PC. Nothing you hear is sent to an online service.

![The caption box showing a Mandarin line and its English translation, one colour per speaker](images/captions.png)

*Sample conversation in Mandarin. Numbered badges identify each speaker, with the English translation below each line.*

## What it does

- **Live captions over any app.** A small box shows what was said and its translation, on top of whatever
  you're watching, without taking the keyboard away from it.
- **Translation that reads naturally.** It translates the meaning, so slang, tone and swearing come through
  instead of word for word.
- **Mixed languages.** Made for people who switch languages mid-sentence, like Mandarin with English. It
  understands Mandarin, Cantonese, Japanese, Korean, English and many more.
- **Captions in your language.** English, Chinese, Korean, Japanese, Spanish, French and others.
  **Both ways** translates in both directions at once.
- **Speaker colours.** Each voice gets its own colour and number.
- **Pick what it listens to.** Every app, every app except some (like Spotify), or only the ones you choose
  (like Discord).
- **Translate text on screen.** Drag a box around any text and the translation is painted over it.
- **Translate pasted text.** Paste or type text on the **Translate** page and read it in your language.
- **History.** A searchable log of every line.

## What you need

- Windows 10 (version 2004 or newer) or Windows 11
- A graphics card with 8 GB or more of video memory. NVIDIA cards work best.
- About 14 GB of free disk space (7 GB on graphics cards with 12 GB or less, which get smaller AI models)

## Install

1. Download **[LiveSubs.exe](https://github.com/ssw236/LiveSubs/releases/latest/download/LiveSubs.exe)**
   from the [newest release](https://github.com/ssw236/LiveSubs/releases/latest) and run it.
2. Press Enter to use the folder it suggests, or type another one. It sets everything up, including Python
   if you don't have it, and downloads the AI models that suit your graphics card. If it stops part way,
   run it again and it carries on.
3. Open **LiveSubs** from the shortcut on your Desktop.

Windows may say "Windows protected your PC", because LiveSubs.exe isn't signed. Click **More info**, then
**Run anyway**.

## Updates

LiveSubs updates by itself. When it opens, it looks for a newer release and downloads it in the
background, ready for the next time you open it. To switch straight away, click **Restart to update** on
the **Settings** page. Your AI models, settings and chat logs are never touched. Each release's changes
are listed on the [releases page](https://github.com/ssw236/LiveSubs/releases).

You can turn this off on the **Settings** page, and update by hand with **Update LiveSubs.bat** in your
LiveSubs folder.

## Using it

![LiveSubs Home with live caption controls](images/control-panel.png)

On **Home**, start or stop captions, hide or show the overlay, and choose the caption languages.
**Choose apps** lets you listen to just the apps you select. To leave specific apps out instead,
pick **All apps except...** under **Listen to**. **Call setup** has the output device, topic and custom words.
You can open **Chat history** from Home or the sidebar.

Subtitles start when LiveSubs opens. Drag the caption box to move it, scroll on it to change the text size,
and right-click it for more. It shows the newest line long enough to read, then goes away until someone
speaks again. To keep earlier lines on screen, raise **Lines on screen** on the **Captions** page.

| Keys | What they do |
| --- | --- |
| `Ctrl+Alt+T` | Drag a box around text to translate it. Click the key on the **Home** page to change it. |
| `Ctrl+Alt+L` | Lock or unlock the captions. Locked captions let clicks go through to what's behind. |
| `Ctrl+Alt+H` | Hide or show the captions |

**Lock** and **Hide captions** are buttons on the **Captions** page too.

A translated box appears right where the text was. Click it or press `Esc` to close it, and right-click it
to copy the translation.

### Translate text

![Chinese text and its English translation side by side](images/translate.png)

Open **Translate**, paste or type your text,
choose the language on the right and click **Translate** (or press `Ctrl+Enter`). Use **⇄** to reverse
the languages and swap the completed translation with the original. For a precise swap, choose the
original language on the left instead of **Auto-detect**. The translation appears
on the right as it's written, and **Copy** puts it on your clipboard. It uses the same translator as the
captions, on your own PC.

### Caption settings

- **Spoken language:** *Auto-detect* works out which languages it's hearing. If you know them, pick them,
  like *Chinese (Mandarin) + English*.
- **Topic:** say what you're listening to, like *"Weekly call with friends, Mandarin and English"*.
- **Custom words:** names and words that come up, like *Mei* or *Da'an Park*, so they're heard right. You can
  add what each one means or who it is, and the translator uses that too.
- **Background opacity** starts at 55%. Lower it to see more through the box or set it to 0% for text alone. The letters stay fully opaque.
- **Save each line's sound and text** (Settings page): off unless you turn it on. It keeps each line's sound
  in the `training` folder so the AI can be taught your calls later. It records other people's voices, so
  only use it with their OK.

If an app runs fullscreen, set it to **Windowed Fullscreen** (borderless), or the captions can't show on
top of it.

## History

![The history window listing each line with its speaker, language and translation](images/history.png)

**Chat history** on the **Home** page shows every line and translated box. Search it, or
**Export** it to a text file. The last 2 sessions are kept.

## Your files

Everything stays in the LiveSubs folder: the AI models (`models/`), your settings (`settings.json`), chat
logs (`history/`), saved sounds if you turned that on (`training/`), a downloaded update (`update/`) and
logs for troubleshooting (`*.log`).

## Built with

Speech is heard by [SenseVoice](https://github.com/FunAudioLLM/SenseVoice),
[Qwen3-ASR](https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF) and
[ReazonSpeech](https://huggingface.co/csukuangfj/reazonspeech-k2-v2) (Japanese), run by
[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), or by
[faster-whisper](https://github.com/SYSTRAN/faster-whisper). [Silero VAD](https://github.com/snakers4/silero-vad)
hears when someone is talking and [3D-Speaker](https://github.com/modelscope/3D-Speaker) tells voices apart.
Translation is [Qwen3](https://huggingface.co/Qwen/Qwen3-14B-GGUF) on
[llama.cpp](https://github.com/ggml-org/llama.cpp). Text on screen is read by
[RapidOCR](https://github.com/RapidAI/RapidOCR) with [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
models, or [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF). Sound is captured with
[PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch) and [pycaw](https://github.com/AndreMiras/pycaw).

The AI models are downloaded from their publishers, and each has its own license.

## License

MIT - see [LICENSE](LICENSE).
