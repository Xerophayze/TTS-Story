# TTS-Story

Turn a manuscript into a multi-voice audiobook. Cast speakers, direct their delivery, repair individual lines, and export chapters or a complete book. Run synthesis on your own CPU or GPU, or connect to a self-hosted or cloud engine.

[Install TTS-Story](#installation) · [Generate your first audio](docs/help/start-here/quick-start.md) · [Compare engines](docs/help/engines/overview.md) · [API Reference](docs/help/developers/api-reference.md)

**Optional Docker install:** [Pull the prebuilt CPU image](docs/docker.md#published-images) (`ghcr.io/xerophayze/tts-story:0.2.0`) or [build from source](docs/docker.md#building-locally). Docker keeps its own data volumes, separate from your native install. Use the [NVIDIA overlay](docs/docker.md#experimental-nvidia-build) for local CUDA synthesis.

TTS-Story is a web-based, multi-voice text-to-speech application for creating narrated stories and audiobooks. It supports local CPU and GPU models, hosted speech providers, speaker tagging, voice cloning, optional LLM-assisted text preparation, chapter collections, chunk-level repair, and MP3/M4B export workflows.

## Recent updates

- **Developer API:** Optional key enforcement for network clients, endpoint discovery, and an approve/reject and audition workflow for Qwen-designed voices, based on [PR #50](https://github.com/Xerophayze/TTS-Story/pull/50).
- **Cloud voice catalogs:** Check models and voices in Settings for ElevenLabs, Gemini TTS, and OpenAI without generating audio. Live checks covered ElevenLabs Multilingual v2 and v4, both Gemini 3.8 TTS models, and OpenAI Speech and experimental [Realtime narration](docs/help/engines/openai-tts.md). OpenAI's hosted legacy speech models retire January 6, 2027.
- **Hosted Kokoro fixes:** Replicate uses its own voice list in Generate and Library, and Quick Test now returns playable audio. Local voices and blends are unchanged.
- **[Docker engine setup](docs/docker.md#install-local-engines-from-settings):** Install engines from the local Docker UI, keep runtimes across container upgrades, and see a notice before first-use model downloads. CPU and NVIDIA CUDA synthesis were verified. Thanks to [shopsD](https://github.com/shopsD) for the original [Docker contribution](https://github.com/Xerophayze/TTS-Story/pull/46).
- **Library security fix:** Library requests now validate job and file paths. Thanks to **Kayra ([@kayrastos](https://github.com/kayrastos)) / VELNAR** for reporting the issue privately and reviewing the fix. **Update and restart TTS-Story.** The app now listens on the local computer by default; enable LAN access under **Settings → Network & remote admin** only if you need it. See [network setup and private reporting](SECURITY.md).
- **[Faster Audio Library](docs/help/library/audio-library.md):** Existing productions are indexed on first use, so later starts can show the saved listing while changes are checked in the background.
- **[Claude text prep](docs/help/llm/cloud-providers.md):** Direct Anthropic support for manuscript prep and speaker profiles, verified live with Claude Sonnet 5.5. Profile generation also works with the built-in instructions when no override is set. Based on work by [ToxicToucan](https://github.com/ToxicToucan).
- **[Experimental opening-tag prep](docs/help/create-audio/speaker-tags.md):** Try an opening-tag-only prompt that converts model output back to paired tags. The standard directed prompt remains available.

## Interface tour

The redesigned Estudio interface, shown with Lewis Carroll's *Alice's Adventures in Wonderland*. Click any screenshot to view it full size.

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Manuscript and Cast</strong><br />
      <a href="docs/screenshots/studio-manuscript.jpg">
        <img src="docs/screenshots/studio-manuscript.jpg" alt="Estudio script view with passage directions, detected speakers, voice assignments, and Ready indicators" width="420" />
      </a><br />
      <sub>Read the directed script and manage the cast alongside it.</sub>
    </td>
    <td align="center" width="50%">
      <strong>Speaker properties</strong><br />
      <a href="docs/screenshots/studio-speaker-properties.jpg">
        <img src="docs/screenshots/studio-speaker-properties.jpg" alt="Speaker drawer with character profile, voice type, selected sample playback, pitch, speed, and voice design" width="420" />
      </a><br />
      <sub>Assign and preview voices, tune delivery, and mark speakers Ready.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Audio Library</strong><br />
      <a href="docs/screenshots/studio-library.jpg">
        <img src="docs/screenshots/studio-library.jpg" alt="Audio Library with an expanded audiobook chapter collection, durations, review buttons, and export controls" width="420" />
      </a><br />
      <sub>Browse productions, listen by chapter, review chunks, and export audio.</sub>
    </td>
    <td align="center" width="50%">
      <strong>Chunk review and repair</strong><br />
      <a href="docs/screenshots/studio-chunk-review.jpg">
        <img src="docs/screenshots/studio-chunk-review.jpg" alt="Chapter chunk editor with editable voice direction and text, engine and voice selectors, audio effects, and silence controls" width="420" />
      </a><br />
      <sub>Edit individual lines and delivery cues without redoing the whole book.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Voice libraries</strong><br />
      <a href="docs/screenshots/studio-voice-library.jpg">
        <img src="docs/screenshots/studio-voice-library.jpg" alt="Voices workspace with Kokoro preset previews grouped by language and tabs for reference samples, blends, voice creation, and Gemini cloud voices" width="420" />
      </a><br />
      <sub>Explore presets, reusable samples, blends, and designed voices.</sub>
    </td>
    <td align="center" width="50%">
      <strong>Engine management</strong><br />
      <a href="docs/screenshots/studio-engine-settings.jpg">
        <img src="docs/screenshots/studio-engine-settings.jpg" alt="Engine settings separating local engines, cloud connections, and utilities, with readiness status and repair and removal controls" width="420" />
      </a><br />
      <sub>Manage isolated local engines, cloud connections, and optional tools.</sub>
    </td>
  </tr>
</table>

## Highlights

- **Prepare:** Import a document, tag speakers and chapters, or use optional AI text prep with Claude, Gemini, Atlas Cloud, OpenRouter, LM Studio, or Ollama.
- **Cast and direct:** Pick preset or blended voices, clone from reusable reference samples, or design new voices with compatible engines. Control delivery, pronunciation, pitch, speed, and pauses.
- **Generate:** Run jobs with progress and ETA, pause and resume, and recover from interruptions. Output separate chapters, a combined story, or both.
- **Review and export:** Listen by chapter, regenerate only the lines or speakers you need, edit metadata, and export MP3 or chaptered M4B. Guided Tours and searchable Help are built in.

## Installation

Initial setup installs the lightweight TTS-Story application, shared audio tools, and core dependencies. It no longer downloads every local TTS engine or its model stack.

In **Settings → Engine Settings**, install only the local engines you need or configure a connected provider. Local engines use isolated environments. See [engine installation and removal](docs/help/settings/engine-management.md).

### Windows

1. Right-click and save [install-update.bat](https://github.com/Xerophayze/TTS-Story/raw/main/install-update.bat).
2. Run `install-update.bat` and allow setup to finish.
3. Run `run.bat`.
4. Open [http://localhost:5000](http://localhost:5000).

The Windows installer manages the required Python 3.11 core environment. When you later install a local engine from Engine Settings, its installer selects compatible CPU or NVIDIA CUDA packages where that engine supports them, including RTX 50-series/Blackwell handling.

### Linux and macOS

```bash
git clone https://github.com/Xerophayze/TTS-Story.git
cd TTS-Story
chmod +x install-update.sh run.sh
./install-update.sh
./run.sh
```

Linux/macOS setup supports Python 3.9 through 3.12. Apple Silicon uses unified memory rather than a separate VRAM pool; supported engines may use MPS, while the heavier CUDA-focused engines can be substantially slower on CPU.

### Pinokio

1. Open the TTS-Story community page in Pinokio and select **Install**.
2. Wait until the terminal reaches **Setup Complete**.
3. Select **Start**, then **Open Web UI**.

If an older Pinokio installation stopped partway through setup, use **Factory Reset** and install again.

### Updates and repair

Run `install-update.bat` on Windows, `./install-update.sh` on Linux/macOS, or select **Update** in Pinokio. Normal updates reuse healthy environments and reconcile the core application without automatically installing optional engines.

For a comprehensive repair:

```bash
# Windows
setup.bat --repair

# Linux/macOS
./setup.sh --repair
```

## Supported Engines and Hardware

TTS-Story offers both local and connected generation engines. Qwen3 VoiceDesign and OmniVoice Design are additional Voice Creation workflows rather than full-job engines.

### Local engine hardware guide

Upgrading an existing installation? In **Settings → Engines**, use **Update / Repair** for the engines you use, then check the model selection. Saved model IDs are preserved. VoxCPM2 supports voice design and directed cloning; Kitten TTS 2 Nano has a new voice list. For older Kitten projects, keep the 0.8 model or reassign the voices.

The figures below are practical planning ranges for the current adapters and default precision, not guaranteed minimums. **Free VRAM** matters: an 8 GB card with 2 GB already occupied does not provide 8 GB to the model.

| Local engine | Processing support | Approximate free VRAM to plan for | CPU-only use | Important notes |
|---|---|---:|---|---|
| **[Kokoro-82M](docs/help/engines/kokoro.md)** | CPU or NVIDIA CUDA | **0 GB required**; allow roughly **1–2 GB** when using CUDA | **Practical** | Lightweight built-in voices and local blends. |
| **[Chatterbox Turbo](docs/help/engines/chatterbox.md)** | NVIDIA CUDA recommended | About **8 GB** | Selectable, but slow | English voice cloning in an isolated environment, avoiding Qwen3 dependency conflicts. |
| **[VoxCPM2](docs/help/engines/voxcpm.md)** | NVIDIA CUDA recommended | About **8 GB** | Selectable, but impractical for long books | 48 kHz voice design and directed cloning, no transcript required. Legacy 1.5 remains selectable. |
| **[Qwen3-TTS CustomVoice / Clone](docs/help/engines/qwen3.md)** | NVIDIA CUDA recommended | Roughly **6–8 GB** in bf16/fp16; **8 GB+ recommended** | Selectable, but impractical for long books | Each mode normally loads its own 1.7B model. |
| **[OmniVoice Clone](docs/help/engines/omnivoice.md)** | NVIDIA CUDA, Apple MPS, or CPU | Roughly **4–6 GB** in float16; **8 GB is safer** | Supported, but extremely slow | Isolated environment; transcription or float32 can increase memory use. |
| **[Pocket TTS Preset / Clone](docs/help/engines/pocket-tts.md)** | CPU only | **0 GB** | **Designed for CPU** | Pocket TTS 4: seven languages and lightweight English variants. |
| **[KittenTTS](docs/help/engines/kitten-tts.md)** | CPU only | **0 GB** | **Designed for CPU** | Kitten TTS 2 Nano: 37 voices across eight languages. Legacy 0.8 available. |
| **[IndexTTS 2.5](docs/help/engines/index-tts.md)** | NVIDIA CUDA strongly recommended | Plan for **8–12 GB** with emotion guidance; usage varies with precision and text | Selectable, but very slow | Isolated multilingual cloning with passage-level emotion guidance; version 2 also remains selectable. |
| **[Dot.TTS](docs/help/engines/dots-tts.md)** | NVIDIA CUDA strongly recommended | Plan for roughly **10–12 GB** | Installation may work, but inference can be impractical | 48 kHz cloning with optional two-step distilled MeanFlow. |
| **[Audio8 Realistic Air](docs/help/engines/audio8-tts.md)** | NVIDIA CUDA recommended; CPU fallback | Benchmark pending; the BF16 model is compact but codec and generation state add overhead | Available in FP32, but potentially slow | 44.1 kHz cloning in 23 languages; exact reference transcript required; sentence-preserving soft and hard chunk limits. |
| **[Breeze TTS 2](docs/help/engines/breeze-tts-2.md)** | NVIDIA CUDA required | About **7.7 GB** eager; **12 GB recommended**. Fast mode uses about **14.4 GB**; **24 GB recommended** | Not supported by the official runtime | English/Chinese voice design, cloning, and direction. Model weights and self-hosted outputs are research/non-commercial only. Linux is upstream-supported; native Windows integration is experimental. |

### Cloud engine requirements

Cloud engines perform model inference remotely and therefore require **no local TTS VRAM**. Normal system RAM and CPU are still used for text handling, downloads, effects, merging, and encoding.

| Cloud engine | Local VRAM | Account or service requirement | Main consideration |
|---|---:|---|---|
| **Kokoro · Replicate** | **0 GB** | Replicate API token and billing/credits | Provider queues and prediction charges apply. |
| **Chatterbox · Replicate** | **0 GB** | Replicate API token and billing/credits | Text and assigned reference audio are sent to Replicate. |
| **[Microsoft Azure Speech](docs/help/engines/azure-speech.md)** | **0 GB** | Azure Speech key, matching region, and quota | Supported regional service with usage billing. |
| **[Microsoft Edge TTS](docs/help/engines/edge-tts.md)** | **0 GB** | Internet connection; no API key | Experimental consumer endpoint with no availability guarantee. |
| **[ElevenLabs](docs/help/engines/elevenlabs.md)** | **0 GB** | API key, model/voice access, and character quota | Subscription and concurrency limits apply. |
| **[Gemini TTS · Flash / Flash-Lite](docs/help/engines/gemini-tts.md)** | **0 GB** | Dedicated Gemini TTS API key, model access, and quota | Preset or Google-hosted designed voices, passage direction, and billable cloud requests; local reference samples are not uploaded. |
| **[Breeze API](docs/help/engines/breeze-api.md)** | **0 GB** | API key, credits, model and local sample or saved voice ID | Production-scoped uploads, cloning and passage direction. Commercial outputs require an active paid subscription at generation time, not just credits. Separate from local Breeze. |
| **[OpenAI / compatible TTS](docs/help/engines/openai-tts.md)** | **0 GB** | OpenAI key, or a compatible endpoint and any credentials it requires | Experimental Realtime narration for OpenAI; `/audio/speech` for compatible services. |
| **[LocalAI TTS](docs/help/engines/localai-tts.md)** | Depends on the LocalAI host | Running LocalAI server with a TTS model; key only if authentication is enabled | Discovers TTS models and saved profiles, while also accepting freeform voice/speaker IDs and language values for models that do not advertise a voice catalog. |

VRAM use changes with precision, attention backend, chunk length, transcription device, drivers, and other loaded applications. FP16/bfloat16 generally use less memory than float32. NVIDIA CUDA is the primary tested path for the heavier local engines. Setup detects and validates optional FlashAttention 2 for Qwen3; when its CUDA/C++ build toolchain is unavailable, TTS-Story automatically uses PyTorch SDPA acceleration instead.

For model-specific controls, languages, privacy, and limitations, see the [Engine Reference and Comparison](docs/help/engines/overview.md).

## Basic Workflow

1. In **Generate**, paste text or import a document. Use **Prep Text** if needed, then review the speakers and sections.
2. Select an engine, assign voices in **Cast**, and use **Quick Test** before starting a full job.
3. Choose chapter and output options, then select **Generate Audio** and track progress in **Job Queue**.
4. In **Audio Library**, listen, repair or rebuild as needed, and export the result.

Follow the in-app **Guided Tours** or the [first-audio walkthrough](docs/help/start-here/quick-start.md).

## Voice Cloning

In **Voices → Voice prompts**, upload a clean recording you have permission to use. Add an accurate transcript if the engine supports or requires it. Assign the sample to a speaker and preview it before generating a full job. See [Reference Voice Prompts](docs/help/voices/voice-prompts.md) for formats and recording guidance.

## Speaker Tags

Use matching opening and closing tags:

```text
[narrator]The wind moved through the trees.[/narrator]
[alice-female]Did you hear that?[/alice-female]
[marcus-male]Stay close. I'll check outside.[/marcus-male]
```

Speaker names may contain letters, numbers, underscores, and hyphens. When valid speaker-tagged blocks are present, untagged story text may not be synthesized, so review all tags before generating.

See [Speaker and Expression Tags](docs/help/create-audio/speaker-tags.md).

## Performance Guidance

Test one representative chapter before starting a full book; the first preview can include downloads and model warmup. For CPU use, start with Kokoro, Pocket TTS, or KittenTTS. If a GPU model runs out of memory, free VRAM, shorten the engine’s chunks, or switch to a lighter engine. See [Performance Tuning](docs/help/settings/performance.md) for more.

## Help and Troubleshooting

Open the **Help** tab inside TTS-Story for searchable, screenshot-guided instructions. The **?** buttons beside interface controls open the relevant article directly. The same documentation is available under [`docs/help`](docs/help).

Integrating with TTS-Story? The [API Reference (`docs/help/developers/api-reference.md`)](docs/help/developers/api-reference.md) covers network authentication, curl and Python examples, and endpoints for text prep, voices, generation, and downloads. The same reference is available in **Help Center → Developers → API Reference**.

[First-run checklist](docs/help/start-here/first-run.md) · [Troubleshooting checklist](docs/help/troubleshooting/overview.md) · [Prepare an issue report](docs/help/troubleshooting/report-an-issue.md)

## Local Settings and Privacy

Settings and provider API keys are saved locally in `config.json`; the network API key is stored as a hash. The file is excluded from Git. Never commit it, share it, or attach it to a public issue.

Local engines keep manuscript text and synthesis on the computer after required downloads. Cloud TTS providers receive the text they synthesize, and cloud cloning services may also receive reference audio. Cloud LLM providers receive the portions sent through Prep Text.

See [Local Data, API Keys, and Backups](docs/help/settings/data-storage.md) and [Configure Online Services Safely](docs/help/start-here/online-services.md).

## License

TTS-Story's application code is licensed under [Apache 2.0](LICENSE). Third-party code, model weights, voice samples, and hosted services retain their own licenses and terms; this license does not replace them or grant commercial rights to every engine's output. Check the selected project's license/model card and the provider's terms before use or redistribution.

## Credits

TTS-Story integrates the work of the following projects, authors, and providers. Optional engines and remote connections are used only when installed or configured; inclusion here does not imply sponsorship or endorsement.

### Interface contributions

- **Estudio workspace redesign** by [LaMarCab76](https://github.com/LaMarCab76), contributed through [pull request #43](https://github.com/Xerophayze/TTS-Story/pull/43): the redesigned Generate and Cast workspace, speaker drawer, Job Queue, Library, Voices, Settings, Help, and associated interface assets and documentation.

### Speech models and inference projects

- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) by hexgrad
- [Chatterbox](https://github.com/resemble-ai/chatterbox) by Resemble AI
- [VoxCPM](https://github.com/OpenBMB/VoxCPM) by OpenBMB
- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by the Qwen team
- [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) by Kyutai
- [KittenTTS](https://github.com/KittenML/KittenTTS) by KittenML
- [IndexTTS](https://github.com/index-tts/index-tts) by the Bilibili IndexTTS team
- [OmniVoice](https://github.com/k2-fsa/OmniVoice) by the OmniVoice authors and k2-fsa contributors
- [Dot.TTS / dots.tts](https://github.com/studio-dots-ai/dots.tts) by the dots.tts team (originally hosted under RedNote HiLab)
- [Audio8 TTS](https://github.com/Edge0-AI/Audio8_TTS) by the Audio8 / Edge0 team; [model card](https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air)
- [Breeze TTS 2](https://github.com/breezeblue-ai/breeze-tts) by BreezeBlue; [original model](https://huggingface.co/BreezeBlue/Breeze-TTS-2)
- [Breeze-TTS-2.cpp](https://github.com/HoppouAI/Breeze-TTS-2.cpp) and its [GGUF conversions](https://huggingface.co/HoppouAI/Breeze-TTS-2.cpp) by HoppouAI — the community C++/Vulkan implementation used by our Breeze Q8 backend, built on [ggml](https://github.com/ggml-org/ggml). Credit for the original model remains with BreezeBlue.
- [StyleTTS 2](https://github.com/yl4579/StyleTTS2) by Yinghao Aaron Li and coauthors — upstream architecture acknowledged by Kokoro, not a separate selectable TTS-Story engine.

### Remote services and local API connections

- [LocalAI](https://github.com/mudler/LocalAI) by Ettore Di Giacinto (mudler) and contributors — self-hosted TTS connection; individual backend models retain their own authorship and licenses.
- [BreezeBlue](https://breezeblue.ai/) — hosted Breeze synthesis and voice storage.
- [Microsoft Azure Speech](https://azure.microsoft.com/en-us/products/ai-foundry/tools/speech) — hosted speech synthesis.
- [edge-tts](https://github.com/rany2/edge-tts) by rany2 and contributors — community client used for the experimental Microsoft Edge online TTS connection; not the Azure SDK or an official Microsoft client.
- [ElevenLabs](https://elevenlabs.io/) and [Replicate](https://replicate.com/) — hosted speech/model inference.
- [OpenAI](https://openai.com/) — API conventions supported by our OpenAI-compatible TTS and LLM connections. A compatible endpoint may be operated by another provider; compatibility does not imply an OpenAI-hosted model.
- [Google Gemini](https://ai.google.dev/) by Google — manuscript preparation plus optional cloud TTS and hosted voice design, using separate LLM and TTS API-key settings.
- [Anthropic Claude](https://www.anthropic.com/), [Atlas Cloud](https://www.atlascloud.ai/), and [OpenRouter](https://openrouter.ai/) — LLM connections for manuscript preparation.
- [Ollama](https://ollama.com/) and [LM Studio](https://lmstudio.ai/) — local LLM server connections for manuscript preparation.

### Audio tools, transcription, and supporting libraries

- [FFmpeg](https://ffmpeg.org/) and its contributors — encoding, merging, metadata, and audio processing; Windows build distributions from [Gyan](https://www.gyan.dev/ffmpeg/builds/) and [BtbN](https://github.com/BtbN/FFmpeg-Builds).
- [Rubber Band](https://breakfastquay.com/rubberband/) by Breakfast Quay and [SoX](https://sourceforge.net/projects/sox/) by the SoX contributors — time/pitch processing and audio utilities.
- [FunASR](https://github.com/modelscope/FunASR) and [SenseVoice](https://github.com/FunAudioLLM/SenseVoice) by their respective teams — automatic reference-sample transcription.
- [eSpeak NG](https://github.com/espeak-ng/espeak-ng) and [Misaki](https://github.com/hexgrad/misaki) — pronunciation/phonemization support for applicable engines.
- [PyTorch](https://pytorch.org/), [Hugging Face Transformers](https://github.com/huggingface/transformers), and [Hugging Face Hub](https://github.com/huggingface/huggingface_hub) — model execution, loading, and distribution; optional [FlashAttention](https://github.com/Dao-AILab/flash-attention) by Dao-AILab and contributors.
- [Flask](https://flask.palletsprojects.com/) by Pallets — web application framework.
- [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [librosa](https://librosa.org/), [SoundFile](https://github.com/bastibe/python-soundfile), [pydub](https://github.com/jiaaro/pydub), and [pyloudnorm](https://github.com/csteinmetz1/pyloudnorm) — numerical, waveform, and loudness processing.
- Document import and help rendering use [python-docx](https://python-docx.readthedocs.io/), [pypdf](https://pypdf.readthedocs.io/), [EbookLib](https://github.com/aerkalov/ebooklib), [Beautiful Soup](https://www.crummy.com/software/BeautifulSoup/), [striprtf](https://github.com/joshy/striprtf), [odfpy](https://github.com/eea/odfpy), and [Python-Markdown](https://python-markdown.github.io/).
- [TTS Samples](https://github.com/yaph/tts-samples) by yaph — external sample library; respect the rights and terms of each reference recording.

These are project acknowledgements, not an exhaustive transitive-dependency or license-compliance inventory. See [core requirements](requirements.txt) and [optional engine requirements](requirements-engines/) for dependency details, and preserve the applicable upstream license and notice files when redistributing components.

## Support

For bugs and feature requests, open a [GitHub issue](https://github.com/Xerophayze/TTS-Story/issues). Report vulnerabilities [privately](SECURITY.md) instead.

[Support TTS-Story and our other projects](https://xerophayze.com/store.html?category=patron+support).
