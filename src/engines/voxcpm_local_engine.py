"""VoxCPM2 voice design/directed cloning and legacy 1.5 continuation."""
from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf
try:
    import torch
except ImportError:  # Core-only installs do not include local engine runtimes.
    torch = None  # type: ignore[assignment]

from .base import EngineCapabilities, TtsEngineBase, VoiceAssignment
from ..audio_effects import AudioPostProcessor, VoiceFXSettings
from ..voice_directions import compose_voice_direction

logger = logging.getLogger(__name__)

# Disable HuggingFace Hub symlinks warning on Windows
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

try:
    from huggingface_hub import snapshot_download
    from voxcpm import VoxCPM  # type: ignore

    VOXCPM_AVAILABLE = torch is not None
except ImportError:  # pragma: no cover - optional dependency
    VoxCPM = None  # type: ignore[assignment]
    snapshot_download = None  # type: ignore[assignment]
    VOXCPM_AVAILABLE = False


class VoxCPMLocalEngine(TtsEngineBase):
    """Offline VoxCPM engine with voice cloning support."""

    name = "voxcpm_local"
    capabilities = EngineCapabilities(
        supports_voice_cloning=True,
        supports_emotion_tags=True,
        supported_languages="zh en ar my da nl fi fr de el he hi id it ja km ko lo ms no pl pt ru es sw sv tl th tr vi".split(),
    )

    def __init__(
        self,
        *,
        device: str = "auto",
        model_id: str = "openbmb/VoxCPM2",
        default_prompt: Optional[str] = None,
        default_prompt_text: Optional[str] = None,
        cfg_value: float = 2.0,  # Lower CFG for stability - high values cause artifacts/skips
        inference_timesteps: int = 10,
        normalize: bool = True,  # Enable text normalization for numbers/abbreviations
        denoise: bool = False,
    ):
        if not VOXCPM_AVAILABLE:
            raise ImportError("voxcpm is not installed. Run setup to enable VoxCPM local mode.")

        resolved_device = self._resolve_device(device)
        if resolved_device.startswith("cuda") and torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
            logger.info("Enabled cuDNN benchmark mode for faster inference")
        logger.info("Loading VoxCPM model=%s device=%s", model_id, resolved_device)

        # Download model to local directory to avoid Windows symlink issues
        # Use a local cache directory within the project to bypass HF Hub symlink requirements
        local_model_dir = Path(
            os.environ.get("TTS_STORY_ENGINE_MODEL_ROOT")
            or Path(__file__).parent.parent.parent / "models" / "voxcpm"
        )
        local_model_dir.mkdir(parents=True, exist_ok=True)
        model_path = local_model_dir / model_id.replace("/", "_")

        if not all((model_path / filename).is_file() for filename in
                   ("config.json", "model.safetensors", "audiovae.pth", "tokenizer.json")):
            logger.info("Downloading VoxCPM model to %s (this may take a few minutes)...", model_path)
            snapshot_download(
                repo_id=model_id,
                local_dir=str(model_path),
            )

        architecture = json.loads((model_path / "config.json").read_text(encoding="utf-8")).get("architecture", "")
        self.is_v2 = architecture.lower() == "voxcpm2"
        if not self.is_v2:
            self.capabilities = EngineCapabilities(supports_voice_cloning=True, supported_languages=["en", "zh"])
        self.model = VoxCPM.from_pretrained(
            str(model_path), device=resolved_device, load_denoiser=denoise, optimize=False,
        )

        self.device = resolved_device
        self.model_id = model_id
        self.default_prompt = default_prompt
        self.default_prompt_text = default_prompt_text
        self.cfg_value = float(cfg_value)
        self.inference_timesteps = int(inference_timesteps)
        self.normalize = bool(normalize)
        self.denoise = bool(denoise)
        self.post_processor = AudioPostProcessor()

        # Initialize ASR model for automatic transcription (lazy loaded)
        self._asr_model = None
        self._transcript_cache: Dict[str, str] = {}  # In-memory cache
        
        # Persistent transcript storage in data/voice_prompts/transcripts.json
        self._transcripts_file = Path(__file__).parent.parent.parent / "data" / "voice_prompts" / "transcripts.json"
        self._load_persistent_transcripts()

    @property
    def sample_rate(self) -> int:
        try:
            return int(self.model.tts_model.sample_rate)
        except Exception:
            return 48000 if self.is_v2 else 44100

    def _render(self, text, prompt_path, prompt_text, instruction=""):
        options = dict(cfg_value=self.cfg_value, inference_timesteps=self.inference_timesteps,
                       normalize=self.normalize, denoise=self.denoise)
        if self.is_v2:
            # The model expects a single parenthesized prefix. Normalize speech
            # separately so the text normalizer cannot strip the control syntax.
            cue = re.sub(r"\s+", " ", re.sub(r"[()（）]", " ", instruction)).strip()
            if cue:
                if self.normalize:
                    from voxcpm.utils.text_normalize import TextNormalizer
                    if self.model.text_normalizer is None:
                        self.model.text_normalizer = TextNormalizer()
                    text = self.model.text_normalizer.normalize(text)
                options["normalize"] = False
                text = f"({cue}){text}"
            return self.model.generate(text=text, reference_wav_path=prompt_path, **options)
        if prompt_path and not prompt_text:
            prompt_text = self._transcribe_audio(prompt_path)
            if not prompt_text:
                raise ValueError("VoxCPM 1.5 needs a reference transcript. Add one or use VoxCPM2.")
        return self.model.generate(text=text, prompt_wav_path=prompt_path,
                                   prompt_text=prompt_text if prompt_path else None, **options)

    def generate_audio(
        self,
        text: str,
        voice: Optional[str] = None,
        lang_code: Optional[str] = None,
        speed: float = 1.0,
        sample_rate: Optional[int] = None,
        audio_prompt_path: Optional[str] = None,
        fx_settings=None,
        **_kwargs,
    ) -> np.ndarray:
        """Single-clip synthesis for preview use (skips SoX post-processing)."""
        design = _kwargs.get("design_instruction")
        if design and not self.is_v2:
            raise ValueError("Voice design requires VoxCPM2.")
        prompt_path = None if design else (audio_prompt_path or self.default_prompt)
        prompt_text = _kwargs.get("prompt_text") or self.default_prompt_text
        if prompt_path:
            prompt_path = self._resolve_prompt_path(prompt_path)
        instruction = design or compose_voice_direction(_kwargs.get("extra"), _kwargs.get("delivery_instruction"))
        if design and _kwargs.get("seed") is not None:
            torch.manual_seed(int(_kwargs["seed"]))
        wav = self._render(text, prompt_path, prompt_text, instruction)
        audio = np.asarray(wav, dtype=np.float32)
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val * 0.95
        return audio

    def generate_batch(
        self,
        segments: List[Dict],
        voice_config: Dict[str, Dict],
        output_dir: Path,
        speed: float = 1.0,
        sample_rate: Optional[int] = None,
        progress_cb=None,
        chunk_cb=None,
        parallel_workers: int = 1,
        group_by_speaker: bool = False,
    ) -> List[str]:
        if sample_rate and sample_rate != self.sample_rate:
            logger.warning(
                "VoxCPM outputs at %s Hz. Requested sample rate %s will be resampled during merge.",
                self.sample_rate,
                sample_rate,
            )
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Group non-consecutive same-speaker segments together so the model
        # processes all chunks for one voice before switching to the next,
        # avoiding repeated prompt re-encoding on every speaker switch.
        # Stamp each segment with its narrative order_index before any grouping
        # so filenames always reflect playback order regardless of processing order.
        _order = 0
        for original_index, seg in enumerate(segments):
            seg["_original_segment_index"] = original_index
            seg["_chunk_order_start"] = _order
            _order += len(seg.get("chunks") or [])
        total_chunks_count = _order

        if group_by_speaker and len(segments) > 1:
            seen: List[str] = []
            by_spk: Dict[str, List] = {}
            for seg in segments:
                spk = seg.get("speaker") or "default"
                if spk not in by_spk:
                    seen.append(spk)
                    by_spk[spk] = []
                by_spk[spk].append(seg)
            segments = [seg for spk in seen for seg in by_spk[spk]]

        files: List[Optional[str]] = [None] * total_chunks_count
        for seg_idx, segment in enumerate(segments):
            speaker = segment["speaker"]
            chunks = segment["chunks"]
            assignment = self._voice_assignment_for(voice_config, speaker)
            delivery = segment.get("delivery_instruction") or segment.get("emotion") or ""
            assignment.extra["delivery_instruction"] = delivery
            logger.info(
                "VoxCPM segment %s/%s speaker=%s voice_prompt=%s",
                seg_idx + 1,
                len(segments),
                speaker,
                assignment.audio_prompt_path,
            )

            for chunk_idx, chunk_text in enumerate(chunks):
                order_index = segment["_chunk_order_start"] + chunk_idx
                output_path = output_dir / f"chunk_{order_index:04d}.wav"
                audio = self._synthesize(chunk_text, assignment)
                sf.write(str(output_path), audio, self.sample_rate)
                files[order_index] = str(output_path)
                if callable(progress_cb):
                    try:
                        progress_cb()
                    except Exception:
                        # JobPaused or other cancellation exception - re-raise so caller handles it
                        raise
                if callable(chunk_cb):
                    chunk_meta = {
                        "speaker": speaker,
                        "text": chunk_text,
                        "segment_index": segment["_original_segment_index"],
                        "delivery_instruction": delivery,
                        "chunk_index": chunk_idx,
                        "order_index": order_index,
                    }
                    chunk_cb(chunk_idx, chunk_meta, str(output_path))

        return [path for path in files if path]

    def cleanup(self) -> None:  # pragma: no cover
        logger.info("Cleaning up VoxCPM Local engine resources")
        try:
            # Unload ASR model first (SenseVoice)
            if hasattr(self, "_asr_model") and self._asr_model is not None:
                logger.info("Unloading SenseVoice ASR model")
                del self._asr_model
                self._asr_model = None
        except Exception:
            pass
        try:
            # Unload main VoxCPM model
            if hasattr(self, "model") and self.model is not None:
                logger.info("Unloading VoxCPM TTS model")
                del self.model
                self.model = None
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            allocated = torch.cuda.memory_allocated(0) / 1024**3
            logger.info("GPU memory after VoxCPM cleanup: %.2f GB", allocated)

    def _voice_assignment_for(self, voice_config: Dict[str, Dict], speaker: str) -> VoiceAssignment:
        payload = voice_config.get(speaker) or voice_config.get("default") or {}
        return VoiceAssignment(
            voice=payload.get("voice"),
            lang_code=payload.get("lang_code"),
            audio_prompt_path=payload.get("audio_prompt_path"),
            fx_payload=payload.get("fx"),
            speed_override=payload.get("speed"),
            extra=dict(payload.get("extra") or {}),
        )

    def _resolve_prompt_path(self, prompt_path: Optional[str]) -> Optional[str]:
        if not prompt_path:
            return None
        resolved = Path(prompt_path)
        if resolved.exists():
            final_path = str(resolved)
        else:
            # Check in data/voice_prompts directory (shared with Chatterbox)
            voice_prompts_dir = Path(__file__).parent.parent.parent / "data" / "voice_prompts"
            in_prompts_dir = voice_prompts_dir / prompt_path
            if in_prompts_dir.exists():
                final_path = str(in_prompts_dir)
            # Also check if it's just a filename without the directory prefix
            elif not resolved.is_absolute():
                in_prompts_dir_name = voice_prompts_dir / Path(prompt_path).name
                if in_prompts_dir_name.exists():
                    final_path = str(in_prompts_dir_name)
                else:
                    raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
            else:
                raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
        
        # Warn about lossy formats that can cause audio artifacts
        ext = Path(final_path).suffix.lower()
        if ext in (".mp3", ".aac", ".ogg", ".m4a", ".wma"):
            logger.warning(
                "Voice prompt '%s' uses lossy compression (%s). "
                "This can cause audio artifacts and skips in generated speech. "
                "For best quality, use WAV or FLAC files.",
                Path(final_path).name, ext
            )
        
        return final_path

    def _get_audio_hash(self, audio_path: str) -> str:
        """Get a hash key for an audio file based on filename and modification time."""
        path = Path(audio_path)
        # Use filename + file size + mtime for a quick unique key
        stat = path.stat()
        key_data = f"{path.name}:{stat.st_size}:{stat.st_mtime}"
        return hashlib.md5(key_data.encode()).hexdigest()[:16]

    def _load_persistent_transcripts(self) -> None:
        """Load transcripts from JSON file."""
        if self._transcripts_file.exists():
            try:
                with open(self._transcripts_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self._transcript_cache = data.get("transcripts", {})
                    logger.info("Loaded %d cached transcripts from %s", 
                               len(self._transcript_cache), self._transcripts_file.name)
            except Exception as e:
                logger.warning("Failed to load transcripts file: %s", e)
                self._transcript_cache = {}

    def _save_persistent_transcripts(self) -> None:
        """Save transcripts to JSON file."""
        try:
            self._transcripts_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._transcripts_file, "w", encoding="utf-8") as f:
                json.dump({"transcripts": self._transcript_cache}, f, indent=2, ensure_ascii=False)
            logger.debug("Saved %d transcripts to %s", len(self._transcript_cache), self._transcripts_file.name)
        except Exception as e:
            logger.warning("Failed to save transcripts file: %s", e)

    def _transcribe_audio(self, audio_path: str) -> Optional[str]:
        """Automatically transcribe reference audio using SenseVoice ASR."""
        # Use a hash key that includes file metadata for cache lookup
        cache_key = self._get_audio_hash(audio_path)
        
        # Check persistent cache first
        if cache_key in self._transcript_cache:
            logger.info("Using cached transcript for %s", Path(audio_path).name)
            return self._transcript_cache[cache_key]

        try:
            from funasr import AutoModel as FunASRAutoModel
        except ImportError:
            logger.warning("SenseVoice (funasr) not available for automatic transcription. "
                          "Install with: pip install funasr")
            return None

        try:
            # Lazy load ASR model
            if self._asr_model is None:
                logger.info("Loading SenseVoice ASR model for automatic transcription...")
                self._asr_model = FunASRAutoModel(
                    model="iic/SenseVoiceSmall",
                    trust_remote_code=True,
                    device=self.device,
                    disable_update=True,  # Prevent network check on every load
                )

            # Transcribe the audio
            result = self._asr_model.generate(input=audio_path, batch_size_s=0)
            if result and len(result) > 0:
                # SenseVoice returns list of dicts with 'text' key
                transcript = result[0].get("text", "").strip()
                if transcript:
                    # Clean SenseVoice special tags like <|en|><|NEUTRAL|><|Speech|><|woitn|>
                    transcript = re.sub(r'<\|[^|]+\|>', '', transcript).strip()
                    if transcript:
                        # Cache the result persistently
                        self._transcript_cache[cache_key] = transcript
                        self._save_persistent_transcripts()
                        logger.info("Auto-transcribed and cached: %s -> %r", Path(audio_path).name, transcript[:80])
                        return transcript
        except Exception as e:
            logger.warning("Failed to auto-transcribe reference audio: %s", e)

        return None

    def _synthesize(self, text: str, assignment: VoiceAssignment) -> np.ndarray:
        prompt_path = assignment.audio_prompt_path or self.default_prompt
        prompt_text = assignment.extra.get("prompt_text") or self.default_prompt_text
        fx_settings = VoiceFXSettings.from_payload(assignment.fx_payload)

        # Convert MP3 voice prompts to WAV to prevent artifacts
        from ..audio_effects import convert_mp3_to_wav_if_needed
        temp_mp3_conv = None
        if prompt_path:
            prompt_path = self._resolve_prompt_path(prompt_path)
            prompt_path, temp_mp3_conv = convert_mp3_to_wav_if_needed(prompt_path)

        temp_prompt = None
        try:
            if prompt_path and fx_settings:
                temp_prompt = self.post_processor.prepare_prompt_audio(prompt_path, fx_settings)
                if temp_prompt:
                    prompt_path = str(temp_prompt)
                    if fx_settings.tone != "neutral":
                        fx_settings = VoiceFXSettings(pitch_semitones=0.0, speed=1.0, tone=fx_settings.tone)
                    else:
                        fx_settings = None

            cue = compose_voice_direction(assignment.extra, assignment.extra.get("delivery_instruction"))
            wav = self._render(text, prompt_path, prompt_text, cue)
        finally:
            if temp_prompt:
                Path(temp_prompt).unlink(missing_ok=True)
            if temp_mp3_conv:
                temp_mp3_conv.unlink(missing_ok=True)

        if fx_settings:
            wav = self.post_processor.apply(wav, self.sample_rate, fx_settings)
        audio = np.asarray(wav, dtype=np.float32)
        
        # Normalize audio to prevent clipping and reduce artifacts
        max_val = np.abs(audio).max()
        if max_val > 0:
            # Normalize to 0.95 to leave headroom and prevent clipping
            audio = audio / max_val * 0.95
        
        return self.post_processor.apply_sox_post(audio, self.sample_rate)

    def _resolve_device(self, device: str) -> str:
        device = (device or "auto").strip().lower()
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device
