"""Offline contract tests for the optional engine workers and casting UI."""
from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import app
from src.engines import audio8_tts_engine as air, kitten_tts_engine as kitten
from src.engines import pocket_tts_engine as pocket, voxcpm_local_engine as vox


def fake_vox():
    engine = vox.VoxCPMLocalEngine.__new__(vox.VoxCPMLocalEngine)
    engine.model = SimpleNamespace(generate=Mock(return_value=np.ones(480, dtype=np.float32)))
    engine.is_v2 = True
    engine.default_prompt = engine.default_prompt_text = None
    engine.normalize = engine.denoise = False
    engine.cfg_value, engine.inference_timesteps = 2, 10
    engine.post_processor = SimpleNamespace(apply_sox_post=lambda audio, rate: audio)
    return engine


def test_voxcpm2_directed_clone_preserves_text_and_metadata(tmp_path):
    engine = fake_vox()
    sample = tmp_path / "sample.wav"
    sample.touch()
    extra = {"speaker_profile": {"voice": "Clear and bright", "description": "Secret backstory"}}
    config = {"reader": {"audio_prompt_path": str(sample), "extra": extra}}
    chunks = []
    engine.generate_batch(
        [{"speaker": "reader", "chunks": ["Hello!"], "delivery_instruction": "Excited (but calm)."},
         {"speaker": "reader", "chunks": ["Goodbye."], "emotion": "Quietly."}],
        config, tmp_path, chunk_cb=lambda _, meta, path: chunks.append(meta),
    )
    first, second = [call.kwargs for call in engine.model.generate.call_args_list]
    assert first["reference_wav_path"] == str(sample)
    assert "prompt_wav_path" not in first and "prompt_text" not in first
    assert first["text"].startswith("(Clear and bright. Excited")
    assert first["text"].count(")") == 1 and first["text"].endswith(")Hello!")
    assert second["text"] == "(Clear and bright. Quietly.)Goodbye."
    assert chunks[0]["text"] == "Hello!"
    assert chunks[0]["delivery_instruction"] == "Excited (but calm)."
    assert "delivery_instruction" not in extra


def test_voxcpm2_design_ignores_default_sample(monkeypatch):
    engine = fake_vox()
    engine.default_prompt = "unrelated.wav"
    seed = Mock()
    monkeypatch.setattr(vox, "torch", SimpleNamespace(manual_seed=seed))
    engine.generate_audio("Listen.", design_instruction="Warm narrator", seed=44)
    seed.assert_called_once_with(44)
    kwargs = engine.model.generate.call_args.kwargs
    assert kwargs["reference_wav_path"] is None
    assert kwargs["text"] == "(Warm narrator)Listen."
    assert engine.sample_rate == 48000


def test_legacy_voxcpm_keeps_transcript_mode():
    engine = fake_vox()
    engine.is_v2 = False
    engine._render("Listen.", "old.wav", "Earlier words.", "This must not be read.")
    kwargs = engine.model.generate.call_args.kwargs
    assert kwargs["prompt_wav_path"] == "old.wav"
    assert kwargs["prompt_text"] == "Earlier words."
    assert kwargs["text"] == "Listen." and "reference_wav_path" not in kwargs


def test_voxcpm_casting_routes_and_controls(monkeypatch):
    client = app.app.test_client()
    html = client.get("/").get_data(as_text=True)
    assert 'data-voice-engine="voxcpm"' in html
    assert 'value="voxcpm" data-voice-design-option' in html
    assert "Eleanor" in html and "Juliette" in html
    monkeypatch.setattr(app, "isolated_engine_available", lambda name: name == "voxcpm_local")
    enqueue = Mock(return_value="task")
    monkeypatch.setattr(app, "_enqueue_qwen3_voice_design_task", enqueue)
    response = client.post("/api/voxcpm/voice-design/preview", json={"text": "Hello", "instruct": "Warm"})
    assert response.status_code == 202
    assert enqueue.call_args.args[0] == "voxcpm_voice_design_preview"
    monkeypatch.setitem(app.jobs, "task", {"status": "completed", "job_type": "voxcpm_voice_design_preview"})
    assert client.get("/api/voxcpm/voice-design/tasks/task").status_code == 200
    assert client.get("/api/qwen3/voice-design/tasks/task").status_code == 400


def test_designed_voice_api_preserves_voxcpm_provider():
    entry = {"id": "reader", "voice_design": {"engine": "voxcpm_voice_design"}}
    voice = app._public_designed_voice(entry)
    assert voice["engine"] == "voxcpm_voice_design"
    assert voice["approval_status"] == "pending"


def test_kitten_model_catalog_and_cache_key():
    assert len(kitten.KITTEN_TTS_BUILTIN_VOICES) == 37
    assert len(kitten.KITTEN_NANO_VOICES) == 8
    signature = app._engine_signature("kitten_tts", app.DEFAULT_CONFIG)
    assert signature != app._engine_signature("kitten_tts", {"kitten_tts_model_id": "legacy"})


@pytest.mark.parametrize("variant, expected", [("b6369a24", "english"), ("french", "french")])
def test_pocket_v4_uses_language_and_sampler(monkeypatch, variant, expected):
    def load_model(language, sampler_decode_steps, **kwargs):
        assert "lsd_decode_steps" not in kwargs
        return language, sampler_decode_steps
    monkeypatch.setattr(pocket, "POCKET_TTS_AVAILABLE", True)
    monkeypatch.setattr(pocket, "TTSModel", SimpleNamespace(load_model=load_model))
    assert pocket.PocketTTSEngine(model_variant=variant, lsd_decode_steps=2).model == (expected, 2)


def test_audio8_download_excludes_duplicate_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("TTS_STORY_ENGINE_MODEL_ROOT", str(tmp_path))
    download = Mock(side_effect=lambda **kw: Path(kw["local_dir"]).mkdir(parents=True))
    monkeypatch.setattr(air, "snapshot_download", download)
    for _ in range(2):
        air.Audio8TTSEngine._ensure_model(app.DEFAULT_CONFIG["audio8_tts_model_id"])
    assert download.call_count == 1
    assert "llama-cpp/*" in download.call_args.kwargs["ignore_patterns"]
    assert len(download.call_args.kwargs["revision"]) == 40


def test_distilled_dot_omits_sampling_overrides(tmp_path, monkeypatch):
    worker = runpy.run_path(str(Path(app.__file__).parent / "engines/dots-tts/dots_tts_worker.py"))
    generate = worker["_generate_chunks"]
    calls = []
    def synth(*, text, **kwargs):
        calls.append(kwargs)
        return {"audio": np.ones(50)}
    monkeypatch.setitem(generate.__globals__, "_load_runtime", lambda job: SimpleNamespace(generate=synth))
    job = {"chunks": [{"text": "Hello", "output_path": str(tmp_path / "test.wav")}], "num_steps": 24}
    generate(dict(job, model_id="dots-studio/dots.tts-mf-2steps"))
    generate(dict(job, model_id="rednote-hilab/dots.tts-soar"))
    assert not calls[0]
    assert calls[1]["num_steps"] == 24
