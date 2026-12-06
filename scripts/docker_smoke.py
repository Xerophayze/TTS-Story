"""Exercise a disposable Docker deployment without contacting a real provider."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import subprocess
import threading
import time
from pathlib import Path

import requests


BASE = "http://127.0.0.1:5000"
PROJECT_ID = "docker-smoke-project"
PROMPT_NAME = "docker-smoke-reference.wav"
TEXT = "This is a short test of the Docker audio workflow."


def api(path, **kwargs):
    method = kwargs.pop("method", "GET")
    response = requests.request(method, BASE + path, timeout=15, **kwargs)
    response.raise_for_status()
    result = response.json()
    if not result.get("success"):
        raise RuntimeError(f"{path}: {result.get('error', 'request failed')}")
    return result


def generate_and_save():
    if requests.get(BASE + "/api/projects/" + PROJECT_ID, timeout=5).status_code != 404:
        raise RuntimeError("Use a fresh, disposable Compose project for this smoke test.")
    audio = subprocess.check_output(["espeak-ng", "--stdout", TEXT])

    class SpeechFixture(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/audio/speech":
                self.send_error(404)
                return
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(audio)))
            self.end_headers()
            self.wfile.write(audio)

    with ThreadingHTTPServer(("127.0.0.1", 0), SpeechFixture) as fixture:
        thread = threading.Thread(target=fixture.serve_forever, daemon=True)
        thread.start()
        try:
            api("/api/settings", method="POST", json={
                "openai_tts_base_url": f"http://127.0.0.1:{fixture.server_port}/v1",
                "openai_tts_model": "smoke-model", "openai_tts_default_voice": "smoke-voice",
            })
            api("/api/voice-prompts/upload", method="POST", files={"file": (PROMPT_NAME, audio, "audio/wav")})
            job_id = api("/api/generate", method="POST", json={
                "text": TEXT, "tts_engine": "openai_tts", "output_format": "wav",
                "voice_assignments": {"default": {"voice": "smoke-voice"}},
            })["job_id"]
            for _ in range(90):
                status = api(f"/api/jobs/{job_id}/details?include_text=0")["job"]
                if status["status"] in {"completed", "done"}:
                    break
                if status["status"] in {"failed", "cancelled"}:
                    raise RuntimeError(f"Generation failed: {status.get('error')}")
                time.sleep(1)
            else:
                raise TimeoutError("Generation did not finish")
            api("/api/projects", method="POST", json={"project": {
                "id": PROJECT_ID, "name": "Docker smoke test", "text": TEXT, "smoke_job_id": job_id,
                "smoke_instance": api("/api/system/status")["instance_id"],
            }})
            check_persistence(check_recreated=False)
        finally:
            fixture.shutdown()
            thread.join(timeout=5)


def check_persistence(check_recreated=True):
    project = api("/api/projects/" + PROJECT_ID)["project"]
    assert project["text"] == TEXT
    if check_recreated:
        assert api("/api/system/status")["instance_id"] != project["smoke_instance"]
    assert api("/api/settings")["settings"]["openai_tts_model"] == "smoke-model"
    assert any(voice["name"] == PROMPT_NAME for voice in api("/api/voice-prompts")["prompts"])
    job_id = project["smoke_job_id"]
    assert any(item["job_id"] == job_id for item in api("/api/library")["items"])
    response = requests.get(BASE + "/api/download/" + job_id, timeout=10)
    response.raise_for_status()
    assert response.content.startswith(b"RIFF") and len(response.content) > 44
    print("Verified configuration, saved project, reference voice, library entry, and downloadable audio.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["seed", "verify"])
    args = parser.parse_args()
    if os.environ.get("TTS_STORY_CONTAINER") != "1" or os.environ.get("TTS_STORY_SMOKE") != "1":
        parser.error("Run only in a disposable container with TTS_STORY_SMOKE=1.")
    if os.getuid() == 0 or not Path("/app/data").is_dir():
        parser.error("Expected the non-root TTS-Story Docker service.")
    generate_and_save() if args.phase == "seed" else check_persistence()
