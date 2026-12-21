# API Reference

Scripts can prepare manuscripts, discover and audition voices, enqueue narration, track jobs, and download finished audio. The web interface uses the same API. Start with the routes documented below; `GET /api/endpoints` lists every registered API path and method in your running build, including UI and admin routes that may change between versions. Check the release you deploy before upgrading an integration. There is no separate versioned API or per-user workspace.

## Connect and authenticate

1. Find the app URL: native installations default to `http://127.0.0.1:5000`; Docker Compose defaults to `http://127.0.0.1:5001` on the host. For another computer, use the server's LAN URL or configured HTTPS origin. See the [LAN guide](https://github.com/Xerophayze/TTS-Story/blob/main/SECURITY.md#optional-lan-access) and [Docker guide](https://github.com/Xerophayze/TTS-Story/blob/main/docs/docker.md).
2. On the host, go to **Settings → Network & remote admin → Network API access**. Choose **No API key (trusted network)** to preserve existing behavior, or **Require a network API key**. For key-required mode, **Generate API key**, copy it to a password or secrets manager, select the mode, and save. No restart is needed for a key or mode change; changing the listener itself is separate and can require a restart.
3. In key-required mode, send `X-TTS-Story-API-Key` with every API request and audio download. Browser users can enter the same key once to unlock the app for up to 12 hours. Rotating the key invalidates the previous key and its browser sessions. Direct host access does not need this key.

![TTS-Story Settings with the Remote admin section in the sidebar](../../../static/help/screenshots/settings-foundations.png)

*In the current interface, this sidebar section is named Network & remote admin.*

Use HTTPS for remote access. Do not put the key in a URL, source code, command history, or logs; inject it into the environment of your script. This is a shared integration key, not a user account: it grants access to operational routes that can read manuscripts or audio, submit billable jobs, and change or delete production data. Only give it to trusted clients. Upstream provider keys remain separate. If you configured a LAN password, HTTP Basic (`tts` plus that password) remains required **in addition to** the API key. Engine installation, restart, API key management, and settings writes in key-required mode still require the separate local/admin authorization. The settings endpoint redacts stored provider credentials for non-admin network callers in that mode.

Point `TTS_STORY_URL` at your installation and inject `TTS_STORY_API_KEY` from your secret store. These shell examples use Bash; on PowerShell use `curl.exe` and `$env:TTS_STORY_URL` / `$env:TTS_STORY_API_KEY`. Omit the key header in trusted-network mode. If a LAN password is enabled, add `-u tts` to curl to prompt for it.

```bash
curl --fail-with-body -H "X-TTS-Story-API-Key: $TTS_STORY_API_KEY" \
  "$TTS_STORY_URL/api/system/status"
curl --fail-with-body -H "X-TTS-Story-API-Key: $TTS_STORY_API_KEY" \
  "$TTS_STORY_URL/api/endpoints"
```

## Generate and download narration

This Python example uses an installed Kokoro Local engine with `af_bella` available. For other engines, choose an ID from engine discovery and use that engine's voice name or reference. Run `pip install requests` if needed. For a LAN password, set `TTS_STORY_LAN_PASSWORD` in the script environment from your secret store.

```python
import os
import time

import requests

base = os.environ.get("TTS_STORY_URL", "http://127.0.0.1:5000").rstrip("/")
client = requests.Session()
if key := os.environ.get("TTS_STORY_API_KEY"):
    client.headers["X-TTS-Story-API-Key"] = key
if password := os.environ.get("TTS_STORY_LAN_PASSWORD"):
    client.auth = ("tts", password)

def call(method, path, **kwargs):
    response = client.request(method, base + path, timeout=30, **kwargs)
    response.raise_for_status()
    return response

text = "[narrator]The house at the end of the lane was dark.[/narrator]"
analysis = call("POST", "/api/analyze", json={"text": text, "tts_engine": "kokoro"}).json()
print(analysis["statistics"])
job = call("POST", "/api/generate", json={
    "text": text,
    "tts_engine": "kokoro",
    "voice_assignments": {"narrator": {"voice": "af_bella", "lang_code": "a"}},
    "output_format": "mp3",
}).json()
job_id = job["job_id"]

for _ in range(150):
    status = call("GET", f"/api/jobs/{job_id}/details?include_text=0").json()["job"]
    print(status["status"], status.get("processed_chunks"), status.get("total_chunks"))
    if status["status"] == "completed":
        break
    if status["status"] not in {"queued", "running", "processing"}:
        raise RuntimeError(status.get("error") or status["status"])
    time.sleep(2)
else:
    raise TimeoutError(f"Still waiting for {job_id}; resume polling without resubmitting the job.")

with call("GET", f"/api/download/{job_id}", stream=True) as audio:
    with open("story.mp3", "wb") as output:
        for block in audio.iter_content(chunk_size=1024 * 1024):
            output.write(block)
```

`POST /api/generate` queues work rather than returning audio. Optional settings include `split_by_chapter`, `section_headings`, and (when splitting) `generate_full_story`. Untagged text uses the `default` voice assignment. Each tagged speaker can have its own assignment. `POST /api/preview` accepts a short `text`, `tts_engine`, `voice`, and optional `lang_code`; decode `audio_base64` as WAV. Previewing through a paid provider can incur a charge.

## Use a Qwen or VoxCPM2 designed voice in an integration

For VoxCPM2, use the same workflow below with `/api/voxcpm/voice-design/` instead of `/api/qwen3/voice-design/` for preview, task polling and save. Send `text` and `instruct` (or `voice_design_prompt` or `voice_type`), optionally a numeric `seed`. Save with a `name`, the returned `result.preview_text` as `text` and `result.audio_base64` as `audio_base64`. The approval and sample endpoints are shared.

1. Generate and save an audition with Qwen Voice Design through the app, or use `POST /api/qwen3/voice-design/preview` with `text` and voice design `instruct`. Poll `GET /api/qwen3/voice-design/tasks/<job_id>` until `completed`, then send the audition's `result.audio_base64` as `audio_base64`, `result.cleanup_applied` as `cleanup_applied`, the original `text`, and a `name` to `POST /api/qwen3/voice-design/save`. Poll the save job in the same way. `GET /api/designed-voices?status=pending` lists unreviewed samples. Omit `status` for approved/available voices, or use `rejected` or `all`.
2. Use the returned `voice_code` (prefixed with `designed_`) in `GET /api/designed-voices/<voice_code>` for metadata and `GET /api/designed-voices/<voice_code>/sample` for WAV bytes, including before approval.
3. `POST /api/designed-voices/<voice_code>/approve` makes the voice available for synthesis. `POST …/reject` archives it without removing its audio. No request body is needed. Both actions return the updated voice. A missing WAV prevents approval.
4. Pass the code as `voice` in `/api/preview` or in a speaker's `/api/generate` assignment. The server resolves it to the approved reference sample. Use a supported local reference engine: `qwen3_clone`, `omnivoice_clone`, `chatterbox_turbo_local`, `voxcpm_local`, `pocket_tts`, `dots_tts`, `audio8_tts`, or `breeze_tts_2`. Configure that engine and its dependencies first. These codes are distinct from Kokoro blends and hosted voice IDs. Approval governs these API codes; it does not alter existing assignments made directly to files in the app.

## Endpoint guide

| Task | Endpoints and inputs |
| --- | --- |
| Discover engines and voices | `GET /api/engines/status`, `GET /api/voices`, `GET /api/voice-prompts`, `GET /api/chatterbox-voices`, `GET /api/pocket-tts/voices`. Discover configured hosted/local-provider presets from e.g. `/api/gemini-tts/catalog`, `/api/breeze-api/catalog`, `/api/localai-tts/catalog`, `/api/azure-speech/voices`, and `/api/elevenlabs/catalog`. |
| Import and analyze text | `GET /api/supported-formats`; `POST /api/extract-document` as multipart form with a `file` field; `POST /api/analyze` with `text` and optional `tts_engine`; `POST /api/sections/preview` with `text` for chapter and section detection. |
| Prep Text | `POST /api/gemini/sections` with `text` to plan sections; `POST /api/gemini/process-section` with a section's `content` and optional `prompt_override` or `known_speakers`; `POST /api/gemini/speaker-profiles` with `context` and `speakers`. The historical `/gemini/` path also works with other configured Prep Text providers, including Anthropic. |
| Queue and control jobs | `POST /api/generate`, `GET /api/queue`, `GET /api/jobs/<job_id>/details?include_text=0`, `POST /api/jobs/<job_id>/pause`, `POST /api/jobs/<job_id>/resume`, `POST /api/cancel/<job_id>`. Use the returned job ID; poll every few seconds rather than submitting again. |
| Browse library and review | `GET /api/library` returns `items`; `GET /api/library/<job_id>/chapter-durations` gives section timing; `GET /api/library/<job_id>/chunks` and `GET /api/jobs/<job_id>/chunks` are the library and queued-job review views. Review and rebuild operations are listed under `/api/jobs/<job_id>/review/…` and `/api/library/<job_id>/rebuild/…` in discovery. |
| Export | `GET /api/download/<job_id>` serves completed audio (use the library's chapter or full-story links for split productions); `GET /api/download/<job_id>/zip` packages a collection; `POST /api/download/<job_id>/m4b` requests audiobook export; `GET /api/download/<job_id>/m4b/progress` checks progress. Send authentication on `/static/audio/…` outputs and `/static/samples/…` previews too. |
| Work with saved projects | `GET /api/projects?summary=1` lists project IDs and names; `GET /api/projects/<project_id>` loads the full record; `POST /api/projects` takes `{"project": {...}}`; `POST /api/projects/import` takes `{"projects": [...]}`; `DELETE /api/projects/<project_id>` deletes a saved project. Projects and generation jobs have separate IDs. |
| Browser session and admin | `GET /api/access/session` reports session validity; `POST` with a valid key header issues the browser cookie (scripts can skip this); `DELETE` clears it. Manage network policy in Settings. Discovery includes admin routes, but listing a route does not grant access to it. |

## Errors and integration tips

- Most JSON endpoints return `success` and, on failure, an `error` message. Downloads and samples return bytes instead. Check status and content type before saving a response as audio.
- `400` generally means missing or invalid input. `401` with `code: network_api_key_required` means the network key or browser session is missing or invalid; `401` with a Basic challenge means the LAN password is required. `403` means the current network, browser origin, or administrator permissions do not allow the request. Prefer server-side scripts or same-origin browser clients; the API does not enable cross-origin browser access.
- `404` can mean the route isn't in this version, the ID is unknown, or an asset is missing. `502` can indicate an upstream service error; inspect the returned message and provider status. Do not blindly retry generation, voice design, or other side-effecting requests: they can create duplicate work or charges. Check the queue or voice registry first.
- `GET /api/system/status` is a lightweight authenticated probe. Docker's `/healthz` is a separate container-local probe, not a public API endpoint.
