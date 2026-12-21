# Docker deployment

Docker is an optional, experimental Linux x86-64 deployment for TTS-Story. The base image connects to cloud or self-hosted providers; the optional overlays add a local KittenTTS CPU engine or a CUDA runtime. It is separate from the Windows, Linux/macOS and Pinokio installers. The Compose service has its own data volumes and uses host port **5001**, leaving the native app's port 5000 alone. Use a current Docker Engine (28 or later, or current Docker Desktop) and Compose v2.

## Published images

The public [v0.2.0 release](https://github.com/Xerophayze/TTS-Story/releases/tag/v0.2.0) ships a prebuilt Linux x86-64 CPU image. It does not require a GitHub sign-in, a source checkout, or a local build. Use the [NVIDIA overlay](#experimental-nvidia-build) if you want local CUDA synthesis.

Save the [release Compose file](https://raw.githubusercontent.com/Xerophayze/TTS-Story/v0.2.0/compose.yaml) as `compose.yaml`. In the same folder, add this line to `.env`:

```dotenv
TTS_STORY_IMAGE=ghcr.io/xerophayze/tts-story:0.2.0
```

Keep `:0.2.0` to pin this release, or use `ghcr.io/xerophayze/tts-story:latest` to follow stable CPU releases as they are promoted. Docker Compose does not update a running container automatically: pull and recreate it with the commands below. The NVIDIA overlay still builds from source.

Then run these commands from that folder:

```sh
docker compose pull
docker compose up -d --no-build --wait
```

Open <http://127.0.0.1:5001>. The image has Linux FFmpeg built in. Local engine installations and model downloads are separate and persist in Docker volumes.

Maintainers: in the `docker-publish` Actions workflow, enter a stable version and select **Build and publish a versioned CPU image** plus **Point latest at this stable release** when publishing a new stable image. To promote an already published image without rebuilding it, select only the `latest` option. Leave it off for prereleases or when publishing an older version.

## Building locally

From the repository root:

```sh
docker compose up -d --build --wait
docker compose ps
```

Open <http://127.0.0.1:5001>. Set `TTS_STORY_PORT` in your environment or a local `.env` file if you need another host port. Configure a provider under **Settings → Engine Settings**. From the container, `localhost` refers to the container itself, not a provider on the host. On Docker Desktop, use `host.docker.internal` for a provider on the host if the provider listens on an address reachable from Docker. For another container on the same trusted network, use its service name.

The images install Linux FFmpeg from the base Debian distribution at build time. No separate FFmpeg download is needed, and Windows executables from a native installation are excluded from Docker builds.

## Experimental NVIDIA build

The optional CUDA overlay provides CUDA-enabled PyTorch, includes the C compiler and headers needed by Triton, and requests one NVIDIA GPU. It requires a working NVIDIA-enabled Docker runtime on the host. This image does not bundle model weights or isolated local engines; CUDA availability alone does not establish compatibility with a particular TTS engine.

```sh
docker compose -f compose.yaml -f compose.cuda.yaml up -d --build --wait
docker compose -f compose.yaml -f compose.cuda.yaml exec tts-story python -c 'import torch; print(torch.cuda.get_device_name(0))'
```

Use the same pair of Compose files when managing that deployment. The overlay keeps the base port mapping and volumes. Run it as a separate Compose project with another host port if you also want to keep the CPU container running.

## Install local engines from Settings

In the standard loopback-only Compose deployment, open the application on the Docker host and use **Settings → Engine Settings → Install engine**. No remote-admin token or separate shell installer is needed. The installer runs as the app's unprivileged container user, in the selected engine's own environment. GPU-capable engines such as OmniVoice require the NVIDIA overlay for local CUDA inference. The first synthesis may download the model.

The UI offers a restart when an engine needs one. Engine runtimes installed by this setup stay in their own named volume when the container is rebuilt or replaced. Older, manually installed runtimes that lived only in a container are not migrated into that new volume. To update an existing deployment, rebuild it with the same Compose project name and files you originally used, then refresh the browser.

The first generation with a model-backed engine shows a notice if supporting files may still need to download. Keep the job running; synthesis continues after setup. Pocket voice cloning requires a Hugging Face read token with access to the gated model, verified in Pocket's Settings. Preset voices do not require that token.

Verified in Docker Desktop's Linux container on an NVIDIA RTX 5080: Kokoro, Chatterbox, VoxCPM 1.5, Qwen3 Custom Voice and Voice Clone, OmniVoice, IndexTTS 2 and 2.5, Dot.TTS, Audio8 TTS, and standard Breeze TTS 2 on CUDA; Pocket presets and cloning and KittenTTS on CPU. The installable Edge client was verified against its hosted service. Experimental Breeze Q8 needs Vulkan tooling and a visible Vulkan GPU; the CUDA overlay does not provide those prerequisites.

Cloud smoke tests generated audio with Gemini Flash and Flash-Lite, Breeze API, Kokoro and Chatterbox on Replicate, OpenAI Speech and Realtime, and ElevenLabs Multilingual v2 and v4. Gemini also passed directed manuscript prep through chapter and full-story playback in the Library, and Claude passed tagging and speaker-profile generation. Azure Speech was verified on the Windows host, not in the container; no LocalAI server was configured for this Docker pass.

## Experimental local KittenTTS (CPU)

Use this overlay instead of the CUDA overlay to build KittenTTS into the image:

```sh
docker compose -f compose.yaml -f compose.kitten.yaml up -d --build --wait
```

Choose **KittenTTS** in Generate and assign one of its preset voices. The first synthesis downloads the weights from Hugging Face; the Kitten-specific volumes retain the downloads after replacing the container. No GPU or cloud synthesis API key is required.

## Persistence, upgrades and ownership

The base Compose file defines six named volumes:

| Volume | Container path | Purpose |
| --- | --- | --- |
| `tts-data` | `/app/data` | Configuration, saved projects, jobs DB and metadata, voice prompts |
| `tts-audio` | `/app/static/audio` | Generated audio and chapter exports |
| `tts-samples` | `/app/static/samples` | Voice sample files |
| `tts-models` | `/app/models` | Application-managed models, where supported |
| `tts-cache` | `/home/tts/.cache` | Hugging Face / XDG model caches |
| `tts-engines` | `/app/engines` | Installed engine environments and engine-specific caches |

The container uses UID/GID **1000:1000**. Docker named volumes are
recommended. For host bind mounts, create directories owned by that UID/GID
before starting, and do not make the application directories world-writable.

This can usually be done in Linux via running the command `chown -R 1000:1000 <bind/mount/on/host>`

Before an upgrade, stop the service and back up the named volumes, especially `tts-data` and `tts-audio`. Rebuild or pull the new image and use `compose up` to replace the container; the volumes stay attached. `docker compose down` keeps those volumes, but adding `--volumes` deletes them. Treat `tts-data` backups as private because `/app/data/config.json` can contain API keys. This workflow does not read or update an existing native install.

## Security and operations
- The default host port binds to `127.0.0.1`. Keep the service on a trusted Docker network. For remote use, put an authenticated HTTPS reverse proxy in front, restrict ingress, keep the public `Host` header, and set `TTS_STORY_PUBLIC_ORIGIN` to the exact HTTPS origin. Do not publish the app directly on a public interface. [`SECURITY.md`](../SECURITY.md) explains the native defaults and security considerations.
- The default Compose file permits browser engine installation and app restart only from the host's loopback URL through its private Docker bridge. Setting a public origin disables this local permission; remote engine administration still requires the existing administrator token. Set `TTS_STORY_CONTAINER_LOCAL_ENGINE_ADMIN=0` if you customize networking or want to disable local browser installs.
- `TTS_STORY_LAN_PASSWORD` is optional browser authentication with username `tts`. Use HTTPS for remote connections and do not reuse provider keys as passwords. The native LAN toggle does not control Compose networking.
- The internal `/healthz` check detects HTTP startup, **not** model readiness or provider availability.
- The service uses a production WSGI server with a single process and eight
  threads. Never run additional WSGI workers or replicas against its
  in-process dispatcher.
