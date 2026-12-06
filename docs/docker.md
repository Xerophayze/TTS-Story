# Docker deployment

Docker is an optional, experimental Linux x86-64 deployment for the TTS-Story web app and connected cloud or self-hosted providers. It is separate from the Windows, Linux/macOS and Pinokio installers. The Compose service has its own data volumes and uses host port **5001**, leaving the native app's port 5000 alone. Use a current Docker Engine (28 or later, or current Docker Desktop) and Compose v2.

## Building locally

From the repository root:

```sh
docker compose up -d --build --wait
docker compose ps
```

Open <http://127.0.0.1:5001>. Set `TTS_STORY_PORT` in your environment or a local `.env` file if you need another host port. Configure a provider under **Settings → Engine Settings**. From the container, `localhost` refers to the container itself, not a provider on the host. On Docker Desktop, use `host.docker.internal` for a provider on the host if the provider listens on an address reachable from Docker. For another container on the same trusted network, use its service name.

## Published images

The GitHub Actions workflow can publish a CPU image to GHCR from a version tag. Until a container tag is published, use the local build above. To use a published image, set `TTS_STORY_IMAGE=ghcr.io/xerophayze/tts-story:<published-tag>` in `.env`, then run:

```sh
docker compose pull
docker compose up -d --no-build --wait
```

The separate `cuda` build target is experimental. It provides CUDA-enabled PyTorch, but neither it nor the CPU image bundles model weights or isolated local engines. Installing local engines from the web UI in a container is not part of this baseline. An NVIDIA-enabled host runtime is required for GPU passthrough.

## Persistence, upgrades and ownership

Compose defines five named volumes:

| Volume | Container path | Purpose |
| --- | --- | --- |
| `tts-data` | `/app/data` | Configuration, saved projects, jobs DB and metadata, voice prompts |
| `tts-audio` | `/app/static/audio` | Generated audio and chapter exports |
| `tts-samples` | `/app/static/samples` | Voice sample files |
| `tts-models` | `/app/models` | Application-managed models, where supported |
| `tts-cache` | `/home/tts/.cache` | Hugging Face / XDG model caches |

The container uses UID/GID **1000:1000**. Docker named volumes are
recommended. For host bind mounts, create directories owned by that UID/GID
before starting, and do not make the application directories world-writable.

This can usually be done in Linux via running the command `chown -R 1000:1000 <bind/mount/on/host>`

Before an upgrade, stop the service and back up the named volumes, especially `tts-data` and `tts-audio`. Rebuild or pull the new image and use `compose up` to replace the container; the volumes stay attached. `docker compose down` keeps those volumes, but adding `--volumes` deletes them. Treat `tts-data` backups as private because `/app/data/config.json` can contain API keys. This workflow does not read or update an existing native install.

## Security and operations
- The default host port binds to `127.0.0.1`. Keep the service on a trusted Docker network. For remote use, put an authenticated HTTPS reverse proxy in front, restrict ingress, keep the public `Host` header, and set `TTS_STORY_PUBLIC_ORIGIN` to the exact HTTPS origin. Do not publish the app directly on a public interface. [`SECURITY.md`](../SECURITY.md) explains the native defaults and security considerations.
- `TTS_STORY_LAN_PASSWORD` is optional browser authentication with username `tts`. Use HTTPS for remote connections and do not reuse provider keys as passwords. The native LAN toggle does not control Compose networking.
- The internal `/healthz` check detects HTTP startup, **not** model readiness or provider availability.
- The service uses a production WSGI server with a single process and eight
  threads. Never run additional WSGI workers or replicas against its
  in-process dispatcher.
