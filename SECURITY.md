# Security and private reports

Please do not open a public issue for an unpatched vulnerability. Open the [security advisories page](https://github.com/Xerophayze/TTS-Story/security/advisories) and choose **Report a vulnerability** to contact the maintainers privately. Include affected versions, reproduction steps and impact, but do not include credentials or private manuscripts.

TTS-Story is designed for a trusted local computer. Its default listener accepts connections only on `127.0.0.1`; it does not enable Flask debug mode. Keep the application and its dependencies up to date and back up audio and project data.

## Optional LAN access

LAN access can expose manuscripts, audio, API keys, settings and controls to other users on the network. It is not a multi-user security boundary. On the computer running TTS-Story, open **Settings → Network & remote admin**, enable local network access, read and acknowledge the warning, and click **Save network access**. Click **Restart TTS-Story** to apply the change. If the app was started without the standard launcher, close and reopen it instead. You may set an optional network password there; it is stored as a hash. The server then listens on all IPv4 interfaces. Do not expose it directly to the internet.

Alternatively, start with `run.bat --listen-lan` on Windows or `./run.sh --listen-lan` on Linux/macOS and type `I UNDERSTAND` at the warning to accept the risk. Changing this setting does not override a command-line or environment request to enable LAN access; remove that option as well when disabling LAN access.

For unattended deployments, explicitly set `TTS_STORY_LAN=1` and `TTS_STORY_ACKNOWLEDGE_LAN_RISK=1` instead of using the interactive prompt. An optional `TTS_STORY_LAN_PASSWORD` of at least 12 characters enables HTTP Basic authentication with username `tts` and overrides the saved network password. Store this password securely and never commit it. **HTTP Basic authentication does not encrypt traffic**; use an authenticated HTTPS reverse proxy and restrict network access when confidentiality is needed. A proxy requires LAN mode and may set `TTS_STORY_PUBLIC_ORIGIN` to its exact public origin (for example, `https://tts.example.com`) so same-origin request checks work. Trust proxy and network configuration only when you control it.

Loopback binding and browser-origin checks are defense in depth, not protection against malicious software or users already controlling the local machine. A reverse proxy should authenticate all routes, not only the engine-management endpoints.

For Docker, the host port is restricted separately by Compose. Keep the default loopback mapping or use an authenticated HTTPS proxy as described in the [Docker guide](docs/docker.md#security-and-operations).
