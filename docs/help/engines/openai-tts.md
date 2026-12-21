# OpenAI-compatible TTS

This engine supports the OpenAI Realtime API and OpenAI-compatible `/audio/speech` endpoints. OpenAI’s hosted legacy speech models are [scheduled to retire January 6, 2027](https://developers.openai.com/api/docs/deprecations). That schedule does not affect third-party endpoints.

## Connect the service

![Settings → Engines list where OpenAI TTS is listed under Cloud · remote](../../../static/help/screenshots/engine-settings-navigation.png)

1. Open [Settings → Engines](app:settings/openai-tts) and select **OpenAI TTS**.
2. For OpenAI, enter your API key and leave the base URL at `https://api.openai.com/v1`. Click **Test connection & load models and voices** to check which supported speech models the key can see. This does not synthesize audio, test billing, or save the key.
3. For a compatible provider, enter its base URL or full `/audio/speech` URL and its model and voice IDs. A local service may not require a key. There is no standard catalog for compatible services, so the catalog button does not send the key to that endpoint.
4. Choose a model and voice, click **Save provider**, and generate a short preview before starting a long job. For OpenAI’s hosted replacement, select **GPT-Realtime 2.1 mini (experimental narration)**. Existing settings are not switched automatically.

## Voices and models

The voice selector includes the documented presets for the selected model. Enter additional provider IDs in **Additional voice IDs**. The catalog does not enumerate custom OpenAI voices. An ID beginning with `voice_` is sent as a custom-voice object; other compatible provider names are sent as strings.

TTS-Story does not create OpenAI custom voices. Eligible users can add the `voice_...` ID of a sample-based voice created through OpenAI’s consent workflow. Prompt-designed GPT-Live voices are not supported here.

The model field is editable for compatible providers. Voice instructions work only with models that support them. Realtime is a conversational model, so TTS-Story compares each returned transcript with the passage and rejects chunks that differ. Even a harmless difference in spelling or number formatting can fail this check. For long productions, test short representative passages or use a dedicated TTS engine.

## Speed and voice effects

Speaker speed is applied by the provider up to its supported limit. For Realtime speeds above 1.5×, TTS-Story applies the remaining adjustment locally along with pitch and tone.

## Troubleshooting

- **401:** Check the key and make sure it belongs to the configured provider.
- **403:** Verify model and voice access.
- **429:** Reduce parallel requests or check quota and billing.
- **404:** Confirm the URL ends at `/v1` or the full `/audio/speech` route.
- **Voice rejected:** Use a built-in name or an exact custom/provider voice ID.

Treat API keys like passwords. They are stored in local configuration and scrubbed by the repository sync safety check.
