# VoxCPM2

VoxCPM2 runs locally. Design a voice from a description, or clone a recording and change the delivery from line to line. Output is 48 kHz before final conversion. Allow roughly 8 GB of free GPU memory; the first run downloads the model.

## Cast a speaker

1. In [Settings → Engines](app:settings/voxcpm), install VoxCPM or use **Update / Repair** on an existing installation. Choose `openbmb/VoxCPM2`, save, and restart if requested.
2. In Generate, select VoxCPM2, open a speaker and choose **VoxCPM2 · Design**. Enter a Voice Design Prompt such as “Clear, low alto with a gentle rasp and measured pace.” Generate candidates, listen, and choose one. **Generate voices** also works for a batch.
3. For a reusable sample, use **Voices → Voice creation → VoxCPM2**. Or upload a clean [reference recording](help:voice-prompts) you have permission to use. Assign the sample to the speaker; no reference transcript is required for V2.

![Voice prompts sub-tab used to manage cloning reference recordings](../../../static/help/screenshots/voice-prompts.png)

## Direct the performance

Keep stable traits in **Voice Type** and use **Strict Book Conversion V3 Directed** or add a direction before the line:

```text
[direction]Quietly, with growing suspicion.[/direction]
[jo]Who left this here?[/jo]
```

TTS-Story combines Voice Type and delivery only when synthesizing. Character Profile and the design prompt stay separate. In Library → Review Chunks, edit Voice Direction and regenerate one line to audition a change.

## Tuning and compatibility

Start with Device **auto**, CFG **2**, and **10** timesteps. Shorten chunks if delivery drifts. Higher timesteps cost more time. Denoising is optional.

For older projects select `openbmb/VoxCPM1.5` and the original voice. This English/Chinese model uses continuation with a matching transcript (automatic transcription if omitted); it does not support V2 direction. Voice creation always runs V2.

[OpenBMB VoxCPM documentation](https://github.com/OpenBMB/VoxCPM)
