# Voice cloning samples (Fish Audio S2 Pro)

Two clips that xpu-serve made with Fish Audio S2 Pro (`ggml-org/s2-pro-GGUF:Q8_0`, f16) on an Arc Pro B60, each
cloning a voice from a short reference clip through `POST /v1/audio/speech` (`ref_audio` and `ref_text`).

| File | Reference voice | Reference clip |
|---|---|---|
| `voice1_lemmino_s2pro.wav` | LEMMiNO's narration | "Shouting at Stars: A History of Interstellar Messages" (https://www.youtube.com/watch?v=uFI5WpK2sgg), 4:47 to 5:07 |
| `voice2_fireship_s2pro.wav` | Fireship's narration | "Did AI just crack the 49 year old math that secures the internet?" (https://www.youtube.com/watch?v=_uakNjlJ718), 0:10 to 0:40 |

Both read the same text:

> Take a slow, deep breath. Let your shoulders soften, and let the noise of the day drift quietly away. There is
> nothing you need to do right now.

How they were made:

1. The reference clip was cut from the video's audio, and the voice separated from the background music
   (demucs, `htdemucs`, two stems).
2. Its transcript came from Qwen3-ASR-1.7B served by xpu-serve (`POST /v1/audio/transcriptions`).
3. The clip and its transcript went to the speech API:

```bash
curl -s http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' -d '{
  "input": "Take a slow, deep breath. ...",
  "ref_audio": "data:audio/wav;base64,...", "ref_text": "<the transcript>",
  "seed": 42, "response_format": "wav"}' -o voice1_lemmino_s2pro.wav
```

The output is 44.1 kHz mono WAV. The reference clips themselves are not included.

These are synthetic speech made for testing voice cloning. They are not recordings of the people whose voices they
imitate, and those people have not endorsed them. The model is under the Fish Audio Research License.
