"""Voice commands: speech in the browser's recording -> text, with OpenAI's Whisper, locally.

The model loads the first time it is needed (the first time ever, it downloads about
0.5 GB to ~/.cache/whisper). It runs on the GPU when there is room next to the LLM,
otherwise on the CPU: slower (a few seconds per sentence), but it never takes the
LLM's memory.
"""

import subprocess
import threading
import time

import imageio_ffmpeg  # comes with imageio[ffmpeg]: an ffmpeg program we can call
import numpy as np
import torch

MODEL = "small.en"  # English only: more accurate than "small" at the same size
NEEDS_GPU_MEMORY = 1.2e9  # bytes free on the GPU to run there, else the CPU
RATE = 16000  # Whisper listens at 16 kHz, mono
# Words Whisper should expect. Without them it may hear "ark" for arc, "meters" for m...
HINT = (
    "Commands for a robot dog: walk forward, back, left, right, turn left, turn right, "
    "arc, circle, square, rectangle, triangle, figure eight, metres, degrees, slow, fast, stop."
)

_model, _device = None, None
_lock = threading.Lock()  # one transcription at a time


def transcribe(audio_bytes):
    """Recorded audio (webm, ogg, wav...) -> {"text", "seconds", "device"}."""
    began = time.perf_counter()
    samples = _decode(audio_bytes)
    with _lock:
        model = _load()
        result = model.transcribe(
            samples, language="en", initial_prompt=HINT, temperature=0.0,
            fp16=_device == "cuda", condition_on_previous_text=False,
        )  # fmt: skip
    return {
        "text": result["text"].strip(),
        "seconds": round(time.perf_counter() - began, 2),
        "device": _device,
    }


def _decode(audio_bytes):
    """Any audio file -> 16 kHz mono float samples between -1 and 1, using ffmpeg."""
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", "pipe:0",
               "-f", "s16le", "-ac", "1", "-ar", str(RATE), "pipe:1"]  # fmt: skip
    out = subprocess.run(command, input=audio_bytes, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0


def _load():
    """The Whisper model, loaded (and the first time ever, downloaded) when it is needed."""
    global _model, _device
    if _model is None:
        import whisper  # imported here, so the bench starts fast and works without it

        free = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
        _device = "cuda" if free > NEEDS_GPU_MEMORY else "cpu"
        print(f"Loading Whisper {MODEL} on the {_device} ({free / 1e9:.1f} GB free on the GPU)...")
        _model = whisper.load_model(MODEL, device=_device)
    return _model
