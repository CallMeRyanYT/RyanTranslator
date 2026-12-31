"""Isolated, persistent CPU speech and GPU conversion service. No audio files."""

import base64
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np


def main():
    replies = sys.stdout
    sys.stdout = sys.stderr
    import torch

    torch.set_num_threads(min(6, max(1, (os.cpu_count() or 8) // 2)))
    silero = converter = None
    sys.path.insert(0, str(Path(sys.prefix) / "networks-0.1.5"))
    for line in sys.stdin:
        try:
            job = json.loads(line)
            action = job["action"]
            audio = None
            if action in ("warm-silero", "silero"):
                if silero is None:
                    path = Path(job["models"]) / "silero-v4-ru.pt"
                    silero = torch.package.PackageImporter(str(path)).load_pickle("tts_models", "model")
                    silero.to(torch.device("cpu"))
                    if action == "warm-silero":
                        for _ in range(2):
                            silero.apply_tts(
                                text="Подожди секунду, я скоро буду.", speaker="aidar", sample_rate=48000
                            )
                if action == "silero":
                    speaker = job["speaker"]
                    audio = (
                        silero.apply_tts(text=job["text"], speaker=speaker, sample_rate=48000)
                        .cpu()
                        .numpy()
                    )
                result = {"ok": "Silero • CPU"}
            elif action == "validate":
                from rvc_engine import build_generator, checkpoint

                build_generator(*checkpoint(job["path"]), False)
                result = {"ok": "Validated"}
            elif action == "unload":
                converter = None
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
                result = {"ok": "Unloaded"}
            elif action == "load":
                from rvc_engine import Converter

                converter = None
                try:
                    converter = Converter(job["base"], job["folder"], job.get("cpu", False))
                except RuntimeError as exc:
                    if "cuda" not in str(exc).lower() and not isinstance(
                        exc, torch.cuda.OutOfMemoryError
                    ):
                        raise
                if converter is None:
                    torch.cuda.empty_cache()
                    converter = Converter(job["base"], job["folder"], True)
                result = {"ok": converter.status}
            elif action == "convert" and converter is not None:
                pcm = np.frombuffer(base64.b64decode(job["pcm"]), dtype="<f4").copy()
                audio = converter.convert(pcm, job)
                result = {"ok": converter.status}
            else:
                raise ValueError("Preload an RVC profile first.")
            if audio is not None:
                result["pcm"] = base64.b64encode(np.asarray(audio, dtype="<f4")).decode("ascii")
        except Exception as exc:
            if os.getenv("RYANTRANSLATOR_VOICE_DEBUG"):
                traceback.print_exc()
            result = {"error": str(exc)[:180] or type(exc).__name__}
        print(json.dumps(result), file=replies, flush=True)


if __name__ == "__main__":
    main()
