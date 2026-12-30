"""Private JSON-lines worker. Runs with the optional, isolated PyTorch interpreter."""

import base64
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np


def main():
    replies = sys.stdout
    sys.stdout = sys.stderr
    import soundfile as sf
    import torch

    torch.set_num_threads(min(4, max(2, (os.cpu_count() or 8) // 2)))
    model = silero = None
    silero_warmed = False
    device = None

    def process(request):
        nonlocal model, device, silero, silero_warmed
        root = Path(request["models"])
        action = request["action"]
        if action in ("silero", "warm-silero"):
            if silero is None:
                silero = torch.package.PackageImporter(str(root / "silero-v4-ru.pt")).load_pickle(
                    "tts_models", "model"
                )
                silero.to(torch.device("cpu"))
            if not silero_warmed:
                # Two short TorchScript JIT passes bring subsequent CPU calls down to ~75-120ms.
                for _ in range(2):
                    silero.apply_tts(text="Привет.", speaker="aidar", sample_rate=48000)
                silero_warmed = True
            if action == "warm-silero":
                return "Silero • CPU"
            speaker = request.get("speaker") or "aidar"
            audio = silero.apply_tts(text=request["text"], speaker=speaker, sample_rate=48000)
            samples = audio.detach().cpu().numpy().astype(np.float32, copy=False)
            if request.get("inline"):
                pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                return {
                    "backend": "Silero • CPU",
                    "pcm16_b64": base64.b64encode(pcm16).decode("ascii"),
                    "rate": 48000,
                }
            sf.write(request["output"], samples, 48000)
            return "Silero • CPU"

        from qwen_tts import Qwen3TTSModel, VoiceClonePromptItem

        gpu = not request.get("cpu") and torch.cuda.is_available()
        if gpu and device != "cuda:0":
            gpu = torch.cuda.mem_get_info()[0] >= 3300 * 1048576
        target = "cuda:0" if gpu else "cpu"
        dtype = (
            (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            if gpu
            else torch.float32
        )
        if gpu and device == "cpu-cache":
            model.model.to(target)
            model.model.speech_tokenizer.model.to(target)
            device = target
        if model is None or device != target:
            model = None
            model = Qwen3TTSModel.from_pretrained(
                str(root / "qwen3-tts"),
                device_map=target,
                dtype=dtype,
                local_files_only=True,
                attn_implementation="sdpa",
            )
            device = target
        profile = Path(request["profile"])
        if action == "build":
            samples, rate = sf.read(request["sample"], dtype="float32")
            items = model.create_voice_clone_prompt(ref_audio=(samples, rate), ref_text=request["text"])
            rows = []
            for item in items:
                row = {}
                for field in fields(item):
                    value = getattr(item, field.name)
                    row[field.name] = value.detach().cpu() if torch.is_tensor(value) else value
                rows.append(row)
            temp = profile.with_suffix(".part")
            torch.save(rows, temp)
            temp.replace(profile)
        elif action == "clone":
            rows = torch.load(profile, weights_only=True, map_location=device)
            for row in rows:
                row["ref_spk_embedding"] = row["ref_spk_embedding"].to(dtype=dtype)
            items = [VoiceClonePromptItem(**row) for row in rows]
            wavs, rate = model.generate_voice_clone(
                text=request["text"],
                language="Russian",
                voice_clone_prompt=items,
                max_new_tokens=min(720, 60 + len(request["text"]) * 2),
            )
            sf.write(request["output"], wavs[0], rate)
        elif action != "warm-clone":
            raise ValueError("Invalid job")
        result = "Qwen3-TTS • " + device
        if gpu and request.get("offload"):
            model.model.to("cpu")
            model.model.speech_tokenizer.model.to("cpu")
            device = "cpu-cache"
            torch.cuda.empty_cache()
        return result

    for line in sys.stdin:
        try:
            with torch.inference_mode():
                payload = process(json.loads(line))
                if isinstance(payload, dict):
                    result = {"ok": payload["backend"], **payload}
                else:
                    result = {"ok": payload}
        except Exception as exc:
            result = {
                "error": type(exc).__name__,
                "cuda": device == "cuda:0" or "cuda" in str(exc).lower(),
            }
            if os.getenv("RYANTRANSLATOR_VOICE_DEBUG") == "1":
                import traceback

                traceback.print_exc()
        print(json.dumps(result), file=replies, flush=True)


if __name__ == "__main__":
    main()
