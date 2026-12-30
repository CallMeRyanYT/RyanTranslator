"""Private JSON-lines worker. Runs with the optional, isolated PyTorch interpreter."""

import json
import os
import sys
from dataclasses import fields
from pathlib import Path


def main():
    replies = sys.stdout
    sys.stdout = sys.stderr
    import soundfile as sf
    import torch

    torch.set_num_threads(min(8, max(1, (os.cpu_count() or 8) // 2)))
    model = silero = None
    device = None

    def process(request):
        nonlocal model, device, silero
        root = Path(request["models"])
        action = request["action"]
        if action in ("silero", "warm-silero"):
            if silero is None:
                silero = torch.package.PackageImporter(str(root / "silero-v4-ru.pt")).load_pickle(
                    "tts_models", "model"
                )
                silero.to(torch.device("cpu"))
            if action == "warm-silero":
                return "Silero • CPU"
            audio = silero.apply_tts(text=request["text"], speaker="aidar", sample_rate=48000)
            sf.write(request["output"], audio.cpu().numpy(), 48000)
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
                result = {"ok": process(json.loads(line))}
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
