"""Standalone PyTorch host. Keep the CUDA DLLs separate from CTranslate2."""

import base64
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel


class Recognizer:
    def __init__(self, folder, context):
        torch.set_num_threads(4)
        self.multi = folder.name == "gigaam_multi"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # The parent verifies the complete revision, including modeling_gigaam.py.
        self.model = AutoModel.from_pretrained(
            str(folder.resolve()),
            revision="ctc" if folder.name == "gigaam_ctc" else "rnnt",
            local_files_only=True,
            trust_remote_code=True,
            device=self.device,
            fp16_encoder=self.device == "cuda",
        ).eval()
        if self.device == "cuda":
            # Drop the temporary full-precision encoder allocation before loading RVC.
            torch.cuda.empty_cache()
        self.stream = self.model.create_stream(future_context_ms=context)

    @torch.inference_mode()
    def run(self, action, pcm=""):
        if action == "reset":
            self.stream.reset_state()
            return ""
        if action == "flush":
            text = self.stream.flush()["e2e"].text
            self.stream.reset_state()
            return text
        samples = np.frombuffer(base64.b64decode(pcm), dtype="<f4").copy()
        packet = torch.from_numpy(samples).to(self.device)
        if action == "step":
            return self.stream.transcribe_partial(packet)["e2e"].text
        if action not in ("mic", "clip"):
            raise ValueError("Unknown recognition command")
        # Same inference as the pinned transcribe(), without file I/O or a second model.
        model = self.model.model
        lengths = torch.tensor([packet.numel()], device=self.device)
        language = "en" if self.multi and action == "mic" else None
        encoded, out_lengths = model.forward(
            packet.unsqueeze(0), lengths, language, future_context_ms=None
        )
        return model._decode(encoded, out_lengths, lengths, False)["e2e"][0][0]

    def close(self):
        del self.stream, self.model
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()


def main():
    output = sys.stdout
    sys.stdout = sys.stderr

    def reply(**data):
        print(json.dumps(data), file=output, flush=True)

    engine = None
    try:
        engine = Recognizer(Path(sys.argv[1]), int(sys.argv[2]))
        gpu = engine.device == "cuda"
        reply(
            device="CUDA: "
            + torch.cuda.get_device_name().removeprefix("NVIDIA GeForce ").removesuffix(" Laptop GPU")
            if gpu
            else "CPU"
        )
        for line in sys.stdin:
            request = json.loads(line)
            if request["action"] == "close":
                break
            result = engine.run(**request)
            reply(
                text=result,
                allocated=torch.cuda.memory_allocated() if gpu else 0,
                reserved=torch.cuda.memory_reserved() if gpu else 0,
            )
    except Exception as exc:
        reply(error=f"{type(exc).__name__}: {exc}")
    finally:
        if engine is not None:
            engine.close()


if __name__ == "__main__":
    main()
