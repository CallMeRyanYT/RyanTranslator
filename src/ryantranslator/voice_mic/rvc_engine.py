"""In-memory RVC inference. Imported only in the isolated voice process."""

import math
from pathlib import Path

import numpy as np
import soxr
import torch
from scipy.ndimage import median_filter, uniform_filter1d


def checkpoint(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or "weight" not in data or len(data.get("config", [])) != 18:
        raise ValueError("Import an exported Applio inference .pth, not a training checkpoint.")
    weights = data["weight"]
    cfg = list(data["config"])
    cfg[-3] = weights["emb_g.weight"].shape[0]
    cfg[-1] = int(str(cfg[-1]).lower().replace("k", "000"))
    dim = weights["enc_p.emb_phone.weight"].shape[1]
    if (
        cfg[-1] not in (32000, 40000, 48000)
        or dim not in (256, 768)
        or int(data.get("f0", 1)) != 1
        or "enc_p.emb_pitch.weight" not in weights
    ):
        raise ValueError("Use a pitch-guided v1 or v2 RVC export at 32, 40 or 48 kHz.")
    if (
        any(
            type(cfg[i]) is not int or not 1 <= cfg[i] <= 8192
            for i in (0, 1, 2, 3, 4, 5, 6, 7, 13, 15, 16)
        )
        or math.prod(cfg[12]) != cfg[-1] // 100
    ):
        raise ValueError("Invalid RVC architecture")
    return cfg, weights, dim


def build_generator(cfg, weights, dim, half):
    from rvc_python.lib.infer_pack.models import SynthesizerTrnMs256NSFsid, SynthesizerTrnMs768NSFsid

    cls = SynthesizerTrnMs768NSFsid if dim == 768 else SynthesizerTrnMs256NSFsid
    net = cls(*cfg, is_half=half)
    del net.enc_q
    missing, _ = net.load_state_dict(weights, strict=False)
    if missing:
        raise ValueError("Incomplete inference weights")
    net.dec.remove_weight_norm()
    net.flow.remove_weight_norm()
    return net.eval()


class Converter:
    def __init__(self, base, folder, cpu=False):
        from rvc_python.lib.rmvpe import RMVPE
        from transformers import HubertModel

        class Encoder(HubertModel):
            def __init__(self, config):
                super().__init__(config)
                self.final_proj = torch.nn.Linear(768, 256)

        folder = Path(folder)
        cfg, weights, self.dim = checkpoint(folder / "ryan.pth")
        half = not cpu and torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 1200 * 1048576
        self.device = "cuda:0" if half else "cpu"
        self.dtype = torch.float16 if half else torch.float32
        self.status = "Loaded — CUDA fp16" if half else "Loaded — CPU fp32"
        self.rate = cfg[-1]
        self.net = build_generator(cfg, weights, self.dim, half).to(self.device, self.dtype)
        base = Path(base)
        self.hubert = (
            Encoder.from_pretrained(str(base / "hubert_base"), local_files_only=True)
            .eval()
            .to(self.device, self.dtype)
        )
        self.pitch = RMVPE(str(base / "rmvpe.pt"), is_half=half, device=self.device)
        self.index = None
        index = folder / "ryan.index"
        if index.exists():
            try:
                import faiss

                faiss.omp_set_num_threads(3)
                idx = faiss.read_index(str(index))
                if idx.d != self.dim or not 0 < idx.ntotal <= 2000000:
                    raise ValueError
                self.bank = idx.reconstruct_n(0, idx.ntotal)
                self.index = idx
            except Exception:
                self.status += " • index unavailable"
        self.convert(np.zeros(48000, np.float32), {})

    @torch.inference_mode()
    def convert(self, samples, opts):
        x = soxr.resample(samples, 48000, 16000)
        pad = 1600
        x = np.pad(x, pad, mode="reflect")
        f0 = self.pitch.infer_from_audio(x, thred=0.03).astype(np.float32)
        radius = opts.get("filter_radius", 3)
        if radius:
            f0 = median_filter(f0, 2 * radius + 1)
        f0 *= 2 ** (opts.get("pitch_shift", 0) / 12)
        mel = 1127 * np.log1p(f0 / 700)
        lo, hi = 1127 * np.log1p(np.array([50, 1100]) / 700)
        coarse = np.rint(np.clip((mel - lo) * 254 / (hi - lo) + 1, 1, 255)).astype(np.int64)
        tensor = torch.from_numpy(x).to(self.device, self.dtype)[None]
        states = self.hubert(tensor, output_hidden_states=True).hidden_states
        features = states[12] if self.dim == 768 else self.hubert.final_proj(states[9])
        original = features
        mix = opts.get("index_rate", 0.65)
        if self.index and mix:
            distances, ids = self.index.search(
                features[0].float().cpu().numpy(), min(8, self.index.ntotal)
            )
            weights = np.where(ids < 0, 0.0, 1 / np.maximum(distances, 1e-6) ** 2)
            weights /= np.maximum(weights.sum(1, keepdims=True), 1e-20)
            matched = (self.bank[ids] * weights[..., None]).sum(1)
            features = features.lerp(torch.from_numpy(matched).to(self.device, self.dtype)[None], mix)
        n = min(len(x) // 160, len(f0), features.shape[1] * 2)

        def up(a):
            return a.repeat_interleave(2, dim=1)[:, :n]

        features = up(features)
        pitch = torch.from_numpy(f0[:n]).to(self.device)[None]
        protect = opts.get("protect", 0.33)
        if protect < 0.5 and self.index and mix:
            features = torch.where(
                (pitch > 0).unsqueeze(-1), features, up(original).lerp(features, protect)
            )
        y = self.net.infer(
            features,
            torch.tensor([n], device=self.device),
            torch.from_numpy(coarse[:n]).to(self.device)[None],
            pitch,
            torch.tensor([0], device=self.device),
        )[0][0, 0]
        start = self.rate // 10
        out = soxr.resample(
            y.float().cpu().numpy()[start : start + round(len(samples) * self.rate / 48000)],
            self.rate,
            48000,
        )
        out = out[: len(samples)]
        if not np.isfinite(out).all() or len(out) < len(samples) * 0.9:
            raise RuntimeError("Invalid RVC output")
        strength = opts.get("rms_mix_rate", 0.25)
        if strength < 1:

            def rms(a):
                return np.sqrt(np.maximum(uniform_filter1d(a * a, 12000), 1e-7))

            out *= np.clip(rms(samples[: len(out)]) / rms(out), 0.25, 4) ** (1 - strength)
        return out
