import sys
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml, sphn, julius

BASE_DIR = Path(__file__).resolve().parent
SR = 44100


def load_model():
    sys.path.insert(0, str(BASE_DIR / "SCNet-main" / "SCNet-main"))
    from scnet.SCNet import SCNet
    with (BASE_DIR / "config.yaml").open(encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)["model"]
    if list(cfg["dims"]) != [4, 64, 128, 256]:
        raise ValueError("Wrong model config in config.yaml")
    checkpoint = torch.load(BASE_DIR / "SCNet-large.th", map_location="cpu", weights_only=True)
    state = {k.removeprefix("module."): v for k, v in checkpoint["best_state"].items()}
    model = SCNet(**cfg).eval()
    model.load_state_dict(state, strict=True)
    del checkpoint, state
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable - this app needs the GPU.")
    return model.to("cuda")


def load_audio(path):
    data, sr = sphn.read(str(path))
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 1:
        data = data[None, :]
    if data.ndim != 2 or data.shape[0] not in (1, 2):
        raise ValueError(f"Expected mono/stereo audio, got shape {data.shape}")
    x = torch.from_numpy(data.copy())
    if x.shape[0] == 1:
        x = x.repeat(2, 1)
    if sr != SR:
        x = julius.resample_frac(x, int(sr), SR)
    if not torch.isfinite(x).all():
        raise ValueError("Audio contains invalid samples.")
    return x


def save_wav(path, arr, normalize=True):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    gain = 1.0
    if normalize:
        peak = float(np.abs(arr).max())
        gain = min(1.0, 0.99 / max(peak, 1e-8))
    pcm = (arr.T * gain * 32767).round().astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(arr.shape[0])
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(pcm.tobytes())


def separate(model, song_path, progress=None):
    x = load_audio(song_path)
    if x.shape[-1] < SR // 10:
        raise ValueError("Song is too short.")
    mono = x.mean(0)
    mean, std = mono.mean(), mono.std()
    if std < 1e-8:
        raise ValueError("Song is silent.")
    x = (x - mean) / std
    length = x.shape[-1]
    segment = 4 * SR
    stride = segment // 2
    out = torch.zeros(len(model.sources), 2, length)
    weights = torch.zeros(length)
    ramp = torch.arange(1, segment + 1, dtype=torch.float32)
    weight = torch.minimum(ramp, ramp.flip(0))
    weight /= weight.max()
    n_chunks = (length + stride - 1) // stride
    with torch.inference_mode():
        for i, offset in enumerate(range(0, length, stride)):
            n = min(segment, length - offset)
            chunk = F.pad(x[:, offset:offset + n], (0, segment - n))
            pred = model(chunk[None].to("cuda"))[0].cpu()[..., :n]
            out[..., offset:offset + n] += pred * weight[:n]
            weights[offset:offset + n] += weight[:n]
            print(f"chunk {i + 1}/{n_chunks}", flush=True)
            if progress:
                progress(0.05 + 0.85 * (i + 1) / n_chunks, f"Separating chunk {i + 1} of {n_chunks}")
            if offset + n == length:
                break
    out = out / weights * std + mean
    if not torch.isfinite(out).all():
        raise ValueError("Model produced invalid samples.")
    peak = float(out.abs().max())
    gain = min(1.0, 0.99 / max(peak, 1e-8))
    folder = BASE_DIR / "mixes" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True, exist_ok=False)
    stems = {}
    for i, name in enumerate(model.sources):
        arr = (out[i] * gain).numpy().astype(np.float32)
        stems[name] = arr
        save_wav(folder / f"{name}.wav", arr, normalize=False)
    return stems, folder
