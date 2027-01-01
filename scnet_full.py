from pathlib import Path
from datetime import datetime
import os, sys, time, wave
import numpy as np
import torch
import torch.nn.functional as F
import yaml, sphn, julius

root = Path(r'C:\Users\aryan\scnet-test')
audio = Path(input('Drag an MP3 or WAV here, then press Enter: ').strip().strip(chr(34)).strip(chr(39)))
if not audio.is_file():
    raise FileNotFoundError(audio)
sys.path.insert(0, str(root / 'SCNet-main' / 'SCNet-main'))
from scnet.SCNet import SCNet
with (root / 'config.yaml').open(encoding='utf-8-sig') as f:
    cfg = yaml.safe_load(f)['model']
if list(cfg['dims']) != [4, 64, 128, 256]:
    raise ValueError('Wrong model config')
checkpoint = torch.load(root / 'SCNet-large.th', map_location='cpu', weights_only=True)
state = {k.removeprefix('module.'): v for k, v in checkpoint['best_state'].items()}
model = SCNet(**cfg).eval()
model.load_state_dict(state, strict=True)
del checkpoint, state
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable')
model = model.to('cuda')
print('Reading:', audio, flush=True)
data, sr = sphn.read(str(audio))
data = np.asarray(data, dtype=np.float32)
if data.ndim == 1:
    data = data[None, :]
if data.ndim != 2 or data.shape[0] not in (1, 2):
    raise ValueError(f'Expected mono/stereo channels-first audio, got {data.shape}')
x = torch.from_numpy(data.copy())
if x.shape[0] == 1:
    x = x.repeat(2, 1)
if sr != 44100:
    x = julius.resample_frac(x, int(sr), 44100)
if x.shape[-1] < 4410 or not torch.isfinite(x).all():
    raise ValueError('Audio is too short or contains invalid samples')
mono = x.mean(0)
mean, std = mono.mean(), mono.std()
if std < 1e-8:
    raise ValueError('Selected clip is silent')
x = (x - mean) / std
length = x.shape[-1]
segment = 4 * 44100
stride = segment // 2
out = torch.zeros(len(model.sources), 2, length)
weights = torch.zeros(length)
ramp = torch.arange(1, segment + 1, dtype=torch.float32)
weight = torch.minimum(ramp, ramp.flip(0))
weight /= weight.max()
start = time.perf_counter()
print('Separating full song in 4-second chunks...', flush=True)
with torch.inference_mode():
    for offset in range(0, length, stride):
        n = min(segment, length - offset)
        chunk = F.pad(x[:, offset:offset+n], (0, segment-n))
        pred = model(chunk[None].to('cuda'))[0].cpu()[..., :n]
        out[..., offset:offset+n] += pred * weight[:n]
        weights[offset:offset+n] += weight[:n]
        print(f'{min(offset+n, length)/44100:.0f}s / {length/44100:.0f}s', flush=True)
        if offset + n == length:
            break
out /= weights
out = out * std + mean
if not torch.isfinite(out).all():
    raise ValueError('Model produced invalid samples')
peak = float(out.abs().max())
gain = min(1.0, 0.99 / max(peak, 1e-8))
folder = root / ('full-output-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
folder.mkdir()
for i, name in enumerate(model.sources):
    pcm = (out[i].T.numpy() * gain * 32767).round().astype('<i2')
    with wave.open(str(folder / (name + '.wav')), 'wb') as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(44100)
        f.writeframes(pcm.tobytes())
print(f'DONE: {length/44100:.1f}s audio in {time.perf_counter()-start:.1f}s', flush=True)
print('Shared output gain:', gain, flush=True)
print('OUTPUT:', folder, flush=True)
os.startfile(folder)
input('Press Enter to close...')
