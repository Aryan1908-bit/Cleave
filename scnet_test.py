from pathlib import Path
from datetime import datetime
import os, sys, time, wave
import numpy as np
import torch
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
data = data[:, :int(sr * 4)]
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
start = time.perf_counter()
print('Separating up to 4 seconds...', flush=True)
with torch.inference_mode():
    out = model(x[None].to('cuda'))[0].cpu()
out = out * std + mean
if not torch.isfinite(out).all():
    raise ValueError('Model produced invalid samples')
peak = float(out.abs().max())
gain = min(1.0, 0.99 / max(peak, 1e-8))
folder = root / ('test-output-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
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
