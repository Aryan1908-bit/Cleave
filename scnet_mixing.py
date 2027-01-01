from datetime import datetime

import numpy as np

from scnet_engine import load_audio, save_wav, SR


def duck_gain_curve(voice, n, duck_amount):
    win = int(0.05 * SR)
    hop = 512
    sq = voice ** 2
    if len(sq) <= win:
        frames = np.array([float(np.sqrt(sq.mean()))]) if len(sq) else np.array([0.0])
    else:
        c = np.concatenate(([0.0], np.cumsum(sq)))
        rms = np.sqrt(np.maximum((c[win:] - c[:-win]) / win, 0))
        frames = rms[::hop]
    scale = np.percentile(frames, 95)
    if scale <= 1e-6:
        return None
    duck_f = 1.0 - (duck_amount / 100.0) * np.clip(frames / scale, 0, 1)
    if len(duck_f) > 9:
        duck_f = np.convolve(np.pad(duck_f, 4, mode="edge"), np.ones(9) / 9, mode="valid")
    xp = np.minimum(np.arange(len(duck_f)) * hop + win // 2, n - 1)
    return np.interp(np.arange(n), xp, duck_f).astype(np.float32)


def mix_stems(stems, gains_pct, voice_path=None, duck_amount=60, voice_gain=100):
    music = None
    for name, arr in stems.items():
        part = arr * (gains_pct.get(name, 100) / 100.0)
        music = part if music is None else music + part
    n = music.shape[-1]
    if voice_path:
        voice = load_audio(voice_path).mean(0).numpy()
        if voice.shape[0] > n:
            voice = voice[:n]
        else:
            voice = np.pad(voice, (0, n - voice.shape[0]))
        duck = duck_gain_curve(voice, n, duck_amount)
        if duck is not None:
            music = music * duck[None, :]
        music = music + voice[None, :] * (voice_gain / 100.0)
    if not np.isfinite(music).all():
        raise ValueError("Mix produced invalid samples.")
    return music


def save_mix(music, folder):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"mix-{datetime.now().strftime('%H%M%S-%f')}.wav"
    save_wav(target, music)
    return target
