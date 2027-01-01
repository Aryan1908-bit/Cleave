# Cleave

Local AI stem separation and reel-audio mixing for Windows. Cleave splits a song into vocals, drums, bass and other on your own GPU, then lets you set the level of each stem, drop a voiceover on top with the music ducking under it, and export the mix.

Status: working local prototype (November 2026). It runs on `127.0.0.1` only. No hosting, no accounts, no payments.

## What is here

Two separation back ends and one mixer.

**Demucs (`app.py`)** - the first version. A Gradio page that runs the pretrained `htdemucs` model through Demucs and saves four stems. It loads the model once, has a low-memory mode that drops the segment size, and writes each run to its own folder under `separated/`.

**SCNet-large** - the second version, better quality:

- `scnet_engine.py` loads the SCNet-large checkpoint and config, then separates a whole song in 4 second windows with a 50% stride and a triangular overlap-add, so long songs fit in GPU memory. Stems are written as WAV.
- `scnet_mixing.py` mixes the stems with per-stem gains, adds a voiceover, and builds a ducking curve from the voiceover's short-time RMS so the music drops under speech.
- `scnet_mixer.py` is the Gradio "Reel Audio Mixer": 1. Separate, 2. Build mix. Sliders for each stem, ducking amount and voice volume, and a saved WAV mix.
- `scnet_test.py` separates the first 4 seconds of a file, as a quick check that the checkpoint loads and the GPU works.
- `scnet_full.py` separates a whole song from the command line and opens the output folder.

## Setup

Windows 10/11, Python 3.12, an NVIDIA GPU. The development machine was an HP OMEN 16 with an RTX 5050 (8 GB VRAM), and that is the only hardware this has been run on.

The pinned install used while building it:

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install demucs==4.1.0 sphn==0.2.1 lameenc==1.9.0 numpy==2.5.5 safetensors==0.8.0 PyYAML==6.0.3 julius==0.2.8
.venv\Scripts\python -m pip install gradio==6.32.0
```

PyTorch has to be the CUDA build. `demucs.exe` was blocked by Windows Smart App Control on that machine, so the app is started through the Python entry point:

```
.venv\Scripts\python.exe app.py
.venv\Scripts\python.exe scnet_mixer.py
```

Not included in this repository: the SCNet source and the `SCNet-large.th` weights (about 161 MB), which sit next to `scnet_engine.py` in `SCNet-main/` and are downloaded separately, and the Demucs weights, which download on first run.

## What works

- `app.py`: a song split end to end on the GPU, all four stems played back.
- `scnet_engine.py` / `scnet_full.py`: a short clip and a full song separated in 4 second chunks.
- `scnet_mixer.py`: separate, set stem levels, add a voiceover with ducking, and save a mix WAV.

## Known limits and unfinished parts

- The stem previews play one at a time. There is no live combined preview.
- The sliders only affect the saved mix, not the previews.
- Export is WAV only, no MP3.
- The voiceover starts at the start of the song, and anything longer than the song is cut.
- The current front end, Cleave Browser (upload, automatic separation, one mixer with a Save button), was packaged as a Windows installer and is not in this repository yet.
- No installer or packaging in this repository.
- The SCNet scripts expect the model files and the SCNet code at fixed paths next to the script, so they need those paths adjusted before they run elsewhere.

The code in this repository is the version that was running on the laptop in November 2026. The one change since it was first written is the `allowed_paths` argument on the launch call in `scnet_mixer.py`, which Gradio needs to serve the saved mixes.
