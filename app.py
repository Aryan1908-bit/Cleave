import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import re
import threading
import time
import webbrowser
from pathlib import Path

import gradio as gr
import torch
from demucs.api import Separator
from demucs.audio import save_audio

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "separated"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_separator = None
_separator_lock = threading.Lock()


def get_separator(low_memory):
    global _separator
    with _separator_lock:
        if _separator is None:
            kwargs = {"model": "htdemucs", "device": DEVICE, "progress": True}
            if low_memory:
                kwargs["segment"] = 7
            _separator = Separator(**kwargs)
        elif low_memory:
            _separator.update_parameter(segment=7)
        return _separator


def safe_stem_name(filename):
    stem = Path(filename).stem
    stem = re.sub(r"[^\w\s\-\(\)\[\]]", "", stem).strip()
    stem = re.sub(r"\s+", " ", stem)
    return stem[:60] or "track"


def unique_out_dir(name):
    candidate = OUTPUT_DIR / name
    if not candidate.exists():
        return candidate
    for i in range(2, 100):
        candidate = OUTPUT_DIR / f"{name} ({i})"
        if not candidate.exists():
            return candidate
    raise RuntimeError("Too many existing output folders for this song name.")


def split_song(audio_path, low_memory, progress=gr.Progress()):
    if not audio_path:
        raise gr.Error("Choose an audio file first.")
    progress(0, desc="Loading model (first run downloads it)...")
    try:
        separator = get_separator(low_memory)
    except Exception as exc:
        raise gr.Error(f"Model failed to load: {exc}")
    progress(0.1, desc="Separating - progress shows in the black window")
    try:
        _, stems = separator.separate_audio_file(Path(audio_path))
    except torch.cuda.OutOfMemoryError:
        raise gr.Error("GPU ran out of memory. Close browsers and other apps, tick 'Low memory mode', and try again.")
    except Exception as exc:
        raise gr.Error(f"Separation failed: {exc}")
    progress(0.9, desc="Saving stems...")
    out_dir = unique_out_dir(safe_stem_name(audio_path))
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {}
    for name, wav in stems.items():
        target = out_dir / f"{name}.wav"
        save_audio(wav, str(target), separator.samplerate)
        saved[name] = target
    paths = [str(saved[k]) for k in ["vocals", "drums", "bass", "other"] if k in saved]
    while len(paths) < 4:
        paths.append(None)
    progress(1.0, desc="Done")
    return (*paths, f"Saved to {out_dir}")


with gr.Blocks(analytics_enabled=False, title="Music Splitter") as demo:
    gr.Markdown("# Music Splitter\nDrop a song, get vocals, drums, bass and the rest.")
    with gr.Row():
        audio_in = gr.Audio(label="Song", type="filepath", sources=["upload"])
        with gr.Column():
            low_mem = gr.Checkbox(label="Low memory mode (use if you get out-of-memory errors)", value=False)
            split_btn = gr.Button("Split", variant="primary")
    with gr.Row():
        vocals_out = gr.Audio(label="Vocals", interactive=False)
        drums_out = gr.Audio(label="Drums", interactive=False)
    with gr.Row():
        bass_out = gr.Audio(label="Bass", interactive=False)
        other_out = gr.Audio(label="Other", interactive=False)
    status = gr.Textbox(label="Status", interactive=False)
    split_btn.click(split_song, inputs=[audio_in, low_mem], outputs=[vocals_out, drums_out, bass_out, other_out, status])


def open_browser_when_ready(url):
    time.sleep(1.5)
    webbrowser.open(url)


if __name__ == "__main__":
    HOST, PORT = "127.0.0.1", 7860
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Using device: {DEVICE}")
    print(f"Open http://{HOST}:{PORT} in your browser if it does not open itself.")
    threading.Thread(target=open_browser_when_ready, args=(f"http://{HOST}:{PORT}",), daemon=True).start()
    demo.launch(server_name=HOST, server_port=PORT, share=False)
