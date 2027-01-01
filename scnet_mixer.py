import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import threading
import webbrowser

import gradio as gr

from scnet_engine import load_model, separate
from scnet_mixing import mix_stems, save_mix

STEM_NAMES = ["vocals", "drums", "bass", "other"]
_model, _source = None, None
_stems, _folder = {}, None
_lock = threading.Lock()


def separate_song(song_path, progress=gr.Progress()):
    global _model, _stems, _folder, _source
    if not song_path:
        raise gr.Error("Choose a song first.")
    yield (None, None, None, None, "Separating...")
    with _lock:
        _stems, _folder, _source = {}, None, None
        if _model is None:
            progress(0, desc="Loading model (first run)...")
            try:
                _model = load_model()
            except Exception as exc:
                raise gr.Error(f"Model failed to load: {exc}")
        progress(0.05, desc="Reading song...")
        try:
            _stems, _folder = separate(_model, song_path, progress)
        except Exception as exc:
            _stems = {}
            raise gr.Error(f"Separation failed: {exc}")
        _source = song_path
        paths = [str(_folder / f"{n}.wav") if n in _stems else None for n in STEM_NAMES]
    yield (*paths, f"Stems from {os.path.basename(song_path)} saved to {_folder}")


def clear_for_new_song(_path):
    global _stems, _folder, _source
    with _lock:
        _stems, _folder, _source = {}, None, None
    return (None, None, None, None, None, "New song - press 1. Separate.")


def build_mix(song_path, voice_path, duck_amount, voice_gain, v, d, b, o):
    with _lock:
        if not _stems or _source is None or _source != song_path:
            raise gr.Error("Press 1. Separate for this song first.")
        gains = {"vocals": v, "drums": d, "bass": b, "other": o}
        try:
            music = mix_stems(_stems, gains, voice_path, duck_amount, voice_gain)
            target = save_mix(music, _folder)
        except Exception as exc:
            raise gr.Error(f"Mix failed: {exc}")
    return str(target), f"Mix saved to {target}"


def build_demo():
    with gr.Blocks(analytics_enabled=False, title="Reel Audio Mixer") as demo:
        gr.Markdown("# Reel Audio Mixer")
        with gr.Row():
            song_in = gr.Audio(label="Song", type="filepath", sources=["upload"])
            sep_btn = gr.Button("1. Separate", variant="primary")
        stem_audio, stem_sliders = [], []
        for i in range(0, 4, 2):
            with gr.Row():
                for name in STEM_NAMES[i:i + 2]:
                    with gr.Column():
                        stem_audio.append(gr.Audio(label=name.capitalize(), interactive=False))
                        stem_sliders.append(gr.Slider(0, 150, value=100, step=5, label=name.capitalize() + " vol %"))
        gr.Markdown("### Voiceover")
        with gr.Row():
            voice_in = gr.Audio(label="Voiceover (starts at song start; extra is cut)", type="filepath", sources=["upload"])
            with gr.Column():
                duck_slider = gr.Slider(0, 100, value=60, step=5, label="Duck under voice %")
                voice_gain = gr.Slider(0, 200, value=100, step=5, label="Voice volume %")
        mix_btn = gr.Button("2. Build mix", variant="primary")
        mix_out = gr.Audio(label="Mix", interactive=False)
        status = gr.Textbox(label="Status", interactive=False)
        sep_btn.click(separate_song, inputs=[song_in], outputs=[*stem_audio, status])
        song_in.change(clear_for_new_song, inputs=[song_in], outputs=[*stem_audio, mix_out, status])
        mix_btn.click(build_mix, inputs=[song_in, voice_in, duck_slider, voice_gain, *stem_sliders], outputs=[mix_out, status])
    return demo


if __name__ == "__main__":
    HOST, PORT = "127.0.0.1", 7861
    print(f"If no browser tab opens, go to http://{HOST}:{PORT}. Keep this window open.")
    threading.Timer(1.5, webbrowser.open, args=(f"http://{HOST}:{PORT}",)).start()
    build_demo().launch(server_name=HOST, server_port=PORT, share=False, allowed_paths=[r"C:\Users\aryan\scnet-test\mixes"])
