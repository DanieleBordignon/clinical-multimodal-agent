"""
video_crop.py
Ritaglio del video intero per l'analisi visiva (nodo video_crop del grafo di app_gui.py).

Nei video registrati in sala lo stimolo mostrato al paziente occupa il quadrante in basso a destra.
Per i video caricati interi, scene e VLM lavorano sul solo quadrante in basso a destra (metà larghezza e
metà altezza, il 25% dell'area). Audio e trascrizione usano il video intero; il ritaglio copia l'audio senza
modifiche e ha gli stessi tempi del video intero, quindi timeline e segmenti restano allineati.

Stessa logica del nodo video_crop di NeuroReflectOR (backend/video_crop.py), riscritta qui perché le due
repo non condividono codice: stesso filtro ffmpeg, stessa codifica, stessa regola (si ritaglia solo se al
caricamento il video è indicato come intero; i video già ritagliati non vengono toccati).

Il video intero resta dov'è; il ritaglio è salvato in <esperimento>/video_crop.mp4.
"""

import os
import re
import shutil
import subprocess
from typing import Callable, Optional

CROP_FILENAME = "video_crop.mp4"

# Quadrante in basso a destra; larghezza e altezza pari (richieste dalla codifica H.264 yuv420p)
CROP_FILTER = "crop=trunc(iw/4)*2:trunc(ih/4)*2:iw-trunc(iw/4)*2:ih-trunc(ih/4)*2"

# File solo audio: non c'è niente da ritagliare
AUDIO_EXTENSIONS = (".mp3", ".wav", ".m4a")


def ffmpeg_executable() -> str:
    """ffmpeg di sistema se presente, altrimenti quello incluso in imageio-ffmpeg (dipendenza di moviepy)."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def cropped_video_path(exp_dir: str) -> str:
    return os.path.join(exp_dir, CROP_FILENAME)


def crop_is_current(video_path: str, crop_path: str) -> bool:
    """Ritaglio già fatto dopo l'ultimo caricamento del video."""
    return os.path.exists(crop_path) and os.path.getmtime(crop_path) >= os.path.getmtime(video_path)


def crop_video(
    video_path: str,
    crop_path: str,
    duration: Optional[float] = None,
    on_progress: Optional[Callable[[float], None]] = None,
) -> None:
    """Scrive in crop_path il quadrante in basso a destra di video_path (on_progress riceve la frazione da 0 a 1)."""
    tmp_path = crop_path[:-len(".mp4")] + ".tmp.mp4"
    cmd = [
        ffmpeg_executable(), "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-vf", CROP_FILTER,
        "-c:v", "libx264", "-preset", "ultrafast",
        "-c:a", "copy",
        "-progress", "pipe:1", "-nostats",
        tmp_path
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        for line in proc.stdout:
            match = re.match(r"out_time_us=(\d+)", line.strip())
            if match and duration and on_progress:
                on_progress(min(1.0, int(match.group(1)) / 1e6 / duration))
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"Ritaglio del video non riuscito: {proc.stderr.read().strip()[-500:]}")
        os.replace(tmp_path, crop_path)
    finally:
        if proc.poll() is None:
            proc.kill()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
