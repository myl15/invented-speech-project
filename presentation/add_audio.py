"""Put each scene's sound back into its slide clips, after `manim-slides render`.

    python presentation/add_audio.py TheGame HearTheDifference

Manim writes a scene's sound (self.add_sound) into the full scene video and a .wav next to
it (media/videos/slides/<quality>/<Scene>.wav), but manim-slides cuts the scene into one
silent clip per slide. This script cuts the .wav at the same boundaries and muxes each
piece into its clip, so `manim-slides present` plays the sound. Run it after every render
of a scene that has sound. Clips that already have audio are left alone.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import av
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def duration(path: Path) -> float:
    with av.open(str(path)) as c:
        return float(c.duration) / av.time_base


def has_audio(path: Path) -> bool:
    with av.open(str(path)) as c:
        return any(s.type == "audio" for s in c.streams)


def main(scenes: list[str]):
    for scene in scenes:
        cfg = ROOT / "slides" / f"{scene}.json"
        wavs = sorted((ROOT / "media/videos/slides").glob(f"*/{scene}.wav"),
                      key=lambda p: p.stat().st_mtime)
        if not cfg.exists() or not wavs:
            print(f"{scene}: nothing to do (no slides/{scene}.json or no {scene}.wav)")
            continue
        wav = wavs[-1]                      # the most recent render's sound
        t = 0.0
        done = 0
        for slide in json.loads(cfg.read_text())["slides"]:
            clip = ROOT / slide["file"]
            dur = duration(clip)
            if not has_audio(clip):
                tmp = clip.with_suffix(".tmp.mp4")
                subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(clip),
                                "-ss", f"{t:.3f}", "-t", f"{dur:.3f}", "-i", str(wav),
                                "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac",
                                "-af", "apad", "-shortest", str(tmp)], check=True)
                tmp.replace(clip)
                done += 1
            t += dur
        print(f"{scene}: sound added to {done} clip(s) from {wav.relative_to(ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["TheGame", "HearTheDifference"])
