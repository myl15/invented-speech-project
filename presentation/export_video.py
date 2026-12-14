"""Join the rendered slides into one video file (e.g. to submit or share the talk).

    uv run python presentation/export_video.py                     # -> presentation/export/talk.mp4
    uv run python presentation/export_video.py --hold 4 --out talk.mp4

Uses the slide clips manim-slides wrote to slides/ (render first, then run add_audio.py),
in talk order (slides.SCENES). The last frame of every slide is held for --hold seconds,
standing in for the presenter's pause, so viewers have time to read it. Sound is kept where
a clip has it (TheGame, HearTheDifference, ThankYou); everything else gets silence.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import av
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
sys.path.insert(0, str(Path(__file__).resolve().parent))


def has_audio(path: Path) -> bool:
    with av.open(str(path)) as c:
        return any(s.type == "audio" for s in c.streams)


def segment(clip: Path, out: Path, hold: float, fps: int):
    """Re-encode one slide clip with its last frame held, and a stereo 48 kHz audio track."""
    vf = f"tpad=stop_mode=clone:stop_duration={hold},fps={fps},format=yuv420p"
    if has_audio(clip):
        inputs, amap = ["-i", str(clip)], "0:a"
        af = ["-af", "apad"]
    else:
        inputs = ["-i", str(clip), "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo"]
        amap, af = "1:a", []
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", *inputs, "-map", "0:v", "-map", amap,
                    "-vf", vf, *af, "-shortest", "-c:v", "libx264", "-preset", "medium",
                    "-crf", "18", "-c:a", "aac", "-ar", "48000", "-ac", "2", str(out)],
                   check=True)


def main():
    from slides import SCENES

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("scenes", nargs="*", default=SCENES, help="scenes in order (default: talk order)")
    p.add_argument("--hold", type=float, default=3.0, help="seconds to hold each slide's last frame")
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--out", type=Path, default=ROOT / "presentation/export/talk.mp4")
    args = p.parse_args()

    clips = []
    for scene in args.scenes:
        cfg = ROOT / "slides" / f"{scene}.json"
        if not cfg.exists():
            sys.exit(f"no slides/{scene}.json: render {scene} first")
        clips += [ROOT / s["file"] for s in json.loads(cfg.read_text())["slides"]]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        parts = []
        for k, clip in enumerate(clips):
            part = Path(tmp) / f"{k:03d}.mp4"
            segment(clip, part, args.hold, args.fps)
            parts.append(part)
            print(f"\r{k + 1}/{len(clips)} slides", end="", flush=True)
        print()
        listing = Path(tmp) / "parts.txt"
        listing.write_text("".join(f"file '{q.as_posix()}'\n" for q in parts))
        subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(listing), "-c", "copy", "-movflags", "+faststart",
                        str(args.out)], check=True)
    with av.open(str(args.out)) as c:
        minutes = float(c.duration) / av.time_base / 60
    print(f"wrote {args.out.relative_to(ROOT)} ({len(clips)} slides, {minutes:.1f} min)")


if __name__ == "__main__":
    main()
