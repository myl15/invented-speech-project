"""Animate every object's message over training, one panel per run, side by side.

    python notebooks/language_animation.py runs/exports/split_seed8 runs/exports/iterated_extended_seed8
    python notebooks/language_animation.py runs/exports/iterated_extended_seed8 \\
        --listen "medium red circle" --out runs/media/iterated_seed8.mp4
    python notebooks/language_animation.py runs/exports/split_seed8 --out split.gif

Arguments are exports (notebooks/export_language.py) or run folders.

Each panel is the run's whole lexicon: rows are shapes, columns are colours, and each cell
has three lines (small, medium, large), one coloured chip per token. A compositional
language shows up as stripes: the same chip in the same position down a column (colour),
across a row (shape) or on the same line of every cell (size). Dashed outlines mark held-out
objects; a dark outline flags a message that changed since the previous frame. The strip
under each panel traces topographic similarity and held-out accuracy, with generation
boundaries (iterated runs) as faint vertical lines.

Runs share one clock (training step); a shorter run holds its last frame. --listen adds an
audio track: that object's message (from the first run, or --listen-run) every
--audio-period seconds, so viewers hear the word settle while they watch. .mp4 output
carries the audio; .gif output is silent. ffmpeg comes from the imageio-ffmpeg package.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch, Rectangle

from common import GRID, INK, INK2, SERIES, SURFACE, token_colors
from export_language import load_language, render_message, write_wav

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

CHIP_W, CHIP_H, CHIP_GAP = 1.0, 0.78, 0.08
LINE_H = 1.0
CELL_PAD = 0.45


def _text_color(hex_color: str) -> str:
    r, g, b = to_rgb(hex_color)
    return SURFACE if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.55 else INK


def _pretty(run: str) -> str:
    cond, _, seed = run.rpartition("_seed")
    return f"{cond.replace('_', ' ')} · seed {seed}" if cond else run


class Panel:
    """One run's lexicon grid plus its metric strip."""

    def __init__(self, fig, gs_grid, gs_strip, lang: dict, steps_max: int,
                 listen: int | None):
        self.lang = lang
        attrs = list(lang["attributes"].items())
        (self.a_row, rows), (self.a_col, cols), (self.a_line, lines) = attrs[0], attrs[1], attrs[2]
        L = lang["msg_len"]
        self.tok_col = token_colors(lang["tokens"])
        self.tok_idx = {t: i for i, t in enumerate(lang["tokens"])}
        meanings = np.array(lang["meanings"])
        test = set(lang["test_ids"])
        self.cell_w = L * (CHIP_W + CHIP_GAP) + 2 * CELL_PAD
        self.cell_h = len(lines) * LINE_H + 2 * CELL_PAD

        ax = self.ax = fig.add_subplot(gs_grid)
        ax.set_xlim(-3.4, len(cols) * self.cell_w + 0.2)
        ax.set_ylim(len(rows) * self.cell_h + 0.2, -1.6)
        ax.set_aspect("equal")
        ax.axis("off")

        for c, name in enumerate(cols):
            ax.text((c + 0.5) * self.cell_w, -0.55, name, ha="center", va="center",
                    fontsize=10, color=INK)
        for r, name in enumerate(rows):
            ax.text(-0.85, (r + 0.5) * self.cell_h, name, ha="right", va="center",
                    fontsize=10, color=INK)
            for c in range(len(cols)):
                ax.add_patch(Rectangle((c * self.cell_w + 0.08, r * self.cell_h + 0.08),
                                       self.cell_w - 0.16, self.cell_h - 0.16,
                                       facecolor="none", edgecolor=GRID, lw=1))
        for s, name in enumerate(lines):
            ax.text(-0.2, CELL_PAD + (s + 0.5) * LINE_H, name[0], ha="right", va="center",
                    fontsize=7, color=INK2)

        self.chips = {}      # object -> [(rect, text)]
        for i, (r, c, s) in enumerate(meanings[:, [0, 1, 2]]):
            x0 = c * self.cell_w + CELL_PAD
            y0 = r * self.cell_h + CELL_PAD + s * LINE_H + (LINE_H - CHIP_H) / 2
            if listen == i:
                ax.add_patch(Rectangle((x0 - 0.22, y0 - 0.12),
                                       L * (CHIP_W + CHIP_GAP) + 0.36, CHIP_H + 0.24,
                                       facecolor="#f5e3a8", edgecolor="none", zorder=0))
            if i in test:
                ax.add_patch(FancyBboxPatch((x0 - 0.12, y0 - 0.07),
                                            L * (CHIP_W + CHIP_GAP) + 0.16, CHIP_H + 0.14,
                                            boxstyle="round,pad=0,rounding_size=0.15",
                                            facecolor="none", edgecolor=INK2, lw=1, ls=(0, (2, 2)),
                                            zorder=1))
            row = []
            for j in range(L):
                x = x0 + j * (CHIP_W + CHIP_GAP)
                rect = Rectangle((x, y0), CHIP_W, CHIP_H, facecolor=GRID, edgecolor="none",
                                 lw=0, zorder=2)
                ax.add_patch(rect)
                txt = ax.text(x + CHIP_W / 2, y0 + CHIP_H / 2, "", ha="center", va="center",
                              fontsize=7.5, zorder=3)
                row.append((rect, txt))
            self.chips[i] = row

        ax.set_title(_pretty(lang["run"]), loc="left", fontsize=13, color=INK, pad=22)
        self.status = ax.text(0, -1.25, "", fontsize=9.5, color=INK2, ha="left", va="center")

        # metric strip
        sx = self.strip = fig.add_subplot(gs_strip)
        snaps = lang["snapshots"]
        st = [s["step"] for s in snaps]
        sx.plot(st, [np.nan if s["topsim"] is None else s["topsim"] for s in snaps],
                color=SERIES[0], lw=1.6, label="topsim")
        ev = [e for e in lang["evals"] if e["test_acc"] is not None]
        if ev:
            sx.plot([e["step"] for e in ev], [e["test_acc"] for e in ev], color=SERIES[1],
                    lw=1.6, marker="o", markersize=3, label="held-out acc.")
        for g in lang["generations"]:
            sx.axvline(g["step"], color=GRID, lw=0.8, zorder=0)
        sx.set_xlim(0, steps_max)
        sx.set_ylim(0, 1)
        sx.set_yticks([0, 0.5, 1])
        sx.tick_params(labelsize=8)
        sx.set_xlabel("training step", fontsize=8, color=INK2)
        sx.legend(loc="upper left", fontsize=7.5, ncols=2)
        self.cursor = sx.axvline(0, color=INK, lw=1.2)
        self.prev = None

    def snapshot_at(self, step: int) -> dict:
        snaps = self.lang["snapshots"]
        k = np.searchsorted([s["step"] for s in snaps], step, side="right") - 1
        return snaps[max(k, 0)]

    def draw(self, step: int):
        snap = self.snapshot_at(step)
        msgs = snap["messages"]
        for i, row in self.chips.items():
            toks = msgs[i].split("-")
            changed = self.prev is not None and self.prev[i] != msgs[i]
            for (rect, txt), t in zip(row, toks):
                col = self.tok_col[self.tok_idx[t]]
                rect.set_facecolor(col)
                rect.set_edgecolor(INK if changed else "none")
                rect.set_linewidth(1.6 if changed else 0)
                txt.set_text("" if t == "_" else t)
                txt.set_color(_text_color(col))
        self.prev = msgs
        ev = [e for e in self.lang["evals"] if e["step"] <= snap["step"]
              and e["test_acc"] is not None]
        parts = [f"step {snap['step']:,}"]
        if self.lang["generations"]:
            parts.append(f"generation {snap['generation']}")
        parts.append(f"{snap['distinct']} distinct messages")
        if ev:
            parts.append(f"held-out acc. {ev[-1]['test_acc']:.2f}")
        if snap is self.lang["snapshots"][-1] and step > snap["step"]:
            parts.append("finished")
        self.status.set_text("  ·  ".join(parts))
        self.cursor.set_xdata([snap["step"]])


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.split("\n")[1:]))
    p.add_argument("runs", nargs="+", type=Path, help="exports or run folders")
    p.add_argument("--out", type=Path, default=None,
                   help=".mp4 (with audio) or .gif; default runs/media/<runs>.mp4")
    p.add_argument("--fps", type=float, default=6)
    p.add_argument("--max-frames", type=int, default=200, help="subsample snapshots to this")
    p.add_argument("--hold", type=float, default=2.5, help="seconds to hold the last frame")
    p.add_argument("--listen", default=None, help="object whose message forms the audio track")
    p.add_argument("--listen-run", type=int, default=0, help="which run to listen to")
    p.add_argument("--audio-period", type=float, default=1.0, help="seconds between messages")
    p.add_argument("--slow", type=float, default=1.0, help="token duration multiplier (audio)")
    p.add_argument("--dpi", type=int, default=110)
    args = p.parse_args()

    langs = [load_language(r) for r in args.runs]
    out = args.out or Path("runs/media") / ("__".join(l["run"] for l in langs) + ".mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    listen = None
    if args.listen is not None:
        objs = langs[args.listen_run]["objects"]
        if args.listen not in objs:
            raise SystemExit(f"unknown object {args.listen!r}; e.g. {objs[:3]}")
        listen = objs.index(args.listen)

    steps = sorted({s["step"] for l in langs for s in l["snapshots"]})
    if len(steps) > args.max_frames:
        steps = [steps[i] for i in np.linspace(0, len(steps) - 1, args.max_frames).round().astype(int)]
    n_hold = int(round(args.hold * args.fps))
    frames = steps + [steps[-1]] * n_hold
    steps_max = max(l["snapshots"][-1]["step"] for l in langs)

    n = len(langs)
    fig = plt.figure(figsize=(7.4 * n, 8.4), layout="constrained")
    gs = fig.add_gridspec(2, n, height_ratios=[5.2, 1])
    panels = [Panel(fig, gs[0, k], gs[1, k], l, steps_max,
                    listen if k == args.listen_run else None) for k, l in enumerate(langs)]
    fig.supxlabel("rows: shape · columns: colour · lines in a cell: small / medium / "
             "large · one chip per token, blank = silence · dashed: held-out object · "
             "dark outline: changed since the previous frame"
             + (" · highlighted: the object you hear" if listen is not None else ""),
             fontsize=8.5, color=INK2)

    def update(k):
        for pnl in panels:
            pnl.draw(frames[k])
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), blit=False)
    is_gif = out.suffix.lower() == ".gif"
    video = out if (is_gif or listen is None) else Path(tempfile.mkdtemp()) / "video.mp4"
    writer = (PillowWriter(fps=args.fps) if is_gif else
              FFMpegWriter(fps=args.fps, codec="libx264",
                           extra_args=["-pix_fmt", "yuv420p", "-crf", "20"]))
    print(f"rendering {len(frames)} frames ({len(frames) / args.fps:.1f} s)...")
    anim.save(video, writer=writer, dpi=args.dpi)
    plt.close(fig)

    if listen is not None and not is_gif:
        lang = langs[args.listen_run]
        fs = lang["fs"]
        total = len(frames) / args.fps
        track = np.zeros(int(total * fs) + fs, np.float32)
        t = 0.0
        while t < total - 0.3:
            k = min(int(t * args.fps), len(frames) - 1)
            snap = panels[args.listen_run].snapshot_at(frames[k])
            y = render_message(snap["messages"][listen], lang["seg_dur"] * args.slow, fs)
            i0 = int(t * fs)
            track[i0:i0 + len(y)] += y[:len(track) - i0] * 0.8
            t += args.audio_period
        wav = video.with_suffix(".wav")
        write_wav(wav, track[:int(total * fs)], fs)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                        "-i", str(video), "-i", str(wav), "-c:v", "copy", "-c:a", "aac",
                        "-b:a", "128k", "-shortest", str(out)], check=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
