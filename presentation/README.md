# Talk slides (Manim + manim-slides)

Animated slides for the in-class presentation. Each slide section is a Manim scene in
[slides.py](slides.py). [manim-slides](https://github.com/jeertmans/manim-slides) plays the
scenes full screen and pauses wherever the code calls `self.next_slide()`, so you advance
with the arrow keys as with ordinary slides.

| Scene | What it shows | Data |
|---|---|---|
| `Title` | title, subtitle, a real message as a logo | `languages/iterated_extended.json` |
| `TheGame` | target → speaker → 3 tokens → spectrogram + sound → listener picks among 4 | final iterated language |
| `Objective` *(optional)* | the speaker loss (needs LaTeX; plain-text fallback otherwise) | — |
| `LanguageGrows` | baseline and iterated lexicons side by side over training | `languages/split.json`, `languages/iterated_extended.json` |
| `IteratedLearning` | one hand-over: taught 60%, guessed the rest, green/red = reproduced or not | `iterated.json` |
| `HearTheDifference` | the same object in four colours, played in each language | `languages/*.json`, `audio/` |
| `Results` | held-out accuracy per condition (bar = mean, dots = seeds) | `results.json` |
| `WhyRL` | why the speaker needs RL: no gradient through the synthesizer | — |
| `TheGoal` | naming held-out objects by reusing parts | `languages/ceiling.json` |
| `SameReward` | baseline vs designed language: same reward, very different generalisation | `languages/*.json`, `results.json` |
| `RewardAttempts` | everything we tried, group by group | `results.json` |
| `Lessons` | what the project teaches about reward design | `results.json` |

## 1. One-time setup

Manim draws text with Cairo and Pango. On Linux with Python 3.14 their Python bindings have
no prebuilt wheels, so they are compiled during the install, which needs the system headers
(on Windows, see [below](#on-windows)):

```bash
sudo apt install build-essential python3-dev pkg-config libcairo2-dev libpango1.0-dev
# optional, only for the Objective slide's equation (MathTex):
sudo apt install texlive-latex-extra texlive-fonts-extra dvisvgm

uv add --group slides "manim>=0.21,<0.22" manim-slides
```

Manim is pinned below 0.22 because manim-slides 5.7.0 sets a config option
(`write_to_movie`) that Manim 0.22 removed. Lift the pin once a manim-slides release
supports 0.22.

The `slides` dependency group keeps Manim out of the training environment. A plain
`uv sync` removes packages from non-default groups, so either run `uv sync --group slides`,
or make the group default by adding `default-groups = ["dev", "slides"]` under `[tool.uv]`
in `pyproject.toml`. To check the install:
`uv run manim --version && uv run manim-slides --version`.
`manim-slides present` needs Qt, which the project already has through PyQt6.

### On Windows

`pyproject.toml` lists Windows (x86_64) as a supported `uv` environment, so the steps above
work with these differences:

- **No system headers.** `pycairo` and `manimpango` have prebuilt Windows wheels for
  Python 3.14, so skip the first `apt` line; `uv sync --group slides` is enough.
- **LaTeX (optional, `Objective` slide only):** install MiKTeX or TeX Live for Windows
  instead of the `texlive-*` packages, and check that `latex` and `dvisvgm` are on `PATH`.
- **Fonts:** if `FONT = "sans-serif"` in `slides.py` renders oddly, set an installed font
  such as `"Segoe UI"` or `"Arial"`.
- ffmpeg comes from `imageio-ffmpeg` on every platform; nothing to install.

## On another machine (no training runs)

Everything the slides read is committed in `presentation/assets/`, so a fresh clone renders
and presents without `runs/`. Skip step (a) below; it rebuilds the assets from `runs/`.

```bash
git clone https://github.com/myl15/invented-speech-project.git && cd invented-speech-project
uv sync --group slides            # Linux also needs the apt headers from section 1
uv run manim-slides render -q h presentation/slides.py Title TheGame WhyRL TheGoal SameReward RewardAttempts IteratedLearning LanguageGrows HearTheDifference Lessons ThankYou
uv run python presentation/add_audio.py TheGame HearTheDifference ThankYou
presentation/present.sh           # Windows: presentation/present.ps1
```

## 2. Workflow

Run from the project root.

```bash
# (a) export runs and build the assets (re-run whenever runs or the showcase seed change)
uv run python notebooks/export_language.py runs/split_seed* runs/iterated_extended_seed* runs/ceiling_seed*
uv run python presentation/prepare_assets.py --seed 8

# (b) draft render: low quality, fast. Render one scene while editing it
uv run manim-slides render -ql presentation/slides.py TheGame

# (b2) after rendering TheGame or HearTheDifference, put their sound back into the slide clips
uv run python presentation/add_audio.py TheGame HearTheDifference ThankYou

# (c) present (reads the rendered slides from ./slides/). On GNOME use the launcher, which
#     works around a Qt crash: presentation/present.sh  (all scenes, or pass scene names)
uv run manim-slides present Title TheGame WhyRL TheGoal SameReward RewardAttempts IteratedLearning LanguageGrows HearTheDifference Lessons ThankYou

# (d) final render before the talk: 1080p (-q h) or 4K (-q k). Write the space: manim-slides
#     reads "-qh" as its own -h (help) flag and renders nothing
uv run manim-slides render -q h presentation/slides.py Title TheGame WhyRL TheGoal SameReward RewardAttempts IteratedLearning LanguageGrows HearTheDifference Lessons ThankYou
uv run python presentation/add_audio.py TheGame HearTheDifference ThankYou
```

While presenting: → / Space next, ← previous, F full screen, Q quit.

**Windows (PowerShell).** Two commands differ; everything else above runs as written.

```powershell
# (a) PowerShell does not expand runs/split_seed* for Python, so expand the folders first
#     (or run the bash line above from Git Bash)
uv run python notebooks/export_language.py (Get-ChildItem -Directory runs/split_seed*, runs/iterated_extended_seed*, runs/ceiling_seed*).FullName

# (c) present: use the PowerShell launcher (all scenes, or pass scene names)
presentation/present.ps1
```

If PowerShell refuses to run the script (execution policy), use
`powershell -ExecutionPolicy Bypass -File presentation/present.ps1`.

Backup formats, in case you can't run Python on the classroom computer:

```bash
uv run manim-slides convert --to html Title TheGame WhyRL TheGoal SameReward RewardAttempts IteratedLearning LanguageGrows HearTheDifference Lessons ThankYou talk.html
uv run manim-slides convert --to pptx Title TheGame WhyRL TheGoal SameReward RewardAttempts IteratedLearning LanguageGrows HearTheDifference Lessons ThankYou talk.pptx
```

Files to hand in (e.g. on Canvas). Render and run `add_audio.py` first; output goes to
`presentation/export/` (gitignored):

```bash
# PDF: one page per slide (its last frame), no animation or sound
uv run manim-slides convert --to pdf Title TheGame WhyRL TheGoal SameReward RewardAttempts IteratedLearning LanguageGrows HearTheDifference Lessons ThankYou presentation/export/invented-speech.pdf
# PowerPoint: animated slides, with the speaker notes in the notes pane
uv run manim-slides convert --to pptx Title TheGame WhyRL TheGoal SameReward RewardAttempts IteratedLearning LanguageGrows HearTheDifference Lessons ThankYou presentation/export/invented-speech.pptx
# MP4: every slide in order with its sound, each slide's last frame held 3 s (--hold)
uv run python presentation/export_video.py
```

## 3. Customising

- **Text:** `TITLE`, `SUBTITLE`, `AUTHOR` and `FONT` at the top of `slides.py`, and
  `Lessons.POINTS` and `RewardAttempts.GROUPS` (written against the 10-seed results of 12.01.2026).
- **Which runs:** `prepare_assets.py --seed N` picks the showcase seed for every condition.
  The ceiling falls back to its first seed. Seed 8 has the clearest contrast (iterated 0.72 vs
  baseline 0.38 held-out); seed 1 is more typical. If you use 8, say it's the clearest
  example and show the all-seed numbers on the `Results` slide.
- **The hand-over slide:** `prepare_assets.py --generation G` picks which hand-over to show.
  The real share of objects shown (60%) and the logged reproduction rate are used. *Which*
  objects were shown isn't logged per object, so a random 60% stands in, and the student's
  messages are its first snapshot after imitation, 50 steps in. The slide's wording reflects
  this; keep it that way.
- **Timing:** `LanguageGrows.KEYFRAMES` and `SECONDS_PER_KEYFRAME`; `run_time=` on any `play`.
- **Minimal pairs:** `HearTheDifference.BASE` (object) and `VARY` (`"shape"`, `"color"`,
  `"size"`). Audio is rendered 1.6× slower than training (`SLOW` in `prepare_assets.py`).
- **Results metric:** `Results.METRIC`. Any key in `results.json` works, e.g.
  `test_acc_minimal`, `topsim_symbolic`, `posdis`.

### Adding a scene

```python
class MyScene(Slide):
    def construct(self):
        self.add(heading("Title of the slide"))
        thing = T("Some text", 28)
        self.play(FadeIn(thing))
        self.next_slide()            # wait for a key press here
        self.play(thing.animate.shift(UP))
        self.next_slide(loop=True)   # this part loops until the key press
        self.play(Indicate(thing))
        self.next_slide()
```

Then add it to the render and present commands in talk order. Useful helpers in `slides.py`:
- `LexiconGrid(lang, messages)`, the whole lexicon. `Transform(grid, LexiconGrid(...))`
  animates changes in place.
- `message(key, colors)`, one message as token chips.
- `object_mob(lang, i)`, an object as a coloured shape.
- `language(cond)` / `snapshot_at(lang, step)`, the data.
- `self.add_sound(path)`, play a .wav at that moment.

To show a finished figure (e.g. from `runs/analysis/`), use
`ImageMobject("runs/analysis/split/training_curves.png").set(width=12)`.

## 4. Caveats

- **Draft-rendered and checked.** Every scene renders at `-ql` with Manim 0.21.0 and
  manim-slides 5.7.0, and its frames were checked for overlaps. Check the `-q h` render once
  too.
- **Pillow shim.** Manim 0.21 calls `Image.fromarray(..., mode="RGBA")` in a way that
  current Pillow rejects, whenever an image (the spectrogram) is on screen. `slides.py`
  patches that one call at import time instead of downgrading Pillow for the whole project.
  Remove the shim when you upgrade Manim.
- **`present` crashes on recent GNOME** (Linux only) with `GLib-GIO-ERROR ... does not contain a key
  named 'antialiasing'`. Qt's GNOME theme integration reads a setting that newer GNOME
  removed. Run with `QT_QPA_PLATFORMTHEME=generic` (or `export` it in `~/.bashrc`);
  `QT_QPA_PLATFORM=xcb` also works.
- **Don't redirect render output to a file.** `manim-slides render ... > log.txt` exits
  immediately (code 120) without rendering. Output to the terminal or through a pipe
  (`| tee log.txt`) works. Seen on Linux; untested on Windows, where the equivalent is
  `| Tee-Object log.txt`.
- **Grid sizes** for the lexicon slides are `GROW_SCALE` and `HANDOVER_SCALE` in
  `slides.py`.
- **Sound:** manim-slides cuts each scene into silent per-slide clips, even though Manim
  rendered the sound. `add_audio.py` copies the right stretch of the scene's audio back
  into each clip; run it after every render of `TheGame` or `HearTheDifference`, including
  the final `-q h` render. `manim-slides present` then plays it. The HTML export
  (`convert --to html`) mutes background video, so in that format play the clips from
  `runs/media/clips_*/` or the explorer page instead. The cue sheets (`.txt`) list what
  plays when.
- Rendered video goes to `media/` and slide data to `slides/` in the project root. Both are
  safe to delete and can be added to `.gitignore`.
