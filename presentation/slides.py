"""Talk slides as Manim animations, presented with manim-slides.

See presentation/README.md for setup. From the project root:

    python presentation/prepare_assets.py
    manim-slides render -ql presentation/slides.py Title TheGame WhyRL TheGoal SameReward RewardAttempts IteratedLearning LanguageGrows HearTheDifference Lessons
    python presentation/add_audio.py TheGame HearTheDifference
    presentation/present.sh

Each class is one section of the talk; self.next_slide() marks where a key press advances.
The scenes read only presentation/assets/ (made by prepare_assets.py), so they re-render
with new runs after re-running that script.
"""
from __future__ import annotations

import json
import shutil
import wave
from pathlib import Path

import numpy as np
from manim import (BOLD, DL, PI, AnimationGroup, linear, DOWN, LEFT, ORIGIN, RIGHT, UL, UP, Arrow, Circle,
                   Create, DashedLine, DashedVMobject, FadeIn, GrowFromEdge, FadeOut, ImageMobject, Indicate, LaggedStart,
                   Line, MathTex, Rectangle, RoundedRectangle, Square, Star,
                   SurroundingRectangle, Text, Transform, Triangle, VGroup, Write, config)
from manim_slides import Slide as _Slide
from PIL import Image

ASSETS = Path(__file__).resolve().parent / "assets"

# Compatibility shim: Manim 0.21 builds its image canvas with
# Image.fromarray(np.zeros((h, w)), mode="RGBA"), which current Pillow rejects. Fall back to
# an equivalent call when that happens; everything else goes through unchanged.
_fromarray = Image.fromarray


def _fromarray_compat(obj, mode=None):
    try:
        return _fromarray(obj, mode) if mode else _fromarray(obj)
    except ValueError:
        arr = np.asarray(obj)
        if mode == "RGBA" and arr.ndim == 2:
            return Image.new("RGBA", (arr.shape[1], arr.shape[0]))
        return _fromarray(arr.astype(np.uint8)).convert(mode)


Image.fromarray = _fromarray_compat

# ---------------------------------------------------------------------------- style
# Same palette as the figures (src/invented_speech_project/analyze.py).
class Slide(_Slide):
    """manim-slides ends each clip one frame before the last animation finishes, so a box
    being drawn shows with a gap. Holding a few frames before every pause fixes that.

    NOTES: speaker notes (Markdown), one per slide of the scene, in order. They show in the
    presenter's info window (second screen), the HTML speaker view (S) and PPTX notes.
    NOTES[0] belongs to the scene's first slide; each next_slide() call then attaches the
    next entry to the slide it starts."""
    HOLD = 0.15
    NOTES: list[str] = []

    def setup(self):
        super().setup()
        self._notes = iter(self.NOTES)
        # Nothing has played yet, so this only sets the first slide's notes.
        super().next_slide(notes=next(self._notes, ""))

    def next_slide(self, *args, **kwargs):
        if self._current_animation > self._start_animation:
            self.wait(self.HOLD)
        kwargs.setdefault("notes", next(self._notes, ""))
        super().next_slide(*args, **kwargs)


SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SILENCE = "#b9b8b2"
GOOD, BAD = "#1baf7a", "#e34948"
OBJECT_COLORS = {"red": "#e34948", "green": "#008300", "blue": "#2a78d6", "yellow": "#eda100"}
config.background_color = SURFACE

FONT = "sans-serif"          # change to a font you have, e.g. "Inter" or "Helvetica"
TITLE = "Invented Speech"
SUBTITLE = "Emergent acoustic communication between agents"
AUTHOR = "Myles Barney · CS401R Fall 2026"


def T(text: str, size: float = 28, color: str = INK, **kw) -> Text:
    return Text(text, font=FONT, font_size=size, color=color, **kw)


def heading(text: str) -> Text:
    return T(text, 38, weight=BOLD).to_corner(UL, buff=0.5)


# ---------------------------------------------------------------------------- data
def load(name: str) -> dict:
    return json.loads((ASSETS / name).read_text())


def language(cond: str) -> dict:
    return load(f"languages/{cond}.json")


def snapshot_at(lang: dict, step: int) -> dict:
    snaps = lang["snapshots"]
    k = int(np.searchsorted([s["step"] for s in snaps], step, side="right")) - 1
    return snaps[max(k, 0)]


def obj_index(lang: dict, name: str) -> int:
    return lang["objects"].index(name)


def wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def token_color_map(tokens: list[str]) -> dict:
    out, k = {}, 0
    for t in tokens:
        if t == "_":
            out[t] = SILENCE
        else:
            out[t] = SERIES[k % len(SERIES)]
            k += 1
    return out


def text_on(hex_color: str) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return SURFACE if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.55 else INK


# ---------------------------------------------------------------------------- mobjects
def chip(tok: str, colors: dict, w: float = 0.42, h: float = 0.32) -> VGroup:
    box = RoundedRectangle(corner_radius=0.05, width=w, height=h)
    box.set_fill(colors[tok], opacity=1).set_stroke(width=0)
    if tok == "_":
        return VGroup(box)
    label = T(tok, h * 42, text_on(colors[tok])).move_to(box)
    return VGroup(box, label)


def message(key: str, colors: dict, w: float = 0.42, h: float = 0.32) -> VGroup:
    return VGroup(*[chip(t, colors, w, h) for t in key.split("-")]).arrange(RIGHT, buff=0.04)


def shape(shape_name: str, color_name: str, size_name: str = "medium") -> VGroup:
    r = {"small": 0.22, "medium": 0.32, "large": 0.42}.get(size_name, 0.32)
    fill = OBJECT_COLORS.get(color_name, INK2)
    mob = {"circle": lambda: Circle(radius=r),
           "square": lambda: Square(side_length=1.7 * r),
           "triangle": lambda: Triangle().scale(1.15 * r),
           "star": lambda: Star(n=5, outer_radius=1.15 * r)}[shape_name]()
    return mob.set_fill(fill, opacity=1).set_stroke(INK, width=1.5)


def object_mob(lang: dict, i: int) -> VGroup:
    names = lang["objects"][i].split()       # "<size> <color> <shape>"
    return shape(names[2], names[1], names[0])


class LexiconGrid(VGroup):
    """Rows: shapes; columns: colours; three message lines per cell (sizes). The structure
    is identical for every set of messages, so Transform(grid, LexiconGrid(...)) animates
    token changes in place."""

    def __init__(self, lang: dict, messages: list[str], chip_w: float = 0.3,
                 chip_h: float = 0.23, dim: set | None = None, labels: bool = True):
        super().__init__()
        colors = token_color_map(lang["tokens"])
        attrs = list(lang["attributes"].items())
        rows, cols = attrs[0][1], attrs[1][1]
        meanings = lang["meanings"]
        cells = []
        for r in range(len(rows)):
            for c in range(len(cols)):
                ids = [i for i, m in enumerate(meanings) if m[0] == r and m[1] == c]
                ids.sort(key=lambda i: meanings[i][2])
                lines = VGroup(*[message(messages[i], colors, chip_w, chip_h) for i in ids])
                lines.arrange(DOWN, buff=0.06)
                for i, ln in zip(ids, lines):
                    if dim and i in dim:
                        ln.set_opacity(0.2)
                frame = RoundedRectangle(corner_radius=0.06, width=lines.width + 0.22,
                                         height=lines.height + 0.2)
                frame.set_stroke(GRID, width=1.5).set_fill(opacity=0)
                cells.append(VGroup(frame, lines))
        self.cells = VGroup(*cells).arrange_in_grid(len(rows), len(cols), buff=0.1)
        self.lines = {}
        for (r, c), cell in zip([(r, c) for r in range(len(rows)) for c in range(len(cols))],
                                self.cells):
            ids = sorted([i for i, m in enumerate(meanings) if m[0] == r and m[1] == c],
                         key=lambda i: meanings[i][2])
            for i, ln in zip(ids, cell[1]):
                self.lines[i] = ln
        self.add(self.cells)
        if labels:
            col_labels = VGroup(*[T(n, 16, INK2).next_to(self.cells[c], UP, buff=0.1)
                                  for c, n in enumerate(cols)])
            row_labels = VGroup(*[T(n, 16, INK2).next_to(self.cells[r * len(cols)], LEFT,
                                                          buff=0.12)
                                  for r, n in enumerate(rows)])
            self.add(col_labels, row_labels)


# ---------------------------------------------------------------------------- scenes
class Title(Slide):
    NOTES = ["""
        **Opening (~20 s)**
        - Human languages are built from reusable parts: "red" means red whatever it's attached to.
        - Question: if two agents must invent a way to talk **through sound**, with no vocabulary
          given, does a language with reusable parts emerge?
        - And does it let them name things they've **never seen**?
        - The logo above the title is a real 3-sound word our agents invented.
        """]

    def construct(self):
        title = T(TITLE, 64, weight=BOLD)
        sub = T(SUBTITLE, 30, INK2).next_to(title, DOWN, buff=0.35)
        who = T(AUTHOR, 22, INK2).next_to(sub, DOWN, buff=0.6)
        # a 3-token message as a logo
        lang = language("iterated_extended")
        logo = message(lang["snapshots"][-1]["messages"][0], token_color_map(lang["tokens"]),
                       0.7, 0.5).next_to(title, UP, buff=0.6)
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in logo], lag_ratio=0.2))
        self.play(Write(title), FadeIn(sub, shift=UP * 0.2))
        self.play(FadeIn(who))
        self.next_slide()


class TheGame(Slide):
    """Speaker sees a target, emits three tokens, the synthesizer turns them into sound, the
    listener hears it and picks among four candidates."""
    TARGET = "medium red square"
    NOTES = [
        """
        **The game: a referential game**
        - Objects have 3 attributes: 4 shapes × 4 colours × 3 sizes = **48 objects**.
        - The **speaker** is shown one target object, here a medium red square.
        """,
        """
        - It answers with a message of **3 tokens**, picked one at a time from 9 sounds:
          5 vowels, s, sh, h, and silence.
        - 9³ = **729 possible messages**, but nothing says which means what.
        """,
        """
        - A **formant synthesizer** turns the tokens into an actual waveform (listen).
        - Every time it's spoken: random pitch/formant jitter (8 versions) + background noise
          at 20 dB SNR. So the listener must recognise *sounds*, not memorise exact files.
        """,
        """
        - The **listener** only hears the audio (as a spectrogram) and sees 4 candidates:
          the target + 3 distractors. Here the distractors differ by just one attribute.
        """,
        """
        - Right pick → **both agents get reward 1**; wrong → 0.
        - That's the only feedback. Each training step plays 128 of these games.
        """,
    ]

    def construct(self):
        lang = language("iterated_extended")
        colors = token_color_map(lang["tokens"])
        final = lang["snapshots"][-1]["messages"]
        t = obj_index(lang, self.TARGET)
        key = final[t]
        self.add(heading("The game"))

        target = object_mob(lang, t).scale(1.4).move_to(LEFT * 5.2 + UP * 0.6)
        tlabel = T("target", 20, INK2).next_to(target, DOWN)
        speaker = RoundedRectangle(corner_radius=0.15, width=2.0, height=1.0)
        speaker.set_stroke(INK, 2).move_to(LEFT * 2.6 + UP * 0.6)
        slabel = T("speaker", 24).move_to(speaker)
        self.play(FadeIn(target), FadeIn(tlabel))
        self.play(Create(speaker), Write(slabel),
                  Create(Arrow(target.get_right(), speaker.get_left(), buff=0.15, color=INK2)))
        self.next_slide()

        msg = message(key, colors, 0.6, 0.45).next_to(speaker, DOWN, buff=0.8)
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for c in msg], lag_ratio=0.35))
        cap = T("3 tokens from 9 sounds: a e i o u s sh h (silence)", 18, INK2)
        self.play(FadeIn(cap.next_to(msg, DOWN, buff=0.25)))
        self.next_slide()

        spec_path = ASSETS / "spectrograms" / f"{key}.png"
        wav = ASSETS / "audio" / f"{key}.wav"
        spec = (ImageMobject(str(spec_path)).set(height=1.6) if spec_path.exists()
                else Rectangle(width=2.9, height=1.6).set_fill(GRID, 1).set_stroke(width=0))
        spec.move_to(RIGHT * 0.9 + UP * 0.6)
        flabel = T("formant synthesizer + noise", 18, INK2).next_to(spec, UP, buff=0.15)
        self.play(Create(Arrow(speaker.get_right(), spec.get_left(), buff=0.15, color=INK2)),
                  FadeIn(spec), FadeIn(flabel))
        if wav.exists():
            self.add_sound(str(wav))
            self.wait(wav_seconds(wav) + 0.2)
        self.next_slide()

        listener = RoundedRectangle(corner_radius=0.15, width=2.0, height=1.0)
        listener.set_stroke(INK, 2).move_to(RIGHT * 4.3 + UP * 0.6)
        llabel = T("listener", 24).move_to(listener)
        names = lang["objects"]
        m = np.array(lang["meanings"])
        distract = [i for i in range(len(names)) if i != t and (m[i] != m[t]).sum() == 1][:3]
        cands = [t] + distract
        order = [cands[k] for k in (2, 0, 3, 1)]          # target not always first
        row = VGroup(*[object_mob(lang, i) for i in order]).arrange(RIGHT, buff=0.45)
        row.next_to(listener, DOWN, buff=0.9)
        self.play(Create(Arrow(spec.get_right(), listener.get_left(), buff=0.15, color=INK2)),
                  Create(listener), Write(llabel))
        self.play(LaggedStart(*[FadeIn(o, shift=UP * 0.2) for o in row], lag_ratio=0.15))
        self.next_slide()

        pick = SurroundingRectangle(row[order.index(t)], color=GOOD, buff=0.12,
                                    corner_radius=0.08)
        reward = T("correct → reward for both agents", 22, GOOD).next_to(row, DOWN, buff=0.4)
        self.play(Create(pick), FadeIn(reward))
        self.next_slide()


def labeled_box(text: str, width: float = 2.1) -> VGroup:
    b = RoundedRectangle(corner_radius=0.15, width=width, height=0.9).set_stroke(INK, 2)
    return VGroup(b, T(text, 22).move_to(b))


class WhyRL(Slide):
    """The speaker can't be trained by backpropagation from the listener: its tokens are
    discrete choices and the synthesizer is a black box. So it learns from a scalar reward."""
    NOTES = [
        """
        - Same pipeline: speaker → tokens → synthesizer → listener.
        - The only signal coming back is a single number: did the listener pick the target?
        """,
        """
        **Why the speaker can't just backpropagate**
        - Backprop needs a smooth chain from the speaker's weights to the loss. It breaks twice:
        - **Discrete choice:** the speaker *samples* a token. A tiny weight change doesn't
          change which token comes out, so the derivative is zero or undefined.
        - **Synthesizer:** the audio is a pre-rendered lookup by message id, made outside
          PyTorch. Message #42 isn't "a bit more" than #41.
        - Gradients reach the audio, then stop. So: treat the speaker as an RL agent.
        """,
        """
        **Reading the formula, term by term** (s = object, a = message)
        - **∇θ J(θ):** how to change the speaker's weights θ to raise expected reward J.
        - **E over a ~ πθ:** averaged over messages the speaker itself samples
          (in practice, a batch of 128 games).
        - **πθ(a | s):** probability the speaker gives message a for object s
          (product of its 3 token probabilities).
        - **∇ log πθ(a | s):** the direction in weight space that makes a *more likely*.
          This we *can* differentiate, even though a itself is discrete.
        - **r(s, a):** reward, 1 if the listener picked the target, else 0.
        - **r̄ (baseline):** running average of recent reward. Subtracting it doesn't change
          the gradient on average, but cuts the noise: wins push a message up, losses now push
          it **down** (without it, a 0 reward teaches nothing).
        - **η ∇H — the entropy bonus:** H[πθ(·|s)] = −Σ π log π measures how *spread out*
          the speaker's choices are: high when it still tries many messages, 0 when it always
          says the same thing. Adding η·H to the objective **rewards staying uncertain**, so
          the speaker keeps exploring instead of locking into the first code that works.
          η = 0.01 keeps it small next to the task reward. Even so, per-token entropy fell to
          ~0.1 by step 2,000 and the language stopped changing, so later we try 5× more.
        - **Listener:** sees the correct answer, so it trains with ordinary cross-entropy.
        """,
    ]

    def construct(self):
        self.add(heading("Why reinforcement learning?"))
        lang = language("iterated_extended")
        key = lang["snapshots"][-1]["messages"][obj_index(lang, TheGame.TARGET)]
        spk, syn, lis = labeled_box("speaker"), labeled_box("synthesizer", 2.4), labeled_box("listener")
        msg = message(key, token_color_map(lang["tokens"]), 0.45, 0.34)
        row = VGroup(spk, msg, syn, lis).arrange(RIGHT, buff=0.75).move_to(UP * 1.7)
        arrows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.1, color=INK2)
                          for a, b in zip(row[:-1], row[1:])])
        rew = T("reward r = 1 if it picks the target, else 0", 20, GOOD).next_to(lis, DOWN, buff=0.3)
        rew.align_to(lis, RIGHT)
        self.play(FadeIn(row), Create(arrows))
        self.play(FadeIn(rew))
        self.next_slide()

        y = spk.get_bottom()[1] - 0.95
        back = DashedLine([lis.get_center()[0], y, 0], [spk.get_center()[0], y, 0],
                          color=BAD, stroke_width=3).add_tip(tip_length=0.2)
        cx = syn.get_center()[0]
        cross = VGroup(Line([cx - 0.22, y - 0.22, 0], [cx + 0.22, y + 0.22, 0]),
                       Line([cx - 0.22, y + 0.22, 0], [cx + 0.22, y - 0.22, 0])).set_stroke(BAD, 6)
        why = T("No gradient can flow back to the speaker: its tokens are discrete choices,\n"
                "and the synthesizer is not differentiable.", 22).next_to(back, DOWN, buff=0.35)
        self.play(Create(back), run_time=0.8)
        self.play(Create(cross), FadeIn(why))
        self.next_slide()

        if shutil.which("latex"):
            eq = MathTex(r"\nabla_\theta J(\theta) \;=\; \mathbb{E}_{a\sim\pi_\theta}\!\big[\,"
                         r"(r(s,a)-\bar r)\,\nabla_\theta \log \pi_\theta(a \mid s)\,\big]"
                         r"\;+\;\eta\,\nabla_\theta \mathcal{H}\big[\pi_\theta(\cdot \mid s)\big]",
                         color=INK, font_size=40)
        else:
            eq = T("∇J(θ) = E_a~π [ (r(s,a) − r̄) ∇ log π(a | s) ]  +  η ∇H[π(· | s)]", 28)
        eq.next_to(why, DOWN, buff=0.45)
        plain = T("s = target object,  a = message,  r̄ = running average reward.\n"
                  "REINFORCE term: make rewarded messages more likely, unrewarded ones less likely.\n"
                  "Entropy bonus (η = 0.01): keeps the speaker trying new messages, not locking in early.\n"
                  "The listener sees the right answer, so it trains normally (cross-entropy).",
                  20, INK2).next_to(eq, DOWN, buff=0.3)
        self.play(Write(eq))
        self.play(FadeIn(plain))
        self.next_slide()


class TheGoal(Slide):
    """Held-out objects, and why naming them needs a language built from parts."""
    NOTES = [
        """
        **The real test: generalization**
        - 20% of the 48 combinations are **never** used in training (dashed).
        - Every *attribute value* still appears in training. Only these *combinations* are new.
        - After training, we ask the speaker to name them and the listener to pick them out.
        """,
        """
        - A compositional language solves this for free: if part 1 means shape and part 2
          means colour, a new combination is just known parts put together.
        - A memorised list of words (one arbitrary word per object) has nothing to say
          about an object it never saw.
        - Example uses the hand-designed code we use as a reference later.
        """,
    ]

    def construct(self):
        self.add(heading("The goal: name objects never seen in training"))
        lang = language("ceiling")      # its held-out set matches the example below
        test = set(lang["test_ids"])
        meanings = lang["meanings"]
        cells, faded = [], []
        for r in range(4):
            for c in range(4):
                ids = sorted([i for i, m in enumerate(meanings) if m[0] == r and m[1] == c],
                             key=lambda i: meanings[i][2])
                icons = VGroup(*[object_mob(lang, i).scale(0.5) for i in ids])
                icons.arrange(RIGHT, buff=0.1, aligned_edge=DOWN)
                for i, ic in zip(ids, icons):
                    if i in test:
                        ic.set_fill(opacity=0.12).set_stroke(opacity=0.35)
                        faded.append(ic)
                cells.append(icons)
        grid = VGroup(*cells).arrange_in_grid(4, 4, buff=(0.5, 0.45)).move_to(LEFT * 3.3 + DOWN * 0.4)
        boxes = VGroup(*[DashedVMobject(SurroundingRectangle(ic, buff=0.06, corner_radius=0.05)
                                        .set_stroke(INK2, 1.5), num_dashes=14) for ic in faded])
        n_test = len(test)
        counts = T(f"{len(meanings) - n_test} objects to train on\n"
                   f"{n_test} never seen in training (dashed)", 26).move_to(RIGHT * 3.6 + UP * 1.6)
        self.play(FadeIn(grid))
        self.play(Create(boxes), FadeIn(counts))
        self.next_slide()

        # A compositional language names a new object by reusing parts of known words.
        ceil = language("ceiling")
        cm = np.array(ceil["meanings"])
        ctest, ctrain = set(ceil["test_ids"]), set(ceil["train_ids"])
        final = ceil["snapshots"][-1]["messages"]
        example = None
        for j in sorted(ctest):
            a = [i for i in ctrain if cm[i][0] == cm[j][0] and cm[i][2] == cm[j][2]]  # same shape
            b = [i for i in ctrain if cm[i][1] == cm[j][1] and cm[i][2] == cm[j][2]]  # same colour
            if a and b:
                example = (a[0], b[0], j)
                break
        if example is None:
            self.next_slide()
            return
        colors = token_color_map(ceil["tokens"])
        rows = VGroup()
        for i, note in zip(example, ["seen", "seen", "new: reuse the parts"]):
            rows.add(VGroup(object_mob(ceil, i).scale(0.9), message(final[i], colors, 0.55, 0.42),
                            T(note, 20, INK2 if note == "seen" else INK)).arrange(RIGHT, buff=0.4))
        rows.arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to(RIGHT * 3.6 + DOWN * 0.7)
        a_msg, b_msg, j_msg = rows[0][1], rows[1][1], rows[2][1]
        hl = VGroup(*[SurroundingRectangle(m[k], buff=0.04, corner_radius=0.04, color=col,
                                           stroke_width=3)
                      for m, k, col in [(a_msg, 0, SERIES[1]), (j_msg, 0, SERIES[1]),
                                        (b_msg, 1, SERIES[6]), (j_msg, 1, SERIES[6])]])
        cap = T("In a compositional language, part 1 means shape and part 2 means color,\n"
                "so new combinations come for free.", 20, INK2).to_edge(DOWN, buff=0.3)
        self.play(FadeOut(counts), FadeIn(rows[:2]))
        self.play(FadeIn(rows[2]))
        self.play(Create(hl), FadeIn(cap))
        self.next_slide()


class SameReward(Slide):
    """The key problem: a memorised language and a compositional one earn nearly the same
    reward, because the reward only ever checks training objects."""
    LEFT_COND, RIGHT_COND = "split", "ceiling"
    NOTES = [
        """
        **How to read the grid:** rows = shape, columns = colour, the 3 lines in a cell = the
        3 sizes. Each coloured chip is one sound.
        - Left: what our baseline agents invented. Right: a hand-designed compositional code
          (position 1 = shape, 2 = colour, 3 = size) that the same agents learned by imitation.
        - On the right, chips repeat along rows and columns. On the left, they mostly don't.
        """,
        """
        - Reward on training objects: both close to the top
          (means over 10 seeds: baseline 0.91, designed 1.00).
        - From the reward's point of view, they're both good languages.
        """,
        """
        - On new objects they're very different: mean 0.63 vs 0.95.
        - The baseline also varies a lot between seeds (0.38 to 0.78).
        """,
        """
        **The core RL problem of this project**
        - The reward only measures what we can check, success on training objects, and many
          languages max it out.
        - RL finds whichever is easiest to reach, usually a memorised word list.
        - So the question became: *can we change the reward or the setup so that the
          compositional language is the one that wins?*
        """,
    ]

    def construct(self):
        self.add(heading("The catch: the reward can't see generalization"))
        sides = []
        for k, (cond, name) in enumerate([(self.LEFT_COND, "learned by the baseline"),
                                          (self.RIGHT_COND, "designed to be compositional")]):
            lang = language(cond)
            g = LexiconGrid(lang, lang["snapshots"][-1]["messages"]).scale(0.78)
            g.move_to((LEFT if k == 0 else RIGHT) * 3.55 + UP * 0.15)
            lab = T(name, 22, weight=BOLD).next_to(g, UP, buff=0.12)
            fin = lang.get("final") or {}
            rew = T(f"reward on training objects: {fin.get('acc_standard', float('nan')):.2f}",
                    20).next_to(g, DOWN, buff=0.2)
            gen = T(f"accuracy on new objects: {fin.get('test_acc_standard', float('nan')):.2f}",
                    20, BAD if k == 0 else GOOD, weight=BOLD).next_to(rew, DOWN, buff=0.12)
            res = load("results.json").get(cond, {})
            if "test_acc_standard_mean" in res:
                n = len(res["seeds"])
                gen.add(T(f"(this seed; mean over {n} seeds {res['test_acc_standard_mean']:.2f})",
                          15, INK2).next_to(gen, DOWN, buff=0.06))
            sides.append((g, lab, rew, gen))
        self.play(*[FadeIn(VGroup(g, lab)) for g, lab, _, _ in sides])
        self.next_slide()
        self.play(*[FadeIn(rew) for _, _, rew, _ in sides])
        self.next_slide()
        self.play(*[FadeIn(gen) for _, _, _, gen in sides])
        self.next_slide()
        cap = T("Both languages score almost the same reward, so the reward can't tell them apart.\n"
                "Nothing pushes the speaker toward the one that generalizes.", 20, INK)
        cap.to_edge(DOWN, buff=0.2)
        self.play(FadeIn(cap))
        self.next_slide()


class RewardAttempts(Slide):
    """Everything we tried, revealed group by group: held-out accuracy (bar = mean over
    seeds, dots = seeds) and structure (topsim). Groups and notes are below; conditions
    missing from results.json are skipped."""
    GROUPS = [
        ("Starting point", ["split"], SERIES[0],
         "Reward = 1 if the listener picks the target.\nNear-perfect on training objects,\n"
         "much worse on new ones."),
        ("Change the reward signal", ["logprob", "generalize"], SERIES[1],
         "Log-prob: a graded reward instead of 0/1.\nBlind-spot: also reward being understood\n"
         "by listeners that never saw some objects.\nThe language changes shape, but new\n"
         "objects don't improve significantly."),
        ("Explore more", ["explore"], SERIES[3],
         "5x entropy bonus, so the speaker keeps\ntrying new words. Twice as many words,\n"
         "a little less structure, no reliable gain."),
        ("Change the game", ["hard", "bottleneck", "resets"], SERIES[6],
         "Harder distractors, fewer sounds, or a\nfresh listener every 1,000 steps.\n"
         "Hard distractors hurt; the others\ndon't reliably help new objects."),
        ("Train longer", ["split_long"], INK2,
         "Same baseline, 10,000 steps: no gain.\nIterated learning's longer training\n"
         "isn't what helps."),
        ("Change who learns", ["iterated", "iterated_extended"], SERIES[2],
         "Iterated learning: hand the language to a\nnew speaker every few hundred steps.\n"
         "4 hand-overs: more structure only.\n19 hand-overs: best on new objects\n"
         "(8/10 seeds) and most consistent."),
        ("Reference", ["ceiling"], GRID,
         "A hand-designed compositional code,\nlearned by imitation: what the same agents\n"
         "can reach with the right language."),
    ]
    METRIC = "test_acc_standard"
    # One note per group above, in the same order (assumes every group has results).
    # Numbers: means over 10 seeds; significance = paired Wilcoxon vs. the baseline seeds.
    NOTES = [
        """
        **How to read this:** bar = mean accuracy on the never-seen objects over 10 seeds,
        dots = individual seeds, dashed line = chance (0.25, one of 4). Right column =
        **topsim**: correlation between how different two objects are and how different their
        words are (1 = perfectly systematic, 0 = arbitrary).

        **Starting point (baseline)**
        - 0/1 reward, entropy bonus 0.01, 5,000 steps, 20% of objects held out.
        - Training objects: 0.91. New objects: **0.63**, and seeds range 0.38 to 0.78.
        - Topsim 0.29. Only ~21 distinct words for 48 objects, so many words are reused.
        """,
        """
        **Change the reward signal**
        - **Log-prob reward:** instead of 1/0, reward = log-probability the listener puts on
          the target. Graded credit even when it's wrong, so a lower-variance gradient.
          Result: a smaller (11 words), more position-structured language (posdis 0.26 vs
          0.16), but *worse* communication on training objects (0.79) and 0.62 on new ones.
        - **Blind-spot reward:** 2 extra listeners that each never see a random 20% of the
          training objects. The speaker gets half-weight reward when they still pick out a
          blind-spot object, a stand-in for "new object" that never touches the real test set.
          Blind spots redrawn every 1,000 steps.
          Result: 0.68, and seeds much more consistent (sd 0.06 vs 0.11), but the gain in the
          mean isn't significant (p > 0.2).
        """,
        """
        **Explore more**
        - Entropy bonus η: 0.01 → **0.05** (5×), to stop the early lock-in.
        - Entropy stays up and the speaker uses **36 words** (vs 21). Training accuracy rises
          to 0.97.
        - But structure drops a bit (topsim 0.26) and new objects: 0.66, not significant.
        - So early lock-in wasn't what limited generalization.
        """,
        """
        **Change the game**
        - **Hard distractors:** objects that differ from the target in exactly one attribute
          are 10× likelier as distractors (~2/3 of them), so every attribute must be encoded.
          Result: **worse**, 0.55. Harder game, but still memorisable.
        - **Only 4 sounds (bottleneck):** i, u, s, h → 64 possible messages for 48 objects,
          so an arbitrary list barely fits while "one position per attribute" fits exactly.
          More structure (posdis 0.28) but 0.61 on new objects.
        - **Listener resets:** a brand-new listener every 1,000 steps, so the language must be
          easy to *learn* ("ease of teaching", Li & Bowling 2019). 0.64, no reliable gain.
        - (Also tried 8 candidates instead of 4: 0.66, not shown.)
        """,
        """
        **Train longer (a control)**
        - Same baseline for 10,000 steps instead of 5,000: 0.65 (+0.02, only 5/10 seeds
          better), topsim unchanged (0.29).
        - Needed because iterated learning trains for 10,000 steps. This rules out "it just
          trained longer".
        """,
        """
        **Change who learns: iterated learning**
        - Every N steps the speaker (and listener) is replaced by a fresh one. The new speaker
          first imitates the old one on a random **60%** of training objects (300 supervised
          steps), then must guess the other 40% and keeps playing the game.
        - **4 generations** (every 1,000 of 5,000 steps): more structure (topsim 0.38, +0.09,
          9/10 seeds, p = 0.006), but new objects don't improve (0.65).
        - **19 generations** (every 500 of 10,000 steps): best on new objects, **0.73**
          (+0.10, 8/10 seeds), topsim **0.44** (+0.15, 9/10, p = 0.004), most consistent
          (sd 0.06), no failed seeds.
        """,
        """
        **Reference: the ceiling**
        - Not an emergent language: the speaker only imitates a hand-designed compositional
          code (position 1 = shape, 2 = colour, 3 = size; sounds i, u, s, h).
        - Same agents, same listener training: **0.95** on new objects, topsim 0.93.
        - So the agents *can* generalize when the language is right. The gap from 0.73 to
          0.95 is how far emergence still falls short.
        """,
    ]

    def construct(self):
        res = load("results.json")
        self.add(heading("Trying to make the reward ask for generalization"))
        x_bar, scale, row_h = -3.0, 3.9, 0.33
        x_ts, x_note = 1.75, 2.35
        top = 2.55
        groups = [(g, [c for c in conds if c in res], col, note)
                  for g, conds, col, note in self.GROUPS]
        groups = [g for g in groups if g[1]]
        n_rows = sum(1 + len(c) for _, c, _, _ in groups)
        bottom = top - (n_rows - 1) * row_h
        hdr = VGroup(T("accuracy on new objects", 16, INK2).move_to([x_bar + 0.5 * scale, top + 0.42, 0]),
                     T("topsim", 16, INK2).move_to([x_ts, top + 0.42, 0]))
        frame = VGroup()
        for v, lab in [(0.25, "chance"), (0.5, "0.5"), (0.75, "0.75"), (1.0, "1.0")]:
            x = x_bar + v * scale
            frame.add(DashedLine([x, top + 0.2, 0], [x, bottom - 0.2, 0],
                                 color=INK2 if v == 0.25 else GRID, stroke_width=1.3),
                      T(lab, 13, INK2).move_to([x, bottom - 0.42, 0]))
        frame.add(Line([x_bar, top + 0.2, 0], [x_bar, bottom - 0.2, 0], color=INK2, stroke_width=2))
        self.play(FadeIn(hdr), FadeIn(frame))

        note_mob = None
        y = top
        for g, conds, col, note in groups:
            items = VGroup(T(g, 15, INK2, weight=BOLD).move_to([-6.9, y, 0], aligned_edge=LEFT))
            y -= row_h
            anims = []
            for cond in conds:
                r = res[cond]
                mean = r[f"{self.METRIC}_mean"]
                lab = T(r["label"], 16).move_to([x_bar - 0.15, y, 0], aligned_edge=RIGHT)
                bar = Rectangle(width=max(mean * scale, 0.01), height=row_h * 0.62)
                bar.set_fill(col, 0.9).set_stroke(width=0).move_to([x_bar, y, 0], aligned_edge=LEFT)
                rng = np.random.default_rng(len(cond))
                dots = VGroup(*[Circle(radius=0.035).set_fill(INK, 0.8).set_stroke(width=0)
                                .move_to([x_bar + v * scale, y + rng.uniform(-0.07, 0.07), 0])
                                for v in r[self.METRIC]])
                val = T(f"{mean:.2f}", 14, INK).move_to([x_bar + mean * scale + 0.08, y, 0],
                                                         aligned_edge=LEFT)
                val.shift(RIGHT * max(0, (max(r[self.METRIC]) - mean) * scale + 0.05))
                ts = T(f"{r['topsim_symbolic_mean']:.2f}", 15).move_to([x_ts, y, 0])
                items.add(lab, bar, dots, val, ts)
                anims.append(GrowFromEdge(bar, LEFT))
                y -= row_h
            new_note = T(f"{g}\n{note}", 15, t2w={g: BOLD}).move_to([x_note, top + 0.1, 0],
                                                                    aligned_edge=UL)
            self.play(FadeIn(items[0]), *[FadeIn(m) for m in items[1:] if not isinstance(m, Rectangle)],
                      *anims, (Transform(note_mob, new_note) if note_mob else FadeIn(new_note)),
                      run_time=0.8)
            if note_mob is None:
                note_mob = new_note
            self.next_slide()


class Objective(Slide):
    """Optional: the training objective. MathTex needs a LaTeX install; without one this
    slide falls back to plain text."""

    def construct(self):
        self.add(heading("Training"))
        if shutil.which("latex"):
            eq = MathTex(r"\mathcal{L}_{\text{speaker}} = -\frac{1}{B}\sum_b (r_b-\bar r)"
                         r"\sum_t \log \pi_\theta(a_{b,t}\mid s_b, a_{b,<t})"
                         r"\;-\;\eta\,\mathcal{H}[\pi_\theta]", color=INK, font_size=40)
        else:
            eq = T("speaker: REINFORCE on the listener's success (+ entropy bonus)\n"
                   "listener: cross-entropy on the target", 28)
        self.play(Write(eq))
        self.next_slide()


GROW_SCALE = 1.0      # lexicon grid size on LanguageGrows
HANDOVER_SCALE = 1.0  # and on IteratedLearning


class LanguageGrows(Slide):
    """Both languages over training, side by side, at keyframes."""
    LEFT_COND, RIGHT_COND = "split_long", "iterated_extended"
    KEYFRAMES = [0, 100, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000]
    SECONDS_PER_KEYFRAME = 0.9
    NOTES = [
        """
        - Same grid as before (rows = shape, columns = colour, lines = size), now over time.
        - Left: baseline trained for 10,000 steps. Right: iterated learning, same length.
        - Step 0: random messages on both sides.
        """,
        """
        - Watch the right side: each time a new generation takes over, the language is squeezed
          through imitation from 60% of the objects. Parts that can't be guessed from the rest
          disappear.
        - Left side changes less and less once the speaker's entropy collapses
          (around step 2,000).
        """,
        """
        - Look for the same chip in the same position along a row or column: that's a reusable
          word part (e.g. one sound = "square").
        - Caveat: iterated languages are also *smaller*. In some seeds shape is dropped
          entirely, so part of the gain is from simplifying, not only better structure.
        """,
    ]

    def construct(self):
        self.add(heading("A language develops"))
        langs = [language(self.LEFT_COND), language(self.RIGHT_COND)]
        titles = ["baseline (10,000 steps)", "iterated learning"]
        grids, labels, steps = [], [], []
        for k, (lang, name) in enumerate(zip(langs, titles)):
            g = LexiconGrid(lang, snapshot_at(lang, 0)["messages"]).scale(GROW_SCALE)
            g.move_to((LEFT if k == 0 else RIGHT) * 3.6 + DOWN * 0.45)
            lab = T(name, 24, weight=BOLD).next_to(g, UP, buff=0.15)
            st = T("step 0", 18, INK2).next_to(g, DOWN, buff=0.15)
            grids.append(g), labels.append(lab), steps.append(st)
        self.play(*[FadeIn(g) for g in grids], *[FadeIn(l) for l in labels],
                  *[FadeIn(s) for s in steps])
        self.next_slide()

        for step in self.KEYFRAMES[1:]:
            anims = []
            for k, lang in enumerate(langs):
                snap = snapshot_at(lang, step)
                new = LexiconGrid(lang, snap["messages"]).scale(GROW_SCALE).move_to(grids[k])
                txt = f"step {snap['step']:,}" + (f" · gen. {snap['generation']}"
                                                   if lang["generations"] else "")
                anims += [Transform(grids[k], new),
                          Transform(steps[k], T(txt, 18, INK2).move_to(steps[k]))]
            self.play(*anims, run_time=self.SECONDS_PER_KEYFRAME)
        self.next_slide()

        note = T("same chip in the same place across a row or column = a reusable word part",
                 20, INK2).to_edge(DOWN, buff=0.25)
        self.play(FadeIn(note))
        self.next_slide()


class IteratedLearning(Slide):
    """One hand-over between generations, from real messages (assets/iterated.json)."""
    NOTES = [
        """
        **Iterated learning (Kirby; Ren et al. 2020)**
        - Real data from one hand-over. Left: the old speaker's language. Faded = held-out
          objects, never used.
        - Right: a brand-new speaker that knows nothing yet.
        """,
        """
        - Step 1, imitation: it's taught the old speaker's words for a random 60% of the
          training objects. Plain supervised learning, 300 steps.
        """,
        """
        - Step 2: it has to produce words for the remaining 40% on its own.
        - Green = it came up with the same word the old speaker used; red = different.
        - It can only get these right if the language has a pattern it can pick up from the
          60% it saw.
        """,
        """
        - Then the new pair plays the game (the RL reward again) until the next hand-over.
        - The pressure isn't in the reward: it's in **transmission**. Only what can be learned
          from part of the data survives each generation, and that is exactly what a
          compositional language is.
        - Untaught words reproduced rose over generations in 8/10 seeds.
        """,
    ]

    def construct(self):
        h = load("iterated.json")
        self.add(heading("What helped: change who learns, not the reward"))
        test = set(h["test_ids"])
        shown = set(h["shown"])
        unseen = [i for i in h["train_ids"] if i not in shown]
        lang = {"tokens": h["tokens"], "attributes": h["attributes"], "meanings": h["meanings"]}

        teacher = LexiconGrid(lang, h["teacher"], dim=test).scale(HANDOVER_SCALE)
        teacher.move_to(LEFT * 3.6 + DOWN * 0.35)
        blank = ["_-_-_"] * len(h["objects"])
        student = LexiconGrid(lang, blank, dim=set(range(len(blank)))).scale(HANDOVER_SCALE)
        student.move_to(RIGHT * 3.6 + DOWN * 0.35)
        tl = T(f"old speaker (generation {h['generation']})", 22, weight=BOLD)
        sl = T("new speaker", 22, weight=BOLD)
        tl.next_to(teacher, UP, buff=0.15), sl.next_to(student, UP, buff=0.15)
        self.play(FadeIn(teacher), FadeIn(tl), FadeIn(student), FadeIn(sl))
        self.next_slide()

        cap = T("taught 60% of the objects by imitation", 22, INK2).to_edge(DOWN, buff=0.3)
        taught = LexiconGrid(lang, [h["teacher"][i] if i in shown else "_-_-_"
                                    for i in range(len(blank))],
                             dim=set(range(len(blank))) - shown).scale(HANDOVER_SCALE).move_to(student)
        self.play(*[Indicate(teacher.lines[i], color=SERIES[0], scale_factor=1.05)
                    for i in shown], FadeIn(cap))
        self.play(Transform(student, taught))
        self.next_slide()

        guessed = LexiconGrid(lang, [h["student"][i] if (i in shown or i in unseen) else "_-_-_"
                                     for i in range(len(blank))], dim=test).scale(HANDOVER_SCALE)
        guessed.move_to(student)
        cap2 = T("…and has to guess the rest. Green: same word as the old speaker",
                 22, INK2).to_edge(DOWN, buff=0.3)
        self.play(Transform(student, guessed), Transform(cap, cap2))
        marks = VGroup(*[SurroundingRectangle(student.lines[i], buff=0.03, corner_radius=0.04,
                                              color=GOOD if h["student"][i] == h["teacher"][i]
                                              else BAD, stroke_width=2.5) for i in unseen])
        self.play(LaggedStart(*[Create(m) for m in marks], lag_ratio=0.05))
        self.next_slide()

        logged = h["logged"]
        msg = (f"This hand-over: {logged.get('unseen_match', 0):.0%} of the untaught words reproduced.\n"
               "After 19 hand-overs, only structure that can be learned from part of the data is left.")
        self.play(Transform(cap, T(msg, 22, INK).to_edge(DOWN, buff=0.3)))
        self.next_slide()


class HearTheDifference(Slide):
    """Minimal pairs: the same object in four colours, in each language. Audio comes from
    assets/audio (prepare_assets.py renders it slower than training so people can hear it)."""
    BASE = "medium red square"
    VARY = "color"
    CONDS = [("split", "baseline"), ("iterated_extended", "iterated learning"),
             ("ceiling", "designed language")]
    # The words quoted in these notes are seed 8's (prepare_assets.py --seed 8).
    NOTES = [
        """
        **Listen** (audio slowed 1.6× so people can hear it).
        - Medium square in red, green, blue, yellow: only the colour changes.
        - **The red one was never seen in training** (held out in all three runs). The other
          three were trained on.
        - **Baseline:** a-a-u, a-a-a, a-a-_, a-a-u. The new red square gets the *same word as
          yellow*, so the listener can't tell them apart. No colour part to reuse.
        """,
        """
        - **Iterated learning:** a-_-h, a-h-h, a-a-h, a-_-_. All four distinct, and the new red
          square gets a fresh word in the same pattern as green and blue (a-?-h, colour in the
          middle).
        """,
        """
        - **Designed language:** u-i-i, u-u-u, u-s-u, u-h-u. Middle sound = colour (i/u/s/h).
        - Even here the speaker slips on the never-seen red square (last sound i instead of u),
          but its colour part is right.
        """,
    ]

    def construct(self):
        self.add(heading("Listen: change only the colour"))
        rows = []
        y = 1.6
        for cond, name in self.CONDS:
            path = ASSETS / "languages" / f"{cond}.json"
            if not path.exists():
                continue
            lang = json.loads(path.read_text())
            colors = token_color_map(lang["tokens"])
            final = lang["snapshots"][-1]["messages"]
            m = np.array(lang["meanings"])
            b = obj_index(lang, self.BASE)
            a = list(lang["attributes"]).index(self.VARY)
            ids = [int(np.flatnonzero((m == np.where(np.arange(m.shape[1]) == a, v, m[b])).all(1))[0])
                   for v in range(len(lang["attributes"][self.VARY]))]
            items = VGroup(*[VGroup(object_mob(lang, i).scale(0.8),
                                    message(final[i], colors, 0.5, 0.38)).arrange(DOWN, buff=0.15)
                             for i in ids]).arrange(RIGHT, buff=0.7)
            label = T(name, 24, weight=BOLD)
            row = VGroup(label, items).arrange(RIGHT, buff=0.8).move_to(UP * y)
            label.align_to(LEFT * 6.3, LEFT)
            items.next_to(label, RIGHT, buff=0.8).align_to(LEFT * 2.2, LEFT)
            rows.append((row, items, [final[i] for i in ids]))
            y -= 2.1

        for row, items, keys in rows:
            self.play(FadeIn(row))
            for item, key in zip(items, keys):
                wav = ASSETS / "audio" / f"{key}.wav"
                box = SurroundingRectangle(item, color=SERIES[0], buff=0.1, corner_radius=0.08)
                self.play(Create(box), run_time=0.2)
                if wav.exists():
                    self.add_sound(str(wav))
                    self.wait(wav_seconds(wav) + 0.25)
                self.play(FadeOut(box), run_time=0.15)
            self.next_slide()


class Results(Slide):
    """Held-out accuracy per condition: bar = mean over seeds, dots = seeds."""
    METRIC, LABEL = "test_acc_standard", "accuracy on held-out objects"

    def construct(self):
        res = load("results.json")
        self.add(heading("Does it generalize?"))
        conds = list(res)
        x0, width, height, gap = -5.2, 1.3, 4.2, 0.75
        base_y = -2.6
        axis = Line([x0 - 0.4, base_y, 0], [x0 + len(conds) * (width + gap), base_y, 0],
                    color=INK2, stroke_width=2)
        ticks = VGroup()
        for v in (0.25, 0.5, 0.75, 1.0):
            y = base_y + v * height
            ticks.add(DashedLine([x0 - 0.4, y, 0], [axis.get_end()[0], y, 0],
                                 color=INK2 if v == 0.25 else GRID,
                                 stroke_width=1.6 if v == 0.25 else 1.2),
                      T(f"{v:.2f}", 16, INK2).move_to([x0 - 0.85, y, 0]))
        chance = T("chance", 14, INK2).move_to([axis.get_end()[0] + 0.45, base_y + 0.25 * height, 0])
        self.play(Create(axis), FadeIn(ticks), FadeIn(chance),
                  FadeIn(T(self.LABEL, 20, INK2).next_to(axis, DOWN, buff=1.0)))
        for k, cond in enumerate(conds):
            r = res[cond]
            cx = x0 + width / 2 + k * (width + gap)
            mean = r[f"{self.METRIC}_mean"]
            color = INK2 if cond == "ceiling" else SERIES[0 if cond == "split" else 2]
            bar = Rectangle(width=width, height=max(mean * height, 0.01))
            bar.set_fill(color, 0.85).set_stroke(width=0)
            bar.move_to([cx, base_y + mean * height / 2, 0])
            rng = np.random.default_rng(k)
            dots = VGroup(*[Circle(radius=0.05).set_fill(INK, 1).set_stroke(width=0).move_to(
                [cx + rng.uniform(-0.3, 0.3), base_y + v * height, 0]) for v in r[self.METRIC]])
            val = T(f"{mean:.2f}", 18, SURFACE, weight=BOLD).move_to([cx, base_y + 0.3, 0])
            name = T(r["label"], 16, INK).next_to(np.array([cx, base_y, 0.0]), DOWN, buff=0.2)
            self.play(FadeIn(bar, shift=UP * 0.3), FadeIn(name), run_time=0.5)
            self.play(LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.05), FadeIn(val),
                      run_time=0.6)
            self.next_slide()


class Lessons(Slide):
    """What the project teaches about reward design. Revealed one point at a time."""
    POINTS = [
        "The reward measures what we can check (success on training objects),\n"
        "not what we want (naming new objects).",
        "Many languages earn full reward. RL finds whichever is easiest to reach,\n"
        "and that is usually a memorised word list.",
        "Changing the reward changed the language's shape (log-prob: fewer words;\n"
        "more exploration: more words), not how well it generalized.",
        "Rewarding generalization directly needs a stand-in for unseen data.\n"
        "The stand-in got optimised: steadier results, no significant gain on new objects.",
        "What helped was passing the language between generations, not changing\n"
        "the reward, and not training longer.",
        "Still {iterated_extended:.2f} vs {ceiling:.2f} for a designed code,\n"
        "rewarding generalization is an open problem.",
    ]

    NOTES = [
        """
        **Lessons: reward design**
        - Classic RL issue, here very concrete: the reward is a *proxy*. We can check
          "did the listener pick the target on objects we train on", not "will this language
          work on objects nobody has seen".
        """,
        """
        - Many policies earn full reward. Among them, RL converges to whatever is easiest to
          reach from a random start, and a memorised list is easier than a system.
        - Every condition reached about the same training reward (~0.8 to 1.0), but held-out
          accuracy ranged 0.55 to 0.95.
        """,
        """
        - Reward changes acted on the *form* of the language: log-prob → 11 words, more
          structured; 5× exploration → 36 words, less structured.
        - Neither moved generalization significantly.
        """,
        """
        - To reward generalization you need unseen data to measure it on, so we built a
          stand-in (blind-spot listeners).
        - The speaker optimised the stand-in: results got steadier (sd halved) but the mean
          gain wasn't significant. Proxy of a proxy.
        """,
        """
        - What worked changed the **learning setup**, not the reward: languages must survive
          being re-learned from partial data.
        - The 10,000-step control rules out "just more training".
        """,
        """
        - 0.73 vs 0.95: the same agents could do much better with the right language.
        - Open question: a reward, or a training pressure, that selects for structure directly.
        """,
    ]

    def construct(self):
        self.add(heading("What we learned about designing rewards"))
        res = load("results.json")
        means = {c: r["test_acc_standard_mean"] for c, r in res.items()}
        items = VGroup()
        for p in self.POINTS:
            try:
                p = p.format(**means)
            except KeyError:
                pass
            items.add(VGroup(T("•", 23), T(p, 23)).arrange(RIGHT, buff=0.2, aligned_edge=UP))
        items.arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        items.move_to(ORIGIN + DOWN * 0.3)
        for it in items:
            self.play(FadeIn(it, shift=RIGHT * 0.2))
            self.next_slide()


class ThankYou(Slide):
    """The send-off: the formant synthesizer says "thank you" (keyframes hand-set in
    prepare_assets.thank_you, with sounds the agents never had), the spectrogram is drawn
    in time with the sound, then token-chip confetti."""
    # where each sound sits in the utterance, in seconds (prepare_assets.thank_you x 1.15)
    SOUNDS = [("th", 0.10), ("a", 0.30), ("ng", 0.48), ("k", 0.62), ("y", 0.74), ("u", 1.10)]
    NOTES = ["""
        **Plays through on its own.**
        - That "thank you" was said by our formant synthesizer, using four sounds the agents
          never had: th, ng, k, y.

        **Likely questions**
        - *Why not Gumbel-softmax?* It fixes the discrete choice, but a "70% i + 30% u" token
          has no sound in our synthesizer. You'd need a differentiable synthesizer, and then
          the speaker isn't choosing discrete sounds anymore.
        - *Why 3 tokens?* 729 messages for 48 objects: room for both a word list and a
          one-slot-per-attribute code, so the agents' choice between them is the experiment.
        - *Is the iterated gain real?* 10 seeds, +0.10 held-out (8/10 seeds); topsim +0.15,
          p = 0.004; the 10k-step baseline control rules out training length.
        """]

    def construct(self):
        colors = token_color_map(language("iterated_extended")["tokens"])
        wav, png = ASSETS / "audio" / "_thanks.wav", ASSETS / "spectrograms" / "_thanks.png"
        dur = wav_seconds(wav)

        speaker = labeled_box("speaker", 1.8).move_to(LEFT * 5.4 + UP * 1.2)
        listener = labeled_box("you", 1.8).move_to(RIGHT * 5.4 + UP * 1.2)
        spec = ImageMobject(str(png)).set(width=6.6).move_to(UP * 1.2)
        a1 = Arrow(speaker.get_right(), spec.get_left(), buff=0.12, color=INK2)
        a2 = Arrow(spec.get_right(), listener.get_left(), buff=0.12, color=INK2)
        cover = Rectangle(width=spec.width + 0.06, height=spec.height + 0.06)
        cover.set_fill(SURFACE, 1).set_stroke(width=0).move_to(spec)
        head = Line(spec.get_corner(UL), spec.get_corner(DL), color=SERIES[1], stroke_width=4)
        self.play(Create(speaker), Create(listener), Create(a1), Create(a2))
        self.add(spec, cover, head)
        self.wait(0.4)

        # One slide: everything below plays without a click.
        # the sound, with the spectrogram drawn under a moving playhead
        self.add_sound(str(wav))
        self.play(cover.animate.stretch_to_fit_width(0.01).align_to(spec, RIGHT),
                  head.animate.move_to([spec.get_right()[0], head.get_center()[1], 0]),
                  run_time=dur, rate_func=linear)
        self.remove(cover)
        x0 = spec.get_left()[0]
        labels = VGroup(*[T(s, 18, INK2).move_to([x0 + t / dur * spec.width,
                                                  spec.get_bottom()[1] - 0.25, 0])
                          for s, t in self.SOUNDS])
        self.play(FadeOut(head), LaggedStart(*[FadeIn(l, shift=UP * 0.1) for l in labels],
                                             lag_ratio=0.12),
                  listener[0].animate.set_stroke(GOOD, 3), run_time=0.9)
        self.wait(0.6)

        # thank you + confetti
        title = T("Thank you!", 64, weight=BOLD).move_to(DOWN * 1.35)
        rng = np.random.default_rng(3)
        toks = [t for t in colors if t != "_"]
        confetti = VGroup()
        targets = []
        for _ in range(44):
            c = chip(str(rng.choice(toks)), colors, 0.42, 0.32).move_to(title)
            c.scale(0.4).set_opacity(0)
            ang = rng.uniform(0, 2 * PI)
            r = rng.uniform(2.0, 6.5)
            targets.append(([r * np.cos(ang), -1.35 + 0.6 * r * np.sin(ang), 0],
                            rng.uniform(-PI, PI)))
            confetti.add(c)
        self.add(confetti)
        burst = [c.animate.move_to(tgt).rotate(rot).scale(2.5).set_opacity(1)
                 for c, (tgt, rot) in zip(confetti, targets)]
        self.play(Write(title), LaggedStart(*burst, lag_ratio=0.02), run_time=1.4)
        fall = [c.animate.shift(DOWN * rng.uniform(2.5, 4.5)).rotate(rng.uniform(-PI, PI))
                .set_opacity(0) for c in confetti]
        q = T("Questions?", 32, INK2).next_to(title, DOWN, buff=0.4)
        # foot = T("Said by our formant synthesizer, using four sounds the agents never had: "
        #          "th, ng, k, y.", 15, INK2).to_edge(DOWN, buff=0.25)
        self.play(LaggedStart(*fall, lag_ratio=0.015), FadeIn(q, shift=UP * 0.2), run_time=1.6)
        self.remove(confetti)
        self.next_slide()


# Talk order (used by the commands in README.md).
SCENES = ["Title", "TheGame", "WhyRL", "TheGoal", "SameReward", "RewardAttempts",
          "IteratedLearning", "LanguageGrows", "HearTheDifference", "Lessons", "ThankYou"]
