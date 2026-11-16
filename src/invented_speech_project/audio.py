"""
formant_synthesizer.py: a self-contained Klatt-style cascade formant synthesizer.

Requires only numpy and scipy (sounddevice is optional, for FormantSynthesizer.play).

    from formant_synthesizer import FormantSynthesizer

    synth = FormantSynthesizer(fs=16000)

    # 1) Quick vowel
    y = synth.vowel("a", duration=0.6, f0=120)

    # 2) Sparse keyframes: give times plus any parameters you want to vary.
    #    Parameters you leave out take their default (neutral) value.
    y = synth.synthesize({
        "times": [0.0, 0.1, 0.5, 0.6],
        "AV":    [0,   1,   1,   0],
        "F1":    [700, 700, 300, 300],
        "F2":    [1200, 1200, 2300, 2300],
    })

    # 3) Dense frames at a fixed frame rate (e.g. predicted by a model, 200 frames/s)
    y = synth.synthesize_frames({"F0": f0_array, "F1": f1_array, ...}, frame_rate=200)

    # 4) Discrete messages from a fixed token inventory (for emergent-communication
    #    experiments: the speaker emits token ids, the listener hears audio)
    y = synth.speak(["a", "s", "i"])             # token names ...
    y = synth.speak([0, 5, 2])                   # ... or integer indices
    table = synth.render_all(length=3)           # every possible 3-token message, rendered once
    row = synth.message_index([0, 5, 2])         # which row of `table` is this message?

    synth.save("out.wav", y)

By default every method scales its output to a peak of 0.5 (normalize=False keeps
absolute levels, which is what you want when comparing loudness across sounds).

Signal flow:

    f0 track ──► [1] glottal pulses ──► [2] smoothing (2-pole low-pass)
                                              │  × voicing amplitude AV
                      aspiration noise × AH ──┤ (+)
                                              ▼
                      [3] cascade: F1 → F2 → F3 → F4 → F5 resonators
                                              ▼
                      [4] lip radiation (first difference, +6 dB/oct)
                                              ▼ (+)  ◄── [5] frication: noise × AF
                                              ▼            through a high-frequency resonator
                                           output

Every control (F0, F1..F5, B1..B5, AV, AH, AF, FF, BF) is a "track": one value per
sample, built from sparse keyframes or dense frames by linear interpolation.

Run this file directly to write demo.wav ("s" followed by an "ah" -> "ee" glide)
and print a report on the token inventory.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.io import wavfile


# ==========================================================================
# DSP building blocks (module-private)
# ==========================================================================

def _resonator_coeffs(F, B, fs):
    """Map formant frequency F and bandwidth B (Hz) to difference-equation coefficients.

        y[n] = A*x[n] + b1*y[n-1] + b2*y[n-2]

    Poles sit at radius r = exp(-pi*B/fs) and angle w = 2*pi*F/fs, so
        b1 = 2 r cos(w),  b2 = -r^2.
    A = 1 - b1 - b2 makes the gain at 0 Hz equal to 1.
    F and B may be scalars or per-sample arrays.
    """
    r = np.exp(-np.pi * np.asarray(B, dtype=float) / fs)
    w = 2 * np.pi * np.asarray(F, dtype=float) / fs
    b1 = 2 * r * np.cos(w)
    b2 = -r * r
    A = 1 - b1 - b2
    return A, b1, b2


def _resonate(x, F, B, fs):
    """Run signal x through a two-pole resonator whose F and B may change over time.

    The only state is the last two *outputs* (y1, y2). They carry across
    samples even while the coefficients change, so the filter keeps its
    "ringing" and there are no clicks when a formant moves.
    """
    n_samples = len(x)
    F = np.broadcast_to(F, (n_samples,))
    B = np.broadcast_to(B, (n_samples,))
    A, b1, b2 = _resonator_coeffs(F, B, fs)
    # Plain Python lists are much faster than numpy scalars inside a scalar loop.
    xl, Al, b1l, b2l = x.tolist(), A.tolist(), b1.tolist(), b2.tolist()
    y = [0.0] * n_samples
    y1 = y2 = 0.0
    for n in range(n_samples):
        yn = Al[n] * xl[n] + b1l[n] * y1 + b2l[n] * y2
        y[n] = yn
        y2, y1 = y1, yn
    return np.array(y)


def _glottal_source(f0, fs, smooth_bw=100.0):
    """[1]-[2] Impulse train at a (possibly changing) f0, smoothed into rounded pulses.

    f0 is a per-sample array in Hz. We integrate it to get 'phase' in cycles;
    every time the phase crosses an integer, a new glottal pulse starts.
    Impulse height is fs/f0 so the average level stays ~1 whatever the pitch.

    Smoothing: a resonator with F = 0 is two real poles at radius r, a
    low-pass that gives about -12 dB/octave, like a real glottal source.
    """
    phase = np.cumsum(f0) / fs
    pulse_starts = np.nonzero(np.diff(np.floor(phase)) > 0)[0] + 1
    pulses = np.zeros(len(f0))
    pulses[pulse_starts] = fs / f0[pulse_starts]
    return _resonate(pulses, 0.0, smooth_bw, fs)


def _cascade(source, formants, bandwidths, fs):
    """[3] Chain of formant resonators; formants/bandwidths are lists of per-sample tracks."""
    y = source
    for F, B in zip(formants, bandwidths):
        y = _resonate(y, F, B, fs)
    return y


def _radiation(y):
    """[4] First difference: y[n] - y[n-1]. Boosts high frequencies by +6 dB/octave
    and removes the DC offset left by the glottal flow."""
    return np.diff(y, prepend=0.0)


def _make_tracks(params, duration, fs):
    """Linearly interpolate keyframes ({"times": [...], name: [...]}) to per-sample arrays.

    Interpolating frequencies linearly is simple and sounds fine; interpolating
    on a log scale is also common for f0.
    """
    t_keys = np.asarray(params["times"], dtype=float)
    t = np.arange(int(duration * fs)) / fs
    return {k: np.interp(t, t_keys, v) for k, v in params.items() if k != "times"}


# ==========================================================================
# Public class
# ==========================================================================

class FormantSynthesizer:
    """Cascade formant synthesizer with sensible defaults.

    Control parameters (all in Hz unless noted):
        F0          fundamental frequency (pitch)
        AV          voicing amplitude (1 = nominal)
        AH          aspiration (breath) amplitude
        AF          frication amplitude
        FF, BF      frication resonator frequency / bandwidth
        F1..F5      formant frequencies
        B1..B5      formant bandwidths
    """

    # Neutral, schwa-like defaults. Silent until AV/AH/AF say otherwise.
    DEFAULTS = {
        "F0": 120.0, "AV": 0.0, "AH": 0.0, "AF": 0.0, "FF": 5500.0, "BF": 1500.0,
        "F1": 500.0, "F2": 1500.0, "F3": 2500.0, "F4": 3300.0, "F5": 3750.0,
        "B1": 80.0, "B2": 90.0, "B3": 120.0, "B4": 250.0, "B5": 200.0,
    }

    # Approximate adult-male F1/F2/F3 targets for a few vowels (illustrative, not exact).
    VOWELS = {
        "a": (730, 1090, 2440),
        "e": (530, 1840, 2480),
        "i": (270, 2290, 3010),
        "o": (570, 840, 2410),
        "u": (300, 870, 2240),
    }

    # Fixed token inventory for speak(). Each token overrides some parameters during its
    # segment; anything not listed keeps its default (formants: the previous token's value).
    # Order defines the integer ids: "a"=0, "e"=1, ... "_"=8.
    # The AV/AH/AF levels were calibrated so every token has about the same RMS loudness
    # (verify with token_levels()); otherwise the quiet consonants would be masked.
    TOKEN_TABLE = {
        "a":  dict(AV=0.487, F1=730, F2=1090, F3=2440),
        "e":  dict(AV=1.0, F1=530, F2=1840, F3=2480),
        "i":  dict(AV=1.134, F1=270, F2=2290, F3=3010),
        "o":  dict(AV=0.582, F1=570, F2=840,  F3=2410),
        "u":  dict(AV=1.173, F1=300, F2=870,  F3=2240),
        "s":  dict(AF=0.004, FF=5500, BF=1500),            # high-frequency hiss
        "sh": dict(AF=0.017, FF=2800, BF=1000),            # lower-frequency hiss
        "h":  dict(AH=1.821, F1=500, F2=1500, F3=2500),    # breathy, vowel-less
        "_":  dict(),                                    # silence
    }

    N_FORMANTS = 5

    def __init__(self, fs: int = 16000, seed: int = 0, defaults: dict | None = None,
                 tokens: dict | list | None = None):
        """tokens: None for the built-in inventory, a list of names to use a subset
        of TOKEN_TABLE (the list order sets the integer ids), or a dict
        {name: {param: value}} for a fully custom inventory."""
        self.fs = int(fs)
        self.seed = seed
        self.defaults = {**self.DEFAULTS, **(defaults or {})}
        self._check_frequencies(self.defaults, what="defaults")

        if tokens is None:
            table = dict(self.TOKEN_TABLE)
        elif isinstance(tokens, dict):
            table = dict(tokens)
        else:
            missing = [t for t in tokens if t not in self.TOKEN_TABLE]
            if missing:
                raise ValueError(f"unknown tokens {missing}; built-ins are {list(self.TOKEN_TABLE)}")
            table = {t: self.TOKEN_TABLE[t] for t in tokens}
        for name, spec in table.items():
            bad = set(spec) - set(self.defaults)
            if bad:
                raise ValueError(f"token {name!r} sets unknown parameters {sorted(bad)}")
        self.token_table = table
        self.tokens = list(table)          # index -> name

    # ------------------------------------------------------------------
    # Public API: general synthesis
    # ------------------------------------------------------------------
    def synthesize(self, keyframes: dict, duration: float | None = None,
                   normalize: bool = True) -> np.ndarray:
        """Synthesize from sparse keyframes.

        keyframes must contain "times" (seconds, increasing) and any parameters
        you want to vary, each a list the same length as "times". Missing
        parameters use their default value for the whole utterance.
        Between keyframes, values are linearly interpolated; outside them, held.
        """
        if "times" not in keyframes:
            raise ValueError('keyframes needs a "times" list')
        times = np.asarray(keyframes["times"], dtype=float)
        if times.ndim != 1 or len(times) == 0:
            raise ValueError('"times" must be a non-empty 1-D list')
        if np.any(np.diff(times) < 0):
            raise ValueError('"times" must be non-decreasing')

        full = {"times": times}
        for name, default in self.defaults.items():
            if name in keyframes:
                values = np.asarray(keyframes[name], dtype=float)
                if values.shape != times.shape:
                    raise ValueError(
                        f'"{name}" has {values.shape} values but "times" has {times.shape}')
                full[name] = values
            else:
                full[name] = np.full_like(times, default)

        unknown = set(keyframes) - set(full)
        if unknown:
            raise ValueError(f"unknown parameters: {sorted(unknown)}")

        self._check_frequencies(full, what="keyframes")
        duration = float(times[-1]) if duration is None else float(duration)
        return self._render(full, duration, normalize)

    def synthesize_frames(self, frames: dict, frame_rate: float,
                          normalize: bool = True) -> np.ndarray:
        """Synthesize from dense, uniformly spaced frames.

        frames: {parameter name: 1-D array with one value per frame}. All arrays
        must have the same length. frame_rate is in frames per second
        (e.g. 200 for 5 ms frames). Missing parameters use their defaults.
        """
        if not frames:
            raise ValueError("frames is empty")
        lengths = {len(np.asarray(v)) for v in frames.values()}
        if len(lengths) != 1:
            raise ValueError(f"all frame arrays must have equal length, got {sorted(lengths)}")
        n_frames = lengths.pop()
        times = np.arange(n_frames) / float(frame_rate)
        keyframes = {"times": times, **{k: np.asarray(v, dtype=float) for k, v in frames.items()}}
        return self.synthesize(keyframes, duration=n_frames / float(frame_rate),
                               normalize=normalize)

    def vowel(self, name: str, duration: float = 0.5, f0: float = 120.0,
              fade: float = 0.03) -> np.ndarray:
        """A steady vowel from the preset table, with short fades to avoid clicks."""
        if name not in self.VOWELS:
            raise ValueError(f"unknown vowel {name!r}; choose from {sorted(self.VOWELS)}")
        f1, f2, f3 = self.VOWELS[name]
        t = [0.0, fade, max(duration - fade, fade), duration]
        return self.synthesize({
            "times": t,
            "F0": [f0] * 4,
            "AV": [0, 1, 1, 0],
            "F1": [f1] * 4, "F2": [f2] * 4, "F3": [f3] * 4,
        })

    def save(self, path: str, y: np.ndarray) -> None:
        """Write a mono 16-bit WAV file."""
        wavfile.write(path, self.fs, (np.clip(y, -1, 1) * 32767).astype(np.int16))

    def play(self, y: np.ndarray) -> None:
        """Play audio (requires the optional sounddevice package)."""
        import sounddevice as sd
        sd.play(y.astype(np.float32), self.fs)
        sd.wait()

    # ------------------------------------------------------------------
    # Public API: discrete messages from a fixed token inventory
    # ------------------------------------------------------------------
    def speak(self, message, seg_dur: float = 0.12, ramp: float = 0.02, f0: float = 120.0,
              jitter: float = 0.0, seed: int | None = None,
              normalize: bool = True) -> np.ndarray:
        """Render a sequence of tokens (names or integer ids) as audio.

        Each token occupies one segment of seg_dur seconds: a steady plateau, with
        `ramp` seconds of linear glide into and out of it (so neighbouring tokens
        blend slightly, as in real speech). The utterance lasts len(message)*seg_dur
        and starts and ends from silence.

        jitter: standard deviation of a log-normal perturbation applied to each
        token's F1-F3 and to the utterance F0 (0 = perfectly clean channel, the
        default). This is the knob for studying how sound categories emerge;
        for a pure message-structure experiment leave it at 0.
        """
        if len(message) == 0:
            raise ValueError("message is empty")
        if not 0 < 2 * ramp < seg_dur:
            raise ValueError("need 0 < 2*ramp < seg_dur")
        specs = self._token_specs(message)
        rng = np.random.default_rng(seed)

        def jit():
            return float(np.exp(rng.normal(0.0, jitter))) if jitter > 0 else 1.0

        names = ("F0", "AV", "AH", "AF", "FF", "BF", "F1", "F2", "F3")
        times, cols = [], {k: [] for k in names}
        last = {k: self.defaults[k] for k in ("F1", "F2", "F3")}   # formants carry over
        f0_utt = f0 * jit()

        def add(t, spec):
            times.append(t)
            for k in names:
                if k == "F0":
                    cols[k].append(f0_utt)
                elif k in last:
                    cols[k].append(spec.get(k, last[k]))
                else:
                    cols[k].append(spec.get(k, self.defaults[k]))

        add(0.0, {})                                     # silent lead-in
        for s, spec in enumerate(specs):
            spec = dict(spec)
            for k in last:
                if k in spec:
                    spec[k] = spec[k] * jit()
                    last[k] = spec[k]
            add(s * seg_dur + ramp, spec)                # plateau start
            add((s + 1) * seg_dur - ramp, spec)          # plateau end
        add(len(specs) * seg_dur, {})                    # silent tail
        return self.synthesize({"times": times, **cols}, normalize=normalize)

    def message_index(self, message) -> int:
        """Row of render_all()'s table for this message (first token most significant)."""
        V = len(self.tokens)
        idx = 0
        for tok in message:
            i = self.tokens.index(tok) if not isinstance(tok, (int, np.integer)) else int(tok)
            if not 0 <= i < V:
                raise ValueError(f"token id {i} outside 0..{V - 1}")
            idx = idx * V + i
        return idx

    def render_all(self, length: int, max_bytes: float = 2e9, **speak_kwargs) -> np.ndarray:
        """Render every possible message of `length` tokens once, as float32.

        With a fixed inventory and clean channel the audio for a message never changes,
        so an RL environment can look sounds up instead of re-synthesizing them.
        Returns an array of shape (n_tokens**length, n_samples); row k is the message
        whose index is k (see message_index). Only valid with jitter=0.
        """
        if speak_kwargs.get("jitter", 0.0) > 0:
            raise ValueError("a precomputed table cannot include jitter; call speak() instead")
        V = len(self.tokens)
        n_msgs = V ** length
        first = self.speak([0] * length, **speak_kwargs)
        est = n_msgs * len(first) * 4
        if est > max_bytes:
            raise ValueError(f"table would need {est / 1e9:.1f} GB (> max_bytes); "
                             f"use a smaller inventory/length or raise max_bytes")
        table = np.empty((n_msgs, len(first)), dtype=np.float32)
        for k, msg in enumerate(itertools.product(range(V), repeat=length)):
            table[k] = self.speak(msg, **speak_kwargs)
        return table

    def token_levels(self, seg_dur: float = 0.12) -> dict:
        """Steady-state RMS level of each token in dB (arbitrary reference), measured before
        peak normalization. Healthy inventories have all non-silent tokens within a few dB."""
        out = {}
        seg = int(seg_dur * self.fs)
        for name in self.tokens:
            y = self.speak([name] * 4, seg_dur=seg_dur, normalize=False)
            rms = float(np.sqrt(np.mean(y[seg:3 * seg] ** 2)))
            out[name] = 20 * np.log10(rms) if rms > 0 else float("-inf")
        return out

    def token_distance_matrix(self, seg_dur: float = 0.12, f_max: float = 6000.0):
        """Pairwise spectral distance between tokens, in dB (RMS difference of smoothed
        log spectra below f_max). Returns (names, matrix). Use it to check that no two
        tokens are too similar for a listener's front end to separate; the distance
        to the silent token is large by construction."""
        from scipy.signal import welch
        seg = int(seg_dur * self.fs)
        spectra = []
        for name in self.tokens:
            y = self.speak([name] * 4, seg_dur=seg_dur, normalize=False)
            f, P = welch(y[seg:3 * seg], fs=self.fs, nperseg=512)
            db = 10 * np.log10(P + 1e-12)
            db = np.convolve(db, np.ones(7) / 7, mode="same")   # smooth over harmonics
            spectra.append(db[f <= f_max])
        S = np.array(spectra)
        D = np.sqrt(((S[:, None, :] - S[None, :, :]) ** 2).mean(axis=2))
        return list(self.tokens), D

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _token_specs(self, message):
        specs = []
        for tok in message:
            if isinstance(tok, (int, np.integer)):
                if not 0 <= int(tok) < len(self.tokens):
                    raise ValueError(f"token id {int(tok)} outside 0..{len(self.tokens) - 1}")
                name = self.tokens[int(tok)]
            else:
                name = tok
            if name not in self.token_table:
                raise ValueError(f"unknown token {name!r}; inventory is {self.tokens}")
            specs.append(self.token_table[name])
        return specs

    def _render(self, params: dict, duration: float, normalize: bool = True) -> np.ndarray:
        """Run the full signal chain on a complete keyframe set."""
        fs = self.fs
        n = int(duration * fs)
        if n == 0:
            return np.zeros(0)
        # Nothing audible requested: avoid dividing by a zero peak below.
        if not any(np.any(params[k] != 0) for k in ("AV", "AH", "AF")):
            return np.zeros(n)

        rng = np.random.default_rng(self.seed)
        p = _make_tracks(params, duration, fs)
        n = len(p["F0"])

        # Source: voicing + aspiration noise
        voiced = _glottal_source(p["F0"], fs) * p["AV"]
        aspiration = rng.standard_normal(n) * 0.02 * p["AH"]
        source = voiced + aspiration

        # Vocal tract
        formants = [p[f"F{i}"] for i in range(1, self.N_FORMANTS + 1)]
        bandwidths = [p[f"B{i}"] for i in range(1, self.N_FORMANTS + 1)]
        tract = _radiation(_cascade(source, formants, bandwidths, fs))

        # Frication: noise that bypasses the formant cascade, shaped by one
        # high-frequency resonator (a crude "s"/"sh").
        noise = rng.standard_normal(n)
        frication = _radiation(_resonate(noise, p["FF"], p["BF"], fs)) * p["AF"]

        out = tract + frication
        if normalize:
            out = out / np.max(np.abs(out)) * 0.5   # peak at 0.5: safe for playback
        return out

    def _check_frequencies(self, params: dict, what: str) -> None:
        nyquist = self.fs / 2
        for name in ["F0", "FF"] + [f"F{i}" for i in range(1, self.N_FORMANTS + 1)]:
            v = np.asarray(params[name], dtype=float)
            if np.any(v <= 0) and name != "FF":
                raise ValueError(f"{name} in {what} must be > 0 Hz")
            if np.any(v >= nyquist):
                raise ValueError(f"{name} in {what} must be below Nyquist ({nyquist:.0f} Hz)")
        for name in ["BF"] + [f"B{i}" for i in range(1, self.N_FORMANTS + 1)]:
            if np.any(np.asarray(params[name], dtype=float) <= 0):
                raise ValueError(f"{name} in {what} must be > 0 Hz")


# ==========================================================================
# Demo: "s" -> "ah" -> "ee", plus an inventory report
# ==========================================================================

def _demo(path: str = "demo.wav") -> np.ndarray:
    synth = FormantSynthesizer()
    y = synth.synthesize({
        "times": [0.00, 0.20, 0.22, 0.35, 0.65, 0.85, 0.95, 1.00],
        "F0":    [120,  120,  120,  125,  115,  100,  95,   95],
        "AV":    [0,    0,    1,    1,    1,    1,    0.5,  0],     # voicing on/off
        "AH":    [0,    0,    0.3,  0,    0,    0,    0,    0],     # a little breath at onset
        "AF":    [1,    1,    0,    0,    0,    0,    0,    0],     # frication on for "s"
        # "ah" (700, 1200) glides to "ee" (300, 2300)
        "F1":    [700,  700,  700,  700,  700,  300,  300,  300],
        "F2":    [1200, 1200, 1200, 1200, 1200, 2300, 2300, 2300],
        "F3":    [2600, 2600, 2600, 2600, 2600, 3000, 3000, 3000],
        "B1":    [130,  130,  130,  130,  130,  80,   80,   80],
        "B2":    [70,   70,   70,   70,   70,   90,   90,   90],
        "B3":    [110,  110,  110,  110,  110,  120,  120,  120],
    })
    synth.save(path, y)
    print(f"wrote {path} ({len(y) / synth.fs:.2f} s)")
    return y


def _inventory_report():
    synth = FormantSynthesizer()
    print("\nToken levels (dB, steady state):")
    for name, db in synth.token_levels().items():
        print(f"  {name:>3}: {db:7.1f}")
    names, D = synth.token_distance_matrix()
    live = [i for i, n in enumerate(names) if n != "_"]
    pairs = sorted((D[i, j], names[i], names[j]) for i in live for j in live if i < j)
    print("\nClosest token pairs (spectral distance, dB):")
    for d, a, b in pairs[:4]:
        print(f"  {a:>3} - {b:<3} {d:5.1f}")


if __name__ == "__main__":
    _demo()
    _inventory_report()