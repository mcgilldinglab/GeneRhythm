"""Three-band (High / Mid / Low) complex-wavelet sonification and clean MusicXML engraving.

Converts single or paired (case vs. control) temporal expression profiles into 3-staff
(High / Mid / Low frequency band) musical notation conserving exact measure durations.
Optionally renders publication SVG/PNG/PDF scores via MuseScore 4 CLI (`mscore`).

Unified linear Tilt + Brightness style mapping (v2.6.1):
  From the reliability-weighted wavelet power P = |W|^2 * R, two log-spectral indices are computed:
    Tilt       T = ln((A_HF + eps) / (A_LF + eps))   (relative high- vs. low-frequency dominance)
    Brightness B = ln(A_HF + eps)                    (absolute high-frequency power)
  Linearly rescaled onto u_T, u_B in [0, 1] via universal anchors (T in [-0.60, 0.90], B in [-6.0, 0.0]),
  with composite style index u_S = 0.75 * u_T + 0.25 * u_B, these indices smoothly modulate musical style
  without dataset-specific labels or hard thresholds:
    - Tempo (BPM)         = 60 + 68 * u_T  (60..128 BPM: brisk for high-frequency acute dynamics, slow for low-frequency)
    - Pitch shift (MIDI)  = round(-6 + 12 * u_S)  (-6..+6 semitones)
    - Base rest gate      = 0.54 - 0.36 * u_T  (0.18..0.54: dense notes for high-Tilt, sparse for low-Tilt)
    - Smooth rhythm scale = style attenuation 17 * (1 - u_S) dB added to local dB level before base-duration doubling (up to 4x)
  Cross-band relative energy weighting ((bmax[k] / own)^0.30) keeps weak bands gentle without silencing them,
  while weaker controls raise the rest gate linearly by +0.30 across 30 dB below the pair maximum and double
  note values every 10 dB (up to 4x).
"""
from __future__ import annotations

import math
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.interpolate import PchipInterpolator

from .core.features import GRID, PERIODS
MIN_COVERAGE, WAVELET = 0.5, "cmor2.0-1.0"
from .core.wavelet import morlet_boundary_reliability, raw_cwt

NFRAME = 64
GC = np.linspace(0.0, 1.0, NFRAME)
PAL3 = {
    "high": (69, 71, 72, 74, 76),
    "mid": (57, 59, 60, 62, 64, 67),
    "low": (45, 48, 50, 52, 55),
}
STEP3 = {"high": 1, "mid": 2, "low": 4}
# Universal linear Tilt + Brightness calibration anchors
TILT_LO, TILT_HI = -0.60, 0.90
BRIGHT_LO, BRIGHT_HI = -6.0, 0.0
TEMPO_MIN, TEMPO_SPAN = 60.0, 68.0      # 60 .. 128 BPM
PITCH_MIN, PITCH_SPAN = -6.0, 12.0      # -6 .. +6 semitones
GATE_MAX, GATE_SPAN = 0.54, 0.36        # 0.54 (low tilt) .. 0.18 (high tilt)
STYLE_DB_SPAN = 17.0                    # smooth dB coarsening offset for low u_S
REL_BAND_POW = 0.30                     # cross-band relative weighting exponent
DB_STEP = 10.0
MAXF = 4
GATE_SLOPE = 0.30
STEPS = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
]


def _density_factor(a: float, style_db: float = 0.0) -> int:
    level_db = 10.0 * math.log10(max(float(a), 1e-12)) - float(style_db)
    return min(MAXF, 2 ** int(max(0, math.floor(-level_db / DB_STEP))))


def _gain(ratio: float) -> float:
    return float(np.clip(1.0 + 10.0 * np.log10(max(ratio, 1e-30)) / 40.0, 0.05, 1.0))


def band_freq(periods: np.ndarray = PERIODS) -> np.ndarray:
    """Map analyzed periods onto normalized `[1, 2]` log-frequency coordinates."""
    f = 1.0 / np.asarray(periods, dtype=np.float64)
    return 2.0 ** ((np.log(f) - np.log(f.min())) / max(np.log(f.max()) - np.log(f.min()), 1e-12))


def band_split(fr: np.ndarray) -> Dict[str, np.ndarray]:
    pos = np.log2(np.asarray(fr, dtype=np.float64))
    return {
        "high": np.flatnonzero(pos > 2.0 / 3.0 + 1e-9),
        "mid": np.flatnonzero((pos >= 1.0 / 3.0 - 1e-9) & (pos <= 2.0 / 3.0 + 1e-9)),
        "low": np.flatnonzero(pos < 1.0 / 3.0 - 1e-9),
    }


def _upsample_cwt(W10: np.ndarray, R10: np.ndarray, grid: np.ndarray = GRID) -> Tuple[np.ndarray, np.ndarray]:
    Wr = PchipInterpolator(grid, W10.real, axis=-1)(GC)
    Wi = PchipInterpolator(grid, W10.imag, axis=-1)(GC)
    R = np.clip(PchipInterpolator(grid, R10, axis=-1)(GC), 0.0, None)
    return Wr + 1j * Wi, R


def _spectral_centroid(W10: np.ndarray, R10: np.ndarray, fr: np.ndarray) -> float:
    P = (np.abs(W10) ** 2 * R10).sum(-1)
    return float((P * fr).sum() / P.sum()) if P.sum() > 0 else 1.5


def compute_linear_style(W: np.ndarray, R: np.ndarray, fr: np.ndarray) -> Dict[str, float]:
    """Derive linear musical style knobs (tempo, pitch shift, rest gate, step scale) from Tilt & Brightness."""
    P = np.abs(W) ** 2 * R
    idx = band_split(fr)
    a_hf = float(P[idx["high"]].sum()) + 1e-12
    a_lf = float(P[idx["low"]].sum()) + 1e-12
    tilt = math.log(a_hf / a_lf)
    bright = math.log(a_hf)
    u_t = float(np.clip((tilt - TILT_LO) / (TILT_HI - TILT_LO), 0.0, 1.0))
    u_b = float(np.clip((bright - BRIGHT_LO) / (BRIGHT_HI - BRIGHT_LO), 0.0, 1.0))
    u_s = 0.75 * u_t + 0.25 * u_b
    tempo_bpm = round(TEMPO_MIN + TEMPO_SPAN * u_t, 1)
    pitch_shift = int(round(PITCH_MIN + PITCH_SPAN * u_s))
    base_gate = GATE_MAX - GATE_SPAN * u_t
    style_db = STYLE_DB_SPAN * (1.0 - u_s)
    return {
        "tilt": tilt,
        "brightness": bright,
        "u_tilt": u_t,
        "u_brightness": u_b,
        "u_style": u_s,
        "tempo_bpm": tempo_bpm,
        "pitch_shift": pitch_shift,
        "base_gate": base_gate,
        "style_db": style_db,
    }


def map_three_band(
    W: np.ndarray,
    R: np.ndarray,
    fr: np.ndarray,
    Escale: Optional[float] = None,
    style: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, List[Tuple[int, int, int, float]]], int, Dict[str, object]]:
    """Convert upsampled complex wavelet matrix into High / Mid / Low musical note events."""
    P = np.abs(W) ** 2 * R
    idx = band_split(fr)
    n_frames = W.shape[1]
    Eb = {k: (P[v].mean(0) if len(v) else np.zeros(n_frames)) for k, v in idx.items()}
    bmax = {k: max(float(e.max()), 1e-30) for k, e in Eb.items()}
    own = max(bmax.values())
    gain = 1.0 if Escale is None else _gain(own / max(Escale, 1e-30))
    st = compute_linear_style(W, R, fr) if style is None else style
    base_gate = float(st["base_gate"])
    style_db = float(st["style_db"])
    pshift = int(st["pitch_shift"])

    events: Dict[str, List[Tuple[int, int, int, float]]] = {}
    bgain: Dict[str, float] = {}

    for k, v in idx.items():
        rel_band = bmax[k] / own
        e = (Eb[k] / bmax[k]) * (rel_band ** REL_BAND_POW)
        bgain[k] = _gain(rel_band)
        rec = np.real((W[v] * R[v]).sum(0)) if len(v) else np.zeros(n_frames)
        rec = rec / max(float(np.abs(rec).max()), 1e-12)
        pal = [p + pshift for p in PAL3[k]]
        a = Eb[k] / (own if Escale is None else max(Escale, 1e-30))
        base = STEP3[k]
        notes = []
        s = 0
        while s < n_frames:
            f = 1
            while s % (base * f * 2) == 0 and s + base * f * 2 <= n_frames:
                f *= 2
            while f > 1 and _density_factor(float(a[s : s + base * f].max()), style_db=style_db) < f:
                f //= 2
            win = min(base * f, n_frames - s)
            dur = min(win, 16)
            ee = float(e[s : s + win].mean())
            loss_db = -10.0 * math.log10(max(float(a[s : s + win].max()), 1e-12))
            gate = base_gate + GATE_SLOPE * min(1.0, max(0.0, loss_db / 30.0))
            if float(e[s : s + win].max()) >= gate:
                pitch_idx = int(round((float(rec[s : s + win].mean()) + 1.0) / 2.0 * (len(pal) - 1)))
                pitch = int(pal[max(0, min(len(pal) - 1, pitch_idx))])
                vel = float(min(1.0, gain * bgain[k] * math.sqrt(max(ee, 0.0))))
                notes.append((s, dur, pitch, vel))
            s += win
        events[k] = notes

    total_e = max(sum(float(e.sum()) for e in Eb.values()), 1e-30)
    share = {k: float(Eb[k].sum() / total_e) for k in Eb}
    return events, n_frames, {
        "gain": gain,
        "band_gain": bgain,
        "band_share": share,
        "band_rows": {k: v.tolist() for k, v in idx.items()},
        "tempo": float(st["tempo_bpm"]),
        "style": st,
    }


def sonify_pair(
    profiles: Sequence[np.ndarray],
    times_list: Optional[Sequence[np.ndarray]] = None,
    periods_list: Optional[Sequence[np.ndarray]] = None,
    grid: np.ndarray = GRID,
) -> List[Dict[str, object]]:
    """Sonify one or more paired profiles (e.g., case & control) with shared loudness & linear style."""
    if times_list is None:
        times_list = [np.linspace(0.0, 1.0, len(y)) for y in profiles]
    if periods_list is None:
        periods_list = [PERIODS] * len(profiles)
    elif np.ndim(periods_list[0]) == 0:
        periods_list = [periods_list] * len(profiles)
    prep = []
    peaks = []
    for y, t, per in zip(profiles, times_list, periods_list):
        per = np.asarray(per, dtype=np.float64)
        W10 = raw_cwt(np.asarray(y, dtype=np.float64)[None, :], np.asarray(t, dtype=np.float64), grid, per)[0]
        R10, _ = morlet_boundary_reliability(grid, per, WAVELET, minimum_coverage=MIN_COVERAGE)
        fr = band_freq(per)
        W, R = _upsample_cwt(W10, R10, grid)
        pk = max(float((np.abs(W[v]) ** 2 * R[v]).mean(0).max()) for v in band_split(fr).values() if len(v))
        prep.append((W, R, fr, _spectral_centroid(W10, R10, fr)))
        peaks.append(pk)

    Escale = max(peaks)
    # Pair style anchored to the dominant (highest-energy) profile so paired conditions share tempo & register
    dom_idx = int(np.argmax(peaks))
    shared_style = compute_linear_style(prep[dom_idx][0], prep[dom_idx][1], prep[dom_idx][2])

    out = []
    for W, R, fr, cent in prep:
        ev, n_frames, info = map_three_band(W, R, fr, Escale=Escale, style=shared_style)
        out.append({"events": ev, "frames": n_frames, "centroid": cent, **info})
    return out


def _dynamic_mark(energy: float) -> str:
    if energy < 0.3:
        return "p"
    if energy < 0.5:
        return "mp"
    if energy < 0.7:
        return "mf"
    if energy < 0.88:
        return "f"
    return "ff"


def write_musicxml(
    events_by_band: Dict[str, Sequence[Tuple[int, int, int, float]]],
    total_frames: int,
    output_path: str | Path,
    divisions: int = 4,
    tempo: float = 100.0,
    show_tempo_mark: bool = True,
) -> Path:
    """Write a clean 3-staff (High / Mid / Low) MusicXML 4.0 score conserving exact bar durations."""
    parts = [
        ("High", events_by_band.get("high", [])),
        ("Mid", events_by_band.get("mid", [])),
        ("Low", events_by_band.get("low", [])),
    ]
    bar = 4 * divisions
    nbar = max(1, math.ceil(total_frames / bar))
    type_map: Dict[int, Tuple[str, int]] = {}
    for q, (tname, dot) in {
        4: ("whole", 0), 3: ("half", 1), 2: ("half", 0), 1.5: ("quarter", 1),
        1: ("quarter", 0), 0.75: ("eighth", 1), 0.5: ("eighth", 0),
        0.375: ("16th", 1), 0.25: ("16th", 0), 0.125: ("32nd", 0),
    }.items():
        k = q * divisions
        if abs(k - round(k)) < 1e-9 and round(k) >= 1:
            type_map[int(round(k))] = (tname, dot)
    vals = sorted(type_map, reverse=True)

    def _split_dur(n: int) -> List[int]:
        res = []
        for v in vals:
            while n >= v:
                res.append(v)
                n -= v
        return res

    root = ET.Element("score-partwise", version="4.0")
    pl = ET.SubElement(root, "part-list")
    for i, _ in enumerate(parts):
        pid = f"P{i + 1}"
        sp = ET.SubElement(pl, "score-part", id=pid)
        ET.SubElement(sp, "part-name").text = ""
        si = ET.SubElement(sp, "score-instrument", id=pid + "-I1")
        ET.SubElement(si, "instrument-name").text = "Piano"
        mi = ET.SubElement(sp, "midi-instrument", id=pid + "-I1")
        ET.SubElement(mi, "midi-channel").text = str(i + 1)
        ET.SubElement(mi, "midi-program").text = "1"

    for k, (_, evs) in enumerate(parts):
        part = ET.SubElement(root, "part", id=f"P{k + 1}")
        med = float(np.median([m for _, _, m, _ in evs])) if evs else (40.0 if k == len(parts) - 1 else 72.0)
        sign, line, oc = ("G", 2, 1) if med >= 79 else ("G", 2, 0) if med >= 57 else ("F", 4, 0)
        bars = [ET.SubElement(part, "measure", number=str(i + 1)) for i in range(nbar)]
        at = ET.SubElement(bars[0], "attributes")
        ET.SubElement(at, "divisions").text = str(divisions)
        key = ET.SubElement(at, "key")
        ET.SubElement(key, "fifths").text = "0"
        tm = ET.SubElement(at, "time")
        ET.SubElement(tm, "beats").text = "4"
        ET.SubElement(tm, "beat-type").text = "4"
        cl = ET.SubElement(at, "clef")
        ET.SubElement(cl, "sign").text = sign
        ET.SubElement(cl, "line").text = str(line)
        if oc:
            ET.SubElement(cl, "clef-octave-change").text = str(oc)
        if k == 0:
            if show_tempo_mark:
                tdir = ET.SubElement(bars[0], "direction", placement="above")
                tdty = ET.SubElement(tdir, "direction-type")
                met = ET.SubElement(tdty, "metronome")
                ET.SubElement(met, "beat-unit").text = "quarter"
                ET.SubElement(met, "per-minute").text = str(int(round(tempo)))
                ET.SubElement(tdir, "sound", tempo=str(tempo))
            else:
                ET.SubElement(bars[0], "sound", tempo=str(tempo))

        segs = []
        cur = 0
        for s_, dd, m, e in evs:
            if s_ > cur:
                segs.append((cur, s_ - cur, None, 0.0))
            segs.append((s_, dd, m, e))
            cur = s_ + dd
        if cur < nbar * bar:
            segs.append((cur, nbar * bar - cur, None, 0.0))

        last_dyn = None
        marked = set()
        bar_e = {}
        for b_ in range(nbar):
            es = [e for s_, _, _, e in evs if s_ // bar == b_]
            if es:
                bar_e[b_] = float(np.mean(es))

        for s_, dd, m, e in segs:
            pos = s_
            rem = dd
            first = True
            while rem > 0:
                b = pos // bar
                chunk = min(rem, bar - pos % bar)
                for j, v in enumerate(_split_dur(chunk)):
                    meas = bars[b]
                    if m is not None and first and j == 0 and b not in marked:
                        marked.add(b)
                        dl = _dynamic_mark(bar_e.get(b, e))
                        if dl != last_dyn:
                            dd_ = ET.SubElement(meas, "direction", placement="below")
                            dty = ET.SubElement(dd_, "direction-type")
                            dy = ET.SubElement(dty, "dynamics")
                            ET.SubElement(dy, dl)
                            last_dyn = dl
                    note = ET.SubElement(meas, "note")
                    if m is None:
                        ET.SubElement(note, "rest")
                    else:
                        st, al_ = STEPS[int(m) % 12]
                        p_ = ET.SubElement(note, "pitch")
                        ET.SubElement(p_, "step").text = st
                        if al_:
                            ET.SubElement(p_, "alter").text = str(al_)
                        ET.SubElement(p_, "octave").text = str(int(m) // 12 - 1)
                    ET.SubElement(note, "duration").text = str(v)
                    stop_tie = m is not None and not (first and j == 0)
                    start_tie = m is not None and (rem - v > 0)
                    if stop_tie:
                        ET.SubElement(note, "tie", type="stop")
                    if start_tie:
                        ET.SubElement(note, "tie", type="start")
                    ET.SubElement(note, "voice").text = "1"
                    tname, dot = type_map[v]
                    ET.SubElement(note, "type").text = tname
                    if dot:
                        ET.SubElement(note, "dot")
                    if stop_tie or start_tie:
                        nt = ET.SubElement(note, "notations")
                        if stop_tie:
                            ET.SubElement(nt, "tied", type="stop")
                        if start_tie:
                            ET.SubElement(nt, "tied", type="start")
                    rem -= v
                    pos += v
                first = False

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(root, space=" ")
    ET.ElementTree(root).write(out, encoding="utf-8", xml_declaration=True)
    for part in ET.parse(out).getroot().findall("part"):
        assert sum(int(n_.findtext("duration") or 0) for n_ in part.iter("note")) == nbar * bar
    return out


def render_musicxml_with_musescore(
    musicxml_path: str | Path,
    output_path: str | Path,
    musescore_bin: Optional[str] = None,
    dpi: int = 300,
) -> Optional[Path]:
    """Engrave a MusicXML score to PNG/PDF/SVG using MuseScore CLI (supports headless Linux via ``QT_QPA_PLATFORM=offscreen``).

    Looks up the binary via ``musescore_bin``, ``$MUSESCORE_BIN``, or ``PATH`` (``mscore``, ``mscore4``,
    ``musescore``, ``musescore4``). When exporting PNG, MuseScore appends ``-1`` to the stem; this helper
    returns the actual written page path automatically.
    """
    import os
    exe = (
        musescore_bin
        or os.environ.get("MUSESCORE_BIN")
        or shutil.which("mscore")
        or shutil.which("mscore4")
        or shutil.which("musescore")
        or shutil.which("musescore4")
    )
    if exe is None:
        return None
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    cmd = [str(exe), "-r", str(int(dpi)), "-o", str(out), str(musicxml_path)]
    subprocess.run(cmd, check=True, env=env)
    if out.exists():
        return out
    page1 = out.with_name(f"{out.stem}-1{out.suffix}")
    return page1 if page1.exists() else out
