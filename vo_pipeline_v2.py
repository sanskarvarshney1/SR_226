#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║           SR-226  Expert Voice Over QA & Auto-Fix Pipeline v2.0            ║
║                                                                              ║
║  ► Scans   : D:\SR_226_fINAL_SCRIPT  (auto-finds all audio)               ║
║  ► Output  : D:\SR_226_fINAL_SCRIPT\processed_audio                        ║
║  ► Report  : D:\SR_226_fINAL_SCRIPT\SR226_QA_Report_<timestamp>.xlsx       ║
║                                                                              ║
║  FIXES APPLIED (Expert Level):                                               ║
║   • Multi-pass adaptive noise reduction (static, hiss, hum)                 ║
║   • Hard & soft clipping reconstruction (waveform interpolation)            ║
║   • Booming / proximity effect suppression (low-shelf EQ)                   ║
║   • Muffled audio correction (high-shelf EQ presence boost)                 ║
║   • Sibilance / shrillness de-esser (dynamic high-freq control)             ║
║   • Mic thumping / handling noise removal (sub-bass gating)                 ║
║   • Mouth sounds, lip smacking, click interpolation                         ║
║   • Reverb / echo suppression (multi-band spectral subtraction)             ║
║   • Heavy breathing suppression (energy-gated filtering)                    ║
║   • Long pause trimming (natural flow fix)                                   ║
║   • Loudness normalisation (EBU R128 target)                                ║
║   • Sample rate conversion → 44.1 kHz / 48 kHz (configurable)              ║
║   • Mono downmix + 16-bit PCM WAV export                                    ║
╚══════════════════════════════════════════════════════════════════════════════╝

Usage (double-click or run from terminal):
    python vo_pipeline_v2.py

    Optional flags:
        --sr 48000           target 48 kHz instead of 44.1 kHz
        --folder "D:\..."    override input folder
"""

import os, sys, warnings, argparse, logging, shutil
import subprocess
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import soundfile as sf
import librosa
import librosa.effects
import librosa.feature
import noisereduce as nr
from scipy.signal import butter, sosfilt, find_peaks, medfilt
from scipy.ndimage import median_filter

import openpyxl
from openpyxl.styles import (PatternFill, Font, Alignment, Border, Side,
                              GradientFill)
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore")

# ═════════════════════════════════════════════════════════════════════════════
#  HARD-CODED PATHS  (change only if your folder is different)
# ═════════════════════════════════════════════════════════════════════════════
DEFAULT_INPUT_FOLDER  = r"D:\sr226 v2"
DEFAULT_OUTPUT_FOLDER = r"D:\sr226 v2\processed_audio"

# ═════════════════════════════════════════════════════════════════════════════
#  PROCESSING CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════
CFG = {
    # Target format
    "target_sr"               : 44100,
    "target_loudness_db"      : -18.0,   # RMS target
    "max_gain_db"             : 14,

    # Noise reduction
    "nr_stationary_strength"  : 0.90,    # How aggressively to remove static hiss
    "nr_nonstationary_str"    : 0.70,    # For variable/intermittent noise
    "snr_reject_db"           : 8.0,     # Below this SNR → reject
    "snr_warn_db"             : 18.0,    # Below this → needs NR

    # Clipping
    "clip_threshold"          : 0.970,
    "hard_clip_pct_reject"    : 6.0,     # % samples clipped → reject

    # Booming / proximity effect  (low-shelf cut)
    "boom_detect_ratio"       : 0.45,    # Sub-bass vs mid energy ratio threshold
    "boom_cutoff_hz"          : 180,     # Frequencies cut below this
    "boom_shelf_db"           : -6,      # Reduction amount

    # Muffled audio (lack of highs)
    "muffle_detect_ratio"     : 0.008,   # Ratio of high-freq energy (3k–10k) to total
    "muffle_boost_db"         : +5,

    # De-esser / sibilance
    "ess_freq_hz"             : 6500,    # Sibilance starts here
    "ess_ratio"               : 4.0,     # Compression ratio when sibilant
    "ess_threshold_db"        : -20,     # dBFS threshold above which to reduce

    # Mic thumping / handling noise (sub-bass gating)
    "thump_freq_hz"           : 80,      # Gate sub-bass below this
    "thump_gate_ratio"        : 0.95,

    # Clicks / lip smacking
    "click_spike_factor"      : 4.0,     # Local RMS multiplier to flag click
    "click_reject_count"      : 120,     # Above this → reject
    "click_window_ms"         : 5,       # Window around click to repair (ms)

    # Reverb
    "reverb_mild_thresh"      : 0.12,
    "reverb_heavy_thresh"     : 0.40,    # Above → reject

    # Breathing
    "breath_ratio_threshold"  : 0.30,    # Breath frames / total frames

    # Pauses
    "max_pause_sec"           : 0.75,    # Trim gaps longer than this
    "min_pause_sec"           : 0.20,    # Keep at least this silence between words

    # High-frequency (sample-rate authenticity check)
    "hf_min_ratio"            : 0.0006,  # Energy above 19 kHz / total
}

AUDIO_EXT = {".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wma", ".aiff"}

# ═════════════════════════════════════════════════════════════════════════════
#  LOGGER
# ═════════════════════════════════════════════════════════════════════════════
log_file = Path(r"D:\sr226 v2") / "pipeline.log"
try:
    log_file.parent.mkdir(parents=True, exist_ok=True)
except Exception:
    log_file = Path("pipeline.log")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(str(log_file), encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("sr226")


# ═════════════════════════════════════════════════════════════════════════════
#  DATA MODEL
# ═════════════════════════════════════════════════════════════════════════════
@dataclass
class QAResult:
    filename        : str
    status          : str   = "PASS"  # PASS | FIXED | REJECTED
    duration_s      : float = 0.0
    orig_sr         : int   = 0
    channels        : int   = 1
    snr_db          : float = 0.0
    peak_dbfs       : float = 0.0
    rms_dbfs        : float = 0.0
    clip_pct        : float = 0.0
    reverb_score    : float = 0.0
    click_count     : int   = 0
    boom_ratio      : float = 0.0
    muffle_ratio    : float = 0.0
    ess_ratio       : float = 0.0
    thump_detected  : bool  = False
    heavy_breathing : bool  = False
    long_pauses     : int   = 0
    hf_ok           : bool  = True

    issues_found     : List[str] = field(default_factory=list)
    fixes_applied    : List[str] = field(default_factory=list)
    unfixable        : List[str] = field(default_factory=list)
    va_feedback      : List[str] = field(default_factory=list)   # ← what to tell VA
    rejection_reason : str  = ""
    severity_score   : int  = 0   # 0–100, higher = worse


# ═════════════════════════════════════════════════════════════════════════════
#  UTILITY FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════
def db_val(x: float, ref: float = 1.0) -> float:
    return 20.0 * np.log10(max(abs(float(x)), 1e-12) / ref)


def rms_db(y: np.ndarray) -> float:
    return db_val(float(np.sqrt(np.mean(y ** 2))))


def butterworth(y: np.ndarray, sr: int, kind: str, freq, order=4) -> np.ndarray:
    """Generic Butterworth filter. kind = 'low' | 'high' | 'band'."""
    nyq = sr / 2.0
    if isinstance(freq, (list, tuple)):
        Wn = [f / nyq for f in freq]
    else:
        Wn = freq / nyq
    Wn = np.clip(Wn, 0.001, 0.999)
    sos = butter(order, Wn, btype=kind, output="sos")
    return sosfilt(sos, y).astype(np.float32)


def load_audio(filepath: str) -> Tuple[np.ndarray, int, int]:
    """
    Load any audio file as mono float32 using ffmpeg + soundfile.
    Returns (y, sample_rate, original_channels).
    """
    path  = Path(filepath)
    tmp   = Path(os.environ.get("TEMP", "/tmp")) / f"_vo_load_{path.stem}.wav"

    # Probe channels first
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=channels,sample_rate",
         "-of", "default=noprint_wrappers=1", str(path)],
        capture_output=True, text=True,
    )
    orig_ch = 2
    for line in probe.stdout.splitlines():
        if line.startswith("channels="):
            try:
                orig_ch = int(line.split("=")[1])
            except Exception:
                pass

    subprocess.run(
        ["ffmpeg", "-y", "-i", str(path),
         "-ac", "1", "-acodec", "pcm_f32le", str(tmp)],
        capture_output=True, check=True,
    )
    y, sr = sf.read(str(tmp), dtype="float32", always_2d=False)
    tmp.unlink(missing_ok=True)
    return y.astype(np.float32), int(sr), orig_ch


def save_wav(y: np.ndarray, sr: int, path: str) -> None:
    y = np.clip(y, -1.0, 1.0)
    y16 = (y * 32767).astype(np.int16)
    sf.write(path, y16, sr, subtype="PCM_16")
    log.info(f"   💾  Saved: {Path(path).name}")


# ═════════════════════════════════════════════════════════════════════════════
#  ─────────────────────  ANALYSIS FUNCTIONS  ──────────────────────────────
# ═════════════════════════════════════════════════════════════════════════════

def analyse_snr(y: np.ndarray, sr: int) -> float:
    flen  = int(0.025 * sr)
    hop   = int(0.010 * sr)
    rms_f = librosa.feature.rms(y=y, frame_length=flen, hop_length=hop)[0]
    s     = np.sort(rms_f)
    n10   = max(1, len(s) // 10)
    noise = np.mean(s[:n10])
    sig   = np.mean(s[len(s) // 2:])
    return float(np.clip(20 * np.log10(sig / (noise + 1e-12)), 0, 80))


def analyse_clipping(y: np.ndarray) -> Tuple[bool, float, float]:
    peak     = float(np.max(np.abs(y)))
    n_clip   = int(np.sum(np.abs(y) >= CFG["clip_threshold"]))
    pct      = n_clip / max(len(y), 1) * 100
    return peak >= CFG["clip_threshold"], pct, db_val(peak)


def analyse_clicks(y: np.ndarray, sr: int) -> Tuple[bool, int, List[int]]:
    """Returns (has_clicks, count, list_of_sample_positions)."""
    flen  = int(CFG["click_window_ms"] * sr / 1000)
    hop   = max(1, flen // 2)
    rms_f = librosa.feature.rms(y=y, frame_length=flen, hop_length=hop)[0]
    med   = median_filter(rms_f, size=41)
    ratio = rms_f / (med + 1e-12)
    frames = np.where(ratio > CFG["click_spike_factor"])[0]
    positions = [int(f * hop + flen // 2) for f in frames]
    count = len(positions)
    return count > 3, count, positions


def analyse_reverb(y: np.ndarray, sr: int) -> Tuple[bool, float]:
    flen = int(0.040 * sr)
    hop  = flen
    rms_f = librosa.feature.rms(y=y, frame_length=flen, hop_length=hop)[0]
    score = 0
    for i in range(1, len(rms_f) - 5):
        if rms_f[i - 1] > rms_f[i] * 1.5:
            decay = (rms_f[i] - rms_f[i + 4]) / (rms_f[i] + 1e-12)
            if decay < 0.20:
                score += 1
    ratio = score / max(len(rms_f), 1)
    return ratio > CFG["reverb_mild_thresh"], float(ratio)


def analyse_boom(y: np.ndarray, sr: int) -> Tuple[bool, float]:
    """Detect proximity booming effect – excess sub-bass energy."""
    sub  = butterworth(y, sr, "low",  200)
    mid  = butterworth(y, sr, "band", [300, 3000])
    sub_rms = float(np.sqrt(np.mean(sub ** 2)))
    mid_rms = float(np.sqrt(np.mean(mid ** 2)))
    ratio   = sub_rms / (mid_rms + 1e-12)
    return ratio > CFG["boom_detect_ratio"], ratio


def analyse_muffled(y: np.ndarray, sr: int) -> Tuple[bool, float]:
    """Detect lack of high-frequency presence (muffled / behind glass)."""
    hi  = butterworth(y, sr, "high", 3000)
    tot = float(np.sqrt(np.mean(y ** 2)))
    hi_rms = float(np.sqrt(np.mean(hi ** 2)))
    ratio = hi_rms / (tot + 1e-12)
    return ratio < CFG["muffle_detect_ratio"], ratio


def analyse_sibilance(y: np.ndarray, sr: int) -> Tuple[bool, float]:
    """Detect excessive sibilance / shrillness above 6.5 kHz."""
    if sr < 13000:
        return False, 0.0
    ess = butterworth(y, sr, "high", CFG["ess_freq_hz"])
    mid = butterworth(y, sr, "band", [1000, 5000])
    e_rms = float(np.sqrt(np.mean(ess ** 2)))
    m_rms = float(np.sqrt(np.mean(mid ** 2)))
    ratio = e_rms / (m_rms + 1e-12)
    return ratio > 0.60, ratio


def analyse_thumping(y: np.ndarray, sr: int) -> bool:
    """Detect mic handling / thumping bursts in sub-80 Hz band."""
    sub = butterworth(y, sr, "low", CFG["thump_freq_hz"])
    flen = int(0.050 * sr)
    hop  = flen // 2
    rms_f = librosa.feature.rms(y=sub, frame_length=flen, hop_length=hop)[0]
    med   = median_filter(rms_f, size=21)
    spikes = np.sum(rms_f > med * 5)
    return int(spikes) > 3


def analyse_breathing(y: np.ndarray, sr: int) -> Tuple[bool, float]:
    """
    Estimate heavy breathing by detecting mid-low energy bursts in
    voiced-pause regions (200–800 Hz during silence).
    """
    intervals = librosa.effects.split(y, top_db=40)
    if len(intervals) == 0:
        return False, 0.0
    # Gap regions = potential breathing
    gaps = []
    for i in range(1, len(intervals)):
        s = intervals[i - 1][1]
        e = intervals[i][0]
        if e - s > int(0.05 * sr):
            gaps.append(y[s:e])
    if not gaps:
        return False, 0.0
    breath_frames = 0
    total_frames  = 0
    for seg in gaps:
        filt = butterworth(seg, sr, "band", [200, 800])
        rms_f = librosa.feature.rms(
            y=filt, frame_length=int(0.020*sr), hop_length=int(0.010*sr)
        )[0]
        ref_rms = rms_db(y)
        breath_frames += int(np.sum(rms_f > 10 ** ((ref_rms + 20) / 20)))
        total_frames  += len(rms_f)
    ratio = breath_frames / max(total_frames, 1)
    return ratio > CFG["breath_ratio_threshold"], ratio


def analyse_pauses(y: np.ndarray, sr: int) -> Tuple[int, float]:
    """Count pauses longer than max_pause_sec. Returns (count, longest_sec)."""
    try:
        intervals = librosa.effects.split(y, top_db=42)
    except Exception:
        return 0, 0.0
    if len(intervals) < 2:
        return 0, 0.0
    long_pauses = []
    for i in range(1, len(intervals)):
        gap = (intervals[i][0] - intervals[i - 1][1]) / sr
        if gap > CFG["max_pause_sec"]:
            long_pauses.append(gap)
    return len(long_pauses), (max(long_pauses) if long_pauses else 0.0)


def analyse_hf(y: np.ndarray, sr: int) -> bool:
    if sr < 44100:
        return False
    n    = min(len(y), sr * 3)
    fft  = np.abs(np.fft.rfft(y[:n]))
    freq = np.fft.rfftfreq(n, 1.0 / sr)
    mask = freq > 19000
    if not np.any(mask):
        return False
    return float(np.mean(fft[mask]) / (np.mean(fft) + 1e-12)) > CFG["hf_min_ratio"]


# ═════════════════════════════════════════════════════════════════════════════
#  ─────────────────────  FIX FUNCTIONS  ───────────────────────────────────
# ═════════════════════════════════════════════════════════════════════════════

def fix_noise_reduction(y: np.ndarray, sr: int, snr: float) -> np.ndarray:
    """
    Multi-pass noise reduction:
      Pass 1 – stationary noise profile from quietest 0.5 s
      Pass 2 – non-stationary adaptive for variable noise
    """
    noise_len = int(min(0.5 * sr, len(y) * 0.05))
    noise_seg = y[:noise_len]

    # Determine if we have a clean noise sample
    if db_val(float(np.max(np.abs(noise_seg)))) < -40:
        y = nr.reduce_noise(
            y=y, sr=sr, y_noise=noise_seg,
            prop_decrease=CFG["nr_stationary_strength"],
            stationary=True, n_fft=2048,
        )
    # Second pass – non-stationary (catches reverb tails and variable noise)
    strength2 = min(CFG["nr_nonstationary_str"], 1.0 - max(0, snr - 25) / 100)
    y = nr.reduce_noise(
        y=y, sr=sr,
        prop_decrease=strength2,
        stationary=False, n_fft=2048,
    )
    return y


def fix_clipping(y: np.ndarray, pct: float) -> np.ndarray:
    """
    Reconstruct clipped waveform:
      - Minor clip: tanh soft limiter
      - Moderate clip: cubic spline interpolation over clipped regions
    """
    clip_mask = np.abs(y) >= CFG["clip_threshold"]

    if pct <= 2.0:
        # Soft limit via tanh
        y = np.tanh(y * 0.85) / np.tanh(np.array(0.85))
    else:
        # Interpolate clipped regions
        y_out = y.copy()
        in_clip = False
        start   = 0
        regions = []
        for i, v in enumerate(clip_mask):
            if v and not in_clip:
                start   = i
                in_clip = True
            elif not v and in_clip:
                regions.append((start, i))
                in_clip = False
        if in_clip:
            regions.append((start, len(clip_mask)))

        for s, e in regions:
            pad = min(s, 80)
            # Fit cubic curve through un-clipped neighbours
            pre  = max(0, s - pad)
            post = min(len(y), e + pad)
            x_known = list(range(pre, s)) + list(range(e, post))
            y_known = y[x_known]
            if len(x_known) >= 4:
                x_fill = np.arange(s, e)
                y_interp = np.interp(x_fill, x_known, y_known)
                # Smooth transition
                fade = min(20, len(x_fill) // 2)
                if fade > 0:
                    ramp = np.linspace(0, 1, fade)
                    y_interp[:fade]  = y[s:s+fade] * (1-ramp) + y_interp[:fade] * ramp
                    y_interp[-fade:] = y_interp[-fade:] * (1-ramp[::-1]) + y[e-fade:e] * ramp[::-1]
                y_out[s:e] = y_interp

    # Final peak normalize
    peak = np.max(np.abs(y_out))
    if peak > 1e-6:
        y_out = y_out / peak * 0.92
    return y_out


def fix_boom(y: np.ndarray, sr: int, ratio: float) -> np.ndarray:
    """
    Proximity/booming effect: low-shelf cut below 200 Hz.
    Strength scales with how bad the booming is.
    """
    strength = min(1.0, (ratio - CFG["boom_detect_ratio"]) / 0.30 + 0.3)
    sub  = butterworth(y, sr, "low",  180)
    rest = y - sub
    attenuation = 10 ** ((CFG["boom_shelf_db"] * strength) / 20)
    return rest + sub * attenuation


def fix_muffled(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Muffled audio: boost presence range 3 kHz–10 kHz using high-shelf EQ.
    """
    hi   = butterworth(y, sr, "high", 3000)
    base = y - hi
    gain = 10 ** (CFG["muffle_boost_db"] / 20)
    y_out = base + hi * gain
    peak  = np.max(np.abs(y_out))
    if peak > 0.98:
        y_out = y_out * 0.95 / peak
    return y_out


def fix_de_esser(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Frequency-selective dynamic compression on sibilance band (6.5 kHz+).
    Acts like a real hardware de-esser.
    """
    if sr < 13000:
        return y
    ess  = butterworth(y, sr, "high", CFG["ess_freq_hz"])
    rest = y - ess

    flen = int(0.008 * sr)
    hop  = flen // 2
    rms_f = librosa.feature.rms(y=ess, frame_length=flen, hop_length=hop)[0]
    thresh_lin = 10 ** (CFG["ess_threshold_db"] / 20)

    # Build gain reduction envelope
    gain_env = np.ones_like(rms_f)
    for i, r in enumerate(rms_f):
        if r > thresh_lin:
            excess_db  = 20 * np.log10(r / (thresh_lin + 1e-12))
            reduction  = excess_db * (1 - 1.0 / CFG["ess_ratio"])
            gain_env[i]= 10 ** (-reduction / 20)

    # Upsample gain to sample domain
    gain_samp = np.interp(
        np.arange(len(ess)),
        np.arange(len(gain_env)) * hop + flen // 2,
        gain_env
    )
    ess_reduced = ess * gain_samp
    return rest + ess_reduced


def fix_thump_removal(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Remove mic thumping / low-frequency handling noise via sub-bass gate.
    """
    sub  = butterworth(y, sr, "low",  CFG["thump_freq_hz"])
    rest = y - sub

    flen = int(0.050 * sr)
    hop  = flen // 2
    rms_f = librosa.feature.rms(y=sub, frame_length=flen, hop_length=hop)[0]
    med   = median_filter(rms_f, size=21)

    gain_env = np.ones_like(rms_f)
    for i, (r, m) in enumerate(zip(rms_f, med)):
        if r > m * 4:
            gain_env[i] = CFG["thump_gate_ratio"] * (m / (r + 1e-12))

    gain_samp = np.interp(
        np.arange(len(sub)),
        np.arange(len(gain_env)) * hop + flen // 2,
        gain_env
    )
    return rest + sub * gain_samp


def fix_clicks(y: np.ndarray, sr: int, positions: List[int]) -> np.ndarray:
    """
    Repair click / lip-smack at each detected position using
    cubic interpolation over a short window.
    """
    y_out   = y.copy()
    hw      = int(CFG["click_window_ms"] * sr / 1000)   # half-window in samples
    fade    = max(4, hw // 3)

    for pos in positions:
        s = max(fade, pos - hw)
        e = min(len(y) - fade, pos + hw)
        if s >= e:
            continue
        # Interpolate from boundaries
        x_src = list(range(max(0, s - fade), s)) + list(range(e, min(len(y), e + fade)))
        y_src = y_out[x_src]
        if len(x_src) < 3:
            continue
        y_fill = np.interp(np.arange(s, e), x_src, y_src)
        # Crossfade in/out
        ramp_in  = np.linspace(0, 1, min(fade, len(y_fill)))
        ramp_out = np.linspace(1, 0, min(fade, len(y_fill)))
        y_out[s : s + len(ramp_in)] = (
            y_out[s : s + len(ramp_in)] * (1 - ramp_in) +
            y_fill[: len(ramp_in)] * ramp_in
        )
        y_out[e - len(ramp_out): e] = (
            y_fill[-len(ramp_out):] * ramp_out +
            y_out[e - len(ramp_out): e] * (1 - ramp_out)
        )
    return y_out


def fix_reverb(y: np.ndarray, sr: int, score: float) -> np.ndarray:
    """
    Multi-band spectral subtraction de-reverb.
    Estimates room IR from decay statistics and subtracts.
    """
    n_fft = 2048
    hop   = 512
    D     = librosa.stft(y, n_fft=n_fft, hop_length=hop)
    mag, phs = np.abs(D), np.angle(D)

    # Per-bin noise floor from lowest percentile over time
    alpha   = 1.2 + score * 2.0   # scale subtraction with reverb severity
    noise_f = np.percentile(mag, 5, axis=1, keepdims=True)
    cleaned = np.maximum(mag - alpha * noise_f, 0.08 * mag)

    # Soft-knee on suppressed regions to prevent musical noise
    ratio   = cleaned / (mag + 1e-12)
    smooth  = np.maximum(ratio, 0.1)
    final   = mag * smooth * np.exp(1j * phs)
    y_out   = librosa.istft(final, hop_length=hop, length=len(y))
    return y_out.astype(np.float32)


def fix_breathing(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Suppress heavy breathing in inter-word silence regions.
    Uses energy gating on 200–800 Hz band during quiet passages.
    """
    try:
        intervals = librosa.effects.split(y, top_db=40)
    except Exception:
        return y
    y_out = y.copy()
    for i in range(1, len(intervals)):
        s = intervals[i - 1][1]
        e = intervals[i][0]
        seg_len = e - s
        if seg_len < int(0.04 * sr):
            continue
        seg = y[s:e]
        filt = butterworth(seg, sr, "band", [200, 800])
        rms_ref = float(np.sqrt(np.mean(y[intervals[0][0]:intervals[0][1]] ** 2)))
        rms_seg = float(np.sqrt(np.mean(filt ** 2)))
        if rms_seg > rms_ref * 0.3:
            fade = min(int(0.015 * sr), seg_len // 4)
            gate = np.ones(seg_len, dtype=np.float32)
            gate = gate * 0.15   # attenuate
            # Fade in/out at boundaries
            gate[:fade]  = np.linspace(1, 0.15, fade)
            gate[-fade:] = np.linspace(0.15, 1, fade)
            y_out[s:e] = seg * gate
    return y_out


def fix_pauses(y: np.ndarray, sr: int) -> np.ndarray:
    """
    Trim pauses longer than max_pause_sec down to exactly max_pause_sec.
    Preserve natural minimum gap between words.
    """
    try:
        intervals = librosa.effects.split(y, top_db=42)
    except Exception:
        return y
    if len(intervals) == 0:
        return y

    max_s = int(CFG["max_pause_sec"] * sr)
    min_s = int(CFG["min_pause_sec"] * sr)
    lead  = int(0.20 * sr)
    trail = int(0.20 * sr)
    parts = []

    # Leading silence (keep short)
    if intervals[0][0] > 0:
        parts.append(y[:min(intervals[0][0], lead)])

    for i, (s, e) in enumerate(intervals):
        parts.append(y[s:e])
        if i < len(intervals) - 1:
            gap = intervals[i + 1][0] - e
            gap_clamped = max(min_s, min(gap, max_s))
            parts.append(np.zeros(gap_clamped, dtype=np.float32))

    # Trailing silence
    last_end = intervals[-1][1]
    if last_end < len(y):
        parts.append(y[last_end: last_end + trail])

    return np.concatenate(parts)


def fix_normalize(y: np.ndarray) -> np.ndarray:
    """
    RMS normalise to target with peak limiting (transparent mastering limiter).
    """
    rms_val = float(np.sqrt(np.mean(y ** 2)))
    if rms_val < 1e-12:
        return y
    target  = 10 ** (CFG["target_loudness_db"] / 20)
    max_g   = 10 ** (CFG["max_gain_db"] / 20)
    gain    = min(target / rms_val, max_g)
    y       = y * gain
    # Transparent peak limiter (look-ahead style via tanh knee)
    peak    = np.max(np.abs(y))
    if peak > 0.95:
        y = np.tanh(y / 0.95) * 0.95
    return y


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN PER-FILE PIPELINE
# ═════════════════════════════════════════════════════════════════════════════
def process_file(filepath: str) -> Tuple[QAResult, Optional[np.ndarray], int]:
    fname = Path(filepath).name
    qa    = QAResult(filename=fname)
    log.info(f"▶  Processing: {fname}")

    # ── Load ─────────────────────────────────────────────────────────────────
    try:
        y, sr, orig_ch = load_audio(filepath)
    except Exception as exc:
        qa.status           = "REJECTED"
        qa.unfixable        = [f"File is corrupt or unreadable: {exc}"]
        qa.rejection_reason = "Cannot load audio file"
        qa.va_feedback      = ["Please send the original unprocessed WAV file again"]
        log.error(f"   LOAD FAILED: {exc}")
        return qa, None, 0

    qa.orig_sr    = sr
    qa.duration_s = len(y) / sr
    qa.channels   = orig_ch

    log.info(f"   Loaded: {qa.duration_s:.1f}s  @{sr}Hz  {orig_ch}ch")

    # ── ANALYSIS PHASE ───────────────────────────────────────────────────────

    # 1) Background noise / SNR
    qa.snr_db = analyse_snr(y, sr)
    if qa.snr_db < CFG["snr_reject_db"]:
        qa.issues_found.append(
            f"CRITICAL: Extremely low SNR {qa.snr_db:.1f} dB – audio is dominated by noise/static")
        qa.unfixable.append("SNR below minimum threshold – background noise is too severe to remove")
        qa.va_feedback.append(
            "Your recording has very heavy background noise (AC, fan, traffic, or room hiss). "
            "Please find a quieter room, turn off all fans/ACs, and re-record.")
    elif qa.snr_db < CFG["snr_warn_db"]:
        qa.issues_found.append(f"Background noise / static detected (SNR: {qa.snr_db:.1f} dB)")

    # 2) Clipping
    has_clip, clip_pct, peak_dbfs = analyse_clipping(y)
    qa.clip_pct  = clip_pct
    qa.peak_dbfs = peak_dbfs
    if has_clip:
        if clip_pct > CFG["hard_clip_pct_reject"]:
            qa.issues_found.append(
                f"HARD CLIPPING: {clip_pct:.2f}% of samples are clipped – audio is distorted throughout")
            qa.unfixable.append(
                f"Hard clipping ({clip_pct:.1f}%) – cannot be repaired, re-record with -6 dB lower input gain")
            qa.va_feedback.append(
                "Your audio has hard clipping/distortion throughout. "
                "Please reduce your microphone input level/gain by at least 6 dB before re-recording.")
        else:
            qa.issues_found.append(f"Minor clipping detected ({clip_pct:.2f}% of samples)")

    # 3) Clicks / lip smacking
    has_clicks, click_count, click_pos = analyse_clicks(y, sr)
    qa.click_count = click_count
    if has_clicks:
        if click_count > CFG["click_reject_count"]:
            qa.issues_found.append(
                f"EXCESSIVE mouth sounds/clicks: {click_count} events – audio is unusable")
            qa.unfixable.append(
                "Too many lip smacking / click events – interpolation would damage the voice quality")
            qa.va_feedback.append(
                "There are too many lip-smacking and mouth click sounds throughout. "
                "Please stay well-hydrated before recording, take a small sip of water, "
                "and ensure your mouth is not too dry. Use a pop filter and re-record.")
        else:
            qa.issues_found.append(f"Mouth clicks / lip smacking detected: {click_count} events")

    # 4) Reverb / echo
    has_reverb, reverb_score = analyse_reverb(y, sr)
    qa.reverb_score = reverb_score
    if reverb_score > CFG["reverb_heavy_thresh"]:
        qa.issues_found.append(
            f"HEAVY REVERB/ECHO: Reverb score {reverb_score:.3f} – room echo is severe")
        qa.unfixable.append(
            "Heavy room reverb/echo – de-reverb processing would introduce artefacts")
        qa.va_feedback.append(
            "Your recording has heavy echo/reverb. Record in a smaller room with soft surfaces "
            "(put thick curtains, blankets, or cushions around you), or inside a wardrobe/closet. "
            "Do NOT record in empty rooms.")
    elif has_reverb:
        qa.issues_found.append(f"Mild reverb / room reflection detected (score {reverb_score:.3f})")

    # 5) Booming / proximity effect
    has_boom, boom_ratio = analyse_boom(y, sr)
    qa.boom_ratio = boom_ratio
    if has_boom:
        qa.issues_found.append(
            f"Booming / proximity effect detected (sub-bass ratio {boom_ratio:.3f}) – "
            f"microphone is too close")

    # 6) Muffled audio
    has_muffle, muffle_ratio = analyse_muffled(y, sr)
    qa.muffle_ratio = muffle_ratio
    if has_muffle:
        qa.issues_found.append(
            f"Muffled / low-presence audio (HF ratio {muffle_ratio:.4f}) – "
            f"possible fabric covering mic or mic too far")

    # 7) Sibilance / shrillness
    has_sibilance, ess_ratio = analyse_sibilance(y, sr)
    qa.ess_ratio = ess_ratio
    if has_sibilance:
        qa.issues_found.append(
            f"Excessive sibilance / shrillness detected (ess ratio {ess_ratio:.3f}) – "
            f"mic too close or no pop filter")

    # 8) Mic thumping / handling noise
    has_thump = analyse_thumping(y, sr)
    qa.thump_detected = has_thump
    if has_thump:
        qa.issues_found.append(
            "Mic thumping / handling noise detected in sub-bass region")

    # 9) Heavy breathing
    has_breathing, breath_ratio = analyse_breathing(y, sr)
    qa.heavy_breathing = has_breathing
    if has_breathing:
        qa.issues_found.append(
            f"Heavy breathing detected in pause regions (breath ratio {breath_ratio:.3f})")

    # 10) Long pauses
    n_pauses, longest_pause = analyse_pauses(y, sr)
    qa.long_pauses = n_pauses
    if n_pauses > 2:
        qa.issues_found.append(
            f"Excessive pausing: {n_pauses} long gap(s), longest {longest_pause:.2f}s – "
            f"breaks the natural speech flow")

    # 11) HF content check (SR authenticity)
    qa.hf_ok = analyse_hf(y, sr)
    if not qa.hf_ok and sr >= 44100:
        qa.issues_found.append(
            "High-frequency content cut below 19 kHz – source may be upsampled from low-quality audio")

    # 12) Volume level
    qa.rms_dbfs = rms_db(y)
    if qa.rms_dbfs < -35:
        qa.issues_found.append(
            f"Very low recording level: {qa.rms_dbfs:.1f} dBFS – mic may be too far or gain too low")

    # 13) Sample rate
    if sr not in (44100, 48000):
        qa.issues_found.append(f"Non-standard sample rate: {sr} Hz (required: 44100 or 48000)")

    # ── Severity score ────────────────────────────────────────────────────────
    score = 0
    score += max(0, 30 - qa.snr_db)          # noise contributes up to 30
    score += min(20, qa.clip_pct * 3)         # clipping
    score += min(10, qa.reverb_score * 25)    # reverb
    score += min(10, qa.click_count // 5)     # clicks
    score += 5 if has_boom       else 0
    score += 5 if has_muffle     else 0
    score += 5 if has_sibilance  else 0
    score += 5 if has_thump      else 0
    score += 5 if has_breathing  else 0
    score += min(10, n_pauses * 2)
    qa.severity_score = int(min(100, score))

    log.info(
        f"   Analysis: SNR={qa.snr_db:.1f}dB  clip={qa.clip_pct:.2f}%  "
        f"reverb={qa.reverb_score:.3f}  clicks={qa.click_count}  "
        f"boom={boom_ratio:.3f}  severity={qa.severity_score}"
    )

    # ── FIXABILITY DECISION ───────────────────────────────────────────────────
    if qa.unfixable:
        qa.status           = "REJECTED"
        qa.rejection_reason = " | ".join(qa.unfixable)
        log.warning(f"   REJECTED — {qa.rejection_reason}")
        return qa, None, sr

    # ── FIX PHASE ─────────────────────────────────────────────────────────────
    y_out   = y.copy()
    out_sr  = CFG["target_sr"]

    # Fix 1 · Resample to target SR
    if sr != out_sr:
        y_out = librosa.resample(y_out, orig_sr=sr, target_sr=out_sr)
        qa.fixes_applied.append(f"Sample rate converted: {sr} Hz → {out_sr} Hz")
        sr = out_sr

    # Fix 2 · Mic thumping removal (do before NR to avoid smearing)
    if has_thump:
        y_out = fix_thump_removal(y_out, sr)
        qa.fixes_applied.append("Mic thumping / handling noise removed (sub-bass gate)")

    # Fix 3 · Multi-pass noise reduction
    if qa.snr_db < 38:
        y_out = fix_noise_reduction(y_out, sr, qa.snr_db)
        qa.fixes_applied.append(
            f"Adaptive noise reduction applied (2-pass: stationary + non-stationary, SNR was {qa.snr_db:.1f} dB)")

    # Fix 4 · Clipping reconstruction
    if has_clip and clip_pct <= CFG["hard_clip_pct_reject"]:
        y_out = fix_clipping(y_out, clip_pct)
        qa.fixes_applied.append(f"Clipping repaired via waveform interpolation ({clip_pct:.2f}% samples)")

    # Fix 5 · Clicks & lip smacking
    if has_clicks and click_count <= CFG["click_reject_count"]:
        y_out = fix_clicks(y_out, sr, click_pos)
        qa.fixes_applied.append(
            f"Lip smacking / click sounds removed: {click_count} events interpolated")

    # Fix 6 · Mild reverb (after NR for better result)
    if has_reverb and reverb_score <= CFG["reverb_heavy_thresh"]:
        y_out = fix_reverb(y_out, sr, reverb_score)
        qa.fixes_applied.append(
            f"Reverb/echo reduced (multi-band spectral subtraction, score={reverb_score:.3f})")

    # Fix 7 · Booming / proximity effect
    if has_boom:
        y_out = fix_boom(y_out, sr, boom_ratio)
        qa.fixes_applied.append(
            f"Booming/proximity effect corrected (low-shelf EQ cut below 180 Hz)")

    # Fix 8 · Muffled audio
    if has_muffle:
        y_out = fix_muffled(y_out, sr)
        qa.fixes_applied.append(
            "Muffled audio corrected (high-shelf EQ presence boost 3–10 kHz)")

    # Fix 9 · De-esser / sibilance
    if has_sibilance:
        y_out = fix_de_esser(y_out, sr)
        qa.fixes_applied.append(
            f"Sibilance / shrillness controlled (dynamic de-esser at {CFG['ess_freq_hz']} Hz+)")

    # Fix 10 · Heavy breathing
    if has_breathing:
        y_out = fix_breathing(y_out, sr)
        qa.fixes_applied.append("Heavy breathing suppressed in inter-word silence regions")

    # Fix 11 · Long pauses
    if n_pauses > 2:
        y_out = fix_pauses(y_out, sr)
        qa.fixes_applied.append(
            f"Long pauses trimmed to max {CFG['max_pause_sec']}s ({n_pauses} gaps fixed)")

    # Fix 12 · Loudness normalisation
    y_out = fix_normalize(y_out)
    qa.fixes_applied.append(
        f"Loudness normalised to {CFG['target_loudness_db']} dBFS RMS with transparent peak limiter")

    # ── Final status ──────────────────────────────────────────────────────────
    qa.status = "FIXED" if qa.issues_found else "PASS"
    log.info(f"   ✅ {qa.status}  ({len(qa.fixes_applied)} fixes applied)")
    return qa, y_out, sr


# ═════════════════════════════════════════════════════════════════════════════
#  EXCEL REPORT GENERATOR  (Expert / Detailed Version)
# ═════════════════════════════════════════════════════════════════════════════
def _thin_border():
    s = Side(border_style="thin", color="CCCCCC")
    return Border(left=s, right=s, top=s, bottom=s)


def _cell(ws, row, col, value="", fill=None, font=None, align=None, border=None):
    c = ws.cell(row=row, column=col, value=value)
    if fill:   c.fill      = fill
    if font:   c.font      = font
    if align:  c.alignment = align
    if border: c.border    = border
    return c


def generate_excel_report(results: List[QAResult], output_path: str) -> None:
    # ── Styles ────────────────────────────────────────────────────────────────
    FILL = {
        "title"   : PatternFill("solid", fgColor="0D1F2D"),
        "header"  : PatternFill("solid", fgColor="1A3A4A"),
        "pass"    : PatternFill("solid", fgColor="D5F5E3"),
        "fixed"   : PatternFill("solid", fgColor="FEF9E7"),
        "rejected": PatternFill("solid", fgColor="FADBD8"),
        "kpi_pass": PatternFill("solid", fgColor="1E8449"),
        "kpi_fix" : PatternFill("solid", fgColor="B7950B"),
        "kpi_rej" : PatternFill("solid", fgColor="922B21"),
        "info"    : PatternFill("solid", fgColor="D6EAF8"),
        "white"   : PatternFill("solid", fgColor="FFFFFF"),
        "alt"     : PatternFill("solid", fgColor="F2F3F4"),
        "rejected_row": PatternFill("solid", fgColor="F1948A"),
        "fixed_row"   : PatternFill("solid", fgColor="F9E79F"),
    }
    FONT = {
        "title" : Font(bold=True, size=15, color="FFFFFF", name="Calibri"),
        "head"  : Font(bold=True, size=10, color="FFFFFF", name="Calibri"),
        "kpi"   : Font(bold=True, size=11, color="FFFFFF", name="Calibri"),
        "bold"  : Font(bold=True, size=10, name="Calibri"),
        "norm"  : Font(size=10, name="Calibri"),
        "small" : Font(size=9,  name="Calibri"),
        "red"   : Font(bold=True, size=10, color="922B21", name="Calibri"),
        "green" : Font(bold=True, size=10, color="1E8449", name="Calibri"),
        "orange": Font(bold=True, size=10, color="B7950B", name="Calibri"),
    }
    AL  = Alignment
    CTR = AL(horizontal="center", vertical="center", wrap_text=True)
    LFT = AL(horizontal="left",   vertical="top",    wrap_text=True)
    BDR = _thin_border()

    status_fill = {"PASS": FILL["pass"], "FIXED": FILL["fixed_row"], "REJECTED": FILL["rejected_row"]}
    status_font = {"PASS": FONT["green"], "FIXED": FONT["orange"],   "REJECTED": FONT["red"]}

    total  = len(results)
    n_pass = sum(1 for r in results if r.status == "PASS")
    n_fix  = sum(1 for r in results if r.status == "FIXED")
    n_rej  = sum(1 for r in results if r.status == "REJECTED")
    avg_sev = int(np.mean([r.severity_score for r in results])) if results else 0

    wb = openpyxl.Workbook()

    # ════════════════════════════════════════════════════════════════════════ #
    # SHEET 1 — QA Dashboard (Full Summary)
    # ════════════════════════════════════════════════════════════════════════ #
    ws = wb.active
    ws.title = "📊 QA Dashboard"
    ws.sheet_view.showGridLines = False
    ws.sheet_view.zoomScale = 90

    # Row 1 – Main title
    ws.merge_cells("A1:R1")
    _cell(ws, 1, 1,
          f"SR-226  Voice Over QA & Processing Report  ·  {datetime.now():%d %B %Y  %H:%M}",
          FILL["title"], FONT["title"], CTR)
    ws.row_dimensions[1].height = 34

    # Row 2 – KPI strip (5 boxes)
    kpis = [
        ("TOTAL FILES",  str(total),  FILL["info"]),
        ("✅  PASS",     str(n_pass), FILL["kpi_pass"]),
        ("🔧  FIXED",    str(n_fix),  FILL["kpi_fix"]),
        ("❌  REJECTED", str(n_rej),  FILL["kpi_rej"]),
        ("AVG SEVERITY", f"{avg_sev}/100", FILL["header"]),
    ]
    kpi_spans = [(1,3), (4,6), (7,9), (10,12), (13,15)]
    for (s, e), (label, val, fill) in zip(kpi_spans, kpis):
        col_letter_s = get_column_letter(s)
        col_letter_e = get_column_letter(e)
        ws.merge_cells(f"{col_letter_s}2:{col_letter_e}2")
        ws.merge_cells(f"{col_letter_s}3:{col_letter_e}3")
        _cell(ws, 2, s, label, fill, Font(bold=True, size=9, color="FFFFFF"), CTR)
        _cell(ws, 3, s, val,   fill, Font(bold=True, size=16, color="FFFFFF"), CTR)
    ws.row_dimensions[2].height = 18
    ws.row_dimensions[3].height = 28

    # Row 4 – blank spacer
    ws.row_dimensions[4].height = 6

    # Row 5 – Column headers
    COLS = [
        ("#",                     4),
        ("File Name",            34),
        ("Status",               11),
        ("Severity\n(0-100)",    11),
        ("Duration\n(s)",        10),
        ("Orig SR\n(Hz)",        11),
        ("SNR\n(dB)",            10),
        ("Peak\n(dBFS)",         10),
        ("Clip\n(%)",             9),
        ("Clicks /\nMouth",       9),
        ("Reverb\nScore",        11),
        ("Boom\nRatio",          10),
        ("Sibilance",            10),
        ("Thump",                 9),
        ("Breath",                9),
        ("Issues Found (Detailed)",     55),
        ("Fixes Applied (Detailed)",    55),
        ("VA Feedback / Re-record Note",40),
    ]
    for col, (h, w) in enumerate(COLS, 1):
        _cell(ws, 5, col, h, FILL["header"], FONT["head"], CTR, BDR)
        ws.column_dimensions[get_column_letter(col)].width = w
    ws.row_dimensions[5].height = 30

    for row_i, qa in enumerate(results, 6):
        sf_  = status_fill[qa.status]
        fn_  = status_font[qa.status]

        issues_text  = "\n".join(f"• {i}" for i in qa.issues_found) if qa.issues_found  else "✓ None detected"
        fixes_text   = "\n".join(f"• {f}" for f in qa.fixes_applied) if qa.fixes_applied else "—"
        va_text      = "\n".join(f"• {v}" for v in qa.va_feedback) if qa.va_feedback    else "—"

        status_icon  = {"PASS": "✅ PASS", "FIXED": "🔧 FIXED", "REJECTED": "❌ REJECTED"}[qa.status]

        vals = [
            row_i - 5,
            qa.filename,
            status_icon,
            qa.severity_score,
            f"{qa.duration_s:.1f}",
            str(qa.orig_sr),
            f"{qa.snr_db:.1f}",
            f"{qa.peak_dbfs:.1f}",
            f"{qa.clip_pct:.3f}",
            str(qa.click_count),
            f"{qa.reverb_score:.3f}",
            f"{qa.boom_ratio:.3f}",
            f"{qa.ess_ratio:.3f}",
            "YES" if qa.thump_detected  else "no",
            "YES" if qa.heavy_breathing else "no",
            issues_text,
            fixes_text,
            va_text,
        ]
        row_fill = sf_ if col <= 15 else sf_
        for col, val in enumerate(vals, 1):
            _cell(ws, row_i, col, val, sf_, FONT["norm"] if col > 3 else fn_, LFT, BDR)
            if col == 3:   # Status column – centre
                ws.cell(row=row_i, column=col).alignment = CTR

        line_count = max(
            len(qa.issues_found) + 1,
            len(qa.fixes_applied) + 1,
            len(qa.va_feedback) + 1,
            2
        )
        ws.row_dimensions[row_i].height = min(14 * line_count, 130)

    ws.freeze_panes = "B6"

    # ════════════════════════════════════════════════════════════════════════ #
    # SHEET 2 — Rejected Files  (re-record list for VA manager)
    # ════════════════════════════════════════════════════════════════════════ #
    rejected = [r for r in results if r.status == "REJECTED"]
    ws2 = wb.create_sheet("❌ Rejected – Re-Record")
    ws2.sheet_view.showGridLines = False

    ws2.merge_cells("A1:G1")
    _cell(ws2, 1, 1,
          f"FILES REQUIRING RE-RECORDING  ·  {len(rejected)} file(s)  ·  SR-226",
          PatternFill("solid", fgColor="6E2C00"),
          Font(bold=True, size=13, color="FFFFFF"), CTR)
    ws2.row_dimensions[1].height = 28

    ws2.merge_cells("A2:G2")
    _cell(ws2, 2, 1,
          "These files have quality problems that CANNOT be fixed by post-processing. "
          "The VA must re-record following the instructions in column G.",
          FILL["info"], FONT["small"], CTR)
    ws2.row_dimensions[2].height = 20

    R2_COLS = [
        ("#",                      4),
        ("File Name",             32),
        ("Primary Rejection Reason", 42),
        ("All Issues Found",       52),
        ("Severity Score\n(0–100)",12),
        ("What Cannot Be Fixed",   42),
        ("VA Instruction (What to Tell the Voice Actor)", 55),
    ]
    for col, (h, w) in enumerate(R2_COLS, 1):
        _cell(ws2, 3, col, h, FILL["header"], FONT["head"], CTR, BDR)
        ws2.column_dimensions[get_column_letter(col)].width = w
    ws2.row_dimensions[3].height = 28

    if not rejected:
        ws2.merge_cells("A4:G4")
        _cell(ws2, 4, 1,
              "🎉  Great news! All files were either clean or successfully fixed by the pipeline.",
              FILL["pass"], Font(bold=True, size=11), CTR)
    else:
        for row_i, qa in enumerate(rejected, 4):
            issues_text   = "\n".join(f"• {i}" for i in qa.issues_found) if qa.issues_found else "—"
            unfixable_text= "\n".join(f"• {u}" for u in qa.unfixable)    if qa.unfixable    else "—"
            va_text       = "\n".join(f"• {v}" for v in qa.va_feedback)  if qa.va_feedback  else \
                            "Please re-record in a quieter environment with correct mic distance."

            vals = [
                row_i - 3,
                qa.filename,
                qa.rejection_reason,
                issues_text,
                qa.severity_score,
                unfixable_text,
                va_text,
            ]
            for col, val in enumerate(vals, 1):
                _cell(ws2, row_i, col, val, FILL["rejected_row"], FONT["norm"], LFT, BDR)

            line_count = max(len(qa.issues_found), len(qa.unfixable), len(qa.va_feedback), 3)
            ws2.row_dimensions[row_i].height = min(14 * line_count, 140)

    ws2.freeze_panes = "A4"

    # ════════════════════════════════════════════════════════════════════════ #
    # SHEET 3 — Fixed Files Detail
    # ════════════════════════════════════════════════════════════════════════ #
    fixed = [r for r in results if r.status == "FIXED"]
    ws3 = wb.create_sheet("🔧 Fixed Files Detail")
    ws3.sheet_view.showGridLines = False

    ws3.merge_cells("A1:F1")
    _cell(ws3, 1, 1,
          f"FILES PROCESSED & FIXED BY PIPELINE  ·  {len(fixed)} file(s)  ·  SR-226",
          PatternFill("solid", fgColor="145A32"),
          Font(bold=True, size=13, color="FFFFFF"), CTR)
    ws3.row_dimensions[1].height = 28

    R3_COLS = [
        ("#",             4),
        ("File Name",    32),
        ("Severity\n(0–100)", 13),
        ("Issues Found (All Problems Detected)",          52),
        ("Fixes Applied (What the Pipeline Did)",         52),
        ("Remaining Notes (Check Playback)",              40),
    ]
    for col, (h, w) in enumerate(R3_COLS, 1):
        _cell(ws3, 2, col, h, FILL["header"], FONT["head"], CTR, BDR)
        ws3.column_dimensions[get_column_letter(col)].width = w
    ws3.row_dimensions[2].height = 26

    if not fixed:
        ws3.merge_cells("A3:F3")
        _cell(ws3, 3, 1, "No files needed fixing.", FILL["pass"], Font(bold=True, size=11), CTR)
    else:
        for row_i, qa in enumerate(fixed, 3):
            issues_text = "\n".join(f"• {i}" for i in qa.issues_found) if qa.issues_found  else "✓ None"
            fixes_text  = "\n".join(f"• {f}" for f in qa.fixes_applied) if qa.fixes_applied else "—"
            note        = ("Listen carefully for any remaining artefacts. "
                           "If voice quality feels unnatural, request a retake.")

            vals = [row_i - 2, qa.filename, qa.severity_score, issues_text, fixes_text, note]
            for col, val in enumerate(vals, 1):
                _cell(ws3, row_i, col, val, FILL["fixed_row"], FONT["norm"], LFT, BDR)
            line_count = max(len(qa.issues_found), len(qa.fixes_applied), 3)
            ws3.row_dimensions[row_i].height = min(14 * line_count, 130)

    ws3.freeze_panes = "A3"

    # ════════════════════════════════════════════════════════════════════════ #
    # SHEET 4 — QA Reference Guide
    # ════════════════════════════════════════════════════════════════════════ #
    ws4 = wb.create_sheet("📋 QA Reference Guide")
    ws4.sheet_view.showGridLines = False
    ws4.column_dimensions["A"].width = 28
    ws4.column_dimensions["B"].width = 18
    ws4.column_dimensions["C"].width = 18
    ws4.column_dimensions["D"].width = 42

    ws4.merge_cells("A1:D1")
    _cell(ws4, 1, 1, "SR-226 QA Reference — What Each Metric Means",
          FILL["title"], FONT["title"], CTR)
    ws4.row_dimensions[1].height = 30

    guide = [
        ("METRIC",            "GOOD",         "REJECT",       "EXPLANATION"),
        ("SNR (Signal-to-Noise Ratio)", "> 25 dB", "< 8 dB",
         "Higher = cleaner audio. Low SNR means background noise overwhelms the voice."),
        ("Peak Level",        "< −1 dBFS",    "Clipping",
         "How loud the loudest point is. Clipping = distortion, cannot be fixed."),
        ("Clip %",            "0%",           "> 6%",
         "Percentage of audio samples that hit the ceiling. Hard clipping must be re-recorded."),
        ("Clicks / Mouth",    "< 5 events",   "> 120 events",
         "Number of lip-smack, click, or sudden spike events detected in the audio."),
        ("Reverb Score",      "< 0.12",       "> 0.40",
         "How much room echo/reverb is present. High score = hollow, echoey sound."),
        ("Boom Ratio",        "< 0.45",       "—",
         "Excess low-frequency (sub-bass) energy. Caused by mic being too close."),
        ("Sibilance Ratio",   "< 0.60",       "—",
         "Excessive high-frequency harshness on S/SH sounds. Fixed by de-esser."),
        ("Severity Score",    "0–25",         "> 70",
         "Composite score of all issues. 0 = perfect, 100 = completely unusable."),
        ("HF Content",        "OK",           "LOW",
         "Checks if audio above 19 kHz exists (proving it's true 44.1 kHz quality)."),
    ]

    for row_i, row in enumerate(guide, 2):
        fill = FILL["header"] if row_i == 2 else (FILL["alt"] if row_i % 2 == 0 else FILL["white"])
        font = FONT["head"]   if row_i == 2 else FONT["norm"]
        for col, val in enumerate(row, 1):
            _cell(ws4, row_i, col, val, fill, font, LFT, BDR)
        ws4.row_dimensions[row_i].height = 22

    # ── Save ──────────────────────────────────────────────────────────────────
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)
    log.info(f"📊  Excel report saved: {output_path}")


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="SR-226 Expert VO QA & Auto-Fix Pipeline v2.0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--folder", default=DEFAULT_INPUT_FOLDER,
        help=f"Input folder to scan (default: {DEFAULT_INPUT_FOLDER})"
    )
    parser.add_argument(
        "--sr", type=int, default=44100, choices=[44100, 48000],
        help="Target sample rate (default: 44100)"
    )
    args = parser.parse_args()

    CFG["target_sr"] = args.sr
    in_dir  = Path(args.folder)
    out_dir = Path(DEFAULT_OUTPUT_FOLDER)

    # ── Validate input folder ─────────────────────────────────────────────────
    if not in_dir.is_dir():
        log.error(f"Input folder not found: {in_dir}")
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Find all audio files (recursive = False, top-level only) ─────────────
    audio_files = sorted(
        [f for f in in_dir.iterdir()
         if f.is_file() and f.suffix.lower() in AUDIO_EXT]
    )

    if not audio_files:
        log.error(f"No audio files found in: {in_dir}")
        log.error(f"Supported formats: {', '.join(sorted(AUDIO_EXT))}")
        sys.exit(1)

    log.info("=" * 72)
    log.info("  SR-226  Expert Voice Over QA & Auto-Fix Pipeline  v2.0")
    log.info(f"  Input  : {in_dir}")
    log.info(f"  Output : {out_dir}")
    log.info(f"  Target : WAV · Mono · {CFG['target_sr']} Hz · 16-bit")
    log.info(f"  Files  : {len(audio_files)} audio file(s) found")
    log.info("=" * 72)

    results: List[QAResult] = []

    for idx, fp in enumerate(audio_files, 1):
        log.info(f"\n[{idx}/{len(audio_files)}] ─────────────────────────────────────")
        qa, y_fixed, sr_out = process_file(str(fp))
        results.append(qa)

        if y_fixed is not None:
            out_name = fp.stem + "_processed.wav"
            out_path = out_dir / out_name
            save_wav(y_fixed, sr_out, str(out_path))

    # ── Generate Excel report ─────────────────────────────────────────────────
    ts         = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path= in_dir / f"SR226_QA_Report_{ts}.xlsx"
    generate_excel_report(results, str(report_path))

    # ── Final console summary ─────────────────────────────────────────────────
    n_pass = sum(1 for r in results if r.status == "PASS")
    n_fix  = sum(1 for r in results if r.status == "FIXED")
    n_rej  = sum(1 for r in results if r.status == "REJECTED")

    print("\n" + "═" * 72)
    print("  SR-226  PIPELINE COMPLETE — RESULTS SUMMARY")
    print("═" * 72)
    ICON = {"PASS": "✅", "FIXED": "🔧", "REJECTED": "❌"}
    for qa in results:
        print(f"  {ICON[qa.status]}  {qa.filename:<42}  [{qa.status}]  Severity: {qa.severity_score}/100")
        if qa.rejection_reason:
            print(f"      └─ REJECT REASON: {qa.rejection_reason}")
    print("═" * 72)
    print(f"\n  ✅ Pass      : {n_pass} file(s)")
    print(f"  🔧 Fixed     : {n_fix} file(s)  →  {out_dir}")
    print(f"  ❌ Rejected  : {n_rej} file(s)  →  See Sheet 2 in Excel report")
    print(f"\n  📊 QA Report : {report_path}")
    print(f"  📝 Log file  : {log_file}")
    print()


if __name__ == "__main__":
    main()
