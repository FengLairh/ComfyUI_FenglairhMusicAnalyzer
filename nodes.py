from __future__ import annotations

import ast
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    import librosa
    from scipy.signal import find_peaks
except Exception as e:
    librosa = None
    find_peaks = None
    _IMPORT_ERROR = e
else:
    _IMPORT_ERROR = None


# -----------------------------
# Utility
# -----------------------------

def _as_mono_numpy(audio: Dict[str, Any]) -> Tuple[np.ndarray, int]:
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("AUDIO input must contain waveform and sample_rate.")

    waveform = audio["waveform"]
    sr = int(audio["sample_rate"])

    if isinstance(waveform, torch.Tensor):
        x = waveform.detach().float().cpu()
        # ComfyUI AUDIO is normally [batch, channels, samples].
        if x.ndim == 3:
            x = x[0]
        if x.ndim == 2:
            x = x.mean(dim=0)
        elif x.ndim != 1:
            x = x.reshape(-1)
        y = x.numpy()
    else:
        y = np.asarray(waveform, dtype=np.float32)
        if y.ndim == 3:
            y = y[0]
        if y.ndim == 2:
            y = y.mean(axis=0)
        y = y.reshape(-1)

    if y.size == 0:
        raise ValueError("Audio waveform is empty.")

    y = np.nan_to_num(y.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1.5:
        y = y / max(peak, 1e-8)

    return y, sr


def _safe_float(v, default=None):
    try:
        if isinstance(v, np.ndarray):
            if v.size == 0:
                return default
            v = v.reshape(-1)[0]
        return float(v)
    except Exception:
        return default


def _safe_int(v, default=None, minimum=None, maximum=None):
    """Parse an integer widget value without letting legacy ``None`` leak through."""
    parsed = _safe_float(v, default)
    if parsed is None:
        return default
    value = int(round(parsed))
    if minimum is not None:
        value = max(int(minimum), value)
    if maximum is not None:
        value = min(int(maximum), value)
    return value


def _round(v: float, n: int = 3) -> float:
    return round(float(v), n)


def _normalize01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values
    lo = float(np.percentile(values, 5))
    hi = float(np.percentile(values, 95))
    if hi <= lo + 1e-9:
        hi = float(values.max())
        lo = float(values.min())
    if hi <= lo + 1e-9:
        return np.zeros_like(values)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0)


def _moving_average(values: np.ndarray, window: int = 3) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.size < 2 or window <= 1:
        return values
    window = min(window, values.size)
    kernel = np.ones(window, dtype=np.float32) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _dedupe_times(events: List[Dict[str, Any]], min_interval: float) -> List[Dict[str, Any]]:
    if not events:
        return []
    events = sorted(events, key=lambda x: x["time_sec"])
    out = []
    for event in events:
        if not out:
            out.append(event)
            continue
        if event["time_sec"] - out[-1]["time_sec"] < min_interval:
            if event.get("strength", 0) > out[-1].get("strength", 0):
                out[-1] = event
        else:
            out.append(event)
    return out


def _compact_events(events: List[Dict[str, Any]], max_items: int) -> List[Dict[str, Any]]:
    if len(events) <= max_items:
        return events
    # Keep strongest events, but restore chronological order.
    chosen = sorted(events, key=lambda x: x.get("strength", 0), reverse=True)[:max_items]
    return sorted(chosen, key=lambda x: x["time_sec"])


def _detect_text_language(text: str) -> Optional[str]:
    if not text:
        return None
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    kana = len(re.findall(r"[\u3040-\u30ff]", text))
    hangul = len(re.findall(r"[\uac00-\ud7af]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    total = max(cjk + kana + hangul + latin, 1)
    if cjk / total > 0.25:
        return "zh"
    if kana / total > 0.20:
        return "ja"
    if hangul / total > 0.20:
        return "ko"
    if latin / total > 0.30:
        return "en"
    return None


def _extract_timestamp_tokens(tokens: Any) -> List[float]:
    if not isinstance(tokens, (list, tuple)):
        return []
    out = []
    pat = re.compile(r"<\|([0-9]+(?:\.[0-9]+)?)\|>")
    for token in tokens:
        if not isinstance(token, str):
            continue
        m = pat.fullmatch(token.strip())
        if m:
            out.append(float(m.group(1)))
    # De-duplicate consecutive duplicates.
    dedup = []
    for t in out:
        if not dedup or abs(t - dedup[-1]) > 1e-6:
            dedup.append(t)
    return dedup


def _to_plain_object(value: Any) -> Any:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return {}
        try:
            return json.loads(s)
        except Exception:
            try:
                obj = ast.literal_eval(s)
                return obj
            except Exception:
                return {"text": value}
    if hasattr(value, "__dict__"):
        try:
            return vars(value)
        except Exception:
            pass
    return {}



def _split_text_units(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    parts = [x.strip() for x in re.split(r"[\n\r]+|(?<=[。！？!?；;，,])", text) if x.strip()]
    if len(parts) > 1:
        return parts
    parts = [x.strip() for x in re.split(r"\s+", text) if x.strip()]
    return parts if len(parts) > 1 else [text]


def _allocate_text_to_intervals(text: str, boundaries: List[float]) -> List[Dict[str, Any]]:
    """Rebuild phrase text when Whisper gives timestamps but no native text segments."""
    if not text or len(boundaries) < 2:
        return []
    boundaries = sorted(set(float(x) for x in boundaries))
    intervals = [(boundaries[i], boundaries[i+1]) for i in range(len(boundaries)-1)]
    units = _split_text_units(text)
    if not intervals or not units:
        return []

    if len(units) == len(intervals):
        return [{
            "id": f"lyr_{i:03d}",
            "start_sec": _round(a),
            "end_sec": _round(b),
            "text": units[i],
            "alignment": "explicit_phrase_count_match",
        } for i, (a, b) in enumerate(intervals)]

    compact = re.sub(r"\s+", "", "".join(units))
    n = len(compact)
    if n == 0:
        return []

    durations = np.asarray([max(b-a, 0.01) for a, b in intervals], dtype=np.float64)
    raw = durations / durations.sum() * n
    counts = np.floor(raw).astype(int)
    if n >= len(intervals):
        counts[counts == 0] = 1

    diff = n - int(counts.sum())
    order = np.argsort(-(raw - np.floor(raw)))
    if diff > 0:
        for i in order[:diff]:
            counts[i] += 1
    elif diff < 0:
        for i in np.argsort(-counts):
            while diff < 0 and counts[i] > 1:
                counts[i] -= 1
                diff += 1
            if diff == 0:
                break
    counts[-1] += n - int(counts.sum())

    out, cur = [], 0
    for i, ((a, b), count) in enumerate(zip(intervals, counts.tolist())):
        piece = compact[cur:cur+max(count, 0)]
        cur += max(count, 0)
        out.append({
            "id": f"lyr_{i:03d}",
            "start_sec": _round(a),
            "end_sec": _round(b),
            "text": piece,
            "alignment": "duration_proportional_reconstruction",
        })
    return out


def _extract_transcript(whisper_output: Any = None, transcript_text: str = "") -> Dict[str, Any]:
    warnings = []
    obj = _to_plain_object(whisper_output)
    raw_text, reported_language, tokens, segments = "", None, [], []

    if isinstance(obj, dict):
        raw_text = str(obj.get("text") or obj.get("transcript") or "")
        reported_language = obj.get("language")
        tokens = obj.get("tokens") or []
        for key in ("segments", "chunks"):
            candidate = obj.get(key)
            if isinstance(candidate, list):
                for seg in candidate:
                    if not isinstance(seg, dict):
                        continue
                    text = str(seg.get("text") or "").strip()
                    start, end = seg.get("start"), seg.get("end")
                    ts = seg.get("timestamp")
                    if isinstance(ts, (list, tuple)) and len(ts) >= 2:
                        start, end = ts[0], ts[1]
                    if start is None or end is None:
                        continue
                    segments.append({
                        "id": f"lyr_{len(segments):03d}",
                        "start_sec": _round(start),
                        "end_sec": _round(end),
                        "text": text,
                        "alignment": "native_whisper_segment",
                    })

    corrected = (transcript_text or "").strip()
    clean_text = corrected if corrected else raw_text.strip()
    detected = _detect_text_language(clean_text)
    language = detected or reported_language
    mismatch = bool(reported_language and detected and reported_language != detected)
    if mismatch:
        warnings.append(f"ASR language mismatch: reported={reported_language}, detected_from_text={detected}.")

    timestamp_markers = _extract_timestamp_tokens(tokens)
    reconstructed = False
    if not segments and clean_text and len(timestamp_markers) >= 2:
        segments = _allocate_text_to_intervals(clean_text, timestamp_markers)
        reconstructed = bool(segments)
        if reconstructed:
            warnings.append(
                "Whisper had timestamp tokens but no native segment text; lyric segments were reconstructed. "
                "For best accuracy, connect corrected lyrics to transcript_text."
            )

    return {
        "language": language,
        "reported_language": reported_language,
        "language_mismatch_detected": mismatch,
        "raw_text": raw_text,
        "clean_text": clean_text,
        "segments": segments,
        "vocal_phrase_boundaries_sec": [_round(t) for t in timestamp_markers],
        "segment_reconstruction_used": reconstructed,
        "warnings": warnings,
    }


def _clock_timestamp_to_seconds(value: str) -> float:
    hours, minutes, seconds = re.split(r":", value.replace(",", "."))
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _parse_qwen_timestamps(timestamp_text: str) -> List[Dict[str, Any]]:
    """Parse Qwen3-ASR plain timestamps and SRT subtitle output."""
    text = str(timestamp_text or "").strip()
    if not text or text.lower().startswith("no timestamps"):
        return []

    segments: List[Dict[str, Any]] = []
    srt_pattern = re.compile(
        r"(?ms)^\s*\d+\s*\r?\n\s*"
        r"(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*"
        r"(\d{2}:\d{2}:\d{2}[,.]\d{3})\s*\r?\n"
        r"(.*?)(?=\r?\n\s*\d+\s*\r?\n|\Z)"
    )
    for match in srt_pattern.finditer(text):
        lyric = re.sub(r"\s*\r?\n\s*", " ", match.group(3)).strip()
        segments.append({
            "id": f"lyr_{len(segments):03d}",
            "start_sec": _round(_clock_timestamp_to_seconds(match.group(1))),
            "end_sec": _round(_clock_timestamp_to_seconds(match.group(2))),
            "text": lyric,
            "alignment": "qwen3_forced_aligner_srt",
        })
    if segments:
        return segments

    line_pattern = re.compile(
        r"^\s*\[?\s*(\d+(?:\.\d+)?)\s*-\s*"
        r"(\d+(?:\.\d+)?)\s*\]?\s*:?[ \t]*(.*?)\s*$"
    )
    for line in text.splitlines():
        match = line_pattern.match(line)
        if not match:
            continue
        segments.append({
            "id": f"lyr_{len(segments):03d}",
            "start_sec": _round(float(match.group(1))),
            "end_sec": _round(float(match.group(2))),
            "text": match.group(3).strip(),
            "alignment": "qwen3_forced_aligner",
        })
    return segments


def _extract_qwen_transcript(
    qwen_asr_text: str,
    qwen_asr_language: str = "",
    qwen_asr_timestamps: str = "",
) -> Dict[str, Any]:
    """Normalize common Qwen3-ASR ComfyUI STRING outputs."""
    segments = _parse_qwen_timestamps(qwen_asr_timestamps)
    clean_text = str(qwen_asr_text or "").strip()
    if not clean_text and segments:
        clean_text = " ".join(segment["text"] for segment in segments if segment["text"]).strip()
    if not clean_text:
        raise ValueError("qwen_asr_text is required; connect the Qwen3-ASR text output.")

    reported_language = str(qwen_asr_language or "").strip() or None
    if reported_language and reported_language.lower() == "auto":
        reported_language = None
    detected_language = _detect_text_language(clean_text)
    mismatch = bool(
        reported_language
        and detected_language
        and reported_language.lower() != detected_language.lower()
    )
    warnings = []
    if mismatch:
        warnings.append(
            f"Qwen ASR language mismatch: reported={reported_language}, "
            f"detected_from_text={detected_language}."
        )
    if qwen_asr_timestamps and not segments:
        warnings.append("Qwen ASR timestamps were present but their format was not recognized.")

    return {
        "source": "qwen3_asr",
        "language": detected_language or reported_language,
        "reported_language": reported_language,
        "language_mismatch_detected": mismatch,
        "raw_text": clean_text,
        "clean_text": clean_text,
        "segments": segments,
        "vocal_phrase_boundaries_sec": [segment["end_sec"] for segment in segments],
        "segment_reconstruction_used": False,
        "warnings": warnings,
    }


# -----------------------------
# DSP Analysis



# -----------------------------
# DSP Analysis
# -----------------------------

def _analyze_beats(y: np.ndarray, sr: int) -> Dict[str, Any]:
    tempo, beat_times = librosa.beat.beat_track(y=y, sr=sr, units="time")
    bpm = _safe_float(tempo, 0.0) or 0.0
    beat_times = np.asarray(beat_times, dtype=np.float32)

    if bpm >= 150:
        visual_bpm = bpm / 2.0
    elif bpm < 70 and bpm > 0:
        visual_bpm = bpm * 2.0
    else:
        visual_bpm = bpm

    # 4/4 is an estimated director grid, not a guaranteed meter inference.
    bar_starts = beat_times[::4] if beat_times.size else np.asarray([], dtype=np.float32)

    return {
        "bpm_raw": _round(bpm, 3),
        "visual_bpm_candidate": _round(visual_bpm, 3),
        "beat_times_sec": [_round(x) for x in beat_times.tolist()],
        "beat_count": int(beat_times.size),
        "bar_starts_estimated_sec": [_round(x) for x in bar_starts.tolist()],
        "time_signature_assumption": "4/4_estimated_for_directing_only",
    }


def _analyze_energy(y: np.ndarray, sr: int, window_sec: float) -> Dict[str, Any]:
    window_sec = max(float(window_sec), 0.10)
    frame_length = int(max(512, round(sr * window_sec)))
    hop_length = frame_length

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    norm = _normalize01(rms)
    smooth = _moving_average(norm, 3)

    curve = [
        {"time_sec": _round(t), "value": _round(v, 4)}
        for t, v in zip(times, smooth)
        if t <= len(y) / sr + 1e-6
    ]

    events = []
    if len(curve) >= 2:
        vals = np.asarray([x["value"] for x in curve], dtype=np.float32)
        ts = np.asarray([x["time_sec"] for x in curve], dtype=np.float32)
        for i in range(len(vals) - 1):
            delta = float(vals[i + 1] - vals[i])
            if vals[i + 1] >= 0.82:
                typ = "peak"
                strength = vals[i + 1]
            elif delta >= 0.12:
                typ = "rise"
                strength = min(1.0, abs(delta) * 2.5)
            elif delta <= -0.12:
                typ = "fall"
                strength = min(1.0, abs(delta) * 2.5)
            else:
                continue
            events.append({
                "start_sec": _round(ts[i]),
                "end_sec": _round(ts[i + 1]),
                "type": typ,
                "strength": _round(strength, 4),
            })

    peak_times = []
    if len(smooth):
        min_distance = max(1, int(round(1.0 / window_sec)))
        peaks, _ = find_peaks(smooth, distance=min_distance, prominence=0.08)
        peak_times = [_round(times[p]) for p in peaks if times[p] <= len(y) / sr + 1e-6]

    return {
        "curve": curve,
        "events": events[:64],
        "peak_times_sec": peak_times[:32],
        "mean": _round(float(np.mean(smooth)) if len(smooth) else 0.0, 4),
        "max": _round(float(np.max(smooth)) if len(smooth) else 0.0, 4),
    }



def _band_ratio(S_col: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> float:
    mask = (freqs >= lo) & (freqs < hi)
    if not np.any(mask):
        return 0.0
    return float(np.sum(S_col[mask]))


def _analyze_drums(y: np.ndarray, sr: int, sensitivity: float) -> Dict[str, Any]:
    sensitivity = float(np.clip(sensitivity, 0.05, 0.99))
    hop = 512
    try:
        _, y_perc = librosa.effects.hpss(y)
    except Exception:
        y_perc = y

    onset_env = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=hop)
    if onset_env.size == 0:
        return {"kick_events": [], "snare_events": [], "hihat_events": [], "onset_events": [],
                "counts": {"kick": 0, "snare": 0, "hihat": 0, "onset": 0}}

    # Avoid the v0.1.0 "all strengths == 1.0" saturation.
    denom = max(float(np.percentile(onset_env, 99)), 1e-9)
    onset_strength = np.clip(onset_env / denom, 0.0, 1.0)

    delta = max(0.04, 0.30 * (1.05 - sensitivity))
    frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=hop, backtrack=False,
        units="frames", delta=delta, wait=max(1, int(0.055 * sr / hop))
    )

    S = np.abs(librosa.stft(y_perc, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    duration = len(y) / sr
    kick, snare, hihat, all_events = [], [], [], []

    for fr in frames:
        fi = int(np.clip(fr, 0, S.shape[1]-1))
        t = float(librosa.frames_to_time(fi, sr=sr, hop_length=hop))
        if t > duration + 1e-6:
            continue
        col = S[:, fi]
        centroid = float(librosa.feature.spectral_centroid(S=col.reshape(-1,1), sr=sr)[0,0])

        low = _band_ratio(col, freqs, 20, 190)
        lowmid = _band_ratio(col, freqs, 190, 700)
        mid = _band_ratio(col, freqs, 700, 4500)
        high = _band_ratio(col, freqs, 4500, min(sr/2, 16000))
        total = max(low + lowmid + mid + high, 1e-9)
        lr, lmr, mr, hr = low/total, lowmid/total, mid/total, high/total

        kick_score = 0.62*lr + 0.18*lmr + 0.20*float(np.clip((2600-centroid)/2600,0,1))
        hihat_score = 0.72*hr + 0.28*float(np.clip((centroid-3500)/7000,0,1))
        snare_score = 0.46*mr + 0.24*lmr + 0.30*(1-float(np.clip(abs(centroid-2600)/3000,0,1)))
        scores = {"kick": kick_score, "snare": snare_score, "hihat": hihat_score}
        typ = max(scores, key=scores.get)
        class_conf = float(np.clip(scores[typ], 0, 1))
        strength = float(np.clip(0.65*onset_strength[min(fi, len(onset_strength)-1)] + 0.35*class_conf, 0, 1))
        if strength < (0.25 - 0.12*sensitivity):
            continue

        ev = {"time_sec": _round(t), "strength": _round(strength,4),
              "class_confidence": _round(class_conf,4), "label": typ}
        all_events.append(ev)
        {"kick": kick, "snare": snare, "hihat": hihat}[typ].append(ev)

    kick = _dedupe_times(kick, 0.16)
    snare = _dedupe_times(snare, 0.16)
    hihat = _dedupe_times(hihat, 0.08)
    all_events = _dedupe_times(all_events, 0.055)

    return {
        "kick_events": kick, "snare_events": snare, "hihat_events": hihat,
        "onset_events": all_events,
        "counts": {"kick": len(kick), "snare": len(snare), "hihat": len(hihat), "onset": len(all_events)},
        "method": "HPSS_percussive_onset_band_classification_v0.1.1",
    }


def _estimate_key_mode(y: np.ndarray, sr: int) -> Tuple[Optional[str], Optional[str], float]:
    if y.size < sr:
        return None, None, 0.0
    try:
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        c = np.mean(chroma, axis=1)
        if np.linalg.norm(c) < 1e-9:
            return None, None, 0.0
        c = (c - c.mean()) / (c.std() + 1e-9)

        scores = []
        for i in range(12):
            maj = np.roll(_MAJOR_PROFILE, i)
            minp = np.roll(_MINOR_PROFILE, i)
            maj = (maj - maj.mean()) / (maj.std() + 1e-9)
            minp = (minp - minp.mean()) / (minp.std() + 1e-9)
            scores.append((float(np.dot(c, maj)), _KEY_NAMES[i], "major"))
            scores.append((float(np.dot(c, minp)), _KEY_NAMES[i], "minor"))

        scores.sort(key=lambda x: x[0], reverse=True)
        best = scores[0]
        second = scores[1]
        gap = max(0.0, best[0] - second[0])
        confidence = float(np.clip(gap / 4.0, 0.0, 1.0))
        return best[1], best[2], confidence
    except Exception:
        return None, None, 0.0


def _analyze_emotion_proxy(
    y: np.ndarray,
    sr: int,
    energy_curve: List[Dict[str, Any]],
    bpm: float,
    window_sec: float,
) -> Dict[str, Any]:
    duration = len(y) / sr
    window_sec = max(2.0, float(window_sec))
    hop_sec = window_sec

    # Energy interpolation helper.
    et = np.array([p["time_sec"] for p in energy_curve], dtype=np.float32) if energy_curve else np.array([0.0])
    ev = np.array([p["value"] for p in energy_curve], dtype=np.float32) if energy_curve else np.array([0.0])

    segments = []
    start = 0.0
    local_onset_counts = []

    # First pass onset densities.
    windows = []
    while start < duration - 1e-6:
        end = min(duration, start + window_sec)
        a = int(start * sr)
        b = int(end * sr)
        chunk = y[a:b]
        if chunk.size < max(512, int(0.4 * sr)):
            break
        onset_env = librosa.onset.onset_strength(y=chunk, sr=sr)
        peaks = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, units="time")
        local_onset_counts.append(len(peaks) / max(end - start, 1e-6))
        windows.append((start, end, chunk))
        start += hop_sec

    max_onset_density = max(local_onset_counts) if local_onset_counts else 1.0
    tempo_factor = float(np.clip((bpm if bpm else 100.0) / 180.0, 0.0, 1.0))

    for idx, (start, end, chunk) in enumerate(windows):
        center = (start + end) * 0.5
        energy = float(np.interp(center, et, ev)) if len(et) else 0.0
        onset_density = local_onset_counts[idx] / max(max_onset_density, 1e-6)

        centroid = librosa.feature.spectral_centroid(y=chunk, sr=sr)[0]
        brightness = float(np.clip(np.mean(centroid) / max(sr * 0.25, 1.0), 0.0, 1.0))

        key, mode, key_conf = _estimate_key_mode(chunk, sr)
        mode_valence = 0.28 if mode == "major" else (-0.28 if mode == "minor" else 0.0)
        valence = float(np.clip(mode_valence + (brightness - 0.5) * 0.18, -1.0, 1.0))
        arousal = float(np.clip(0.58 * energy + 0.24 * onset_density + 0.18 * tempo_factor, 0.0, 1.0))

        if arousal < 0.35:
            label = "gentle" if valence >= 0 else "melancholic"
        elif arousal < 0.68:
            label = "hopeful" if valence >= 0.10 else ("yearning" if valence > -0.35 else "tense")
        else:
            label = "uplifting_release" if valence >= 0 else "intense_dramatic"

        segments.append({
            "start_sec": _round(start),
            "end_sec": _round(end),
            "label": label,
            "intensity": _round(arousal, 4),
            "valence_proxy": _round(valence, 4),
            "arousal_proxy": _round(arousal, 4),
            "key_candidate": key,
            "mode_candidate": mode,
            "confidence": _round(0.35 + 0.25 * key_conf, 3),
            "source": "audio_proxy",
        })

    return {
        "curve": segments[:64],
        "semantic_warning": (
            "Emotion labels are DSP-derived proxies, not semantic truth. "
            "For MV acting, let the LLM fuse these values with lyrics and user intent."
        )
    }



def _merge_short_sections(sections: List[Dict[str, Any]], min_sec: float) -> List[Dict[str, Any]]:
    sections = [dict(x) for x in sections]
    min_sec = max(float(min_sec), 1.0)
    changed = True
    while changed and len(sections) > 1:
        changed = False
        for i, sec in enumerate(sections):
            if sec["end_sec"] - sec["start_sec"] >= min_sec:
                continue
            if i == 0:
                target = 1
            elif i == len(sections)-1:
                target = i-1
            else:
                dl = abs(sections[i-1]["energy_mean"] - sec["energy_mean"])
                dr = abs(sections[i+1]["energy_mean"] - sec["energy_mean"])
                target = i-1 if dl <= dr else i+1

            if target < i:
                sections[target]["end_sec"] = sec["end_sec"]
                sections[target]["energy_mean"] = (sections[target]["energy_mean"] + sec["energy_mean"]) / 2
                sections.pop(i)
            else:
                sections[target]["start_sec"] = sec["start_sec"]
                sections[target]["energy_mean"] = (sections[target]["energy_mean"] + sec["energy_mean"]) / 2
                sections.pop(i)
            changed = True
            break

    for i, sec in enumerate(sections):
        sec["id"] = f"sec_{i:02d}"
        sec["start_sec"], sec["end_sec"] = _round(sec["start_sec"]), _round(sec["end_sec"])
        sec["energy_mean"] = _round(sec["energy_mean"], 4)
    return sections


def _analyze_sections(y: np.ndarray, sr: int, target_sec: float, min_section_sec: float,
                      energy_curve: List[Dict[str, Any]]) -> Dict[str, Any]:
    duration = len(y) / sr
    if duration < 4:
        return {"sections": [{"id":"sec_00","start_sec":0.0,"end_sec":_round(duration),
                              "label":"section_A","energy_mean":0.0,"role_hint":"undetermined"}]}

    target_sec = max(3.0, float(target_sec))
    k = int(np.clip(round(duration / target_sec), 2, 7))
    hop = 512
    try:
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=8, hop_length=hop)
        feat = np.vstack([librosa.util.normalize(chroma, axis=1), librosa.util.normalize(mfcc, axis=1)])
        bounds = librosa.segment.agglomerative(feat, k=k)
        bounds = np.unique(np.concatenate([[0], bounds, [feat.shape[1]-1]]))
        times = librosa.frames_to_time(bounds, sr=sr, hop_length=hop)
        times[0], times[-1] = 0.0, duration
    except Exception:
        times = np.linspace(0.0, duration, k+1)

    et = np.array([p["time_sec"] for p in energy_curve], dtype=np.float32) if energy_curve else np.array([0.0])
    ev = np.array([p["value"] for p in energy_curve], dtype=np.float32) if energy_curve else np.array([0.0])

    sections = []
    for i in range(len(times)-1):
        a, b = float(times[i]), float(times[i+1])
        mask = (et >= a) & (et <= b)
        mean_e = float(np.mean(ev[mask])) if np.any(mask) else float(np.interp((a+b)/2, et, ev))
        sections.append({"id":f"sec_{i:02d}","start_sec":a,"end_sec":b,
                         "label":f"section_{chr(65+i)}","energy_mean":mean_e,"role_hint":"undetermined"})

    sections = _merge_short_sections(sections, min_section_sec)
    means = [x["energy_mean"] for x in sections]
    median = float(np.median(means))
    peak_i = int(np.argmax(means))
    for i, sec in enumerate(sections):
        if i == 0 and sec["energy_mean"] <= median:
            sec["role_hint"] = "intro_or_low_energy_open"
        elif i == len(sections)-1 and sec["energy_mean"] <= median:
            sec["role_hint"] = "outro_or_release"
        elif i == peak_i:
            sec["role_hint"] = "peak_or_chorus_candidate"
        elif i > 0 and sec["energy_mean"] - sections[i-1]["energy_mean"] >= 0.12:
            sec["role_hint"] = "build_or_transition"
        else:
            sec["role_hint"] = "verse_or_steady_section"

    return {
        "sections": sections,
        "method": "unsupervised_boundary_plus_short_section_merge_v0.1.1",
        "semantic_warning": "Section boundaries are audio-derived role hints, not guaranteed verse/chorus semantics."
    }


def _align_boundaries_to_beats(boundaries: List[float], beats: List[float], duration: float) -> List[float]:
    if not boundaries:
        return []
    if not beats:
        return [_round(t) for t in boundaries if 0 < t < duration]
    beat_arr = np.asarray(beats, dtype=np.float32)
    out = []
    for b in boundaries:
        if b <= 0 or b >= duration:
            continue
        idx = int(np.argmin(np.abs(beat_arr - b)))
        aligned = float(beat_arr[idx])
        if 0 < aligned < duration:
            if not out or abs(aligned - out[-1]) > 0.25:
                out.append(aligned)
    return [_round(x) for x in out]


def _energy_state(v: float) -> str:
    return "low" if v < 0.22 else "medium" if v < 0.48 else "high" if v < 0.75 else "peak"


def _compress_energy_arc(curve: List[Dict[str, Any]], duration: float) -> List[Dict[str, Any]]:
    if not curve:
        return []
    arcs, start = [], 0
    states = [_energy_state(float(x["value"])) for x in curve]
    for i in range(1, len(curve)):
        if states[i] != states[start]:
            vals = [float(x["value"]) for x in curve[start:i]]
            arcs.append({"start_sec":curve[start]["time_sec"],"end_sec":curve[i]["time_sec"],
                         "state":states[start],"mean_energy":_round(float(np.mean(vals)),4)})
            start = i
    vals = [float(x["value"]) for x in curve[start:]]
    arcs.append({"start_sec":curve[start]["time_sec"],"end_sec":_round(duration),
                 "state":states[start],"mean_energy":_round(float(np.mean(vals)),4)})
    return arcs[:16]


def _compress_emotion_arc(curve: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for x in curve:
        item = {"start_sec":x["start_sec"],"end_sec":x["end_sec"],"state":x["label"],"intensity":x["intensity"]}
        if out and out[-1]["state"] == item["state"]:
            out[-1]["end_sec"] = item["end_sec"]
            out[-1]["intensity"] = _round((out[-1]["intensity"] + item["intensity"])/2, 4)
        else:
            out.append(item)
    return out[:12]


def _build_director_events(phrase_cuts, sections, energy_peaks, bars, drums, max_items):
    events = []
    for t in phrase_cuts[:8]:
        events.append({"time_sec":float(t),"type":"phrase_cut","strength":1.0})
    for sec in sections[1:8]:
        events.append({"time_sec":float(sec["start_sec"]),"type":"section_boundary","strength":0.88})
    for t in energy_peaks[:6]:
        events.append({"time_sec":float(t),"type":"energy_peak","strength":0.82})
    for t in bars[:6]:
        events.append({"time_sec":float(t),"type":"bar_start","strength":0.62})
    for typ, quota in (("kick",6),("snare",6)):
        for e in _compact_events(drums.get(f"{typ}_events", []), quota):
            events.append({"time_sec":float(e["time_sec"]),"type":typ,"strength":float(e["strength"])})

    pri = {"phrase_cut":100,"section_boundary":90,"energy_peak":80,"kick":70,"bar_start":60,"snare":50}
    events.sort(key=lambda x:x["time_sec"])
    merged = []
    for e in events:
        if merged and abs(e["time_sec"] - merged[-1]["time_sec"]) < 0.10:
            if pri.get(e["type"],0) > pri.get(merged[-1]["type"],0):
                merged[-1] = e
            else:
                merged[-1]["strength"] = max(merged[-1]["strength"], e["strength"])
        else:
            merged.append(e)

    required = [e for e in merged if e["type"] == "phrase_cut"]
    optional = [e for e in merged if e["type"] != "phrase_cut"]
    weights = {"section_boundary":.95,"energy_peak":.9,"kick":.85,"bar_start":.7,"snare":.65}
    optional.sort(key=lambda x: weights.get(x["type"],.5)*x["strength"], reverse=True)
    return sorted((required + optional[:max(0, int(max_items)-len(required))]), key=lambda x:x["time_sec"])

# -----------------------------
# Main node
# -----------------------------


class FenglairhMusicAnalysisForLLM:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "qwen_asr_text": ("STRING", {"forceInput":True}),
                "runtime_profile": (["local_h3_audio_drive", "official_h3_api"], {"default":"local_h3_audio_drive"}),
                "energy_window_sec": ("FLOAT", {"default":0.5,"min":0.1,"max":2.0,"step":0.1}),
                "emotion_window_sec": ("FLOAT", {"default":4.0,"min":2.0,"max":10.0,"step":0.5}),
                "section_target_sec": ("FLOAT", {"default":6.0,"min":3.0,"max":15.0,"step":0.5}),
                "drum_sensitivity": ("FLOAT", {"default":0.60,"min":0.05,"max":0.99,"step":0.01}),
                "max_rhythm_events_for_llm": ("INT", {"default":24,"min":8,"max":48,"step":1}),
            },
            "optional": {
                # Keep this new v0.1.1 input optional and after the legacy
                # required inputs. ComfyUI serializes widget values by order;
                # inserting it in the middle makes old workflows feed
                # drum_sensitivity into min_section_sec and leave the max
                # event count as None.
                "min_section_sec": ("FLOAT", {"default":3.0,"min":1.5,"max":8.0,"step":0.5}),
                "qwen_asr_language": ("STRING", {"forceInput":True}),
                "qwen_asr_timestamps": ("STRING", {"forceInput":True}),
                "creative_brief": ("STRING", {"multiline":True,"default":"","forceInput":False}),
            }
        }

    RETURN_TYPES = ("AUDIO","STRING","STRING","STRING","STRING","STRING","FLOAT","FLOAT")
    RETURN_NAMES = ("source_audio","analysis_json","llm_input_text","energy_curve_json",
                    "emotion_curve_json","summary","bpm","visual_bpm")
    FUNCTION = "analyze"
    CATEGORY = "Fenglairh/Audio"
    DESCRIPTION = "Music analysis for an MV-director LLM using Qwen3-ASR text, language and timestamp outputs."

    def analyze(self, audio, qwen_asr_text, runtime_profile="local_h3_audio_drive", energy_window_sec=0.5,
                emotion_window_sec=4.0, section_target_sec=6.0, min_section_sec=3.0,
                drum_sensitivity=0.60, max_rhythm_events_for_llm=24,
                qwen_asr_language="", qwen_asr_timestamps="", creative_brief=""):

        if librosa is None or find_peaks is None:
            raise RuntimeError(f"Missing dependency. Install requirements.txt. Import error: {_IMPORT_ERROR}")

        # Optional inputs can be omitted by older serialized workflows. Keep
        # the execution path safe for both those workflows and API callers
        # that explicitly pass None.
        min_section_sec = _safe_float(min_section_sec, 3.0)
        min_section_sec = float(np.clip(min_section_sec, 1.5, 8.0))
        max_rhythm_events_for_llm = _safe_int(max_rhythm_events_for_llm, 24, 8, 48)

        y, sr = _as_mono_numpy(audio)
        duration = float(len(y)/sr)
        transcript = _extract_qwen_transcript(
            qwen_asr_text,
            qwen_asr_language,
            qwen_asr_timestamps,
        )
        beat = _analyze_beats(y, sr)
        energy = _analyze_energy(y, sr, energy_window_sec)
        drums = _analyze_drums(y, sr, drum_sensitivity)
        sections = _analyze_sections(y, sr, section_target_sec, min_section_sec, energy["curve"])
        emotion = _analyze_emotion_proxy(y, sr, energy["curve"], beat["bpm_raw"], emotion_window_sec)

        if transcript["segments"]:
            phrase_boundaries = [float(x["end_sec"]) for x in transcript["segments"][:-1]]
        else:
            phrase_boundaries = transcript.get("vocal_phrase_boundaries_sec") or []
        if not phrase_boundaries:
            phrase_boundaries = [float(x["end_sec"]) for x in sections["sections"][:-1]]

        phrase_cuts = _align_boundaries_to_beats(phrase_boundaries, beat["beat_times_sec"], duration)
        energy_arc = _compress_energy_arc(energy["curve"], duration)
        emotion_arc = _compress_emotion_arc(emotion["curve"])
        director_events = _build_director_events(
            phrase_cuts, sections["sections"], energy.get("peak_times_sec", []),
            beat.get("bar_starts_estimated_sec", []), drums, max_rhythm_events_for_llm
        )

        warnings = list(transcript.get("warnings", []))
        warnings += [
            "Emotion Arc is a DSP proxy; semantic acting emotion must be fused with lyrics and creative intent.",
            "Section role hints are heuristic, not guaranteed verse/chorus semantics.",
            "Bar starts use an estimated 4/4 directing grid."
        ]

        duration_policy = "follow_source_audio" if runtime_profile == "local_h3_audio_drive" else "respect_official_h3_endpoint_limit"

        full = {
            "schema_version":"1.2.0","document_type":"fenglairh_music_analysis",
            "runtime_profile":runtime_profile,
            "source":{"duration_sec":_round(duration),"sample_rate_hz":sr},
            "duration_policy":duration_policy,
            "transcript":transcript,"rhythm":beat,"percussion":drums,"structure":sections,
            "energy":{**energy,"director_arc":energy_arc},
            "emotion":{**emotion,"director_arc":emotion_arc},
            "derived_cues":{"phrase_aligned_cut_points_sec":phrase_cuts,"director_events":director_events},
            "quality":{"warnings":warnings}
        }

        payload = {
            "schema_version":"1.2.0","document_type":"h3_mv_llm_audio_payload",
            "runtime_profile":runtime_profile,
            "duration":{"source_duration_sec":_round(duration),"target_duration_policy":duration_policy},
            "creative_brief":creative_brief or "",
            "lyrics":{
                "language":transcript.get("language"),
                "language_mismatch_detected":transcript.get("language_mismatch_detected",False),
                "clean_text":transcript.get("clean_text",""),
                "segments":transcript.get("segments",[])
            },
            "rhythm":{
                "bpm_raw":beat["bpm_raw"],"visual_bpm_candidate":beat["visual_bpm_candidate"],
                "beat_count":beat["beat_count"],"major_cut_points_sec":phrase_cuts
            },
            "structure":{"sections":sections["sections"]},
            "energy_arc":energy_arc,
            "emotion_arc":emotion_arc,
            "percussion_summary":{
                "kick_count":drums["counts"]["kick"],"snare_count":drums["counts"]["snare"],
                "hihat_count":drums["counts"]["hihat"],
                "top_kicks":_compact_events(drums["kick_events"],6),
                "top_snares":_compact_events(drums["snare_events"],6),
                "top_hihats":_compact_events(drums["hihat_events"],4)
            },
            "director_events":director_events,
            "director_rules":{
                "priority":["lyrics_and_major_cuts","section_boundaries","emotion_plus_lyrics",
                            "energy_arc","director_events","kick_snare","micro_onsets"],
                "cut_on_every_beat":False,
                "use_hihat_for_micro_motion_only":True,
                "acting_rule":"Lyrics/user intent control semantic emotion; energy/arousal control movement amplitude, camera speed, lighting, shot density and stage interaction."
            },
            "quality":{"warnings":warnings}
        }

        analysis_json = json.dumps(full, ensure_ascii=False, indent=2)
        llm_json = json.dumps(payload, ensure_ascii=False, indent=2)
        energy_json = json.dumps({"curve":energy["curve"],"director_arc":energy_arc,
                                  "events":energy["events"],"peak_times_sec":energy["peak_times_sec"]},
                                 ensure_ascii=False, indent=2)
        emotion_json = json.dumps({"curve":emotion["curve"],"director_arc":emotion_arc,
                                   "semantic_warning":emotion["semantic_warning"]},
                                  ensure_ascii=False, indent=2)

        llm_input_text = (
            "以下是经过清洗、压缩和导演化归一的音乐分析 JSON。"
            "不要逐拍切镜；优先歌词与 major_cut_points，其次结构、Emotion Arc、Energy Arc，"
            "再用 director_events、Kick/Snare 做动作、灯光、观众互动和少量关键切镜强调。"
            "Emotion Arc 是 DSP proxy，人物真实情绪必须结合歌词与 creative_brief。"
            "不要在最终 H3 Prompt 中原样复述 JSON。\n\n[MUSIC_ANALYSIS_JSON]\n"
            + llm_json + "\n[/MUSIC_ANALYSIS_JSON]"
        )

        summary = (
            f"v0.2.0 | Duration={duration:.2f}s | BPM={beat['bpm_raw']:.2f} "
            f"(visual≈{beat['visual_bpm_candidate']:.2f}) | Beats={beat['beat_count']} | "
            f"Kick={drums['counts']['kick']} Snare={drums['counts']['snare']} HiHat={drums['counts']['hihat']} | "
            f"Sections={len(sections['sections'])} | LyricSegments={len(transcript['segments'])} | "
            f"MajorCuts={phrase_cuts} | DirectorEvents={len(director_events)}"
        )

        return (audio, analysis_json, llm_input_text, energy_json, emotion_json, summary,
                float(beat["bpm_raw"]), float(beat["visual_bpm_candidate"]))


NODE_CLASS_MAPPINGS = {
    "FenglairhMusicAnalysisForLLM": FenglairhMusicAnalysisForLLM,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FenglairhMusicAnalysisForLLM": "Fenglairh Music Analysis for LLM",
}
