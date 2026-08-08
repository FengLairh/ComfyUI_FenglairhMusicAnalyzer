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


def _extract_transcript(whisper_output: Any = None, transcript_text: str = "") -> Dict[str, Any]:
    warnings = []
    obj = _to_plain_object(whisper_output)

    raw_text = ""
    reported_language = None
    tokens = []
    segments = []

    if isinstance(obj, dict):
        raw_text = str(obj.get("text") or obj.get("transcript") or "")
        reported_language = obj.get("language")
        tokens = obj.get("tokens") or []

        for key in ("segments", "chunks"):
            candidate = obj.get(key)
            if isinstance(candidate, list):
                for i, seg in enumerate(candidate):
                    if not isinstance(seg, dict):
                        continue
                    text = str(seg.get("text") or "").strip()
                    start = seg.get("start")
                    end = seg.get("end")
                    if "timestamp" in seg and isinstance(seg["timestamp"], (list, tuple)) and len(seg["timestamp"]) >= 2:
                        start, end = seg["timestamp"][0], seg["timestamp"][1]
                    if start is None or end is None:
                        continue
                    try:
                        segments.append({
                            "id": f"lyr_{i:03d}",
                            "start_sec": _round(start),
                            "end_sec": _round(end),
                            "text": text
                        })
                    except Exception:
                        continue

    if transcript_text and transcript_text.strip():
        clean_text = transcript_text.strip()
        if not raw_text:
            raw_text = clean_text
    else:
        clean_text = raw_text.strip()

    detected_language = _detect_text_language(clean_text)
    language = detected_language or reported_language
    mismatch = bool(reported_language and detected_language and reported_language != detected_language)
    if mismatch:
        warnings.append(
            f"ASR language mismatch: reported={reported_language}, detected_from_text={detected_language}."
        )

    timestamp_markers = _extract_timestamp_tokens(tokens)
    if timestamp_markers and not segments:
        warnings.append(
            "Whisper timestamp tokens were available, but no segment-level text mapping was available; "
            "timestamps are exposed as phrase boundaries only."
        )

    return {
        "language": language,
        "reported_language": reported_language,
        "language_mismatch_detected": mismatch,
        "raw_text": raw_text,
        "clean_text": clean_text,
        "segments": segments,
        "vocal_phrase_boundaries_sec": [_round(t) for t in timestamp_markers],
        "warnings": warnings,
    }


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
        return {"kick_events": [], "snare_events": [], "hihat_events": [], "onset_events": []}

    onset_env_n = _normalize01(onset_env)
    # Higher sensitivity => lower threshold.
    delta = max(0.05, 0.32 * (1.05 - sensitivity))
    frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=hop,
        backtrack=False,
        units="frames",
        delta=delta,
        wait=max(1, int(0.055 * sr / hop)),
    )

    S = np.abs(librosa.stft(y_perc, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    kick, snare, hihat, all_events = [], [], [], []
    max_frame = S.shape[1] - 1

    for fr in frames:
        fr_i = int(np.clip(fr, 0, max_frame))
        t = float(librosa.frames_to_time(fr_i, sr=sr, hop_length=hop))
        if t < 0 or t > len(y) / sr + 1e-6:
            continue

        col = S[:, fr_i]
        low = _band_ratio(col, freqs, 20, 220)
        mid = _band_ratio(col, freqs, 220, 5000)
        high = _band_ratio(col, freqs, 5000, min(sr / 2, 16000))
        total = max(low + mid + high, 1e-9)
        lr, mr, hr = low / total, mid / total, high / total

        strength = float(onset_env_n[min(fr_i, len(onset_env_n) - 1)])
        centroid = float(
            librosa.feature.spectral_centroid(S=col.reshape(-1, 1), sr=sr)[0, 0]
        )

        if lr >= 0.52 or (low > 1.25 * (mid + high)):
            typ = "kick"
        elif hr >= 0.42 and centroid >= 4200:
            typ = "hihat"
        else:
            typ = "snare"

        event = {
            "time_sec": _round(t),
            "strength": _round(strength, 4),
            "label": typ,
        }
        all_events.append(event)
        if typ == "kick":
            kick.append(event)
        elif typ == "hihat":
            hihat.append(event)
        else:
            snare.append(event)

    kick = _dedupe_times(kick, 0.14)
    snare = _dedupe_times(snare, 0.14)
    hihat = _dedupe_times(hihat, 0.08)
    all_events = _dedupe_times(all_events, 0.055)

    return {
        "kick_events": kick,
        "snare_events": snare,
        "hihat_events": hihat,
        "onset_events": all_events,
        "counts": {
            "kick": len(kick),
            "snare": len(snare),
            "hihat": len(hihat),
            "onset": len(all_events),
        },
        "method": "percussive_onset_band_classification_heuristic",
    }


_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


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
    hop_sec = max(1.0, window_sec * 0.75)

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


def _analyze_sections(
    y: np.ndarray,
    sr: int,
    target_sec: float,
    energy_curve: List[Dict[str, Any]],
) -> Dict[str, Any]:
    duration = len(y) / sr
    if duration < 4:
        return {"sections": [{"start_sec": 0.0, "end_sec": _round(duration), "label": "section_A"}]}

    target_sec = max(3.0, float(target_sec))
    k = int(np.clip(round(duration / target_sec), 2, 8))

    hop = 512
    try:
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=8, hop_length=hop)
        # Normalize features to avoid MFCC scale dominating.
        chroma_n = librosa.util.normalize(chroma, axis=1)
        mfcc_n = librosa.util.normalize(mfcc, axis=1)
        feat = np.vstack([chroma_n, mfcc_n])
        bounds = librosa.segment.agglomerative(feat, k=k)
        bounds = np.unique(np.concatenate([[0], bounds, [feat.shape[1] - 1]]))
        times = librosa.frames_to_time(bounds, sr=sr, hop_length=hop)
        times[0] = 0.0
        times[-1] = duration
    except Exception:
        times = np.linspace(0.0, duration, k + 1)

    et = np.array([p["time_sec"] for p in energy_curve], dtype=np.float32) if energy_curve else np.array([0.0])
    ev = np.array([p["value"] for p in energy_curve], dtype=np.float32) if energy_curve else np.array([0.0])

    sections = []
    means = []
    for i in range(len(times) - 1):
        a, b = float(times[i]), float(times[i + 1])
        mask = (et >= a) & (et <= b)
        mean_e = float(np.mean(ev[mask])) if np.any(mask) else float(np.interp((a+b)/2, et, ev))
        means.append(mean_e)
        sections.append({
            "id": f"sec_{i:02d}",
            "start_sec": _round(a),
            "end_sec": _round(b),
            "label": f"section_{chr(65+i)}",
            "energy_mean": _round(mean_e, 4),
            "role_hint": "undetermined",
        })

    if sections:
        max_idx = int(np.argmax(means))
        min_idx = int(np.argmin(means))
        for i, sec in enumerate(sections):
            if i == 0 and sec["energy_mean"] <= float(np.median(means)):
                sec["role_hint"] = "intro_or_low_energy_open"
            elif i == len(sections) - 1 and sec["energy_mean"] <= float(np.median(means)):
                sec["role_hint"] = "outro_or_release"
            elif i == max_idx:
                sec["role_hint"] = "peak_or_chorus_candidate"
            elif i > 0 and means[i] - means[i-1] >= 0.12:
                sec["role_hint"] = "build_or_transition"
            else:
                sec["role_hint"] = "verse_or_steady_section"

    return {
        "sections": sections,
        "method": "unsupervised_audio_boundary_segmentation",
        "semantic_warning": (
            "Section boundaries are audio-derived. Labels such as verse/chorus are role hints, "
            "not guaranteed semantic section recognition."
        )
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


# -----------------------------
# Main node
# -----------------------------

class FenglairhMusicAnalysisForLLM:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "runtime_profile": (
                    ["local_h3_audio_drive", "official_h3_api"],
                    {"default": "local_h3_audio_drive"}
                ),
                "energy_window_sec": (
                    "FLOAT",
                    {"default": 0.5, "min": 0.1, "max": 2.0, "step": 0.1}
                ),
                "emotion_window_sec": (
                    "FLOAT",
                    {"default": 4.0, "min": 2.0, "max": 10.0, "step": 0.5}
                ),
                "section_target_sec": (
                    "FLOAT",
                    {"default": 6.0, "min": 3.0, "max": 15.0, "step": 0.5}
                ),
                "drum_sensitivity": (
                    "FLOAT",
                    {"default": 0.60, "min": 0.05, "max": 0.99, "step": 0.01}
                ),
                "max_rhythm_events_for_llm": (
                    "INT",
                    {"default": 24, "min": 8, "max": 64, "step": 1}
                ),
            },
            "optional": {
                "whisper_output": ("WHISPER_OUTPUT", {"forceInput": True}),
                "transcript_text": ("STRING", {"forceInput": True}),
                "creative_brief": ("STRING", {
                    "multiline": True,
                    "default": "",
                    "forceInput": False
                }),
            },
        }

    RETURN_TYPES = (
        "AUDIO",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "STRING",
        "FLOAT",
        "FLOAT",
    )
    RETURN_NAMES = (
        "source_audio",
        "analysis_json",
        "llm_input_text",
        "energy_curve_json",
        "emotion_curve_json",
        "summary",
        "bpm",
        "visual_bpm",
    )
    FUNCTION = "analyze"
    CATEGORY = "Fenglairh/Audio"
    DESCRIPTION = (
        "Analyze music for an MV-director LLM: BPM/beats, cleaned drum events, RMS energy curve, "
        "audio-derived emotion proxy, unsupervised section boundaries, and optional Whisper cleanup."
    )

    def analyze(
        self,
        audio,
        runtime_profile="local_h3_audio_drive",
        energy_window_sec=0.5,
        emotion_window_sec=4.0,
        section_target_sec=6.0,
        drum_sensitivity=0.60,
        max_rhythm_events_for_llm=24,
        whisper_output=None,
        transcript_text="",
        creative_brief="",
    ):
        if librosa is None or find_peaks is None:
            raise RuntimeError(
                "Missing dependency. Install requirements.txt for ComfyUI_FenglairhMusicAnalyzer. "
                f"Original import error: {_IMPORT_ERROR}"
            )

        y, sr = _as_mono_numpy(audio)
        duration = float(len(y) / sr)

        transcript = _extract_transcript(whisper_output, transcript_text or "")
        beat = _analyze_beats(y, sr)
        energy = _analyze_energy(y, sr, energy_window_sec)
        drums = _analyze_drums(y, sr, drum_sensitivity)
        sections = _analyze_sections(y, sr, section_target_sec, energy["curve"])
        emotion = _analyze_emotion_proxy(
            y,
            sr,
            energy["curve"],
            beat["bpm_raw"],
            emotion_window_sec,
        )

        # Phrase cut candidates: prefer ASR phrase boundaries, otherwise section boundaries.
        phrase_boundaries = transcript.get("vocal_phrase_boundaries_sec") or []
        if not phrase_boundaries:
            phrase_boundaries = [
                s["end_sec"] for s in sections["sections"][:-1]
            ]

        phrase_cuts = _align_boundaries_to_beats(
            phrase_boundaries,
            beat["beat_times_sec"],
            duration,
        )

        # Strong rhythm events for LLM: kicks, snares, bar starts and energy peaks.
        strong_events = []
        for e in drums["kick_events"]:
            if e.get("strength", 0) >= 0.35:
                strong_events.append({
                    "time_sec": e["time_sec"],
                    "type": "kick",
                    "strength": e["strength"],
                })
        for e in drums["snare_events"]:
            if e.get("strength", 0) >= 0.55:
                strong_events.append({
                    "time_sec": e["time_sec"],
                    "type": "snare",
                    "strength": e["strength"],
                })
        for t in beat["bar_starts_estimated_sec"]:
            strong_events.append({
                "time_sec": t,
                "type": "bar_start_estimated",
                "strength": 0.62,
            })
        for t in energy.get("peak_times_sec", []):
            strong_events.append({
                "time_sec": t,
                "type": "energy_peak",
                "strength": 0.78,
            })

        # Merge near-identical events by keeping stronger item.
        strong_events = sorted(strong_events, key=lambda x: x["time_sec"])
        merged = []
        for e in strong_events:
            if merged and abs(e["time_sec"] - merged[-1]["time_sec"]) < 0.08:
                if e["strength"] > merged[-1]["strength"]:
                    merged[-1] = e
            else:
                merged.append(e)
        strong_events = _compact_events(merged, int(max_rhythm_events_for_llm))

        warnings = []
        warnings.extend(transcript.get("warnings", []))
        warnings.append(
            "emotion_curve uses DSP-derived audio proxies; semantic acting emotion should be fused with lyrics/user intent by the LLM."
        )
        warnings.append(
            "section labels are heuristic role hints; exact verse/chorus semantics are not guaranteed."
        )
        warnings.append(
            "bar_starts are estimated using a 4/4 directing grid unless an external meter analyzer is provided."
        )

        duration_policy = (
            "follow_source_audio"
            if runtime_profile == "local_h3_audio_drive"
            else "respect_official_h3_endpoint_limit"
        )

        full_analysis = {
            "schema_version": "1.0.0",
            "document_type": "fenglairh_music_analysis",
            "runtime_profile": runtime_profile,
            "source": {
                "duration_sec": _round(duration),
                "sample_rate_hz": sr,
            },
            "duration_policy": duration_policy,
            "transcript": transcript,
            "rhythm": beat,
            "percussion": drums,
            "structure": sections,
            "energy": energy,
            "emotion": emotion,
            "derived_cues": {
                "phrase_aligned_cut_points_sec": phrase_cuts,
                "strong_rhythm_events": strong_events,
            },
            "quality": {
                "warnings": warnings,
            },
        }

        # Compact payload specifically for an MV-director LLM.
        llm_payload = {
            "schema_version": "1.0.0",
            "document_type": "h3_mv_llm_audio_payload",
            "runtime_profile": runtime_profile,
            "duration": {
                "source_duration_sec": _round(duration),
                "target_duration_policy": duration_policy,
            },
            "creative_brief": creative_brief or "",
            "lyrics": {
                "language": transcript.get("language"),
                "language_mismatch_detected": transcript.get("language_mismatch_detected", False),
                "clean_text": transcript.get("clean_text", ""),
                "segments": transcript.get("segments", []),
                "vocal_phrase_boundaries_sec": transcript.get("vocal_phrase_boundaries_sec", []),
            },
            "rhythm": {
                "bpm_raw": beat["bpm_raw"],
                "visual_bpm_candidate": beat["visual_bpm_candidate"],
                "beat_count": beat["beat_count"],
                "phrase_aligned_cut_points_sec": phrase_cuts,
                "bar_starts_estimated_sec": beat["bar_starts_estimated_sec"][:16],
            },
            "percussion": {
                "kick_events": _compact_events(drums["kick_events"], 16),
                "snare_events": _compact_events(drums["snare_events"], 16),
                "hihat_events": _compact_events(drums["hihat_events"], 16),
            },
            "structure": {
                "sections": sections["sections"],
            },
            "energy": {
                "curve": energy["curve"],
                "events": energy["events"][:24],
                "peak_times_sec": energy["peak_times_sec"][:16],
            },
            "emotion": {
                "curve": emotion["curve"],
                "semantic_warning": emotion["semantic_warning"],
            },
            "director_cues": {
                "strong_rhythm_events": strong_events,
                "priority": [
                    "lyrics_and_phrase_boundaries",
                    "section_boundaries",
                    "emotion_proxy_plus_lyric_semantics",
                    "energy_curve",
                    "bar_starts_and_strong_rhythm",
                    "kick_snare",
                    "micro_onsets",
                ],
                "cut_on_every_beat": False,
                "use_hihat_for_micro_motion_only": True,
                "acting_rule": (
                    "Use lyrics/user intent for semantic emotion; use energy/arousal for movement amplitude, "
                    "camera speed, lighting intensity, and shot density."
                ),
            },
            "quality": {
                "warnings": warnings,
            },
        }

        analysis_json = json.dumps(full_analysis, ensure_ascii=False, indent=2)
        llm_json = json.dumps(llm_payload, ensure_ascii=False, indent=2)
        energy_json = json.dumps(energy, ensure_ascii=False, indent=2)
        emotion_json = json.dumps(emotion, ensure_ascii=False, indent=2)

        llm_input_text = (
            "以下是经过清洗和归一化的音乐分析 JSON。"
            "请按照你的 MiniMax H3 音乐分析驱动 MV 规则使用这些数据："
            "不要逐拍切镜；优先歌词/段落边界，其次情绪与能量，再使用强拍和鼓点作为动作、灯光和关键切镜强调。"
            "Emotion Curve 为音频 DSP proxy，请结合歌词语义和用户创作要求决定人物真实情绪。"
            "不要在最终 H3 Prompt 中原样复述这些原始 JSON。\n\n"
            "[MUSIC_ANALYSIS_JSON]\n"
            + llm_json
            + "\n[/MUSIC_ANALYSIS_JSON]"
        )

        summary = (
            f"Duration={duration:.2f}s | BPM={beat['bpm_raw']:.2f} "
            f"(visual≈{beat['visual_bpm_candidate']:.2f}) | "
            f"Beats={beat['beat_count']} | "
            f"Kick={drums['counts']['kick']} Snare={drums['counts']['snare']} "
            f"HiHat={drums['counts']['hihat']} | "
            f"Sections={len(sections['sections'])} | "
            f"PhraseCuts={phrase_cuts}"
        )

        return (
            audio,
            analysis_json,
            llm_input_text,
            energy_json,
            emotion_json,
            summary,
            float(beat["bpm_raw"]),
            float(beat["visual_bpm_candidate"]),
        )


NODE_CLASS_MAPPINGS = {
    "FenglairhMusicAnalysisForLLM": FenglairhMusicAnalysisForLLM,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FenglairhMusicAnalysisForLLM": "Fenglairh Music Analysis for LLM",
}
