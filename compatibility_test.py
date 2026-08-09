"""Regression checks for ComfyUI compatibility and Qwen3-ASR execution."""

import json

import numpy as np
import nodes

from nodes import FenglairhMusicAnalysisForLLM, _extract_qwen_transcript, _parse_qwen_timestamps, _safe_float, _safe_int


def check_qwen_asr_execution():
    nodes.librosa = object()
    nodes.find_peaks = object()
    nodes._as_mono_numpy = lambda audio: (np.zeros(100, dtype=np.float32), 10)
    nodes._analyze_beats = lambda y, sr: {
        "bpm_raw": 120.0,
        "visual_bpm_candidate": 120.0,
        "beat_count": 20,
        "beat_times_sec": [0.5, 1.0],
        "bar_starts_estimated_sec": [0.5],
    }
    nodes._analyze_energy = lambda y, sr, window: {
        "curve": [], "events": [], "peak_times_sec": []
    }
    nodes._analyze_drums = lambda y, sr, sensitivity: {
        "counts": {"kick": 0, "snare": 0, "hihat": 0},
        "kick_events": [], "snare_events": [], "hihat_events": [],
    }
    nodes._analyze_sections = lambda y, sr, target, minimum, curve: {
        "sections": [{"start_sec": 0.0, "end_sec": 10.0}]
    }
    nodes._analyze_emotion_proxy = lambda y, sr, curve, bpm, window: {
        "curve": [], "semantic_warning": "DSP proxy"
    }
    nodes._compress_energy_arc = lambda curve, duration: []
    nodes._compress_emotion_arc = lambda curve: []
    nodes._build_director_events = lambda *args: []

    output = FenglairhMusicAnalysisForLLM().analyze(
        audio={},
        qwen_asr_text="第一句\n第二句",
        qwen_asr_language="Chinese",
        qwen_asr_timestamps="0.00-2.50: 第一句\n2.50-5.00: 第二句",
    )
    analysis = json.loads(output[1])
    payload = json.loads(output[2].split("[MUSIC_ANALYSIS_JSON]\n", 1)[1].split("\n[/MUSIC_ANALYSIS_JSON]", 1)[0])
    assert analysis["transcript"]["source"] == "qwen3_asr"
    assert payload["lyrics"]["clean_text"] == "第一句\n第二句"
    assert len(payload["lyrics"]["segments"]) == 2
    assert payload["lyrics"]["segments"][1]["end_sec"] == 5.0


def main():
    schema = FenglairhMusicAnalysisForLLM.INPUT_TYPES()
    required = list(schema["required"])
    assert required == [
        "audio",
        "qwen_asr_text",
        "runtime_profile",
        "energy_window_sec",
        "emotion_window_sec",
        "section_target_sec",
        "drum_sensitivity",
        "max_rhythm_events_for_llm",
    ], required
    assert "min_section_sec" not in schema["required"]
    assert schema["optional"]["min_section_sec"][1]["default"] == 3.0
    assert "whisper_output" not in schema["optional"]
    assert "transcript_text" not in schema["optional"]
    assert schema["optional"]["qwen_asr_language"][0] == "STRING"
    assert schema["optional"]["qwen_asr_timestamps"][0] == "STRING"

    # Values from a v0.1.0 workflow must retain their original meaning.
    legacy_values = ["local_h3_audio_drive", 0.5, 4.0, 6.0, 0.60, 24]
    legacy_names = required[2:]
    assert dict(zip(legacy_names, legacy_values))["drum_sensitivity"] == 0.60
    assert dict(zip(legacy_names, legacy_values))["max_rhythm_events_for_llm"] == 24

    assert _safe_float(None, 3.0) == 3.0
    assert _safe_int(None, 24, 8, 48) == 24
    assert _safe_int("16", 24, 8, 48) == 16
    transcript = _extract_qwen_transcript("第一句\n第二句", "Chinese", "")
    assert transcript["source"] == "qwen3_asr"
    assert transcript["clean_text"] == "第一句\n第二句"
    assert transcript["segments"] == []
    try:
        _extract_qwen_transcript("  ")
    except ValueError as error:
        assert "qwen_asr_text is required" in str(error)
    else:
        raise AssertionError("Blank Qwen ASR text must be rejected")

    bracketed = _parse_qwen_timestamps("[0.00 - 1.25] 第一句")
    assert bracketed[0]["text"] == "第一句"
    srt = _parse_qwen_timestamps(
        "1\n00:00:00,000 --> 00:00:01,500\n第一句\n\n"
        "2\n00:00:01,500 --> 00:00:03,000\n第二句"
    )
    assert len(srt) == 2
    assert srt[1]["start_sec"] == 1.5
    check_qwen_asr_execution()
    print("compatibility checks passed")


if __name__ == "__main__":
    main()
