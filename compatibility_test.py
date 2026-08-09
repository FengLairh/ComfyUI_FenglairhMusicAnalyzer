"""Regression checks for ComfyUI widget-order compatibility."""

from nodes import FenglairhMusicAnalysisForLLM, _safe_float, _safe_int


def main():
    schema = FenglairhMusicAnalysisForLLM.INPUT_TYPES()
    required = list(schema["required"])
    assert required == [
        "audio",
        "runtime_profile",
        "energy_window_sec",
        "emotion_window_sec",
        "section_target_sec",
        "drum_sensitivity",
        "max_rhythm_events_for_llm",
    ], required
    assert "min_section_sec" not in schema["required"]
    assert schema["optional"]["min_section_sec"][1]["default"] == 3.0

    # Values from a v0.1.0 workflow must retain their original meaning.
    legacy_values = ["local_h3_audio_drive", 0.5, 4.0, 6.0, 0.60, 24]
    legacy_names = required[1:]
    assert dict(zip(legacy_names, legacy_values))["drum_sensitivity"] == 0.60
    assert dict(zip(legacy_names, legacy_values))["max_rhythm_events_for_llm"] == 24

    assert _safe_float(None, 3.0) == 3.0
    assert _safe_int(None, 24, 8, 48) == 24
    assert _safe_int("16", 24, 8, 48) == 16
    print("compatibility checks passed")


if __name__ == "__main__":
    main()
