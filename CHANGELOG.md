# Changelog

## Unreleased
- Preserve the legacy required-input order so existing ComfyUI workflows do not shift `drum_sensitivity` and `max_rhythm_events_for_llm` when loading v0.1.1.
- Make `min_section_sec` optional for old serialized workflows and normalize explicit `None` values to safe defaults.
- Repair widget values that were already saved while the v0.1.1 input order was incompatible, including shifted values, preserved `creative_brief` text, and the persisted `max_rhythm_events_for_llm=0` / `min_section_sec=null` case.

## v0.1.1
- Reconstruct lyric segments from Whisper timestamp boundaries plus clean/corrected transcript text.
- Improved Kick/Snare/Hi-hat classification and non-saturated event strengths.
- Added type-specific drum de-bounce.
- Added `min_section_sec` and short-section merging.
- Changed Emotion Curve to non-overlapping analysis windows.
- Added compact `energy_arc` and `emotion_arc`.
- Added category-balanced `director_events`; Snare no longer monopolizes the event list.
- Reduced `llm_input_text` to director-relevant data while keeping dense debug data in `analysis_json`.
