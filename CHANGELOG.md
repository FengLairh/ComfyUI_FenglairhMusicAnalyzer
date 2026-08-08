# Changelog

## v0.1.1
- Reconstruct lyric segments from Whisper timestamp boundaries plus clean/corrected transcript text.
- Improved Kick/Snare/Hi-hat classification and non-saturated event strengths.
- Added type-specific drum de-bounce.
- Added `min_section_sec` and short-section merging.
- Changed Emotion Curve to non-overlapping analysis windows.
- Added compact `energy_arc` and `emotion_arc`.
- Added category-balanced `director_events`; Snare no longer monopolizes the event list.
- Reduced `llm_input_text` to director-relevant data while keeping dense debug data in `analysis_json`.
