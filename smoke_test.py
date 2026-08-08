import math
import numpy as np
import torch

from nodes import FenglairhMusicAnalysisForLLM

sr = 22050
duration = 8.0
t = np.arange(int(sr * duration)) / sr

# 180 BPM click-ish synthetic signal + harmonic bed.
y = 0.05 * np.sin(2*np.pi*220*t)
beat_interval = 60.0 / 180.0
for bt in np.arange(0.2, duration, beat_interval):
    i = int(bt * sr)
    n = min(500, len(y)-i)
    if n > 0:
        env = np.exp(-np.arange(n)/80.0)
        y[i:i+n] += 0.6 * env * np.sin(2*np.pi*80*np.arange(n)/sr)

audio = {
    "waveform": torch.tensor(y, dtype=torch.float32)[None, None, :],
    "sample_rate": sr,
}

node = FenglairhMusicAnalysisForLLM()
out = node.analyze(
    audio=audio,
    runtime_profile="local_h3_audio_drive",
    energy_window_sec=0.5,
    emotion_window_sec=3.0,
    section_target_sec=4.0,
    drum_sensitivity=0.6,
    max_rhythm_events_for_llm=16,
    whisper_output={
        "text": "测试中文歌词",
        "language": "en",
        "tokens": ["<|0.00|>", "xxx", "<|4.00|>", "xxx", "<|8.00|>"],
    },
    creative_brief="测试演唱会MV"
)

print(out[5])
print(out[2][:500])
