# 接入你当前 Minimax H3 音频驱动 MV 工作流

当前工作流可以把：

- `LoadAudioUI → FL_Audio_BPM_Analyzer`
- `FL_Audio_BPM_Analyzer → FL_Audio_Drum_Detector`
- 三路结果 → `TextCombinerSix`

这一段替换成：

```text
LoadAudioUI.audio
   ├────────→ MiniMaxH3ReferenceToVideo.ref_audio_0
   ├────────→ VRGDG_MiniMaxH3AudioDrive.source_audio
   └────────→ Fenglairh Music Analysis for LLM.audio

Qwen3-ASR Transcribe.text
   └────────→ Fenglairh Music Analysis for LLM.qwen_asr_text

Qwen3-ASR Transcribe.language
   └────────→ Fenglairh Music Analysis for LLM.qwen_asr_language

Qwen3-ASR Transcribe.timestamps
   └────────→ Fenglairh Music Analysis for LLM.qwen_asr_timestamps

Fenglairh Music Analysis for LLM.llm_input_text
   └────────→ TextCombiner（与用户“内容：...”合并）
                 ↓
            RHLLMChatNode.prompt
```

原来的 `FL_Audio_BPM_Analyzer` / `FL_Audio_Drum_Detector` 可以：
- 删除；或
- 保留作为可视化/调试对照。

建议 LLM 节点 `role/System Prompt` 增加：

```text
当 runtime_profile=local_h3_audio_drive 时：
- target video duration follows source_duration_sec；
- 不得因为官方 API 的 15 秒限制擅自把当前本地工作流的 24.1 秒压缩成 15 秒；
- 所有镜头时间不得超过 source_duration_sec；
- 原音频由 Audio Drive 锁定并最终复用，因此 H3 提示词主要负责画面、表演、镜头和节奏，不依赖生成额外音频。
```
