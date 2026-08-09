# ComfyUI Fenglairh Music Analyzer

一个用于 **音乐 MV / 数字人 MV → LLM 导演 → MiniMax H3** 的 ComfyUI 自定义节点。

## 节点

### Fenglairh Music Analysis for LLM

输入：

- `audio`：ComfyUI `AUDIO`
- `runtime_profile`
  - `local_h3_audio_drive`：跟随实际音频时长
  - `official_h3_api`：由 LLM 按官方 H3 接口限制处理
- `energy_window_sec`：Energy Curve 采样窗口，默认 `0.5s`
- `emotion_window_sec`：Emotion Proxy 分析窗口，默认 `4s`
- `section_target_sec`：无监督音乐结构分段目标长度
- `drum_sensitivity`：鼓点检测灵敏度
- `max_rhythm_events_for_llm`：传给 LLM 的强节奏事件数量上限
- 可选 `whisper_output`：直接连接 MTB `WHISPER_OUTPUT`
- 可选 `transcript_text`：若你已经有清洗后的歌词文本，可直接传入
- 可选 `creative_brief`：MV 创作需求

输出：

- `source_audio`：原音频透传，可继续接 H3 `ref_audio` / Audio Drive
- `analysis_json`：完整分析 JSON
- `llm_input_text`：**推荐直接接到你的 LLM Prompt**
- `energy_curve_json`
- `emotion_curve_json`
- `summary`
- `bpm`
- `visual_bpm`

## 分析内容

节点一次完成：

- 音频时长 / sample rate
- BPM
- Beat 时间
- 估算的视觉 BPM（例如 184 BPM → 92 BPM 的半速导演节奏）
- 估算 Bar Start
- Kick / Snare / Hi-hat / Onset，带去重和强度
- RMS Energy Curve
- Energy Rise / Fall / Peak
- 无监督音乐结构边界
- DSP Emotion Proxy Curve
- Whisper 输出清洗
  - 删除 waveform / tensor / tokens 等对 LLM 无用数据
  - 保留 text / segments / timestamp boundary
  - 自动发现 `language=en` 但文本明显为中文的情况
- 自动生成 Phrase-Aligned Cut Points
- 自动生成适合 MV LLM 的紧凑 JSON

## 重要说明：Emotion Curve

这里的 `emotion.curve` 是 **DSP 音频代理情绪**，不是歌词语义情绪分类器。

它通过：

- RMS 能量
- Onset 密度
- BPM
- 频谱亮度
- Major / Minor 候选

估计：

- arousal
- valence proxy
- gentle / yearning / intense / uplifting_release 等视觉导演标签

最终人物表演情绪仍建议由 LLM 融合：

`歌词语义 + 用户要求 + Emotion Proxy + Energy Curve`

这样比仅仅使用一个音乐情绪分类器更适合 MV 导演。

## 安装

将整个文件夹放到：

```text
ComfyUI/custom_nodes/ComfyUI_FenglairhMusicAnalyzer
```

然后在 ComfyUI Python 环境安装依赖：

```bash
pip install -r ComfyUI/custom_nodes/ComfyUI_FenglairhMusicAnalyzer/requirements.txt
```

重启 ComfyUI。

添加节点：

```text
Fenglairh
└── Audio
    └── Fenglairh Music Analysis for LLM
```

## 你当前工作流推荐接法

```text
LoadAudioUI
   │
   ├─────────────────────────────→ MiniMax ref_audio_0
   │
   ├─────────────────────────────→ VRGDG MiniMax H3 Audio Drive
   │
   └→ Fenglairh Music Analysis for LLM
             ↑
      WHISPER_OUTPUT（可选）
             │
             ├→ llm_input_text
             │        ↓
             │   TextCombiner
             │        +
             │   用户创作需求
             │        ↓
             │   RHLLMChatNode
             │        ↓
             └──── H3 Prompt
```

实际上也可以把 `source_audio` 输出继续接到 H3，这样从节点本身透传同一份音频。

## 建议替换你当前的三路原始输入

原来：

```text
WHISPER_OUTPUT
beat_positions
drum_times_json
    ↓
TextCombinerSix
```

改成：

```text
WHISPER_OUTPUT ─┐
                ↓
AUDIO ──→ Fenglairh Music Analysis for LLM
                ↓
          llm_input_text
                ↓
             LLM
```

这样 LLM 不再直接看到：

- waveform tensor
- byte-level tokens
- beat_frames
- 70 个未经清洗的 snare 点
- 大量无用调试字段

## 推荐 LLM System Prompt 补充

```text
当输入中存在 [MUSIC_ANALYSIS_JSON] 时：
1. 将其视为音乐导演控制数据，不要在最终提示词中原样复述 JSON。
2. 优先级：歌词/phrase boundary > section > emotion > energy > strong rhythm > kick/snare > micro onset。
3. 禁止每个 beat 都切镜。
4. energy 控制动作幅度、运镜速度、光效和镜头密度。
5. emotion curve 是 audio proxy，人物语义情绪必须结合歌词和用户意图。
6. runtime_profile=local_h3_audio_drive 时，遵循 source_duration_sec，不要擅自裁剪到 15 秒。
```


## v0.1.1 推荐参数

```text
runtime_profile = local_h3_audio_drive
energy_window_sec = 0.5
emotion_window_sec = 4.0
section_target_sec = 6.0
min_section_sec = 3.0
drum_sensitivity = 0.60
max_rhythm_events_for_llm = 24
```

### 旧工作流兼容说明

`min_section_sec` 是 v0.1.1 新增的可选参数，放在旧参数之后。这样 ComfyUI 按位置保存的旧版工作流仍会把 `0.60` 读作 `drum_sensitivity`、把 `24` 读作 `max_rhythm_events_for_llm`，不会再出现 `min_section_sec=0.6` 或 `max_rhythm_events_for_llm=None` 的校验错误。

如果工作流曾在输入顺序不兼容的 v0.1.1 中打开并保存，错误值也可能已经写进 `widgets_values`。节点的前端扩展会在工作流加载时识别并迁移这种历史数据：错位的三个参数会恢复到各自字段，原有 `creative_brief` 文本会被保留，`max_rhythm_events_for_llm=0` 和无效的 `min_section_sec` 会恢复为安全默认值。更新后请重启 ComfyUI，并刷新浏览器页面后再运行工作流。

### `transcript_text` 最佳用法
- `whisper_output`：继续连接 MTB 的 `WHISPER_OUTPUT`，用于时间边界。
- `transcript_text`：如果你有准确/修正后的歌词，接这里。v0.1.1 会按 Whisper 时间边界重建 `lyrics.segments`。
- 没有准确歌词时可留空，节点会使用 ASR 的 `text` 尝试重建。
