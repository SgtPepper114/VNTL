# 日语语音字幕实测

当前版的游戏语音、翻译费用、首句等待和可选的单句复听见 [FGO 语音实测](fgo-speech.md)。下文保留早期 0.38 秒实时断句的基线。新版默认停顿为 0.58 秒，文件模式不变。

2026-12-18，在 Windows x64 上用 [Google FLEURS 日语测试集](https://huggingface.co/datasets/google/fleurs/tree/main/data/ja_jp)对比本地识别。模型对照不访问翻译服务。以下分开测量录音转写、进程隔离和翻译导出。

## 同一批录音的模型对照

按官方音频归档顺序取前 100 个不同文本 ID，各用第一次出现的录音。前 50 段用来选择方案，接着用未参与选择的 50 段复核。两组分别有 644.88 和 655.02 秒，合计 21 分 39.90 秒、5,033 个参考字符。

| 模型和切段 | 前 50 段 CER | 后 50 段 CER | 合计编辑距离 / 字符 | 合计 CER | 整段完全匹配 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SenseVoice 实时 | 13.37% | 12.87% | 660 / 5,033 | 13.11% | 5 / 100 |
| ReazonSpeech 实时 | 11.30% | 9.80% | 530 / 5,033 | 10.53% | 12 / 100 |
| Whisper 混合实时 | 9.10% | 8.24% | 436 / 5,033 | **8.66%** | 16 / 100 |
| SenseVoice 文件 | 13.21% | 11.90% | 631 / 5,033 | 12.54% | 8 / 100 |
| ReazonSpeech 文件 | 9.75% | 8.44% | 457 / 5,033 | 9.08% | 15 / 100 |
| Whisper 混合文件 | 5.77% | 5.79% | 291 / 5,033 | **5.78%** | 24 / 100 |

**怎样读表**　“实时”使用实时听写的短切段设置重放相同文件。每段开始时重置语音检测和时间轴，将输出按时序拼接，与 `test.tsv` 第三列对比。双方做 Unicode NFKC 和大小写折叠，仅保留字母、数字和组合标记。CER 为逐段字符编辑距离之和除以参考字符总数，越低越好。用 1 − CER 粗略描述字符表现，混合方案约为实时 91.34%、文件 94.22%。包括插入错误，不能解释成逐字命中概率。一段约 13 秒，可能含多条字幕。数字、汉字读法、外来词和专名的写法差异都可能计错。这里没有测翻译准确率。

六轮中所有录音均有输出，未发现字幕重叠、时长非正或结尾越过文件长度 50 毫秒以上。仅核对时间码结构。测试未覆盖真实游戏中多角色抢话、情绪化配音或特殊人名。真实字幕还需等待停顿和模型推理。

### 为何用混合识别

- [SenseVoice](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html) 为原日语 INT8 方案。[ReazonSpeech k2-v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2) 使用 CPU 四线程、INT8 编码器和联合网络、FP32 解码器，输入两端各补 0.9 秒静音，字幕仍按原音轨计时。
- 试验阶段也对比了 [Kotoba Whisper v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0) 量化版。在前 50 段和相同短切段设置下为 299 / 2,461（12.15%）。单用 Whisper Turbo 在部分短片段上出现大量额外文本，达 613 / 2,461（24.91%）。这是选择模型时的探索，仓库没有打包这两种实验模式。
- 最终采用 [whisper.cpp v1.9.2](https://github.com/ggml-org/whisper.cpp/releases/tag/v1.9.2) 的 CUDA 后端和 large-v3-turbo Q5_0 权重。少于 3 秒的片段直接交给 ReazonSpeech。较长片段先用 Whisper，输出为空、与本机静音输出相同、异常冗长或高度重复时再用 ReazonSpeech 复识。静音检测和这些规则仍可能误判。
- 实时语音检测采用 0.38 秒停顿，连续语音在 5 秒附近尝试切段，7 秒强制结束。文件模式允许更多上下文。CPU 使用 0.38 秒停顿、10 / 12 秒切段，混合模式用 0.9 秒、18 / 20 秒。模型载入前或开始采集后的错误均不会扩大音频来源。仅在 GPU 初始化失败且尚未接收字幕时，用 CPU 重新打开同一来源一次。

### 合成背景干扰

对后 50 条录音加同一套可重现的合成和弦与节拍，按整段波形含停顿计算，原声与背景均方根的比值设为 +6 dB。混音后统一峰值再用实时参数重放。

| 模型 | 原录音 CER | 混音后 CER | 混音后整段无输出 |
| --- | ---: | ---: | ---: |
| SenseVoice | 12.87% | 1,049 / 2,572（40.79%） | 9 / 50 |
| ReazonSpeech | 9.80% | 231 / 2,572（8.98%） | 0 / 50 |
| Whisper 混合 | 8.24% | 211 / 2,572（8.20%） | 0 / 50 |

加入干扰也会改变音量和切段边界。混合方案的差距只有一次字符编辑，不能由此推断背景音乐会改善识别。合成干扰的频谱和节奏有限，未测真实游戏配乐。

## 应用隔离与导出

- 使用 [Windows 进程回环](https://learn.microsoft.com/en-us/samples/microsoft/windows-classic-samples/applicationloopbackaudio-sample/) 采集所选进程及其子进程。以 PID 和进程创建时间共同验证身份。进程树可能包含浏览器的多个标签页，独立音频服务则可能在树外。功能取决于 Windows 实际支持，接口失败会报错。
- 两个独立测试进程同时播放不同频率的低音量信号，分别绑定两者。两轮选中频点与无关频点的幅值分别为 121.2673 / 0.0042 和 121.2671 / 0.0099。只说明这次测试的两个频点。
- 另让两个测试进程同时播放内容不同的公开日语录音。源码和打包子进程均只返回所选录音的学校午餐内容。目标退出后停止听写并要求重新选择。离线测试同时覆盖 PID 重用、切换目标、取消在途翻译和 GPU 初始化失败。
- 用两段相同的 [sherpa-onnx 日语样例](https://k2-fsa.github.io/sherpa/onnx/sense-voice/pretrained.html)和静音合成 18.8 秒 MP4，经打包进程导入。混合模式返回 1,900–7,484 ms 和 11,084–16,668 ms 两条。双语 SRT 逐项比对通过，未写入游戏记忆。两句一起补译使用一次 DeepSeek 文本请求，输入 271、输出 58 tokens。前版在同一文件上逐句请求两次，输入 1,121、输出 46。语音切段和识别结果也有变化，此例不能分离批处理和提示词精简各自的贡献。

## 复测

需安装项目依赖，并先让字幕功能缓存相应语音模型。GPU 安装方式见[使用说明](../使用说明.md#语音字幕)。[评分脚本](../tools/speech_benchmark.py)按 SHA-256 检查语料。每个缓存目录首次使用 `--fetch`，之后可去掉该选项离线运行。下列两组分别下载约 45 MB 和 90 MB。输出文件名须未被占用，默认保存 ID、计数、耗时和版本信息。将 `whisper` 改为 `reazon` 或 `sensevoice` 可比较 CPU 方案，去掉 `--live-vad` 可测文件参数。

```powershell
uv run --locked python tools/speech_benchmark.py . --model whisper --live-vad --cache validation/fleurs --out validation/first.json --fetch
uv run --locked python tools/speech_benchmark.py . --model whisper --live-vad --holdout --cache validation/fleurs-extra --out validation/second.json --fetch
uv run --locked python tools/speech_benchmark.py . --model whisper --live-vad --holdout --cache validation/fleurs-extra --out validation/mixed.json --backing-db 6
```

[进程隔离工具](../tools/verify_process_audio.py)只在明确传入 `--play-test-audio` 时启动测试，短暂播放两路测试音并分别录取两个测试进程，使用当前系统音量。

```powershell
uv run --locked python tools/verify_process_audio.py --play-test-audio
```
