[English](README.md) | 简体中文

# gsv-apple

把你自己训练的 **GPT-SoVITS** 声音移植到 **Apple 芯片（Mac / iPhone）上离线运行**的开源工具链和 Swift 6 运行时 SDK（`GSVKit`）。设计目标是**极致的执行效率**：低首包延迟、低内存、在 iPhone 内存压力下不被系统杀掉。

> [!NOTE]
> 当前状态（`v0.1.2`）：**M0 合同、M1 导出工厂（`gsv-vits` + `coreml`）、M2 运行时基线、M3 Swift 端到端链路、`gsv-apple` CLI（含盲听 A/B 实验框架）及 iPhone `GSVDemoApp` 已落地**。`gsv-apple` 支持单/多音色导出、OpenJTalk 词典校验与自动打包、双进程数值质检、无重编译二次封装以及可复现盲听 A/B；根目录 `Package.swift` 支持 SwiftPM 一键集成并自动拉取经 SHA-256 校验的 `OpenJTalk.xcframework`；Studio 本地 WebUI 与 M4（`coreai` / `gsv-cfm`）持续推进中。

## 组成

| 部分 | 运行在哪里 | 做什么 |
| --- | --- | --- |
| **导出工厂与 CLI**（Python `gsv-apple`） | Mac | 读取 `.ckpt` / `.pth`，按导出策略转换成 Core ML 模型，执行"程序尺子（双进程数值核对）+ 耳朵尺子（盲听 A/B）"双重质检 |
| **VoiceBundle**（`bundle_manifest.json`） | 你的磁盘（**永远不进本仓库**） | 工厂与运行时之间唯一的合同，见 [schemas/voicebundle-1.schema.json](schemas/voicebundle-1.schema.json) |
| **运行时 SDK**（Swift `GSVKit`） | iPhone / Mac | 文本 → 音素 → 声音，边算边播；硬件调度与内存回收内置 |
| **示例 App**（`examples/GSVDemoApp`） | iPhone（iOS 18+） | 零权重独立验证宿主 App，直接加载你导出的 `.gsvbundle` 离线发声 |

扩展方向：

- **模型家族**：`gsv-vits`（v1 / v2 / v2Pro / v2ProPlus，已支持）、`gsv-cfm`（v3 / v4，计划中）
- **苹果后端**：`coreml`（iOS 18+，已支持）、`coreai`（iOS 27+，实验）
- **语言前端**：`ja-openjtalk`（已支持），其他语言后续加入
- **导出策略**：分桶、精度、滑窗、计算单元和内存策略都是配置项，见 [policies/presets/](policies/presets/)

## 安装 `GSVKit`（Swift Package Manager）

在你的 `Package.swift` 中添加本仓库依赖（iOS 18+ / macOS 15+，Swift 6.0+）：

```swift
dependencies: [
    .package(url: "https://github.com/Tina-KameHame/gsv-apple.git", from: "0.1.2")
]
```

或在 Xcode 中选择 **File → Add Package Dependencies…** 并输入 `https://github.com/Tina-KameHame/gsv-apple.git`，按需勾选 `GSVKit`、`GSVBackendCoreML`、`GSVFamilyVITS`、`GSVFrontendJA` 等产物。

- **开箱即用**：SwiftPM 会自动从 GitHub Releases 下载并做 SHA-256 校验预构建的 `OpenJTalk.xcframework`（含 `macos-arm64`、`ios-arm64`、`ios-arm64-simulator`），无需本地手动编译 C/C++。
- **可选本地源码覆盖**：如需自行从源码编译并覆盖本地 `OpenJTalk.xcframework`，可运行 `./tools/build_openjtalk.sh --install-link`（本地存在 `swift/GSVKit/Vendor/OpenJTalk.xcframework` 时 `Package.swift` 自动优先使用；运行 `./tools/build_openjtalk.sh --unlink` 可恢复默认远端产物）。

## 快速开始（Mac 导出与验证）

### 1. 环境准备（Scheme 1：独立 `.venv` + 上游固定 commit）

在仓库外或仓库内创建独立的 Python 3.11+ 虚拟环境并安装 `gsv-apple`（仓库始终保持零权重，所有导出产物与上游缓存均落在仓库外部）：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ./python
# 如需在 Mac 上执行真实权重导出与日语 G2P，请在同一 .venv 中安装 PyTorch、coremltools 与 pyopenjtalk
```

- **上游 GPT-SoVITS 代码**：支持通过 `--upstream-dir /path/to/GPT-SoVITS` 复用本机已有的只读检出，或在未传 `--upstream-dir` 时由导出器自动拉取固定 commit 到仓库外缓存目录（`~/Library/Application Support/gsv-apple/`，可通过 `GSV_CACHE_DIR` / `GSV_OUTPUT_ROOT` 覆盖）。
- **日语 OpenJTalk 词典（Mac 导出用）**：下载并做 SHA-256 校验 `open_jtalk_dic_utf_8-1.11`（导出器会自动发现该默认词典目录，无需从源码编译 XCFramework）：

```bash
./tools/build_openjtalk.sh --fetch-dict --skip-build
```

### 2. `gsv-apple` CLI 常用命令

所有输出路径均受 **L4 零权重防火墙**保护，必须位于本 Git 仓库之外（默认输出到 `~/Library/Application Support/gsv-apple/`，所有子命令均支持 `--json`）：

```bash
# 1) 只读检查权重结构、采样率与声码器感受野
gsv-apple inspect \
  --gpt /path/to/gpt.ckpt \
  --sovits /path/to/sovits.pth \
  --upstream-dir /path/to/GPT-SoVITS

# 2) 规划分桶、滑窗与内存估算（支持预设名或自定义 YAML，可用 --set 覆盖任意策略维度）
gsv-apple plan \
  --policy balanced_dialogue \
  --set buckets.acoustic=96,128,192,256 \
  --corpus /path/to/dialogue.txt

# 3) 导出并执行双进程数值校验（单音色，自动打包已校验的 OpenJTalk 词典；ear_review 始终保持 pending）
gsv-apple export \
  --gpt /path/to/gpt.ckpt \
  --sovits /path/to/sovits.pth \
  --bundle-id my-voice-v1 \
  --policy balanced_dialogue \
  --ref-audio /path/to/ref.wav \
  --ref-text "こんにちは。テスト音声です。" \
  --out ~/Library/Application\ Support/gsv-apple/bundles/my-voice-v1.gsvbundle

#    多音色导出可重复传入 --voice name=wav_path::ref_text[::lang] 或 --voices-json voices.json；
#    如需自定义词典可附加 --user-dict /path/to/user.dict，跳过默认词典可传 --no-dict

# 4) 校验装箱单合同、目录/文件 SHA-256 与 Core ML MIL 不变量（传 --gpt/--sovits 可附加双进程数值比对）
gsv-apple verify ~/Library/Application\ Support/gsv-apple/bundles/my-voice-v1.gsvbundle

# 5) 免重编译二次封装：增删音色、更新词典或切换内存策略（如 low_memory_iphone）
gsv-apple bundle ~/Library/Application\ Support/gsv-apple/bundles/my-voice-v1.gsvbundle \
  --out ~/Library/Application\ Support/gsv-apple/bundles/my-voice-lowmem.gsvbundle \
  --memory-policy low_memory_iphone \
  --user-dict /path/to/user.dict
```

### 3. 可复现盲听 A/B（`gsv-apple ab`）

两把尺子严格分离：只有程序尺子通过（`numeric.status == "pass"`）且完成盲听揭晓后，带上显式 `--confirm` 才允许写入 `ear_review = "approved"`：

```bash
# 1) 生成盲听会话（--synthesize 在独立 apple_runtime 进程用固定种子合成双侧 WAV；
#    也可改用 --baseline-audio-dir / --candidate-audio-dir 导入已渲染音频）
gsv-apple ab create \
  --baseline ~/Library/Application\ Support/gsv-apple/bundles/base.gsvbundle \
  --candidate ~/Library/Application\ Support/gsv-apple/bundles/cand.gsvbundle \
  --synthesize \
  --seed 42 \
  --session-id round-01

# 2) 先听 <session>/blind/<case_id>_{A,B}.wav，逐条或批量打标（支持 A / B / tie，此时不泄露映射）
gsv-apple ab label \
  --session ~/Library/Application\ Support/gsv-apple/ab-sessions/round-01 \
  --case T1 --preference tie --notes "齿音和停顿基本无差别"

# 3) 全部打标后揭晓映射、6 维策略差异、体积变化、冷暖首包/RTF/内存（缺失的真机指标显式标为 unmeasured）
gsv-apple ab reveal \
  --session ~/Library/Application\ Support/gsv-apple/ab-sessions/round-01

# 4) 显式确认决定（--update-candidate-manifest 同步写回候选 bundle_manifest.json 并重新校验）
gsv-apple ab decide \
  --session ~/Library/Application\ Support/gsv-apple/ab-sessions/round-01 \
  --decision approve \
  --confirm \
  --notes "盲听持平但低内存与体积更优" \
  --update-candidate-manifest
```

### 4. 在 iPhone 上运行 `GSVDemoApp`

1. 直接打开 Xcode 工程（SwiftPM 会自动下载并校验 `OpenJTalk.xcframework`）：
   ```bash
   open examples/GSVDemoApp/GSVDemoApp.xcodeproj
   ```
2. 在 Xcode 的 **Signing & Capabilities** 中选择你的个人开发团队（必要时调整 Bundle Identifier），真机运行。
3. 将导出的 `.gsvbundle`（已自动包含 `frontend/open_jtalk_dic_utf_8-1.11/`）通过 AirDrop 或「文件」放入 **我的 iPhone → GSV Demo** 目录即可离线试听。详细步骤与可选本地源码覆盖方式见 [examples/GSVDemoApp/README.md](examples/GSVDemoApp/README.md)。

## 已知问题（Known Issues, v0.1.2）

- 单段长文本中出现句中终结标点（如 `。`）时，上游默认 `repetition_penalty` 可能导致偶发提前结束。实测基准与候选缓解方案见 [docs/architecture.md](docs/architecture.md) 第 11 节第 9 条及 [Issue #1](https://github.com/Tina-KameHame/gsv-apple/issues/1)。

## 先读这两份

1. [docs/architecture.md](docs/architecture.md)：架构蓝图（中文）。讲清"不可动的基线"和"可插拔的插件与配置"的边界，以及硬件调度、内存回收与本地调优盲听工作台的设计。
2. [AGENTS.md](AGENTS.md)：贡献者和 AI 编程助手必须遵守的规则（英文）。

## 可选的外部集成（不属于本项目）

GSVKit 只负责"把文字变成声音并播放出来"。宿主 App 可以通过 `AudioStreamPlayer` 的 `onPCMChunkScheduled` 回调拿到每个即将播放的 PCM 块（带采样率和样本位置），在自己的工程里实现：

- 波形或频谱可视化；
- 根据音量包络驱动的口型动画（例如 Live2D 等 2D/3D 角色）；
- 情绪或表情路由：把自己的业务标签映射到装箱单里的某个声音提示（`voices`）。

这些功能、相关代码和素材**都不会进入本仓库**。

## 零权重承诺

本仓库**永远不包含**模型权重、编译后的模型、参考音频或特征、词典，以及任何角色或场景素材。我们用五层防护来保证：`.gitignore`、提交前扫描、CI 扫描、导出器拒绝在仓库内输出、测试只用现场生成的随机小权重。详见 [docs/architecture.md](docs/architecture.md) 第 8 节。

## 许可证

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE)。第三方组件（OpenJTalk、naist-jdic、MeCab、hts_engine API）的许可声明与上游边界说明见 [NOTICE](NOTICE)。
