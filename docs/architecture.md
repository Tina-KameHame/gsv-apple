# gsv-apple 架构蓝图：让 GPT-SoVITS 声音在 Apple 芯片上跑到极致

日期：2026-12-14 · 状态：**v0.1.2 已发布（M0 合同、M1 导出工厂、M2 运行时基线、M3 Swift 端到端链路、`gsv-apple` CLI + 盲听 A/B 及 iPhone `GSVDemoApp` 已落地）**（含 [ADR-0001](adr/0001-gsvaudio-host-session-and-pcm-stream.md)、[ADR-0002](adr/0002-gsvruntime-memory-lifecycle-singleflight-and-truncation.md) 与 [ADR-0003](adr/0003-audio-lifecycle-and-sampler-top-p-parity.md)；Studio 本地 WebUI 与 M4 `coreai`/`gsv-cfm` 持续推进中）· 规则手册：[AGENTS.md](../AGENTS.md) · 项目简介：[README.md](../README.md)

> [!IMPORTANT]
> **设计立场：执行效率第一。** 所有架构决定都以 Apple 芯片上的**延迟、内存和能耗**为唯一裁判。我们不为了"代码更好懂"而牺牲运行效率；先把它做到最快、最省，再用这份文档把原理讲清楚。

本项目的工程经验来自一次完整的真机移植：一个微调后的 GPT-SoVITS `v2ProPlus` 声音，在 `A19 Pro`（iOS 26）iPhone 上实现了热态长句首包约 `1.9 s`、进程物理内存约 `190 MiB`。当时用到的 `MLState` 原地 KV 缓存、多功能静态分桶、`W=160` 掩码滑窗声码器、离线参考特征、MIL 负轴规范化、OpenJTalk 静态库和 Swift 流式播放，在这里都被提炼成通用、可配置的组件。

---

## 1. 大图：导出工厂 → 装箱单 → 运行时

用一个比喻来理解：

- **Mac 导出工厂（Python `gsv_apple`）**：把用户训练好的权重拆开，改造成苹果芯片能高效执行的模型包，并做质检。
- **集装箱（VoiceBundle）**：工厂产出的文件夹，里面有模型包、参考声音提示包和一张**装箱单 `bundle_manifest.json`**。
- **运行时（Swift `GSVKit`）**：在 iPhone / Mac 上按装箱单接线，边算边播。

```text
┌──────────────── Mac 导出工厂（Python，gsv_apple）────────────────┐
│ 输入：GPT .ckpt + SoVITS .pth + 参考 .wav + 参考台词             │
│   1. 嗅探权重 → 模型家族（gsv-vits / gsv-cfm）                   │
│   2. 读导出策略（分桶 / 精度 / 滑窗 / 计算单元 / 内存）          │
│   3. PyTorch 包装 → 图捕获 → 苹果后端编译（coreml / coreai）     │
│   4. 双尺子质检：程序尺子（数值对比）+ 耳朵尺子（盲听）          │
│   5. 离线预计算声音提示包（VoicePrompt）                         │
└───────────────────────────────┬──────────────────────────────────┘
                                │  只通过 VoiceBundle v1 交接
                                ▼
            ┌────────────── VoiceBundle（在仓库之外）──────────────┐
            │ bundle_manifest.json  ← 合同：schemas/voicebundle-1  │
            │ models/   *.mlmodelc 或 *.aimodel / *.aimodelc       │
            │ voices/   每个声音提示一个 .bin                      │
            └───────────────────────────┬──────────────────────────┘
                                        ▼
┌──────────────── iPhone / Mac 运行时（Swift，GSVKit）─────────────┐
│ 文本 → 语言前端 → 家族流水线（GPT → 声学 → 声码器）              │
│   → AudioChunk 流（自带采样率）→ AudioStreamPlayer（AVAudioEngine）│
│   硬件调度 + MemoryBudgetManager 全程管理算力与内存              │
└──────────────────────────────────────────────────────────────────┘
```

工厂和运行时**只靠装箱单沟通**，装箱单的结构由 [voicebundle-1.schema.json](../schemas/voicebundle-1.schema.json) 定义。工厂新增一个家族或后端时，运行时的播放、取消和内存管理代码一行都不用改。

---

## 2. 五条效率原则

| # | 原则 | 落到实处 |
| --- | --- | --- |
| 1 | **静态派发，热路径零抽象开销** | 家族流水线写成泛型 `VITSPipeline<Backend: InferenceBackend>`。编译器为每个后端生成专用代码，热路径没有 `any` 存在类型装箱、没有协议见证表的间接调用；跨模块的热函数标 `@inlinable` / `@usableFromInline`，让泛型特化能跨过 module 边界 |
| 2 | **GPT 每步零堆分配** | top-k 采样使用预分配的连续 scratch 缓冲（`UnsafeMutableBufferPointer<Float>`），温度缩放、`exp`、求和用 Accelerate `vDSP` / `vForce`；输入张量只创建一次、每步原地改写；输出写进预分配缓冲（Core ML `MLPredictionOptions.outputBackings`，Core AI `outputViews`）。每步没有字典查找、没有字符串拼接 |
| 3 | **张量由后端持有** | 阶段之间传递不透明的 `TensorHandle`，基线不碰里面的字节；只在真正需要 CPU 读数据的边界复制（采样用的 logits、最终 PCM） |
| 4 | **内存预算是一等公民** | `MemoryBudgetManager` 负责 LRU 分桶缓存、系统内存压力响应、KV 状态生命周期和 scratch 池收缩（第 5 节） |
| 5 | **按模块调度算力** | 每个 artifact 单独指定计算单元，后台预热下一个桶（第 5.1 节） |

**为什么不用"通用执行计划虚拟机"？** 让装箱单里放一个 `execution_plan[]`、由 Swift 解释器逐条执行，看起来很灵活，但每个 GPT 步、每个 ODE 步都要付出动态派发、按字符串查表和类型擦除的张量包装成本，编译器也无法跨阶段内联。我们选择**泛型 + 显式流水线**：每个家族用几十行 Swift 把基线提供的积木按顺序拼起来，所有数字都来自装箱单。这样编译器能看到整条热路径，顺带也让代码可以从上往下直接读懂。

---

## 3. 不可动的基线 vs 可插拔插件与配置项

### 3.1 比喻：承重墙、插座、家具、装修方案

- **承重墙（不可动的基线）**：对"模型长什么样"一无所知，只认合同和接口。
- **插座（协议）**：`InferenceBackend`、`ModelFamilyPipeline`、`TextFrontend`。
- **家具（插件）**：只要插头符合插座规格，就可以随时更换。
- **装修方案（配置项）**：不写代码，改一份 YAML 就能调整，例如分桶、精度、内存策略。

### 3.2 边界总表

| 类别 | 内容 | 强制手段 |
| --- | --- | --- |
| **不可动的基线**（Python） | `gsv_apple.core`：schema 与语义校验、插件注册表、子进程阶段运行器、通用规划器（分桶 / 滑窗 / 精度矩阵）、双尺子指标框架、零权重扫描器 | CI import 规则：禁止 import `torch` / `coremltools` / `coreai_torch` / 任何插件 |
| **不可动的基线**（Swift `GSVRuntime`） | 装箱单解码；三大协议；`TensorHandle`；可复用阶段运行器（`ARSemanticRunner`、`BucketedGraphRunner`、`WindowedVocoderRunner`）；零分配 top-k 采样器；取消令牌；串行推理队列；**硬件调度器**与 **`MemoryBudgetManager`** | SwiftPM 依赖图：基线 target 不依赖 `CoreML` / `CoreAI` 或任何插件 target，写了 `import CoreML` 就编译失败 |
| **不可动的基线**（Swift `GSVAudio`） | `AudioStreamPlayer`（`AVAudioEngine`，采样率无关，可取消有界背压，`.dataPlayedBack` 完成语义，硬件播放样本时钟）+ `StreamingSynthesizerCoordinator`，以及一个可选回调 `onPCMChunkScheduled` | 同上 |
| **不可动的基线**（合同） | [voicebundle-1.schema.json](../schemas/voicebundle-1.schema.json)、[export-policy-1.schema.json](../schemas/export-policy-1.schema.json) | Python 与 Swift 两侧按同一份 schema 校验 |
| **插件轴 ①** `ModelFamily` | `gsv-vits`（v1 / v2 / v2Pro / v2ProPlus）、`gsv-cfm`（v3 / v4） | 一个 Python 子包 + 一个 Swift target |
| **插件轴 ②** `AppleBackend` | `coreml`（iOS 18+）、`coreai`（iOS 27+，实验） | 同上；`coreai` 用 `#if canImport(CoreAI)` + `@available(iOS 27, *)` 隔离 |
| **插件轴 ③** `LanguageFrontend` | `ja-openjtalk`（未来增加其他语言） | 同上 |
| **配置轴 ④** `ExportPolicy` | 分桶、滑窗、精度、计算单元、CFM 步数、内存策略 | 纯数据：[policies/presets/](../policies/presets/) 下的 YAML，导出时解析成最终值写进装箱单 |

### 3.3 永远不许写死在基线里的东西

采样率（`24 kHz` / `32 kHz` / `48 kHz`）、hop、分桶表、滑窗宽度与缓冲边、KV 容量、精度、计算单元、模型文件名与函数名、条件张量名、音素表、声音提示名。这些全部来自装箱单或策略文件；声音提示名是自由字符串，不是 Swift `enum`。

---

## 4. 四条扩展轴

### 4.1 ModelFamily：按"结构"分家，而不是按版本号

**时间线陷阱**：`v2Pro` / `v2ProPlus` 发布得**比** `v3` / `v4` **晚**，但仍然是 `v2` 的 VITS 结构。所以我们按声学结构分家：

| | `gsv-vits` | `gsv-cfm` |
| --- | --- | --- |
| 覆盖版本 | v1 / v2 / v2Pro / v2ProPlus | v3 / v4（之后的版本拿到真实权重核对后，以 schema 小版本加入） |
| 第一阶段 | 自回归 GPT 生成语义编号 | 同一套自回归 GPT 运行器 |
| 第二阶段 | VITS `prior + flow` 在一个桶里整段算出隐变量 | 条件流匹配（CFM）：从噪声出发解 `N` 步常微分方程，并把**参考梅尔频谱接在前面"续画"（outpainting）** |
| 声码器输入 | 隐变量帧 | 梅尔帧 |
| 典型输出采样率 | `32 kHz` | `24 kHz`（v3）/ `48 kHz`（v4） |
| 声音提示包 | 参考音素、参考语义编号、音色向量（几 KB） | 另外还需要参考梅尔频谱（几十 ~ 几百 KB） |

> [!WARNING]
> 表里的数字只是**帮助理解的典型值**。代码一律从权重 config 读出并写进装箱单，**不为任何未经实测的版本预埋常量**。

**基线协议（示意）**：

```swift
// GSVRuntime -- illustrative sketch, not final code.
public protocol InferenceBackend: Sendable {
    associatedtype Tensor: TensorHandle          // backend-owned storage (MLMultiArray / NDArray)
    associatedtype Function: CompiledFunction where Function.Tensor == Tensor
    static var capabilities: BackendCapabilities { get }   // stateful KV, multifunction, output backings...
    func loadFunction(_ artifact: ArtifactRef, name: String, units: ComputeUnits) async throws -> Function
}

public protocol ModelFamilyPipeline: Sendable {
    associatedtype Backend: InferenceBackend
    func synthesizeSegment(_ segment: borrowing FrontendSegment,
                           voice: borrowing VoicePrompt<Backend.Tensor>,
                           context: inout SynthesisContext<Backend>,   // scratch pools, caches, token
                           emit: (borrowing AudioChunk) throws -> Void) throws
}
```

**`gsv-vits` 流水线（示意）**：

```swift
public struct VITSPipeline<Backend: InferenceBackend>: ModelFamilyPipeline {
    @inlinable
    public func synthesizeSegment(_ segment: borrowing FrontendSegment,
                                  voice: borrowing VoicePrompt<Backend.Tensor>,
                                  context: inout SynthesisContext<Backend>,
                                  emit: (borrowing AudioChunk) throws -> Void) throws {
        // 1. GPT: prefill once, then one stateful step per token into a reused scratch buffer.
        let codes = try semantic.decode(segment.phoneIDs, voice, &context)
        // 2. Bucket key is family semantics: max(semantic codes, phonemes).
        let bucket = try config.acoustic.buckets.select(max(codes.count, segment.phoneIDs.count))
        // 3. prior + flow over the whole segment inside one static bucket.
        let latent = try acoustic.run(codes, segment.phoneIDs, voice, bucket, &context)
        // 4. Fixed W-frame masked vocoder windows, emitted as soon as each is ready.
        try vocoder.stream(latent, window: config.vocoder.window, &context, emit: emit)
    }
}
```

**`gsv-cfm` 流水线（示意）**：

```swift
public struct CFMPipeline<Backend: InferenceBackend>: ModelFamilyPipeline {
    @inlinable
    public func synthesizeSegment(_ segment: borrowing FrontendSegment,
                                  voice: borrowing VoicePrompt<Backend.Tensor>,
                                  context: inout SynthesisContext<Backend>,
                                  emit: (borrowing AudioChunk) throws -> Void) throws {
        let codes = try semantic.decode(segment.phoneIDs, voice, &context)
        let cond  = try encoder.run(codes, segment.phoneIDs, voice, &context)    // codes -> mel-rate condition
        var prompt = voice.referenceMel                                           // outpainting starts here
        for chunk in cond.chunks(config.cfm.chunkFrames, overlap: config.cfm.overlapFrames) {
            // N ODE steps; with loop == .host each step is one call and a cancellation point.
            let mel = try ode.solve(chunk, prompt: prompt, steps: config.cfm.steps, &context)
            prompt = mel.tail(config.cfm.promptFrames)                            // next chunk continues from here
            try vocoder.stream(mel, window: config.vocoder.window, &context, emit: emit)
        }
    }
}
```

两条流水线的**出口完全一样**：一串带采样率的 `AudioChunk`。

**CFM 的取舍**：

- **首包时间**：至少要等第一块完成 `N` 步 ODE，因此必须分块续画。
- **`loop: host`（默认）**：步数在运行时可调，每步都能检查取消；代价是 `N` 次调用。配合输出缓冲复用（`outputBackings` / `outputViews`），每步的宿主开销可以压到很小。
- **`loop: unrolled`**：调用次数最少，但步数在导出时就固定了，并且只能在块与块之间取消。

**家族插件的 Python 侧职责**：权重嗅探器；**不含数据相关控制流、静态形状**的导出包装器（两个后端共用）；声码器感受野计算器；声音提示提取器；形状忠实的微型权重工厂（第 7 节）。

### 4.2 AppleBackend：Core ML 与 Core AI

| | `coreml`（主力，已实战验证） | `coreai`（实验，WWDC26） |
| --- | --- | --- |
| 最低系统 | iOS 18+ / macOS 15+ | iOS 27+ |
| 图捕获 | `torch.jit.trace` + `coremltools`（有状态 GPT 用 `ct.StateType`） | `torch.export.export` + `coreai-torch` |
| 后端专属图修补 | MIL 负轴规范化（避免 iOS 26 设备端 MLIR 断言）、只写状态防消除锚点、FP16 常数下溢钳位 | 实测后补充 |
| 编译与分发 | `xcrun coremlcompiler` → `.mlmodelc` | `coreai-build package` → 通用 `.aimodel`（设备首次加载时特化并缓存）；`coreai-build compile --platform iOS --min-deployment-version 27.0 [--preferred-compute gpu\|neural-engine]` → 按芯片特化的 `.aimodelc` |
| 多尺寸档位 | Multifunction + `MLModelConfiguration.functionName` | 以 SDK 实测为准 |
| KV 缓存 | `MLState` 原地更新 | 可变 `NDArray` 状态（以实测为准） |
| 零分配 I/O | 输入：用 `MLMultiArray(dataPointer:shape:dataType:strides:deallocator:)` 包住自有缓冲；输出：`MLPredictionOptions.outputBackings`；读写一律按 stride（GPU/ANE 可能有行对齐填充） | `NDArray` + `outputViews` 零拷贝 |
| Objective-C 临时对象 | 每次调用都包在 `autoreleasepool` 里 | 视桥接方式决定 |

**分工**：家族负责"数学"（掩码、缓冲边、注意力偏置），后端负责"捕获与编译"。同一个家族包装器可以同时喂给两个后端，前提是它从第一天起就满足 `torch.export` 的约束。

**能力标志**：每个后端声明自己支持什么（有状态 KV、多函数、输出缓冲、零拷贝），装箱单用 `backend.required_capabilities` 声明需要什么，加载模型之前就会核对。家族代码按能力走分支，不写 `if backend == .coreml`。

### 4.3 LanguageFrontend：文本 → 音素编号

- 合同：`文本 → [FrontendSegment{ phoneIDs }]`，并声明产出的音素表版本 `symbol_set`。如果和装箱单里的不一致，**在加载时直接报错**。
- 第一个插件 `ja-openjtalk`：OpenJTalk 编译成 `XCFramework`，配合标准词典与用户词典。框架和词典由脚本在本地下载 / 编译并校验 sha256，不进仓库。
- 前端可以在装箱单的 `frontend.artifacts` 里声明自己的模型（例如某些语言需要的文本编码器），由同一个后端加载，同样受内存预算管理。

### 4.4 ExportPolicy：纯数据的"装修方案"

CLI、WebUI Studio 和 Agent `SKILL.md` 读的是同一份 YAML，结构由 [export-policy-1.schema.json](../schemas/export-policy-1.schema.json) 校验。项目自带三份预设：

| 预设 | 场景 | 关键取舍 |
| --- | --- | --- |
| [short_interactive.yaml](../policies/presets/short_interactive.yaml) | 助手、游戏短句 | 小桶、`core_frames: 64` 让首块更早出来（缓冲边开销从 25% 升到 50%）、积极预热 |
| [balanced_dialogue.yaml](../policies/presets/balanced_dialogue.yaml) | 对话类应用（默认） | 真机验证过的组合：全 FP16、`128 + 2 × 16`、最多 2 个常驻桶 |
| [low_memory_iphone.yaml](../policies/presets/low_memory_iphone.yaml) | 旧机型或宿主本身很吃内存 | GPT `w8`、只留 1 个常驻桶、关闭预热、每句结束释放 KV、更激进的压力响应 |

规划器在**基线**里，是通用代码：

1. **分桶规划器**：根据用户语料的长度分位数（P50 / P95 / P99）选档位，目标是让期望补零浪费 `Σ p(len) × (bucket(len) − len) / bucket(len)` 尽量小，同时满足 `max_buckets_per_stage` 和内存上限。**桶键由家族定义**：`gsv-vits` 用 `max(语义编号数, 音素数)`，`gsv-cfm` 用梅尔帧数。
2. **滑窗规划器**：每个窗口 = `core` 帧 + 左右各 `halo` 帧，强制 `halo ≥ 感受野`。满足时，接缝在数学上与整句一次生成一致，不需要交叉淡化。
3. **精度矩阵**：按模块选择 `fp32` / `fp16` / `w8` / `w4` / `mixed`（例如声码器里关键算子保持 `fp32`，守住高频）。先自动跑完程序尺子（体积、每步耗时、ANE 占比、SNR、4–16 kHz LSD、KL），再生成**乱序 A/B 盲听页**，由用户耳朵锁定。装箱单里的 `quality_gate.ear_review` 在用户确认前一直是 `pending`。

---

## 5. 硬件调度与内存回收（运行时的核心）

### 5.1 按模块调度算力

| 模块 | 推荐计算单元 | 原因 |
| --- | --- | --- |
| GPT `step`（有状态，每次 1 个 token） | `cpu_and_gpu` | 每步计算量很小，主要成本是调度。ANE 与 CPU/GPU 之间来回切换的开销，会比计算本身还大 |
| GPT `prefill`、`prior + flow`、CFM 编码器 | `cpu_and_gpu`（实测后可改） | 形状静态但含注意力，GPU 稳定 |
| 声码器（固定 `W` 帧卷积） | `all` / `cpu_and_neural_engine` | 计算密集、形状固定，正适合 ANE（参考项目中超过六成算子落在 ANE） |

**后台预热**（`prewarm.strategy: predicted_bucket`）：

```text
时间 →
推理串行队列 : [前端 G2P][GPT prefill][step step step ... EOS][prior+flow @桶B][声码器窗 1][窗 2]…
后台工具队列 :      [按音素数预测桶 B → 异步加载 prior_B / flow_B]
                     ↑ 仅当 os_proc_available_memory() ≥ prewarm.min_available_mb 时才启动
```

GPT 逐字生成通常要几百毫秒到几秒，正好把下一个桶的加载时间"藏"进去。预测错了也不会出错，只是到真正要用时再同步加载。

### 5.2 `MemoryBudgetManager`

iOS 没有交换分区，内存一紧张，系统（Jetsam）会直接杀掉进程。`MemoryBudgetManager` 由四个部件组成：

| 部件 | 做什么 |
| --- | --- |
| **LRU 分桶缓存** | 每个分桶阶段最多常驻 `max_resident_buckets` 个已加载函数（默认 1–2）。句长跨桶时淘汰最久未用的；**正在执行的桶被钉住，绝不淘汰** |
| **`MemoryPressureMonitor`** | 监听 `DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical])`，可选接入宿主的内存警告与进入后台事件；用 `os_proc_available_memory()` 读取剩余可用内存 |
| **Scratch 池** | 采样、I/O 缓冲按最大桶预分配并复用；收到压力事件时收缩到当前需要的大小 |
| **KV 状态生命周期** | `retain_between_utterances` 决定句与句之间是否保留 KV 状态（保留更快，释放更省）；压力大时释放 |

**压力事件如何不拖慢热路径？** 监听器运行在自己的队列上，只做一件事：原子地设置一个"待处理压力等级"标志。推理队列在**安全点**（与取消检查相同的位置：每个 GPT 步、每个 ODE 步、每个声码器窗口、阶段之间）读这个标志，再按装箱单 `memory_policy.pressure_response` 里的顺序执行回收动作。因此热路径上没有锁，只有一次原子读。

| 等级 | 默认动作（以 `balanced_dialogue` 为例） |
| --- | --- |
| `warning` | 取消预热 → 淘汰空闲桶 → 收缩 scratch 池 |
| `critical` | 以上全部 + 释放 KV 状态 |
| `background` | 取消预热 → 淘汰空闲桶 → 释放 KV 状态 |
| `release_all_models`（仅在低内存预设中出现） | 在安全点取消当前合成并卸载全部模型，下次说话时重新加载 |

**每步 `autoreleasepool`（强制）**：每次通过 Objective-C 桥接的后端调用（`MLMultiArray`、`MLDictionaryFeatureProvider` 等）都必须包在 `autoreleasepool { }` 里。否则 200 多个 GPT 步或几十个声码器窗口产生的临时对象，会一直堆到整句结束才释放。

---

## 6. VoiceBundle v1 合同

### 6.1 目录结构

```text
MyVoice.gsvbundle/                 # always lives OUTSIDE the git repository
├── bundle_manifest.json
├── models/
│   ├── semantic.mlmodelc          # or .aimodel / .aimodelc
│   ├── acoustic.mlmodelc          # gsv-vits: prior + flow (multifunction buckets)
│   └── vocoder.mlmodelc
├── voices/
│   ├── default.bin                # VoicePrompt: several tensors at declared offsets
│   └── soft.bin
└── quality/
    └── numeric.json
```

### 6.2 `gsv-vits` 示例（Core ML，32 kHz）

```json
{
  "schema": "gsv-voicebundle/1.0",
  "requires_runtime": "0.1",
  "bundle_id": "example-voice",
  "family": { "id": "gsv-vits", "variant": "v2ProPlus", "config_version": 1 },
  "audio": { "sample_rate": 32000, "channels": 1, "sample_format": "float32" },
  "frontend": { "id": "ja-openjtalk", "symbol_set": "gsv-symbols-v2" },
  "backend": { "id": "coreml", "min_os": { "iOS": "18.0", "macOS": "15.0" },
               "required_capabilities": ["stateful_kv", "multifunction"] },
  "artifacts": {
    "semantic": { "path": "models/semantic.mlmodelc", "format": "mlmodelc", "sha256": "<64 hex>", "bytes": 0,
                  "precision": "fp16", "compute_units": "cpu_and_gpu",
                  "functions": ["prefill_256", "prefill_384", "prefill_512", "prefill_640", "step"],
                  "state": { "kv_capacity": 1024, "dtype": "fp16", "bytes": 0 } },
    "acoustic": { "path": "models/acoustic.mlmodelc", "format": "mlmodelc", "sha256": "<64 hex>", "bytes": 0,
                  "precision": "fp16", "compute_units": "cpu_and_gpu" },
    "vocoder":  { "path": "models/vocoder.mlmodelc", "format": "mlmodelc", "sha256": "<64 hex>", "bytes": 0,
                  "precision": "fp16", "compute_units": "all" }
  },
  "pipeline": {
    "semantic": { "artifact": "semantic", "prefill_buckets": [256, 384, 512, 640],
                  "functions": { "prefill": "prefill_{B}", "step": "step" },
                  "eos_token": 1024, "max_new_tokens": 1000,
                  "sampler_defaults": { "top_k": 15, "top_p": 1.0, "temperature": 1.0 } },
    "acoustic": { "artifact": "acoustic", "buckets": [96, 128, 192, 256, 384, 512],
                  "functions": { "prior": "prior_{B}", "flow": "flow_{B}" },
                  "bucket_key": "max_codes_phones", "latent_frames_per_code": 2 },
    "vocoder":  { "artifact": "vocoder", "input": "latent", "hop_samples": 640, "receptive_field_frames": 11,
                  "window": { "frames": 160, "core": 128, "halo": 16 } }
  },
  "voices": {
    "default_voice": "default",
    "tensor_schema": { "prompt_phone_ids": "int32[P]", "prompt_codes": "int32[1,T]",
                       "ge": "float32[1,1024,1]", "ge_text": "float32[1,512,1]" },
    "prompts": { "default": { "path": "voices/default.bin", "sha256": "<64 hex>", "bytes": 0,
                              "tensors": { "ge": { "dtype": "float32", "shape": [1, 1024, 1],
                                                   "offset": 0, "byte_length": 4096 } } } }
  },
  "memory_policy": {
    "max_resident_buckets": 2,
    "prewarm": { "enabled": true, "strategy": "predicted_bucket", "min_available_mb": 400 },
    "kv_state": { "retain_between_utterances": true },
    "pressure_response": { "warning": ["cancel_prewarm", "evict_idle_buckets", "shrink_scratch"],
                           "critical": ["cancel_prewarm", "evict_idle_buckets", "shrink_scratch", "release_kv_state"] }
  },
  "resolved_policy": { "policy_version": 1, "profile": "balanced_dialogue", "policy_sha256": "<64 hex>",
                       "buckets": { "strategy": "fixed" },
                       "vocoder_window": { "core_frames": 128, "halo_frames": 16, "safety_margin_frames": 5 },
                       "precision": { "semantic": "fp16", "acoustic": "fp16", "vocoder": "fp16" },
                       "compute_units": { "semantic": "cpu_and_gpu", "acoustic": "cpu_and_gpu", "vocoder": "all" } },
  "quality_gate": { "numeric": { "status": "pass" }, "ear_review": "pending" },
  "provenance": { "tool_version": "gsv-apple 0.1.0", "created_at": "2026-11-18T00:00:00Z",
                  "source_sha256": { "gpt": "<64 hex>", "sovits": "<64 hex>" } }
}
```

（示例里的 `<64 hex>` 和 `bytes: 0` 是占位符；为了篇幅，`default.bin` 只列出了一个张量。）

### 6.3 `gsv-cfm` 示例（Core AI，48 kHz，只列不同部分，数值仅示意）

```json
{
  "family": { "id": "gsv-cfm", "variant": "v4", "config_version": 1 },
  "audio": { "sample_rate": 48000, "channels": 1, "sample_format": "float32" },
  "backend": { "id": "coreai", "min_os": { "iOS": "27.0" } },
  "artifacts": {
    "semantic": { "path": "models/semantic.aimodel", "format": "aimodel", "...": "..." },
    "encoder":  { "path": "models/encoder.aimodel",  "format": "aimodel", "...": "..." },
    "cfm":      { "path": "models/cfm.aimodel",      "format": "aimodel", "...": "..." },
    "vocoder":  { "path": "models/vocoder.aimodel",  "format": "aimodel", "...": "..." }
  },
  "pipeline": {
    "semantic": { "...": "same structure as gsv-vits" },
    "encoder":  { "artifact": "encoder", "buckets": [128, 256, 512], "function": "encode_{B}",
                  "bucket_key": "mel_frames", "mel_frames_per_code": 4 },
    "cfm":      { "artifact": "cfm", "function": "step", "solver": "euler", "loop": "host",
                  "steps": { "default": 8, "min": 4, "max": 32 },
                  "chunk_frames": 256, "overlap_frames": 16, "prompt_frames": 64, "mel_bins": 100 },
    "vocoder":  { "artifact": "vocoder", "input": "mel", "hop_samples": 480, "receptive_field_frames": 12,
                  "window": { "frames": 160, "core": 128, "halo": 16 } }
  },
  "voices": {
    "tensor_schema": { "prompt_phone_ids": "int32[P]", "prompt_codes": "int32[1,T]",
                       "ge": "float32[1,C,1]", "ref_mel": "float32[1,M,Tm]" }
  }
}
```

装箱单里**没有** `execution_plan[]`。`pipeline` 是带类型的对象：`family.id` 决定由哪个 Swift 家族 target 解读、套用哪份子 schema，`config_version` 决定子 schema 的版本。schema 管结构；跨字段规则（`frames == core + 2 × halo`、`halo ≥ receptive_field_frames`、桶表严格升序、函数模板能对应到 `functions` 里真实存在的函数名、`resolved_policy` 与 `pipeline` 一致）由 Python 语义校验器和 Swift 解码器检查。

### 6.4 版本规则

| 改动 | 版本变化 | 运行时行为 |
| --- | --- | --- |
| 新增可选字段、新增已核实的 variant | `1.x` 小版本 | 旧运行时忽略未知字段并给出警告 |
| 新增家族或 `pipeline` 子结构 | 家族 `config_version` + `requires_runtime` | 没有对应家族 target 时明确报错 |
| 删除或改变字段含义 | `2.0` 大版本 | 拒绝加载 |

以 `x-` 开头的键保留给实验扩展，运行时会忽略它们。

### 6.5 为什么播放代码不用为新家族改动

1. 所有家族的出口都是 `AudioChunk { utteranceID, index, startSample, sampleRate, samples }`。
2. `AudioStreamPlayer` 用装箱单里的 `audio.sample_rate` 创建 `AVAudioFormat`，由 `AVAudioEngine.mainMixerNode` 重采样到硬件的实际采样率（外放、耳机、蓝牙各不相同）。
3. 播放器对外提供的时钟是**按该采样率计数的已播样本位置**，与家族无关。

---

## 7. 运行时数据流与线程模型

```text
宿主 App
  │ speak(text, voice: "default")             ← 声音提示名是字符串
  ▼
SerialSynthesisWorker（专用串行队列，非主线程，一次只算一句）
  │ 1. TextFrontend → [FrontendSegment]
  │ 2. Pipeline<Backend>.synthesizeSegment(...)
  │      └─ 安全点：取消检查 + 内存压力标志检查（一次原子读）
  │ 3. emit(AudioChunk)
  ▼
StreamingSynthesizerCoordinator ──► AudioStreamPlayer
                                     ├─ 可取消有界背压（不丢块、不阻塞主线程和音频实时线程）
                                     ├─ .dataPlayedBack 判定"真正播完"
                                     ├─ 硬件播放样本时钟（断粮时暂停节点，避免时钟虚走）
                                     └─ onPCMChunkScheduled?(chunk)  ← 可选，宿主自定义消费者
```

- **协作式取消**：单次模型推理没法被 `Task.cancel()` 强行打断，所以只在毫秒级的安全点检查取消令牌。
- **`onPCMChunkScheduled`**：块被排入播放器时同步回调一次，参数是 `borrowing` 的 `AudioChunk`。宿主没设置这个回调时，开销只是一次可选值判空。宿主可以拿它做任何自定义的音频消费；这些功能都不属于 GSVKit。

---

## 8. 五层零权重防火墙与合成权重测试

### 8.1 防火墙

仓库和 git 历史里**永远不出现**：checkpoint、Core ML / Core AI 模型、`.bin` 特征、音频、词典、预编译框架、角色或场景素材，以及任何本机绝对路径。

| 层 | 机制 | 防的是什么 |
| --- | --- | --- |
| L1 | [`.gitignore`](../.gitignore) 扩展名 + 目录黑名单 | 手滑 `git add .` |
| L2 | pre-commit 钩子 `tools/guard/scan.py`（计划中，只用标准库）：按**文件魔数**识别 zip + `data.pkl`、pickle、safetensors 头、RIFF/WAVE、`model.mil`、`coremldata.bin`、protobuf；二进制大小上限 + sha256 白名单；用 `/Users/<name>/` 这类**带用户名段**的模式扫描主机路径（规则文档里单独出现的 `/Users/` 字样不算）；拒绝 Git LFS | 改了扩展名的权重、`git add -f`、本机路径泄露 |
| L3 | CI 对整棵树和 PR 里的每个 commit 跑同一个扫描器 | 没装钩子的贡献者 |
| L4 | 导出器发现输出路径在 git 工作区内就拒绝写入（默认写到 `~/Library/Application Support/gsv-apple/` 或用户指定的外部目录） | 工具自己把模型生成进仓库 |
| L5 | 测试只用运行时现场生成的随机小权重 | "为了测试先放一个小模型" |

schema 本身也是一道防线：`relpath` 禁止绝对路径、`~` 和 `..`；`provenance` 只有版本号和哈希字段，并且 `additionalProperties: false`，根本放不进路径。

### 8.2 合成权重："形状忠实、宽度缩小"

- 每个家族提供 `make_tiny_model(seed)`：**卷积核、膨胀率、上采样倍率、hop、掩码逻辑保持真实**，只缩小通道数和层数。按真实格式写成假 checkpoint 放进临时目录，让嗅探 → 导出 → 编译 → 质检整条链路端到端跑通。
- 必须形状忠实，是因为缓冲边取决于真实的卷积结构；改了结构的玩具模型测不到真正会出错的地方。

| 性质测试 | 证明什么 |
| --- | --- |
| 补零 / 掩码不变性 | 补到任意桶，有效区输出不变 |
| 滑窗接缝等价 | 分窗拼接 == 整句一次生成，且 `halo ≥` 感受野 |
| MIL 负轴为 0 | Core ML 图修补后不再含负轴 |
| 后端 vs PyTorch 数值尺子 | 固定输入下误差在阈值内（两个进程分别运行） |
| schema 黄金文件 | 示例装箱单与预设都能通过校验 |

**Swift 侧**：`GSVTestSupport.MockBackend` 是纯 Swift 的确定性假模型。取消、背压、接缝、断粮测试分别在 `24 kHz`、`32 kHz`、`48 kHz` 下运行。另外还有效率与内存测试：

- GPT 循环每步分配次数为 0（用分配计数器断言）；
- 模拟 `warning` / `critical` 压力事件后，空闲桶被淘汰，正在执行的桶不受影响；
- LRU 在跨桶序列下最多常驻 `max_resident_buckets` 个函数；
- 可用内存低于阈值时跳过预热。

真实装箱单测试只在本地通过环境变量（如 `GSV_REAL_BUNDLE`）开启，默认跳过。

### 8.3 双进程隔离

PyTorch 与原生 Apple 运行时同在一个进程会触发已记录的 GIL 问题，因此基线的阶段运行器天然按子进程执行：`torch` 进程负责加载、标准答案和图捕获；`apple-runtime` 进程负责预测与数值对比；两者通过仓库外临时目录里的数组文件 + JSON 描述交换数据。CLI、WebUI 和 Agent 共用同一个运行器。

---

## 9. 仓库布局

```text
gsv-apple/
├── AGENTS.md  README.md  LICENSE (MIT)  NOTICE  Package.swift
├── .gitignore
├── .github/workflows/             # guard.yml, release-openjtalk.yml
├── docs/
│   ├── architecture.md            # this file
│   └── adr/                       # ADR-0001, ADR-0002
├── schemas/
│   ├── voicebundle-1.schema.json
│   └── export-policy-1.schema.json
├── policies/presets/              # short_interactive / balanced_dialogue / low_memory_iphone
├── python/gsv_apple/
│   ├── core/                      # IMMUTABLE BASE: no torch / coremltools / plugins
│   ├── plugins/{family_vits,backend_coreml,frontend_ja_openjtalk}/  # family_cfm, backend_coreai planned
│   ├── cli/                       # inspect / plan / export / verify / bundle / ab
│   └── studio/                    # planned: local WebUI (wizard + bucket planner + blind A/B room)
├── swift/GSVKit/                  # Package.swift lives at repo root for SwiftPM consumption
│   ├── Sources/
│   │   ├── GSVRuntime/  GSVAudio/          # IMMUTABLE BASE: no CoreML / CoreAI
│   │   ├── GSVKit/                         # umbrella base library
│   │   ├── GSVBackendCoreML/               # GSVBackendCoreAI planned
│   │   ├── GSVFamilyVITS/                  # GSVFamilyCFM planned
│   │   ├── GSVFrontendJA/                  # OpenJTalk.xcframework binary target
│   │   └── GSVTestSupport/                 # MockBackend, allocation counters
│   └── Tests/
├── examples/GSVDemoApp/           # zero-weight iPhone SwiftUI verification app
├── skills/gsv-apple/SKILL.md      # planned: drives the same CLI + policy YAML
└── tools/
    ├── guard/                     # stdlib-only zero-weight / host-path / team-ID scanner
    └── build_openjtalk.sh         # builds OpenJTalk.xcframework + verifies naist-jdic
```

---

## 10. 里程碑

| 里程碑 | 交付 | 怎么验证 |
| --- | --- | --- |
| **M0 合同与地基** | 本文件、`AGENTS.md`、`.gitignore`、两份 schema、三份预设；之后补零权重扫描器、pre-commit、CI | 【程序尺子】schema 是合法的 Draft 2020-12、预设能通过校验；扫描器能拦截在临时目录里现场生成的伪装文件 |
| **M1 导出工厂（gsv-vits + coreml）** | `core` 运行器与规划器、`family_vits`、`backend_coreml`（含 MIL 负轴修补） | 【程序尺子】只用微型合成权重跑通导出 → 编译 → 五项性质测试 |
| **M2 GSVKit 基线** | `GSVRuntime`（泛型协议、零分配采样器、硬件调度器、`MemoryBudgetManager`）+ `GSVAudio` + `MockBackend` | 【程序尺子】三种采样率下行为测试全过；每步零分配；压力 / LRU / 预热测试全过；基线 target 中没有任何 `import CoreML` |
| **M3 端到端 v2 + 三入口** | `GSVBackendCoreML`、`GSVFamilyVITS`、`GSVFrontendJA`；CLI / Studio / `SKILL.md` 共用策略 | 【程序尺子】本地真实装箱单在真机上测首包、`Physical Memory Footprint`，并用 Instruments 模拟内存压力，确认进程存活；【耳朵尺子】用户盲听确认后才把 `ear_review` 设为 `approved` |
| **M4 新轴验证** | `backend_coreai`（实验）与 `family_cfm` | 先用合成权重证明基线 diff 为 0，再用真实权重核对数值并试听 |

---

## 11. 已知取舍与陷阱

1. **家族必须带 Swift 代码**：桶键、条件张量和 CFM 分块都属于家族语义。正因为它们是编译期可见的泛型代码，才能被编译器内联和特化。
2. **零分配的边界**：我们能保证自己的代码每步不分配；后端框架内部是否分配不受我们控制，只能通过复用输入缓冲和输出缓冲（`outputBackings` / `outputViews`）把它降到最低，并用 Instruments 实测确认。
3. **钉住正在用的桶**：LRU 淘汰和压力回收只在安全点执行，绝不能释放正在推理的函数或 KV 状态。
4. **预热也会占内存**：预热期间新旧两个桶可能同时常驻，所以要设 `min_available_mb` 门槛；低内存预设直接关闭预热。
5. **Core AI 仍是实验性的**：有状态 KV、多函数等能力先在本机 SDK 上实测，再写进能力标志；v1 不依赖它。
6. **`torch.export` 更严格**：家族包装器从第一天起就必须是无控制流、静态形状的模块。
7. **CFM 首包更慢、提示包更大**：步数、分块、`loop` 都是策略项，交给用户用耳朵权衡；提示包同样受零权重规则约束，测试一律现场生成。
8. **上游代码**：每个家族固定一个上游 commit，在本地临时副本里运行，不把上游代码复制进本仓库。
9. **上游采样器在句中终结标点处的早停 EOS（`v0.1.0` 已知问题，发版后以 GitHub Issue 跟进）**：
   - **现象与样本边界**：在单套微调模型的一个音色、独立问候句首文本（如 `"こんにちは。..."`）上，以单段 `cut0` 模式、上游默认 `repetition_penalty = 1.35` 跑 100 个种子，观测到约 `8%`（`8/100`，95% CI 约 `3.5%–15%`）的偶发提前截断；同一模型的其他音色与文本用例为 `0/30`。具体比例取决于权重、参考提示与文本结构。暴露面部分来自参考配置的 `cut0`：上游 `api_v2` 默认 `cut5` 会把这类句子切开，而 `TTS.py` 默认 `cut1` 在 2–4 句内保留同样的暴露。隔离 PyTorch FP32 交叉验证使用的是移植后的 `SplitMix64Sampler`，它证明的是后端一致（非 Core ML 漂移），不代表上游原生推理栈上的发生率。
   - **机制**：`repetition_penalty` 把历史中已出现 token 的正 logit 除以 `1.35`，即下调约 `25.9%`。句中停顿处高置信的停顿/静音 token 因此下降约 `5.5–6.7`，而从未出现的 `EOS` 不受影响，其原始排名从 `7–17` 被推到 `1–4`。此外，当 `z_eos / z_pause > 0.741` 时，`EOS` 直接成为惩罚后 logit 的最大值，确定性的 `eosArgmax` 停止分支会立即终止生成，而不只是采样偶然。正常句尾同样部分依赖 `rp = 1.35` 收尾：真实句尾步上原始 `EOS` 只有 `28%–47%` 的情况是原始第 1。
   - **采样器对齐范围（`v0.1.2` 已对齐 `top_p < 1.0`）**：`v0.1.2`（[ADR-0003](adr/0003-audio-lifecycle-and-sampler-top-p-parity.md)）已将 Swift `SplitMix64Sampler.swift` 与 Python CLI `synth_worker.py` 的 `top_p < 1.0` 采样顺序（`repetition_penalty -> 全词表 softmax + cum_probs > top_p（rank 0 必留、不右移） -> / temperature -> top_k -> 最终 softmax`）全部对齐至固定上游 `GPT-SoVITS@b4570b87` `AR/models/utils.py:147-189`，同时保持零分配每步与默认 `top_p = 1.0` 快速路径不变。需注意：在句末点号偏后的用例（`LateDot`）上，`temperature = 0.8, top_p = 0.8` 无论对齐前后都会诱发多秒静音循环（旧 Swift 顺序 `15/25`、上游顺序 `25/25`），关闭惩罚（`rp = 1.0`）则会削弱句尾收尾控制，因此仍**不要**用降低 `temperature` / `top_p` 或关闭 `repetition_penalty` 来规避早停 EOS。
   - **候选缓解离线实测归档（10 策略 × 250 条真实 `v2pp-balanced` 样本，待耳朵尺子与多音色回归决策，暂缓合入；详见 Issue #1）**：
     - 基线诊断复现 `T1_normal` `8/100` 早停（`step / phone_count = 0.346..0.500`），与全套 6 组用例（`T1_normal` / `ShortGreet` / `ShortAck` / `LateDot` / `T1_angry` / `T1_question`）全部 242 条正常结尾（`step / phone_count >= 1.300`，最短为 10 音素短句 `ShortAck`）之间存在 **2.6× 明显断层**；同时 **69.0%** 的正常结尾满足 `raw_eos_rank > 1`。
     - **`C'_0.60`**（`effectiveMinTokens = max(minTokens, floor(0.60 * targetPhoneCount))`）与 **`Hybrid_0.60_rank3`** 均取得 **`0/100` 早停、`0` 循环、`0.00` 正常结尾误拦截**，并在 `ShortGreet` / `ShortAck` / `LateDot` / `T1_angry` / `T1_question` 上全部 `30/30` 逐位一致零尾静音漂移（`T1_normal` 正常种子 `Δmean = +0.03` token）。
     - 全局规则 **`M3g_guarded` / `M3g_unguarded`** 以及全局 **`B'_rank` / `B'_gap`** 均因 69% 正常结尾非原始第 1 而明显拉长短句尾静音（如 `M3g_guarded` 使 `ShortGreet` 最大长度 `23 -> 39`、`ShortAck` 中位数 `15 -> 20` / 最大 `21 -> 31`，单句误拦截 `1.50–1.57` 次；`B'_gap_5.0` 仍漏过 `1/100` 早停）。
     - `v0.1.2` 暂不合入早停缓解逻辑，`C'_0.60`（以及必要时的引号感知分句）保留在 Issue #1 中待人工试听与多音色验证后决策。
10. **`GSVAudio` 迟到回调与引擎恢复（已在 `v0.1.2` 修复，见 [ADR-0003](adr/0003-audio-lifecycle-and-sampler-top-p-parity.md) 与 Issue #2）**：`AudioStreamPlayer` 新增携带代次的 `onPlaybackCompletedWithGeneration` / `onStarvationChangedWithGeneration` 及引擎恢复中断钩子 `onPlaybackInterrupted`（兼容原有回调签名），正常播完即清空 `activeUtteranceID` 避免空闲恢复误触发，`recoverAudioEngine()` 在释放锁与取消旧 token 后通知中断（覆盖活跃流式与 `.drainingTail` 阶段）；`StreamingSynthesizerCoordinator` 改为按 `(utteranceID, playerGenerationID)` 校验所有回调与 `currentClockAnchor()`，引入单调 `highestPlayerGenerationID` 线性化并发 `speak`/`stop`，并通过 `TerminalEventGate` 与 `completion(.success)` 取消态清理保证每条话语最多触发一次终止回调且回调前即清空活跃状态。

## 12. 独立交付、开发路线与本地调优工作台（2026-11-20 追加）

### 12.1 从自己的权重到 iPhone 出声

首版的验收用例是：用户在 Mac 上检出本仓库，提供受支持的 GPT-SoVITS 权重、参考音频和台词，生成 VoiceBundle；一个只依赖 GSVKit 的 iPhone 示例 App 加载该包，输入日语即可离线听到自己的声音。验收使用一套独立于原移植工程的权重，并记录模型变体、设备、系统及导出策略。

| 环节 | 输入 → 输出 | 谁负责决定 |
|---|---|---|
| Mac 导出 | 权重、参考提示、用户语料及策略 → 可校验的 VoiceBundle | 家族插件解释权重和模型数学；后端插件捕获、编译、验证计算图。先交付 gsv-vits + Core ML，Core AI 作为后续实验后端。 |
| iPhone 合成 | 文本和用户选择的声音提示 → 带采样率与位置的 PCM 音频块 | 原生文本前端把文字转成训练时使用的音素 ID。首版日语由 Swift 对接 OpenJTalk 的 C/C++ 接口。运行时按装箱单选择桶、计算单元和窗口并管理取消、内存。 |
| iPhone 播放 | PCM → 有序播放、播放时钟、播完事件 | 独立示例由播放器管理音频会话；嵌入已有录音或播放功能的 App 时，应支持由宿主管理，包括引擎重启路径。宿主也可直接消费 PCM。 |
| 宿主产品 | 对话或业务事件 → 要说的文本与声音提示 | Agent 的轮次、进度播报取舍、表演排队、情绪到表情的映射、嘴型与 Live2D 属于宿主。SDK 的队列只需理解音频的顺序、容量和取消。 |

### 12.2 当前基础与后续顺序

第 1 页的 M0 状态是 11 月 18 日的快照。下表按 11 月 20 日工作树记录源码和测试的覆盖范围；真实权重的独立导出、iPhone 性能和人工试听分别验收。

| 步骤 | 当前可读的实现 | 下一项可验收交付 |
|---|---|---|
| M0 合同与仓库检查 | 两份 schema、三份策略预设、Python/Swift 装箱单校验、仓库扫描器及其测试。 | 把现有扫描器接入提交钩子与 CI，补齐开源许可和第三方声明。 |
| M1 导出 | Python 已有子进程运行器、插件接口、分桶与窗口规划、内存估算、数值指标及人工审核状态。 | 先用形状忠实的小型合成权重跑通 VITS 家族和 Core ML 后端，再用本地真实权重导出。固定 token 和噪声核对有效区、滑窗接缝与波形。 |
| M2 运行时 | GSVRuntime 已有采样器、串行 worker、取消、内存管理及前端协议。GSVAudio 有分块播放器和协调器；MockBackend 供多采样率、抢占、背压与内存测试。 | 接真实后端前补足宿主音频会话接管，验证并发开始/停止、任务取消、异常 bundle 加载及空闲后的资源回收。 |
| M3 独立出声与用户入口 | 已有导出策略和指标可供多个入口复用。 | 接上真实 Swift Core ML 后端、VITS 流水线及日语前端，用音素夹具核对词典、符号表和 ID；通过空白 iPhone App 用例。先让 CLI 产出可复现的单轮报告，再让 Studio 与 skill 驱动同一条命令链。 |
| M4 新后端与家族 | 合同预留后端能力、家族配置和不同采样率。 | 分别验证 Core AI 和 CFM。一次更换一条轴，用同一份输入比较结果，按实测写明支持组合。 |

### 12.3 Studio 让调优参数可以听、可以量

Studio 是运行在 Mac 上的本地 WebUI。用户选择权重、声音提示、代表性短句和长句，取得一份能正常出声的基准，再提出本轮要优化的目标，例如「减少点播放后的等待」或「降低峰值内存」。页面调用与 CLI 相同的规划、导出和验证流程。Mac 试跑和 iPhone 真机测量分别标记设备与系统，便于判断某份配置适用于哪台设备。

| 页面上的说法 | 技术名称 | 结合声音怎么看 |
|---|---|---|
| 给不同长度的句子选合身的格子 | 分桶与补零 | 输入长 90、已导出档位有 96 和 128 时，可选 96 桶并补 6 个空位。显示有效长度、所选桶和补零比例，比较常用句长下的耗时和内存。 |
| 告诉模型哪些位置有内容 | 注意力掩码 | 有效位置在计算注意力时屏蔽填充位置。用同一句补到不同桶，核对有效区输出；卷积等声学层仍需各自处理边界。补位仍可能耗算力。 |
| 用多少位记录或计算一个数 | 精度 | 比较 FP32 与 FP16，或量化部分权重。分别标出权重、计算和 KV 缓存的精度，让用户同时看到体积变化、听到齿音和弱音是否变化。 |
| 把长声音分段生成 | 声码器滑窗 | 每次读取一段声学特征，输出中间有效区，依次拼成声音。窗口较小可能更早交出首块，也可能增加重复计算；用首包时间与接缝试听判断。 |
| 生成这一小段时，需要前后看多远 | 感受野 | 依据卷积结构算出边缘需要多少上下文。窗口左右各多带一段相邻帧，丢弃受边界影响的输出；用固定输入与整段生成对照，听接缝有无杂音。 |
| 允许哪些芯片单元参与 | Apple Neural Engine（ANE）与计算单元策略 | 按模型模块选择允许的 CPU、GPU、ANE 组合。页面分别显示允许配置、可获得的执行观测和真机耗时；无法观测的归属标记为未知。 |

### 12.4 每轮保留一份可复听的 A/B

1. **建立配对。** 第一轮以经验证的基准为参照；之后默认用上一次用户接受的配置对比候选。固定权重、参考声音、测试文本和采样参数，尽量一次只改一个策略维度。保留短句、长句及跨窗口的样本。
2. **生成两套音频。** 数值核对沿用固定输入的 PyTorch 与 Apple 独立进程；试听走完整文本到波形流程，两侧用同一组记录好的种子自由采样。不同后端仍可能生成不同 token，可重听多组配对。基准音频只有在输入、种子和运行配置一致时复用。
3. **先听后揭晓。** 完成的调优轮次输出双方 WAV，为每对样本随机分配 A/B 并保存映射。允许切换、重播和标记「偏好 A / 偏好 B / 听不出差别」，可记下齿音、停顿或接缝问题。揭晓后展示配置差异、冷暖启动条件、首包时间、生成耗时与音频时长之比、峰值内存和包体积；缺失的设备测量标为未测。
4. **留存决定。** 每轮把策略、工具版本、模型与输入指纹、种子、设备信息、音频、数值报告和试听决定保存在仓库外的本地运行目录。用户明确接受才将候选的 ear_review 写为 approved；未试听保持 pending，明确否决记为 rejected。数值失败或缺少任一侧音频时保留失败原因，基准继续可用。「听不出差别」允许用户揭晓后再按速度或内存决定是否采用。
