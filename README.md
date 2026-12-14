English | [简体中文](README.zh-CN.md)

# gsv-apple

An open-source toolchain and Swift 6 runtime SDK (`GSVKit`) for porting user-trained **GPT-SoVITS** voices to run **offline on Apple Silicon (Mac / iPhone)**. Built around **execution efficiency first**: low time-to-first-audio (TTFA), tight physical memory footprint, and Jetsam survival under iOS memory pressure.

> [!NOTE]
> Current status (`v0.1.2`): **M0 contract, M1 export factory (`gsv-vits` + `coreml`), M2 runtime base, M3 end-to-end Swift pipeline, `gsv-apple` CLI (including reproducible blind A/B testing), and the iPhone `GSVDemoApp` are landed**. `gsv-apple` supports single- and multi-voice export, SHA-256 verified OpenJTalk dictionary bundling, dual-process numeric verification, recompile-free repackaging, and blind A/B review. Root `Package.swift` supports one-click SwiftPM installation with automatic SHA-256 verified `OpenJTalk.xcframework` downloads from GitHub Releases; local Studio WebUI and M4 (`coreai` / `gsv-cfm`) are in progress.

## Architecture Overview

| Component | Runs On | Responsibility |
| --- | --- | --- |
| **Export Factory & CLI** (Python `gsv-apple`) | Mac | Reads `.ckpt` / `.pth`, compiles Core ML models per export policy, and runs two-ruler validation (dual-process numeric parity + blind A/B ear review) |
| **VoiceBundle** (`bundle_manifest.json`) | Local disk (**never enters this repo**) | Single contract between factory and runtime; see [schemas/voicebundle-1.schema.json](schemas/voicebundle-1.schema.json) |
| **Runtime SDK** (Swift `GSVKit`) | iPhone / Mac | Text → phonemes → streaming PCM audio with built-in hardware scheduling and memory reclamation |
| **Sample App** (`examples/GSVDemoApp`) | iPhone (iOS 18+) | Zero-weight standalone verification harness that loads your exported `.gsvbundle` offline |

Pluggable extension axes:

- **Model families**: `gsv-vits` (v1 / v2 / v2Pro / v2ProPlus, supported), `gsv-cfm` (v3 / v4, planned)
- **Apple backends**: `coreml` (iOS 18+, supported), `coreai` (iOS 27+, experimental)
- **Language frontends**: `ja-openjtalk` (supported), additional languages planned
- **Export policies**: bucketing, precision, vocoder windowing, compute units, and memory budgets are declarative YAML presets under [policies/presets/](policies/presets/)

## Installing `GSVKit` (Swift Package Manager)

Add `gsv-apple` to your `Package.swift` (iOS 18+ / macOS 15+, Swift 6.0+):

```swift
dependencies: [
    .package(url: "https://github.com/Tina-KameHame/gsv-apple.git", from: "0.1.2")
]
```

Or in Xcode, choose **File → Add Package Dependencies…**, enter `https://github.com/Tina-KameHame/gsv-apple.git`, and select the products you need (`GSVKit`, `GSVBackendCoreML`, `GSVFamilyVITS`, `GSVFrontendJA`).

- **Works out of the box**: SwiftPM automatically downloads and SHA-256 verifies the prebuilt `OpenJTalk.xcframework` (`macos-arm64`, `ios-arm64`, `ios-arm64-simulator`) from GitHub Releases — no local C/C++ build required.
- **Optional local source override**: To build and link `OpenJTalk.xcframework` locally from source instead, run `./tools/build_openjtalk.sh --install-link` (`Package.swift` automatically prefers `swift/GSVKit/Vendor/OpenJTalk.xcframework` when present; run `./tools/build_openjtalk.sh --unlink` to switch back to the remote Release binary).

## Quickstart (Mac Export & Verification)

### 1. Environment Setup (Isolated `.venv` + Pinned Upstream Commit)

Create an isolated Python 3.11+ virtual environment and install `gsv-apple` (all exported bundles and upstream caches live outside the git repository):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ./python
# For real checkpoint export and Japanese G2P on Mac, install PyTorch, coremltools, and pyopenjtalk in the same .venv
```

- **Upstream GPT-SoVITS source**: Pass `--upstream-dir /path/to/GPT-SoVITS` to reuse a local read-only checkout, or omit it to let the exporter fetch the pinned commit automatically into an out-of-repo cache (`~/Library/Application Support/gsv-apple/`, overridable via `GSV_CACHE_DIR` / `GSV_OUTPUT_ROOT`).
- **Japanese OpenJTalk dictionary (for Mac exports)**: Download and SHA-256 verify `open_jtalk_dic_utf_8-1.11` (auto-discovered by `gsv-apple export`, no XCFramework build needed):

```bash
./tools/build_openjtalk.sh --fetch-dict --skip-build
```

### 2. Common `gsv-apple` CLI Commands

Every output path is protected by the **L4 zero-weight firewall** and must reside outside any git worktree (defaults to `~/Library/Application Support/gsv-apple/`; all subcommands support `--json`):

```bash
# 1) Read-only checkpoint inspection (architecture, sample rate, vocoder receptive field)
gsv-apple inspect \
  --gpt /path/to/gpt.ckpt \
  --sovits /path/to/sovits.pth \
  --upstream-dir /path/to/GPT-SoVITS

# 2) Plan buckets, vocoder windowing, and memory estimates (preset name or YAML + --set overrides)
gsv-apple plan \
  --policy balanced_dialogue \
  --set buckets.acoustic=96,128,192,256 \
  --corpus /path/to/dialogue.txt

# 3) Export and run dual-process numeric parity (auto-bundles verified OpenJTalk dict; ear_review stays pending)
gsv-apple export \
  --gpt /path/to/gpt.ckpt \
  --sovits /path/to/sovits.pth \
  --bundle-id my-voice-v1 \
  --policy balanced_dialogue \
  --ref-audio /path/to/ref.wav \
  --ref-text "こんにちは。テスト音声です。" \
  --out ~/Library/Application\ Support/gsv-apple/bundles/my-voice-v1.gsvbundle

#    For multi-voice bundles, pass repeated --voice name=wav_path::ref_text[::lang] or --voices-json voices.json;
#    attach a custom dictionary with --user-dict /path/to/user.dict or skip the default dictionary with --no-dict

# 4) Verify manifest contract, SHA-256 digests, and Core ML MIL invariants (add --gpt/--sovits for numeric parity)
gsv-apple verify ~/Library/Application\ Support/gsv-apple/bundles/my-voice-v1.gsvbundle

# 5) Recompile-free repackaging: add/remove voices, update dictionaries, or switch memory policy (e.g. low_memory_iphone)
gsv-apple bundle ~/Library/Application\ Support/gsv-apple/bundles/my-voice-v1.gsvbundle \
  --out ~/Library/Application\ Support/gsv-apple/bundles/my-voice-lowmem.gsvbundle \
  --memory-policy low_memory_iphone \
  --user-dict /path/to/user.dict
```

### 3. Reproducible Blind A/B Review (`gsv-apple ab`)

Numeric parity and ear review are strictly separated: `ear_review = "approved"` can only be written after numeric checks pass (`numeric.status == "pass"`), blind listening is revealed, and the user passes explicit `--confirm`:

```bash
# 1) Create a blind session (--synthesize renders both bundles in an isolated apple_runtime process with a fixed seed;
#    or import pre-rendered audio via --baseline-audio-dir / --candidate-audio-dir)
gsv-apple ab create \
  --baseline ~/Library/Application\ Support/gsv-apple/bundles/base.gsvbundle \
  --candidate ~/Library/Application\ Support/gsv-apple/bundles/cand.gsvbundle \
  --synthesize \
  --seed 42 \
  --session-id round-01

# 2) Listen to <session>/blind/<case_id>_{A,B}.wav and record blind preferences (A / B / tie; mapping stays hidden)
gsv-apple ab label \
  --session ~/Library/Application\ Support/gsv-apple/ab-sessions/round-01 \
  --case T1 --preference tie --notes "Sibilants and pauses sound equivalent"

# 3) Reveal mapping, 6-axis policy diff, bundle size delta, and TTFA/RTF/memory (missing device metrics stay unmeasured)
gsv-apple ab reveal \
  --session ~/Library/Application\ Support/gsv-apple/ab-sessions/round-01

# 4) Record explicit decision (--update-candidate-manifest writes back and re-validates bundle_manifest.json)
gsv-apple ab decide \
  --session ~/Library/Application\ Support/gsv-apple/ab-sessions/round-01 \
  --decision approve \
  --confirm \
  --notes "Blind tie with lower memory footprint and smaller bundle" \
  --update-candidate-manifest
```

### 4. Running `GSVDemoApp` on iPhone

1. Open the Xcode project directly (SwiftPM automatically fetches and verifies `OpenJTalk.xcframework`):
   ```bash
   open examples/GSVDemoApp/GSVDemoApp.xcodeproj
   ```
2. Select your Apple ID / Personal Team under **Signing & Capabilities** (adjusting the Bundle Identifier if needed), then build and run on a physical iPhone (iOS 18.0+).
3. AirDrop or copy your exported `.gsvbundle` (which already includes `frontend/open_jtalk_dic_utf_8-1.11/`) into **Files → On My iPhone → GSV Demo** to test offline synthesis. See [examples/GSVDemoApp/README.md](examples/GSVDemoApp/README.md) for full instructions and optional local source-build overrides.

## Known Issues (v0.1.2)

- In single-segment long text containing mid-utterance sentence-final punctuation (such as `。`), the upstream default `repetition_penalty` can occasionally trigger premature EOS. See [docs/architecture.md](docs/architecture.md) §11.9 and [Issue #1](https://github.com/Tina-KameHame/gsv-apple/issues/1) for empirical benchmark results and candidate mitigations.

## Documentation

1. [docs/architecture.md](docs/architecture.md): Architecture blueprint (Chinese) covering the immutable base vs. pluggable extension boundary, hardware scheduling, memory reclamation, and blind A/B workflow design.
2. [AGENTS.md](AGENTS.md): Binding contributor and coding-agent engineering rules (English).

## Out-of-Scope Host Integrations

`GSVKit` focuses solely on converting text to streaming audio playback. Host apps can observe every scheduled PCM chunk (with sample rate and sample position) via `AudioStreamPlayer.onPCMChunkScheduled` to build:

- waveform or spectrum visualizations;
- amplitude-driven lip sync (e.g., Live2D or 3D avatars);
- emotion / expression routing mapped to manifest `voices`.

Such host-app features, UI, and character assets are intentionally kept out of this repository.

## Zero-Weight Commitment

This repository **never** contains model weights, compiled Apple models, reference audio or features, dictionaries, or character/scene assets. Five defense layers enforce this: `.gitignore`, local pre-commit scanning (`tools/guard/scan.py`), CI tree + full-history scanning, exporter L4 worktree refusal, and synthetic-weight tests. See [docs/architecture.md](docs/architecture.md) §8.

## License

Licensed under the MIT License; see [LICENSE](LICENSE). Third-party license notices (OpenJTalk, naist-jdic, MeCab, hts_engine API) and upstream boundaries are documented in [NOTICE](NOTICE).
