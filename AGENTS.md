# AGENTS.md -- gsv-apple contributor and agent rules

gsv-apple ports user-trained GPT-SoVITS voices to Apple Silicon (Mac Python
export factory) and ships a Swift 6 runtime SDK (`GSVKit`) for iPhone and Mac.
Architecture and known trade-offs live in [docs/architecture.md](docs/architecture.md);
contracts live in [schemas/voicebundle-1.schema.json](schemas/voicebundle-1.schema.json)
and [schemas/export-policy-1.schema.json](schemas/export-policy-1.schema.json).

## 1. Priorities and review discipline

- **Execution efficiency first**: Never trade Apple Silicon latency, memory, or
  energy for simpler-looking code. Build the fastest, leanest correct design.
- Work in small, verifiable stages (milestones M0-M4). Each stage states what
  was run, what passed, and what remains unverified.

### 1.1 Verifier review discipline

When reviewing backend changes, base every conclusion on the round's diff,
the actual call paths, and externally observable behavior.

1. **State the round's promise.** In one sentence: under which conditions,
   which caller should observe which result. If compatibility or upstream
   alignment is involved, name the compared version, the actual entrypoint,
   and the applicable configuration.
2. **Follow one real request to the end.** Read from the entrypoint to the
   final return value, persisted result, or external side effect. Focus on
   decisions that change the result, operation ordering, and state passed
   across modules. Distinguish stages such as accepted, queued, executed, and
   completed.
3. **Pick the boundaries most likely to overturn the conclusion.** Based on
   the round's changes, dig into the one or two most relevant:
   - Data & algorithms: what happens exactly at the limit? With a non-default
     configuration, is the operation order still equivalent?
   - Concurrency & lifecycle: who holds the state? After cancellation,
     timeout, or switching, can an old task still modify someone else's data?
   - Storage & external calls: if the side effect happened but the success
     response was lost, what does a retry do?
   - Performance: which step does the user actually wait on? Where does the
     measurement start and end? Are cold and warm conditions comparable?
4. **Back conclusions with evidence.** Prefer a small input, event sequence,
   or existing test that distinguishes a correct implementation from a wrong
   one. When it can be run, record the actual observation; a read-only review
   may work it out by hand and mark it as not yet run. A passing normal path
   supports only that path. Performance gains require timing data.
5. **Report by impact.** Each finding states the trigger condition,
   user-visible consequence, source location, and minimal fix direction.
   Separate confirmed defects from hypotheses pending verification. With no
   substantive findings, state the review scope and the most important
   unverified items.

## 2. Immutable Base vs Pluggable Extensions

- **Immutable Base** (`python/gsv_apple/core`, `tools/guard`, Swift `GSVRuntime`,
  Swift `GSVAudio`, `schemas/*.schema.json`): import isolation and zero
  hardcoded model facts (sample rates, hop/window/bucket constants, artifact or
  symbol-set names) are mechanically enforced by `python/tests/test_import_boundary.py`.
  Voice-prompt names are free-form strings, never enums. Do not encode constants
  for unverified upstream versions.
- **Out of scope**: avatar/character rendering, mouth/facial animation, and
  emotion routing belong in host apps on top of `onPCMChunkScheduled`.
- **Changing the base** requires all of: an ADR in `docs/adr/`, a schema version
  decision (patch / minor / major), the full synthetic test suite passing, and
  explicit user approval. Prefer adding a plugin or policy field.
- **Four extension axes** (plugins depend on base; never monkeypatch or reach
  into private base state):
  - `ModelFamily` (`gsv-vits`, `gsv-cfm`): named by architecture, not upstream
    version (`v2Pro`/`v2ProPlus` remain VITS); add a `variant` only after
    inspecting a real checkpoint. Owns model math via control-flow-free,
    static-shape `nn.Module` wrappers shared across backends, plus minimal Swift
    family semantics (pipeline, bucket key, prompt schema) without
    reimplementing playback, cancellation, scheduling, or memory management.
  - `AppleBackend` (`coreml`, `coreai`): owns graph capture and compiler passes
    (`torch.jit.trace` + MIL passes + `coremlcompiler`; `torch.export` +
    `coreai-build`).
  - `LanguageFrontend` (`ja-openjtalk`): text to phoneme IDs + symbol-set check.
  - `ExportPolicy` (`policies/presets/*.yaml`): data-only tuning resolved into
    `bundle_manifest.json`.
- **Contract changes**: structural rules belong in JSON Schemas; cross-field
  invariants must match in both `python/gsv_apple/core/contract.py` and
  `VoiceBundleManifest.swift` with golden tests.

## 3. Runtime performance and memory rules (GSVKit)

- **Static dispatch on hot paths**: pipelines are generic over
  `Backend: InferenceBackend` (hot-path `any` existentials are forbidden by CI);
  avoid dictionary lookups or string formatting inside per-token, per-ODE-step,
  or per-window loops. Resolve function names, buckets, and bindings once at
  load time; mark cross-module hot functions `@inlinable` / `@usableFromInline`.
- **Zero heap allocations per GPT step** in our code: preallocated
  `UnsafeMutableBufferPointer` scratch, Accelerate `vDSP` / `vForce`, in-place
  input mutation, preallocated `outputBackings` / `outputViews`, proven by an
  allocation-counting test.
- Keep inter-stage `TensorHandle` storage backend-owned (copy to host only for
  sampling logits and final PCM), and wrap every Objective-C-bridged backend
  call inside loops in `autoreleasepool { }`.
- Per-artifact compute units come from the manifest (defaults: stateful GPT step
  on `cpu_and_gpu`; static vocoder windows on `all` / `cpu_and_neural_engine`).
- `MemoryBudgetManager`: `max_resident_buckets` LRU + pinned base tier,
  `os_proc_available_memory()` prewarm gate, scratch shrinking, KV lifecycle.
  Pressure handlers only set an atomic flag; reclamation and cancellation share
  safe points on the inference queue (every GPT step, ODE step, vocoder window,
  and stage boundary). Never evict an executing bucket or state.
- Performance claims require numbers (`TTFA`, `RTF`, per-step ms,
  `phys_footprint`, Jetsam survival) and the device / OS measured.

## 4. Process isolation, two rulers, and testing

- **GIL process isolation**: PyTorch work and native Apple runtime prediction /
  compiled-model validation must run in separate processes via the base stage
  runner, exchanging files + JSON in an out-of-repo temp dir. Run upstream
  GPT-SoVITS from a pinned temporary copy; never mutate user checkpoints or
  upstream checkouts.
- **Two rulers**: numeric parity (fixed inputs vs PyTorch) proves conversion
  correctness; human ear review (blind A/B) gates precision/policy choices.
  `quality_gate.ear_review` stays `pending` until explicit user approval.
- **Synthetic-weight testing**: each family provides a seeded, shape-faithful
  (real kernel sizes, dilations, upsample rates, hop, mask logic) width-shrunk
  tiny-model factory covering bucket padding invariance, window seam equivalence
  (`halo >= receptive_field`), zero MIL negative axes, and dual-process parity.
  Swift base tests use `MockBackend` across 24/32/48 kHz plus zero-allocation,
  pressure, LRU, and prewarm gates. Real-bundle tests are opt-in
  (`GSV_REAL_BUNDLE`).

## 5. Zero-Weight & Zero-Host-Path firewall

- Zero checkpoints, compiled Apple models, voice-prompt blobs, audio,
  dictionaries, prebuilt `XCFramework`s, character assets, non-empty
  `DEVELOPMENT_TEAM`, or concrete host user paths may enter this repository or
  its git history (enforced by `.gitignore`, `tools/guard/scan.py` +
  `--history`, CI `guard.yml`, and exporter worktree refusal).
- Never `git add -f` ignored files, add `!` re-include rules for binary/asset
  patterns, or read/reference private workspaces or mounted drives outside this
  repo unless the user explicitly asks for that path.
- Run Python commands with `-B` / `PYTHONDONTWRITEBYTECODE=1` (using the project
  `.venv` for third-party dependencies) so `.pyc` files never pollute the tree.
