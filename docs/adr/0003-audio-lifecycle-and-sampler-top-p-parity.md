# ADR-0003: GSVAudio Generation-Aware Lifecycle Callbacks, Recovery Termination, and Sampler `top_p` Upstream Parity

- Status: Accepted (2026-12-14)
- Scope: Immutable Swift base (`GSVAudio` and `GSVRuntime`), per `AGENTS.md` §2.5

## Context

Post-release tracking (GitHub Issues #1 and #2) identified two correctness gaps in the immutable Swift base that plugins and host apps cannot safely work around:

1. **`GSVAudio` callback generation attribution and `.drainingTail` engine recovery (Issue #2)**:
   - `StreamingSynthesizerCoordinator` previously wired `AudioStreamPlayer.onPlaybackCompleted` and `onStarvationChanged` keyed solely by `utteranceID: UUID`. Under rapid `A -> B -> A` preemption reusing the same `UUID`, a late-arriving callback from generation `A1` could be accepted while `A2` is active, prematurely clearing coordinator state or emitting stale starvation/completion events. Similarly, `currentClockAnchor()` checked `utteranceID` without verifying `generationID`.
   - `AudioStreamPlayer.recoverAudioEngine()` tore down an active or `.drainingTail` utterance (after `markProducerFinished` had already run and the worker had exited) without emitting an interruption callback. Callers waiting for a terminal event during `.drainingTail` could hang indefinitely, while mid-stream recovery needed an at-most-once terminal-event guarantee when interruption and worker cancellation race.
   - Additionally, `AudioStreamPlayer` retained `activeUtteranceID` after normal playback completion, risking spurious interruption notifications if engine recovery ran while idle.

2. **`SplitMix64Sampler` `top_p < 1.0` upstream parity (Issue #1A)**:
   - At default `top_p = 1.0, temperature = 1.0`, `SplitMix64Sampler` matches pinned upstream `GPT-SoVITS` (`AR/models/utils.py`, commit `b4570b876f5c086819ba84e3215472733c6a7b70`).
   - For `top_p < 1.0`, `SplitMix64Sampler` previously applied `temperature -> top_k -> softmax -> top_p` (keeping the threshold-crossing token and renormalizing over `top_k`), whereas upstream `AR/models/utils.py:147-189` (`logits_to_probs`) applies `repetition_penalty -> top_p (full-vocab softmax, cum_probs > top_p with rank-0 forced keep and no right-shift) -> temperature -> top_k -> softmax`.

## Decision

Extend `GSVAudio` additively and align `SplitMix64Sampler` while preserving full API source compatibility, strict lock discipline, and zero per-step heap allocations:

1. **`AudioStreamPlayer` generation-tagged callbacks and recovery interruption (`GSVAudio`)**:
   - Preserve existing `onPlaybackCompleted`, `onStarvationChanged`, `onPlaybackStarted`, and `onPCMChunkScheduled` signatures untouched, and keep `@discardableResult public func startUtterance(_:cancellationToken:) -> UInt64`.
   - Add generation-aware public callbacks:
     - `onPlaybackCompletedWithGeneration: (@Sendable (UUID, UInt64) -> Void)?`
     - `onStarvationChangedWithGeneration: (@Sendable (UUID, UInt64, Bool, Int) -> Void)?`
     - `onPlaybackInterrupted: (@Sendable (UUID, UInt64) -> Void)?`
   - Clear `activeUtteranceID` and `activeCancellationToken` upon normal playback completion (`pendingBufferCount == 0 && producerFinished`) so idle engine recovery never falsely notifies a completed utterance.
   - In `recoverAudioEngine()`, capture `(interruptedUtteranceID, interruptedGenerationID)` under `controlLock -> stateCondition` whenever `activeUtteranceID != nil` (covering both active streaming and `.drainingTail`). Strictly after releasing both locks and cancelling the prior token, dispatch `onPlaybackInterrupted` asynchronously on `callbackQueue` (including when engine restart throws, because the active utterance was torn down). Intentional `stop()`, `cancelIfActive(...)`, and `startUtterance(...)` preemption do not emit `onPlaybackInterrupted`.
   - Expose `flushCallbacks()` to support deterministic callback-drain synchronization in tests without sleeps.

2. **`StreamingSynthesizerCoordinator` `(utteranceID, playerGenerationID)` tracking and single-terminal guarantee (`GSVAudio`)**:
   - Track `currentPlayerGenerationID: UInt64?`, monotonic `highestPlayerGenerationID: UInt64`, and per-utterance `TerminalEventGate` under `stateLock` (leaf lock; never held across `AudioStreamPlayer` calls or callbacks), keying `finishedResults` by `playerGenerationID`.
   - Wire `player.onStarvationChangedWithGeneration`, `player.onPlaybackCompletedWithGeneration`, and `player.onPlaybackInterrupted`, rejecting any callback or `currentClockAnchor()` snapshot whose `(utteranceID, generationID)` does not match active state.
   - On `onPlaybackInterrupted`, atomically match and clear active state under `stateLock` and emit `onSpeechCancelled` through `TerminalEventGate`, guaranteeing at-most-once terminal delivery (`onSpeechFinished` / `onSpeechCancelled` / `onSpeechFailed`) per utterance even when mid-stream engine recovery races with worker cancellation.
   - In `completion(.success)`, if `token.isCancelled` is already observed before `onPlaybackInterrupted` runs (or after direct `player.stop()`), atomically clear matching active state under `stateLock` before emitting `onSpeechCancelled` via `TerminalEventGate` so active state is never leaked inside or after the terminal callback.

3. **`SplitMix64Sampler` and Mac CLI `synth_worker` `top_p < 1.0` exact upstream parity (`GSVRuntime` + `gsv_apple.cli`)**:
   - Keep the existing `top_p >= 1.0` fast path unchanged (zero overhead regression for default `top_p = 1.0`).
   - For `top_p < 1.0`, match upstream `AR/models/utils.py:147-189` and `AR/models/t2s_model.py:900-916`:
     1. Exclude suppressed EOS (`iteration < minTokens`) and apply once-per-unique-token sign-aware `repetition_penalty`, then evaluate `eosArgmax`.
     2. Pack active vocabulary into preallocated `ScratchBufferPool` buffers (`topKValues`, `topKIndices`) and sort descending in place via zero-allocation heapsort (breaking ties by smaller token index).
     3. Compute full-vocabulary stable `Float` softmax (`vDSP` / `vvexpf`) into `topKProbs` and apply upstream cutoff `cum_probs > Float(top_p)` with rank `0` always kept (no right-shift).
     4. Retain `min(keptByTopP, effectiveK)` candidates, apply `temperature` scaling (`vDSP_vsdiv`), sort survivors by ascending token index, compute final stable softmax, and sample via `SplitMix64RNG` inverse CDF.
   - Reuse existing `ScratchBufferPool` vocab-sized buffers (`scores`, `topKValues`, `topKProbs`, `topKIndices`) so `sampleToken` performs strictly zero heap allocations per step for both `top_p = 1.0` and `top_p < 1.0`.
   - Align `python/gsv_apple/cli/synth_worker.py` (`_sample_next_token`) to the identical `top_p < 1.0` order and `Float32` nucleus cutoff so Mac CLI audition matches `GSVKit` and upstream.

## Schema Version Decision

- **None (0 schema bump)**: `schemas/voicebundle-1.schema.json` and `schemas/export-policy-1.schema.json` remain untouched and 100% compatible with existing `v0.1.0`/`v0.1.1` `.gsvbundle` packages.

## Consequences

- Rapid `A -> B -> A` same-UUID preemption can no longer accept stale completion, starvation, interruption, or clock-anchor events from superseded generations.
- Audio route/engine recovery during `.drainingTail` or active streaming always terminates the active utterance cleanly with an at-most-once terminal callback.
- `SplitMix64Sampler` produces upstream-faithful candidate distributions when callers opt into `top_p < 1.0` while preserving zero per-step heap allocations and unchanged default `top_p = 1.0` performance.

## Verification

- Deterministic `GSVKitTests` (no sleep-based timing assumptions):
  - Same-UUID `A -> B -> A` stale `(A, gen1)` completion, starvation, and interruption rejection plus clean `(A, gen2)` completion.
  - `.drainingTail` engine recovery via both `recoverAudioEngine()` and `handleEngineConfigurationChange()` delivering exactly one terminal cancellation and clearing active state.
  - Mid-stream engine recovery single-terminal-event guarantee across concurrent worker cancellation and interruption delivery.
  - Upstream PyTorch `AR/models/utils.py` golden parity suite covering `top_p = 1.0`, `top_p = 0.8 / 0.5 / 0.01`, varied temperatures, exact boundary `cum_probs == top_p` vs `>`, full-vocab softmax denominator contrast, all-negative logits with `repetition_penalty`, `top_k >= vocab`, ties, and `iteration < minTokens` EOS masking.
  - Zero-heap-allocation `malloc_zone_statistics` proof for both `top_p = 1.0` and `top_p = 0.8, temperature = 0.8`.
- Strict Swift 6 build/tests (`-warnings-as-errors`), iOS `GSVDemoApp` build (`generic/platform=iOS`), Python test suite, and zero-weight/host-path guard scan (`tools/guard/scan.py`).
