import Dispatch
import Foundation
import GSVRuntime
import os

/// High-level streaming coordinator bridging a statically specialized ``SerialSynthesisWorker``
/// and a sample-rate-agnostic ``AudioStreamPlayer``.
///
/// Guarantees:
/// - All synthesis, voice prompt mapping, and chunk scheduling run off `MainActor`.
/// - Rapid `speak(A) -> speak(B) -> speak(A)` preemption assigns distinct generation IDs,
///   immediately halts prior audio, wakes backpressure-blocked producers, and discards stale completions.
public final class StreamingSynthesizerCoordinator<Pipeline: ModelFamilyPipeline>: @unchecked Sendable {
    public let worker: SerialSynthesisWorker<Pipeline>
    public let player: AudioStreamPlayer

    private struct State: Sendable {
        var currentUtteranceID: UUID?
        var currentPlayerGenerationID: UInt64?
        var highestPlayerGenerationID: UInt64 = 0
        var currentToken: GSVCancellationToken?
        var currentTerminalGate: TerminalEventGate?
        var finishedResults: [UInt64: SynthesisResult] = [:]
    }

    private struct Callbacks: Sendable {
        var onClockAnchorUpdate: (@Sendable (PlaybackClockAnchor) -> Void)?
        var onStarvationChanged: (@Sendable (UUID, Bool, Int) -> Void)?
        var onProducerFinished: (@Sendable (UUID) -> Void)?
        var onSpeechFinished: (@Sendable (UUID, SynthesisResult?) -> Void)?
        var onSpeechCancelled: (@Sendable (UUID) -> Void)?
        var onSpeechFailed: (@Sendable (UUID, Error) -> Void)?
    }

    private let stateLock = OSAllocatedUnfairLock(initialState: State())
    private let callbackLock = OSAllocatedUnfairLock(initialState: Callbacks())
    private let callbackQueue = DispatchQueue(
        label: "com.gsvkit.audio.coordinator.callbacks",
        qos: .userInitiated
    )

    /// Optional callback invoked when a playback clock anchor updates.
    public var onClockAnchorUpdate: (@Sendable (PlaybackClockAnchor) -> Void)? {
        get { callbackLock.withLock { $0.onClockAnchorUpdate } }
        set { callbackLock.withLock { $0.onClockAnchorUpdate = newValue } }
    }

    /// Optional callback invoked when player buffer underrun starvation changes: `(utteranceID, isStarved, count)`.
    public var onStarvationChanged: (@Sendable (UUID, Bool, Int) -> Void)? {
        get { callbackLock.withLock { $0.onStarvationChanged } }
        set { callbackLock.withLock { $0.onStarvationChanged = newValue } }
    }

    /// Optional callback invoked when the inference producer finishes emitting chunks (audio tail may still drain).
    public var onProducerFinished: (@Sendable (UUID) -> Void)? {
        get { callbackLock.withLock { $0.onProducerFinished } }
        set { callbackLock.withLock { $0.onProducerFinished = newValue } }
    }

    /// Optional callback invoked once both synthesis and `.dataPlayedBack` audio drain complete.
    public var onSpeechFinished: (@Sendable (UUID, SynthesisResult?) -> Void)? {
        get { callbackLock.withLock { $0.onSpeechFinished } }
        set { callbackLock.withLock { $0.onSpeechFinished = newValue } }
    }

    /// Optional callback invoked when an utterance exits cooperatively via cancellation.
    public var onSpeechCancelled: (@Sendable (UUID) -> Void)? {
        get { callbackLock.withLock { $0.onSpeechCancelled } }
        set { callbackLock.withLock { $0.onSpeechCancelled = newValue } }
    }

    /// Optional callback invoked when synthesis or streaming playback fails with a non-cancellation error.
    public var onSpeechFailed: (@Sendable (UUID, Error) -> Void)? {
        get { callbackLock.withLock { $0.onSpeechFailed } }
        set { callbackLock.withLock { $0.onSpeechFailed = newValue } }
    }

    /// Create a streaming coordinator connecting `worker` and `player`.
    ///
    /// - Parameters:
    ///   - worker: Dedicated off-`MainActor` ``SerialSynthesisWorker``.
    ///   - player: Sample-rate-agnostic ``AudioStreamPlayer``.
    public init(worker: SerialSynthesisWorker<Pipeline>, player: AudioStreamPlayer) {
        self.worker = worker
        self.player = player
        wirePlayerCallbacks()
    }

    /// Check whether `utteranceID` (and optional `generationID`) is currently active.
    ///
    /// - Parameters:
    ///   - utteranceID: Candidate utterance identifier.
    ///   - generationID: Optional player generation guard.
    /// - Returns: `true` if currently active.
    public func isUtteranceActive(_ utteranceID: UUID, generationID: UInt64? = nil) -> Bool {
        stateLock.withLock { state in
            guard state.currentUtteranceID == utteranceID else { return false }
            if let generationID {
                return state.currentPlayerGenerationID == generationID
            }
            return true
        }
    }

    /// Return the currently active utterance UUID, or `nil` when idle.
    public func activeUtteranceID() -> UUID? {
        stateLock.withLock { $0.currentUtteranceID }
    }

    /// Return the player generation ID associated with the currently active utterance, or `nil` when idle.
    public func activeGenerationID() -> UInt64? {
        stateLock.withLock { $0.currentPlayerGenerationID }
    }

    /// Return the current hardware-anchored playback sample offset for the active utterance.
    public func currentPlaybackSample() -> Int64? {
        currentClockAnchor()?.playedSamples
    }

    /// Return the latest hardware-anchored playback clock snapshot for the active utterance.
    public func currentClockAnchor() -> PlaybackClockAnchor? {
        let active: (UUID, UInt64)? = stateLock.withLock { state in
            guard let uid = state.currentUtteranceID,
                  let genID = state.currentPlayerGenerationID else {
                return nil
            }
            return (uid, genID)
        }
        guard let (activeID, activeGenID) = active,
              let anchor = player.currentClockAnchor(),
              anchor.utteranceID == activeID,
              anchor.generationID == activeGenID else {
            return nil
        }
        return anchor
    }

    /// Start streaming synthesis and playback for `text`, preempting any prior active utterance.
    ///
    /// - Parameters:
    ///   - text: Input text passed to the pipeline's `TextFrontend`.
    ///   - voiceName: Free-form voice prompt name (`nil` selects `manifest.voices.defaultVoice`).
    ///   - seed: Optional deterministic SplitMix64 seed for token sampling.
    ///   - noiseSeed: Optional deterministic SplitMix64 seed for flow/CFM noise.
    ///   - utteranceID: Optional caller-supplied utterance UUID.
    ///   - onBeforeEnqueueChunk: Optional synchronous hook executed before scheduling onto `player`.
    /// - Returns: Active `utteranceID`.
    @discardableResult
    public func speak(
        text: String,
        voiceName: String? = nil,
        seed: UInt64? = nil,
        noiseSeed: UInt64? = nil,
        utteranceID: UUID = UUID(),
        onBeforeEnqueueChunk: (@Sendable (AudioChunk) throws -> Void)? = nil
    ) -> UUID {
        let token = GSVCancellationToken()
        let terminalGate = TerminalEventGate()

        // Preempt player first so any exiting predecessor calling `cancelIfActive` cannot
        // race ahead of this newer generation.
        let generationID = player.startUtterance(utteranceID, cancellationToken: token)

        let (accepted, previousToken): (Bool, GSVCancellationToken?) = stateLock.withLock { state in
            guard generationID > state.highestPlayerGenerationID else {
                return (false, nil)
            }
            let prev = state.currentToken
            if let prevGen = state.currentPlayerGenerationID {
                state.finishedResults.removeValue(forKey: prevGen)
            }
            state.highestPlayerGenerationID = generationID
            state.currentUtteranceID = utteranceID
            state.currentPlayerGenerationID = generationID
            state.currentToken = token
            state.currentTerminalGate = terminalGate
            return (true, prev)
        }
        previousToken?.cancel()
        if !accepted {
            token.cancel()
            if terminalGate.claim(), let cancelCb = onSpeechCancelled {
                callbackQueue.async { cancelCb(utteranceID) }
            }
            return utteranceID
        }

        let streamErrorBox = StreamErrorBox()

        worker.enqueueSynthesis(
            text: text,
            voiceName: voiceName,
            utteranceID: utteranceID,
            seed: seed,
            noiseSeed: noiseSeed,
            cancellationToken: token,
            onChunkReady: { [weak self] chunk in
                guard let self else { return }
                dispatchPrecondition(condition: .notOnQueue(.main))
                guard !token.isCancelled,
                      self.isUtteranceActive(utteranceID, generationID: generationID) else {
                    return
                }

                do {
                    try onBeforeEnqueueChunk?(chunk)
                    guard !token.isCancelled,
                          self.isUtteranceActive(utteranceID, generationID: generationID) else {
                        return
                    }
                    try self.player.enqueueChunk(chunk, cancellationToken: token)
                    if !token.isCancelled,
                       self.isUtteranceActive(utteranceID, generationID: generationID),
                       let anchor = self.player.currentClockAnchor(),
                       anchor.utteranceID == utteranceID,
                       anchor.generationID == generationID,
                       let anchorCb = self.onClockAnchorUpdate {
                        self.callbackQueue.async { anchorCb(anchor) }
                    }
                } catch {
                    streamErrorBox.recordIfEmpty(error)
                    token.cancel()
                    throw error
                }
            },
            completion: { [weak self] result in
                guard let self else { return }
                let capturedFailure = streamErrorBox.take()

                switch result {
                case .success(let synthResult):
                    let stillActive: Bool = self.stateLock.withLock { state in
                        guard state.currentUtteranceID == utteranceID,
                              state.currentPlayerGenerationID == generationID else {
                            return false
                        }
                        if token.isCancelled {
                            state.currentUtteranceID = nil
                            state.currentPlayerGenerationID = nil
                            state.currentToken = nil
                            state.currentTerminalGate = nil
                            _ = state.finishedResults.removeValue(forKey: generationID)
                            return false
                        }
                        state.finishedResults[generationID] = synthResult
                        return true
                    }
                    guard stillActive else {
                        self.player.cancelIfActive(utteranceID: utteranceID, generationID: generationID)
                        if terminalGate.claim(), let cancelCb = self.onSpeechCancelled {
                            self.callbackQueue.async { cancelCb(utteranceID) }
                        }
                        return
                    }
                    self.player.markProducerFinished(utteranceID: utteranceID, generationID: generationID)
                    if let prodCb = self.onProducerFinished {
                        self.callbackQueue.async { prodCb(utteranceID) }
                    }

                case .failure(let error):
                    let effectiveError = capturedFailure ?? error
                    let isCancellation: Bool
                    if case GSVError.cancelled = effectiveError {
                        isCancellation = true
                    } else if capturedFailure == nil && token.isCancelled {
                        isCancellation = true
                    } else {
                        isCancellation = false
                    }

                    self.player.cancelIfActive(utteranceID: utteranceID, generationID: generationID)
                    self.stateLock.withLock { state in
                        if state.currentUtteranceID == utteranceID && state.currentPlayerGenerationID == generationID {
                            state.currentUtteranceID = nil
                            state.currentPlayerGenerationID = nil
                            state.currentToken = nil
                            state.currentTerminalGate = nil
                            _ = state.finishedResults.removeValue(forKey: generationID)
                        }
                    }

                    guard terminalGate.claim() else { return }
                    if isCancellation {
                        if let cancelCb = self.onSpeechCancelled {
                            self.callbackQueue.async { cancelCb(utteranceID) }
                        }
                    } else if let failCb = self.onSpeechFailed {
                        self.callbackQueue.async { failCb(utteranceID, effectiveError) }
                    }
                }
            }
        )

        return utteranceID
    }

    /// Immediately halt active playback, clear queued buffers, and cancel active synthesis.
    public func stop() {
        let stoppedGeneration = player.stopReturningGeneration()
        let tokenToCancel: GSVCancellationToken? = stateLock.withLock { state in
            guard stoppedGeneration >= state.highestPlayerGenerationID else {
                return nil
            }
            let token = state.currentToken
            if let prevGen = state.currentPlayerGenerationID {
                state.finishedResults.removeValue(forKey: prevGen)
            }
            state.highestPlayerGenerationID = stoppedGeneration
            state.currentUtteranceID = nil
            state.currentPlayerGenerationID = nil
            state.currentToken = nil
            state.currentTerminalGate = nil
            return token
        }
        tokenToCancel?.cancel()
    }

    /// Block until all pending player and coordinator event callbacks have drained (useful in deterministic tests).
    public func flushCallbacks() {
        player.flushCallbacks()
        callbackQueue.sync {}
    }

    private func wirePlayerCallbacks() {
        player.onStarvationChangedWithGeneration = { [weak self] utteranceID, playerGenerationID, isStarved, count in
            guard let self,
                  self.isUtteranceActive(utteranceID, generationID: playerGenerationID) else {
                return
            }
            if let anchor = self.player.currentClockAnchor(),
               anchor.utteranceID == utteranceID,
               anchor.generationID == playerGenerationID,
               let anchorCb = self.onClockAnchorUpdate {
                self.callbackQueue.async { anchorCb(anchor) }
            }
            if let starvCb = self.onStarvationChanged {
                self.callbackQueue.async { starvCb(utteranceID, isStarved, count) }
            }
        }

        player.onPlaybackCompletedWithGeneration = { [weak self] utteranceID, playerGenerationID in
            guard let self else { return }
            let completedOutcome: (gate: TerminalEventGate?, result: SynthesisResult?) = self.stateLock.withLock { state in
                guard state.currentUtteranceID == utteranceID,
                      state.currentPlayerGenerationID == playerGenerationID else {
                    return (nil, nil)
                }
                let res = state.finishedResults.removeValue(forKey: playerGenerationID)
                let gate = state.currentTerminalGate
                state.currentUtteranceID = nil
                state.currentPlayerGenerationID = nil
                state.currentToken = nil
                state.currentTerminalGate = nil
                return (gate, res)
            }
            guard let gate = completedOutcome.gate, gate.claim() else { return }
            if let finishCb = self.onSpeechFinished {
                let finalResult = completedOutcome.result
                self.callbackQueue.async { finishCb(utteranceID, finalResult) }
            }
        }

        player.onPlaybackInterrupted = { [weak self] utteranceID, playerGenerationID in
            guard let self else { return }
            let interruptedGate: TerminalEventGate? = self.stateLock.withLock { state in
                guard state.currentUtteranceID == utteranceID,
                      state.currentPlayerGenerationID == playerGenerationID else {
                    return nil
                }
                _ = state.finishedResults.removeValue(forKey: playerGenerationID)
                let gate = state.currentTerminalGate
                state.currentUtteranceID = nil
                state.currentPlayerGenerationID = nil
                state.currentToken = nil
                state.currentTerminalGate = nil
                return gate
            }
            guard let gate = interruptedGate, gate.claim() else { return }
            if let cancelCb = self.onSpeechCancelled {
                self.callbackQueue.async { cancelCb(utteranceID) }
            }
        }
    }
}

private final class TerminalEventGate: @unchecked Sendable {
    private let claimed = OSAllocatedUnfairLock<Bool>(initialState: false)

    func claim() -> Bool {
        claimed.withLock { alreadyClaimed in
            if alreadyClaimed {
                return false
            }
            alreadyClaimed = true
            return true
        }
    }
}

private final class StreamErrorBox: @unchecked Sendable {
    private let lock = OSAllocatedUnfairLock<Error?>(initialState: nil)

    func recordIfEmpty(_ error: Error) {
        lock.withLock { current in
            if current == nil {
                current = error
            }
        }
    }

    func take() -> Error? {
        lock.withLock { $0 }
    }
}
