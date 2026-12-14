@preconcurrency import AVFoundation
import Dispatch
import Foundation
import GSVRuntime
import os

public enum AudioPlaybackMode: String, Sendable, Equatable {
    case hardwareEngine
    case manualRender
}

public enum AudioSessionOwnership: String, Sendable, Equatable {
    case sdkManaged
    case hostManaged
}

/// Hardware-anchored playback timeline snapshot at the player's configured sample rate.
public struct PlaybackClockAnchor: Sendable, Equatable {
    public let utteranceID: UUID
    public let generationID: UInt64
    public let playedSamples: Int64
    public let scheduledSamples: Int64
    public let completedSamples: Int64
    public let sampleRate: Int
    public let hostTimeSeconds: Double
    public let outputLatencySeconds: Double
    public let isPlaying: Bool
    public let isStarved: Bool
    public let starvationCount: Int
}

/// Sample-rate-agnostic `AVAudioEngine` streaming PCM player with bounded cancellable backpressure,
/// `.dataPlayedBack` hardware completion semantics, and preemption-safe generation IDs.
///
/// Architectural guarantees:
/// - Constructs `AVAudioFormat(standardFormatWithSampleRate: Double(sampleRate), channels: 1)` dynamically
///   from `manifest.audio.sample_rate` (`24 kHz`, `32 kHz`, `48 kHz`, etc.) and lets `mainMixerNode`
///   resample cleanly to the active speaker, wired, or Bluetooth hardware rate.
/// - Enforces strict lock ordering (`controlLock` before `stateCondition`, never reversed) so
///   `AVAudioPlayerNode` completion callbacks never deadlock with `stop()` or block `MainActor`.
/// - Assigns a monotonic `generationID` on every ``startUtterance(_:cancellationToken:)`` so stale
///   `.dataPlayedBack` callbacks from rapid `A -> B -> A` preemption are discarded unconditionally.
/// - Pauses `playerNode` on buffer underrun (starvation) so the hardware playback sample clock
///   freezes instead of advancing through silence.
public final class AudioStreamPlayer: @unchecked Sendable {
    public let sampleRate: Int
    public let requestedMode: AudioPlaybackMode
    public let activeMode: AudioPlaybackMode
    public let sessionOwnership: AudioSessionOwnership
    public let maxPendingChunks: Int
    public let pcmFormat: AVAudioFormat

    private let engine = AVAudioEngine()
    private let playerNode = AVAudioPlayerNode()
    private let sessionConfigurator: (@Sendable () throws -> Void)?
    private let engineStarter: (@Sendable (AVAudioEngine) throws -> Void)?
    private var configChangeObserver: NSObjectProtocol?

    // Strict lock ordering: acquire `controlLock` BEFORE `stateCondition`; never acquire `controlLock`
    // inside `stateCondition` or inside `scheduleBuffer` completion callbacks.
    private let controlLock = NSLock()
    private let stateCondition = NSCondition()
    private let callbackLock = OSAllocatedUnfairLock(initialState: Callbacks())

    private let controlDispatchQueue = DispatchQueue(
        label: "com.gsvkit.audio.player.control",
        qos: .userInitiated
    )
    private let callbackQueue = DispatchQueue(
        label: "com.gsvkit.audio.player.callbacks",
        qos: .userInitiated
    )

    private struct Callbacks: Sendable {
        var onPCMChunkScheduled: (@Sendable (AudioChunk) -> Void)?
        var onPlaybackStarted: (@Sendable (UUID) -> Void)?
        var onStarvationChanged: (@Sendable (UUID, Bool, Int) -> Void)?
        var onStarvationChangedWithGeneration: (@Sendable (UUID, UInt64, Bool, Int) -> Void)?
        var onPlaybackCompleted: (@Sendable (UUID) -> Void)?
        var onPlaybackCompletedWithGeneration: (@Sendable (UUID, UInt64) -> Void)?
        var onPlaybackInterrupted: (@Sendable (UUID, UInt64) -> Void)?
        var onEngineConfigurationChanged: (@Sendable () -> Void)?
        var onEngineRecoveryFailed: (@Sendable (Error) -> Void)?
    }

    // Mutable playback timeline state guarded exclusively by `stateCondition`.
    private var nextGenerationCounter: UInt64 = 0
    private var activeUtteranceID: UUID?
    private var activeGenerationID: UInt64 = 0
    private var activeCancellationToken: GSVCancellationToken?
    private var activeCancellationObserverID: UUID?
    private var pendingBufferCount: Int = 0
    private var pendingSamples: Int64 = 0
    private var scheduledSamples: Int64 = 0
    private var completedSamples: Int64 = 0
    private var lastReportedPlayedSamples: Int64 = 0
    private var timelineBiasSamples: Int64 = 0
    private var producerFinished: Bool = false
    private var isPlaying: Bool = false
    private var isStarved: Bool = false
    private var userPaused: Bool = false
    private var starvationCount: Int = 0
    private var startedNotified: Bool = false

    /// Single optional host hook invoked synchronously when a PCM chunk is scheduled for playback.
    ///
    /// When `nil`, scheduling incurs only a single optional check with zero allocation or dispatch overhead.
    public var onPCMChunkScheduled: (@Sendable (AudioChunk) -> Void)? {
        get { callbackLock.withLock { $0.onPCMChunkScheduled } }
        set { callbackLock.withLock { $0.onPCMChunkScheduled = newValue } }
    }

    /// Optional callback fired when the first chunk of an utterance begins playback.
    public var onPlaybackStarted: (@Sendable (UUID) -> Void)? {
        get { callbackLock.withLock { $0.onPlaybackStarted } }
        set { callbackLock.withLock { $0.onPlaybackStarted = newValue } }
    }

    /// Optional callback fired when buffer underrun starvation starts or clears: `(utteranceID, isStarved, count)`.
    public var onStarvationChanged: (@Sendable (UUID, Bool, Int) -> Void)? {
        get { callbackLock.withLock { $0.onStarvationChanged } }
        set { callbackLock.withLock { $0.onStarvationChanged = newValue } }
    }

    /// Generation-tagged callback fired when buffer underrun starvation starts or clears:
    /// `(utteranceID, generationID, isStarved, count)`.
    public var onStarvationChangedWithGeneration: (@Sendable (UUID, UInt64, Bool, Int) -> Void)? {
        get { callbackLock.withLock { $0.onStarvationChangedWithGeneration } }
        set { callbackLock.withLock { $0.onStarvationChangedWithGeneration = newValue } }
    }

    public var onPlaybackCompleted: (@Sendable (UUID) -> Void)? {
        get { callbackLock.withLock { $0.onPlaybackCompleted } }
        set { callbackLock.withLock { $0.onPlaybackCompleted = newValue } }
    }

    /// Generation-tagged callback fired when an utterance completes audio drain: `(utteranceID, generationID)`.
    public var onPlaybackCompletedWithGeneration: (@Sendable (UUID, UInt64) -> Void)? {
        get { callbackLock.withLock { $0.onPlaybackCompletedWithGeneration } }
        set { callbackLock.withLock { $0.onPlaybackCompletedWithGeneration = newValue } }
    }

    /// Callback fired when `recoverAudioEngine()` tears down an active or `.drainingTail` utterance:
    /// `(utteranceID, generationID)`.
    ///
    /// Intentional `stop()`, `cancelIfActive(...)`, and `startUtterance(...)` preemption do not invoke this hook.
    public var onPlaybackInterrupted: (@Sendable (UUID, UInt64) -> Void)? {
        get { callbackLock.withLock { $0.onPlaybackInterrupted } }
        set { callbackLock.withLock { $0.onPlaybackInterrupted = newValue } }
    }

    public var onEngineConfigurationChanged: (@Sendable () -> Void)? {
        get { callbackLock.withLock { $0.onEngineConfigurationChanged } }
        set { callbackLock.withLock { $0.onEngineConfigurationChanged = newValue } }
    }

    public var onEngineRecoveryFailed: (@Sendable (Error) -> Void)? {
        get { callbackLock.withLock { $0.onEngineRecoveryFailed } }
        set { callbackLock.withLock { $0.onEngineRecoveryFailed = newValue } }
    }

    public convenience init(
        manifest: VoiceBundleManifest,
        mode: AudioPlaybackMode = .hardwareEngine,
        maxPendingChunks: Int = 4,
        allowManualFallback: Bool = true,
        sessionOwnership: AudioSessionOwnership = .sdkManaged
    ) throws {
        try self.init(
            sampleRate: manifest.audio.sampleRate,
            mode: mode,
            maxPendingChunks: maxPendingChunks,
            allowManualFallback: allowManualFallback,
            sessionOwnership: sessionOwnership
        )
    }

    public convenience init(
        sampleRate: Int,
        mode: AudioPlaybackMode = .hardwareEngine,
        maxPendingChunks: Int = 4,
        allowManualFallback: Bool = true,
        sessionOwnership: AudioSessionOwnership = .sdkManaged
    ) throws {
        try self.init(
            sampleRate: sampleRate,
            mode: mode,
            maxPendingChunks: maxPendingChunks,
            allowManualFallback: allowManualFallback,
            sessionOwnership: sessionOwnership,
            sessionConfigurator: nil,
            engineStarter: nil
        )
    }

    internal init(
        sampleRate: Int,
        mode: AudioPlaybackMode = .hardwareEngine,
        maxPendingChunks: Int = 4,
        allowManualFallback: Bool = true,
        sessionOwnership: AudioSessionOwnership = .sdkManaged,
        sessionConfigurator: (@Sendable () throws -> Void)?,
        engineStarter: (@Sendable (AVAudioEngine) throws -> Void)? = nil
    ) throws {
        guard sampleRate > 0,
              let format = AVAudioFormat(standardFormatWithSampleRate: Double(sampleRate), channels: 1) else {
            throw GSVError.audioFailure("Failed to construct mono Float32 AVAudioFormat at \(sampleRate) Hz")
        }
        self.sampleRate = sampleRate
        self.requestedMode = mode
        self.sessionOwnership = sessionOwnership
        self.maxPendingChunks = max(1, maxPendingChunks)
        self.pcmFormat = format
        self.sessionConfigurator = sessionConfigurator
        self.engineStarter = engineStarter

        switch mode {
        case .hardwareEngine:
            engine.attach(playerNode)
            engine.connect(playerNode, to: engine.mainMixerNode, format: format)
            do {
                try Self.configureAudioSession(
                    ownership: sessionOwnership,
                    mode: .hardwareEngine,
                    configurator: sessionConfigurator
                )
                engine.prepare()
                try Self.startAudioEngine(engine, starter: engineStarter)
                self.activeMode = .hardwareEngine
            } catch {
                guard allowManualFallback else {
                    throw GSVError.audioFailure("Failed to start AVAudioEngine: \(error.localizedDescription)")
                }
                engine.stop()
                if playerNode.engine != nil {
                    engine.detach(playerNode)
                }
                engine.reset()
                do {
                    try engine.enableManualRenderingMode(
                        .offline,
                        format: format,
                        maximumFrameCount: 4096
                    )
                    engine.attach(playerNode)
                    engine.connect(playerNode, to: engine.mainMixerNode, format: format)
                    engine.connect(engine.mainMixerNode, to: engine.outputNode, format: format)
                    try Self.startAudioEngine(engine, starter: engineStarter)
                    self.activeMode = .manualRender
                } catch let fallbackError {
                    throw GSVError.audioFailure("AVAudioEngine manual fallback failed: \(fallbackError.localizedDescription)")
                }
            }
        case .manualRender:
            do {
                try Self.configureAudioSession(
                    ownership: sessionOwnership,
                    mode: .manualRender,
                    configurator: sessionConfigurator
                )
                // Must be configured before attaching/connecting nodes so the mixer adopts `format`.
                try engine.enableManualRenderingMode(
                    .offline,
                    format: format,
                    maximumFrameCount: 4096
                )
                engine.attach(playerNode)
                engine.connect(playerNode, to: engine.mainMixerNode, format: format)
                engine.connect(engine.mainMixerNode, to: engine.outputNode, format: format)
                try Self.startAudioEngine(engine, starter: engineStarter)
                self.activeMode = .manualRender
            } catch {
                throw GSVError.audioFailure("Failed to enable AVAudioEngine manual render: \(error.localizedDescription)")
            }
        }

        if activeMode == .hardwareEngine {
            configChangeObserver = NotificationCenter.default.addObserver(
                forName: .AVAudioEngineConfigurationChange,
                object: engine,
                queue: nil
            ) { [weak self] _ in
                self?.handleEngineConfigurationChange()
            }
        }
    }

    deinit {
        if let observer = configChangeObserver {
            NotificationCenter.default.removeObserver(observer)
        }
        stop()
        controlLock.lock()
        engine.stop()
        controlLock.unlock()
    }

    /// Begin a new utterance, preempting any prior utterance and advancing the monotonic `generationID`.
    ///
    /// - Parameters:
    ///   - utteranceID: Identifier of the new utterance.
    ///   - cancellationToken: Optional cooperative token wired to wake bounded backpressure waits.
    /// - Returns: Monotonic `generationID` assigned to this activation.
    @discardableResult
    public func startUtterance(
        _ utteranceID: UUID,
        cancellationToken: GSVCancellationToken? = nil
    ) -> UInt64 {
        var oldTokenToCancel: GSVCancellationToken?
        var oldObserverToRemove: UUID?
        let assignedGeneration: UInt64

        controlLock.lock()
        stateCondition.lock()
        oldTokenToCancel = activeCancellationToken
        oldObserverToRemove = activeCancellationObserverID

        nextGenerationCounter &+= 1
        assignedGeneration = nextGenerationCounter

        // Update active IDs BEFORE `playerNode.stop()` so any synchronous completion callbacks
        // triggered during buffer flushing see the new generation and self-ignore.
        activeUtteranceID = utteranceID
        activeGenerationID = assignedGeneration
        activeCancellationToken = cancellationToken
        activeCancellationObserverID = nil
        pendingBufferCount = 0
        pendingSamples = 0
        scheduledSamples = 0
        completedSamples = 0
        lastReportedPlayedSamples = 0
        timelineBiasSamples = 0
        producerFinished = false
        isPlaying = false
        isStarved = false
        userPaused = false
        starvationCount = 0
        startedNotified = false
        stateCondition.broadcast()
        stateCondition.unlock()

        if playerNode.engine != nil {
            playerNode.stop()
        }
        controlLock.unlock()

        if let oldObs = oldObserverToRemove {
            oldTokenToCancel?.removeCancellationHandler(oldObs)
        }
        oldTokenToCancel?.cancel()

        if let token = cancellationToken {
            let obsID = token.addCancellationHandler { [weak self] in
                self?.wakeBackpressureWaiters()
            }
            stateCondition.lock()
            if activeUtteranceID == utteranceID && activeGenerationID == assignedGeneration {
                activeCancellationObserverID = obsID
            } else {
                stateCondition.unlock()
                token.removeCancellationHandler(obsID)
                return assignedGeneration
            }
            stateCondition.unlock()
        }

        return assignedGeneration
    }

    /// Enqueue one ``AudioChunk`` for playback, suspending the background inference thread
    /// under bounded backpressure when `maxPendingChunks` buffers are already queued.
    ///
    /// - Parameters:
    ///   - chunk: Synthesized PCM chunk whose `sampleRate` must match `self.sampleRate`.
    ///   - cancellationToken: Optional cooperative cancellation token waking waits immediately.
    /// - Throws: ``GSVError.cancelled`` if cancelled/preempted, ``GSVError.nonFiniteValues`` on NaN/Inf,
    ///   or ``GSVError.audioFailure`` on sample-rate mismatch or engine failure.
    public func enqueueChunk(
        _ chunk: AudioChunk,
        cancellationToken: GSVCancellationToken? = nil
    ) throws {
        try cancellationToken?.throwIfCancelled()
        guard chunk.sampleRate == sampleRate else {
            throw GSVError.audioFailure(
                "AudioChunk sampleRate \(chunk.sampleRate) Hz does not match player sampleRate \(sampleRate) Hz"
            )
        }
        if chunk.samples.isEmpty {
            return
        }
        for sample in chunk.samples where !sample.isFinite {
            throw GSVError.nonFiniteValues("Non-finite PCM sample in chunk \(chunk.index)")
        }

        let scopedObserverID = cancellationToken?.addCancellationHandler { [weak self] in
            self?.wakeBackpressureWaiters()
        }
        defer {
            if let obsID = scopedObserverID {
                cancellationToken?.removeCancellationHandler(obsID)
            }
        }

        // Wait under `stateCondition` without holding `controlLock` so `stop()` and completions never block.
        let expectedGeneration: UInt64
        stateCondition.lock()
        while activeUtteranceID == chunk.utteranceID && pendingBufferCount >= maxPendingChunks {
            if cancellationToken?.isCancelled == true {
                stateCondition.unlock()
                throw GSVError.cancelled
            }
            stateCondition.wait()
        }
        guard activeUtteranceID == chunk.utteranceID, cancellationToken?.isCancelled != true else {
            stateCondition.unlock()
            throw GSVError.cancelled
        }
        expectedGeneration = activeGenerationID
        stateCondition.unlock()

        let pcmBuffer = try chunk.makePCMBuffer(format: pcmFormat)
        let sampleCount = Int64(chunk.samples.count)

        var notifyStarted = false
        var notifyStarvationCleared: Int?

        controlLock.lock()
        if !engine.isRunning {
            do {
                try Self.configureAudioSession(
                    ownership: sessionOwnership,
                    mode: activeMode,
                    configurator: sessionConfigurator
                )
                try Self.startAudioEngine(engine, starter: engineStarter)
            } catch {
                controlLock.unlock()
                throw GSVError.audioFailure("Failed to restart AVAudioEngine: \(error.localizedDescription)")
            }
        }

        stateCondition.lock()
        guard activeUtteranceID == chunk.utteranceID,
              activeGenerationID == expectedGeneration,
              cancellationToken?.isCancelled != true,
              pendingBufferCount < maxPendingChunks else {
            stateCondition.unlock()
            controlLock.unlock()
            throw GSVError.cancelled
        }

        pendingBufferCount += 1
        pendingSamples += sampleCount
        scheduledSamples += sampleCount

        let wasStarved = isStarved
        if wasStarved {
            if let rawSample = readRawPlayerSampleTimeLocked() {
                timelineBiasSamples = max(timelineBiasSamples, rawSample - completedSamples)
            }
            isStarved = false
            notifyStarvationCleared = starvationCount
        }

        let shouldStartPlay = !userPaused && (!isPlaying || wasStarved)
        if !userPaused {
            isPlaying = true
        }
        if !startedNotified && !userPaused {
            startedNotified = true
            notifyStarted = true
        }
        stateCondition.unlock()

        // `.dataPlayedBack` waits until the buffer has actually played out through hardware speakers/mixer,
        // whereas `.dataConsumed` fires once the buffer leaves the node in `.manualRender` offline mode.
        let completionType: AVAudioPlayerNodeCompletionCallbackType =
            (activeMode == .hardwareEngine) ? .dataPlayedBack : .dataConsumed
        let utteranceID = chunk.utteranceID
        playerNode.scheduleBuffer(
            pcmBuffer,
            at: nil,
            options: [],
            completionCallbackType: completionType
        ) { [weak self] _ in
            self?.handleBufferPlayedBack(
                utteranceID: utteranceID,
                generationID: expectedGeneration,
                sampleCount: sampleCount
            )
        }

        if shouldStartPlay {
            playerNode.play()
        }
        controlLock.unlock()

        // Single optional-nil check: zero overhead when host does not attach a custom PCM consumer.
        if let hook = onPCMChunkScheduled {
            hook(chunk)
        }

        if notifyStarted, let cb = onPlaybackStarted {
            callbackQueue.async { cb(utteranceID) }
        }
        if let starvCount = notifyStarvationCleared {
            let (legacyCb, genCb) = callbackLock.withLock {
                ($0.onStarvationChanged, $0.onStarvationChangedWithGeneration)
            }
            if legacyCb != nil || genCb != nil {
                callbackQueue.async {
                    genCb?(utteranceID, expectedGeneration, false, starvCount)
                    legacyCb?(utteranceID, false, starvCount)
                }
            }
        }
    }

    /// Mark that the synthesis producer has finished emitting all chunks for `utteranceID`.
    ///
    /// - Parameters:
    ///   - utteranceID: Identifier of the completed utterance.
    ///   - generationID: Optional generation guard to ignore stale completion calls.
    public func markProducerFinished(utteranceID: UUID, generationID: UInt64? = nil) {
        var shouldComplete = false
        var completedGeneration: UInt64 = 0
        var observerToRemove: UUID?
        var tokenForObserver: GSVCancellationToken?

        stateCondition.lock()
        guard activeUtteranceID == utteranceID,
              generationID == nil || activeGenerationID == generationID else {
            stateCondition.unlock()
            return
        }
        producerFinished = true
        if pendingBufferCount == 0 {
            completedGeneration = activeGenerationID
            isPlaying = false
            isStarved = false
            shouldComplete = true
            observerToRemove = activeCancellationObserverID
            tokenForObserver = activeCancellationToken
            activeUtteranceID = nil
            activeCancellationToken = nil
            activeCancellationObserverID = nil
        }
        stateCondition.broadcast()
        stateCondition.unlock()

        if let obs = observerToRemove {
            tokenForObserver?.removeCancellationHandler(obs)
        }
        if shouldComplete {
            let finalGeneration = completedGeneration
            let (legacyCb, genCb) = callbackLock.withLock {
                ($0.onPlaybackCompleted, $0.onPlaybackCompletedWithGeneration)
            }
            if legacyCb != nil || genCb != nil {
                callbackQueue.async {
                    genCb?(utteranceID, finalGeneration)
                    legacyCb?(utteranceID)
                }
            }
        }
    }

    /// Pause playback while retaining scheduled buffers.
    public func pause() {
        controlLock.lock()
        stateCondition.lock()
        guard activeUtteranceID != nil, !userPaused else {
            stateCondition.unlock()
            controlLock.unlock()
            return
        }
        userPaused = true
        if let rawSample = readRawPlayerSampleTimeLocked() {
            let currentPlayed = max(completedSamples, rawSample - timelineBiasSamples)
            lastReportedPlayedSamples = min(max(lastReportedPlayedSamples, currentPlayed), scheduledSamples)
        }
        stateCondition.unlock()
        playerNode.pause()
        controlLock.unlock()
    }

    /// Resume playback after ``pause()`` if buffers remain pending.
    public func resume() {
        controlLock.lock()
        stateCondition.lock()
        guard activeUtteranceID != nil, userPaused else {
            stateCondition.unlock()
            controlLock.unlock()
            return
        }
        userPaused = false
        let shouldPlay = pendingBufferCount > 0 && !isStarved
        if shouldPlay {
            isPlaying = true
        }
        stateCondition.unlock()
        if shouldPlay {
            playerNode.play()
        }
        controlLock.unlock()
    }

    /// Immediately halt playback, flush queued buffers, cancel the active token, and wake waiters.
    public func stop() {
        _ = stopReturningGeneration()
    }

    /// Internal stop variant returning the newly incremented generation ID so
    /// ``StreamingSynthesizerCoordinator`` can linearize `stop()` against concurrent `speak()` calls.
    @discardableResult
    internal func stopReturningGeneration() -> UInt64 {
        var tokenToCancel: GSVCancellationToken?
        var observerToRemove: UUID?
        let stoppedGeneration: UInt64

        controlLock.lock()
        stateCondition.lock()
        tokenToCancel = activeCancellationToken
        observerToRemove = activeCancellationObserverID
        nextGenerationCounter &+= 1
        stoppedGeneration = nextGenerationCounter
        activeUtteranceID = nil
        activeGenerationID = stoppedGeneration
        activeCancellationToken = nil
        activeCancellationObserverID = nil
        pendingBufferCount = 0
        pendingSamples = 0
        scheduledSamples = 0
        completedSamples = 0
        lastReportedPlayedSamples = 0
        timelineBiasSamples = 0
        producerFinished = false
        isPlaying = false
        isStarved = false
        userPaused = false
        stateCondition.broadcast()
        stateCondition.unlock()

        if playerNode.engine != nil {
            playerNode.stop()
        }
        controlLock.unlock()

        if let obs = observerToRemove {
            tokenToCancel?.removeCancellationHandler(obs)
        }
        tokenToCancel?.cancel()
        return stoppedGeneration
    }

    public func recoverAudioEngine() throws {
        var oldTokenToCancel: GSVCancellationToken?
        var oldObserverToRemove: UUID?
        var interruptedUtteranceID: UUID?
        var interruptedGenerationID: UInt64 = 0
        var recoveryError: Error?

        controlLock.lock()
        // Invalidate active generation and wake waiters before mutating engine graph.
        stateCondition.lock()
        oldTokenToCancel = activeCancellationToken
        oldObserverToRemove = activeCancellationObserverID
        if let activeID = activeUtteranceID {
            interruptedUtteranceID = activeID
            interruptedGenerationID = activeGenerationID
        }
        nextGenerationCounter &+= 1
        activeUtteranceID = nil
        activeGenerationID = nextGenerationCounter
        activeCancellationToken = nil
        activeCancellationObserverID = nil
        pendingBufferCount = 0
        pendingSamples = 0
        scheduledSamples = 0
        completedSamples = 0
        lastReportedPlayedSamples = 0
        timelineBiasSamples = 0
        producerFinished = false
        isPlaying = false
        isStarved = false
        userPaused = false
        starvationCount = 0
        startedNotified = false
        stateCondition.broadcast()
        stateCondition.unlock()

        if playerNode.engine != nil {
            playerNode.stop()
        }
        engine.stop()
        if playerNode.engine != nil {
            engine.detach(playerNode)
        }
        engine.reset()

        do {
            if activeMode == .manualRender {
                try engine.enableManualRenderingMode(
                    .offline,
                    format: pcmFormat,
                    maximumFrameCount: 4096
                )
                engine.attach(playerNode)
                engine.connect(playerNode, to: engine.mainMixerNode, format: pcmFormat)
                engine.connect(engine.mainMixerNode, to: engine.outputNode, format: pcmFormat)
            } else {
                engine.attach(playerNode)
                engine.connect(playerNode, to: engine.mainMixerNode, format: pcmFormat)
            }
            try Self.configureAudioSession(
                ownership: sessionOwnership,
                mode: activeMode,
                configurator: sessionConfigurator
            )
            engine.prepare()
            try Self.startAudioEngine(engine, starter: engineStarter)
        } catch {
            recoveryError = error
        }
        controlLock.unlock()

        if let obs = oldObserverToRemove {
            oldTokenToCancel?.removeCancellationHandler(obs)
        }
        oldTokenToCancel?.cancel()

        if let interruptedID = interruptedUtteranceID,
           let interruptedCb = onPlaybackInterrupted {
            let interruptedGen = interruptedGenerationID
            callbackQueue.async { interruptedCb(interruptedID, interruptedGen) }
        }

        if let recoveryError {
            if let gsvError = recoveryError as? GSVError {
                throw gsvError
            }
            throw GSVError.audioFailure("Failed to recover AVAudioEngine: \(recoveryError.localizedDescription)")
        }
    }

    public func handleEngineConfigurationChange() {
        if let cb = onEngineConfigurationChanged {
            callbackQueue.async { cb() }
        }
        // Recover off the notification thread to preserve strict controlLock -> stateCondition order.
        controlDispatchQueue.async { [weak self] in
            guard let self else { return }
            do {
                try self.recoverAudioEngine()
            } catch {
                if let failCb = self.onEngineRecoveryFailed {
                    self.callbackQueue.async { failCb(error) }
                }
            }
        }
    }

    /// Atomically halt playback only if `utteranceID` (and optional `generationID`) is still active.
    ///
    /// - Parameters:
    ///   - utteranceID: Utterance identifier that failed or cancelled.
    ///   - generationID: Optional generation ID to avoid cancelling a newer utterance with the same UUID.
    public func cancelIfActive(utteranceID: UUID, generationID: UInt64? = nil) {
        var tokenToCancel: GSVCancellationToken?
        var observerToRemove: UUID?

        controlLock.lock()
        stateCondition.lock()
        guard activeUtteranceID == utteranceID,
              generationID == nil || activeGenerationID == generationID else {
            stateCondition.unlock()
            controlLock.unlock()
            return
        }
        tokenToCancel = activeCancellationToken
        observerToRemove = activeCancellationObserverID
        nextGenerationCounter &+= 1
        activeUtteranceID = nil
        activeGenerationID = nextGenerationCounter
        activeCancellationToken = nil
        activeCancellationObserverID = nil
        pendingBufferCount = 0
        pendingSamples = 0
        scheduledSamples = 0
        completedSamples = 0
        lastReportedPlayedSamples = 0
        timelineBiasSamples = 0
        producerFinished = false
        isPlaying = false
        isStarved = false
        userPaused = false
        stateCondition.broadcast()
        stateCondition.unlock()

        if playerNode.engine != nil {
            playerNode.stop()
        }
        controlLock.unlock()

        if let obs = observerToRemove {
            tokenToCancel?.removeCancellationHandler(obs)
        }
        tokenToCancel?.cancel()
    }

    /// Return the current hardware-anchored playback sample position at `self.sampleRate`,
    /// or `nil` when no utterance is active.
    ///
    /// - Returns: Monotonic played sample offset in `[0, scheduledSamples]`, or `nil`.
    public func currentPlaybackSample() -> Int64? {
        currentClockAnchor()?.playedSamples
    }

    /// Read the hardware-anchored playback clock snapshot using `lastRenderTime` and `playerTime(forNodeTime:)`.
    ///
    /// - Returns: Current ``PlaybackClockAnchor``, or `nil` when idle.
    public func currentClockAnchor() -> PlaybackClockAnchor? {
        controlLock.lock()
        stateCondition.lock()
        defer {
            stateCondition.unlock()
            controlLock.unlock()
        }
        guard let uid = activeUtteranceID else {
            return nil
        }

        let outputLatency = Self.currentOutputLatency(engine: engine, mode: activeMode)
        var renderTime: AVAudioTime?
        var playerTime: AVAudioTime?

        // Query `playerTime(forNodeTime:)` only while node & engine are actively playing;
        // AVAudioPlayerNode raises an Objective-C NSException otherwise.
        if !isStarved,
           isPlaying,
           !userPaused,
           engine.isRunning,
           playerNode.engine != nil,
           playerNode.isPlaying {
            let rt = playerNode.lastRenderTime
            renderTime = rt
            if let validRT = rt, validRT.isSampleTimeValid || validRT.isHostTimeValid {
                playerTime = playerNode.playerTime(forNodeTime: validRT)
            }
        }

        let hostSeconds: Double
        if let rt = renderTime, rt.isHostTimeValid {
            hostSeconds = AVAudioTime.seconds(forHostTime: rt.hostTime)
        } else {
            hostSeconds = ProcessInfo.processInfo.systemUptime
        }

        let played: Int64
        if isStarved || !isPlaying || userPaused {
            played = min(max(completedSamples, lastReportedPlayedSamples), scheduledSamples)
        } else if let pt = playerTime, pt.isSampleTimeValid, pt.sampleRate > 0 {
            let converted = Int64((Double(pt.sampleTime) * Double(sampleRate) / pt.sampleRate).rounded())
            let adjusted = converted - timelineBiasSamples
            let lowerBound = max(completedSamples, lastReportedPlayedSamples)
            played = min(max(lowerBound, adjusted), scheduledSamples)
            lastReportedPlayedSamples = played
        } else {
            played = min(max(completedSamples, lastReportedPlayedSamples), scheduledSamples)
        }

        return PlaybackClockAnchor(
            utteranceID: uid,
            generationID: activeGenerationID,
            playedSamples: played,
            scheduledSamples: scheduledSamples,
            completedSamples: completedSamples,
            sampleRate: sampleRate,
            hostTimeSeconds: hostSeconds,
            outputLatencySeconds: outputLatency,
            isPlaying: isPlaying && !userPaused && engine.isRunning,
            isStarved: isStarved,
            starvationCount: starvationCount
        )
    }

    /// Block until all pending player event callbacks have drained (useful in deterministic tests).
    public func flushCallbacks() {
        callbackQueue.sync {}
    }

    internal func flushControlQueue() {
        controlDispatchQueue.sync {}
    }

    /// Return current pending buffer count, generation ID, and starvation telemetry for tests.
    public func diagnosticsSnapshot() -> (
        generationID: UInt64,
        pendingChunks: Int,
        starvationCount: Int,
        isStarved: Bool
    ) {
        stateCondition.lock()
        defer { stateCondition.unlock() }
        return (activeGenerationID, pendingBufferCount, starvationCount, isStarved)
    }

    /// Pull `frameCount` mono `Float32` samples synchronously in `.manualRender` offline mode.
    ///
    /// - Parameters:
    ///   - frameCount: Number of frames at `self.sampleRate` to render (`<= 4096`).
    /// - Returns: Rendered mono `Float32` samples.
    /// - Throws: ``GSVError.audioFailure`` if not in `.manualRender` mode or `renderOffline` fails.
    public func renderManualFrames(_ frameCount: AVAudioFrameCount) throws -> [Float] {
        guard activeMode == .manualRender else {
            throw GSVError.audioFailure("Player is not configured in .manualRender mode")
        }
        guard let buffer = AVAudioPCMBuffer(pcmFormat: pcmFormat, frameCapacity: frameCount) else {
            throw GSVError.audioFailure("Failed to allocate manual render buffer")
        }
        controlLock.lock()
        defer { controlLock.unlock() }
        var outSamples = [Float](repeating: 0.0, count: Int(frameCount))
        let status = try engine.renderOffline(frameCount, to: buffer)
        switch status {
        case .success:
            if let ch = buffer.floatChannelData?[0] {
                let count = min(Int(buffer.frameLength), Int(frameCount))
                for i in 0..<count {
                    outSamples[i] = ch[i]
                }
            }
            return outSamples
        case .insufficientDataFromInputNode, .cannotDoInCurrentContext, .error:
            throw GSVError.audioFailure("renderOffline returned status \(status.rawValue)")
        @unknown default:
            throw GSVError.audioFailure("renderOffline returned unknown status")
        }
    }

    // MARK: - Private Helpers

    private static func configureAudioSession(
        ownership: AudioSessionOwnership,
        mode: AudioPlaybackMode,
        configurator: (@Sendable () throws -> Void)?
    ) throws {
        guard ownership == .sdkManaged else { return }
        if let configurator {
            try configurator()
            return
        }
        #if os(iOS)
        guard mode == .hardwareEngine else { return }
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playback, mode: .default, options: [])
        try session.setActive(true)
        #endif
    }

    private static func startAudioEngine(
        _ engine: AVAudioEngine,
        starter: (@Sendable (AVAudioEngine) throws -> Void)?
    ) throws {
        if let starter {
            try starter(engine)
        } else {
            try engine.start()
        }
    }

    private func wakeBackpressureWaiters() {
        stateCondition.lock()
        stateCondition.broadcast()
        stateCondition.unlock()
    }

    private func readRawPlayerSampleTimeLocked() -> Int64? {
        guard engine.isRunning,
              playerNode.engine != nil,
              playerNode.isPlaying,
              let rt = playerNode.lastRenderTime,
              rt.isSampleTimeValid || rt.isHostTimeValid,
              let pt = playerNode.playerTime(forNodeTime: rt),
              pt.isSampleTimeValid,
              pt.sampleRate > 0 else {
            return nil
        }
        return Int64((Double(pt.sampleTime) * Double(sampleRate) / pt.sampleRate).rounded())
    }

    private static func currentOutputLatency(engine: AVAudioEngine, mode: AudioPlaybackMode) -> Double {
        guard mode == .hardwareEngine, engine.isRunning else { return 0.0 }
        #if os(iOS)
        return AVAudioSession.sharedInstance().outputLatency
        #else
        return engine.outputNode.presentationLatency
        #endif
    }

    private func handleBufferPlayedBack(utteranceID: UUID, generationID: UInt64, sampleCount: Int64) {
        var starvationTriggeredCount: Int?
        var playbackCompleted = false
        var observerToRemove: UUID?
        var tokenForObserver: GSVCancellationToken?

        stateCondition.lock()
        // Reject stale completions from cancelled or preempted generations.
        guard activeUtteranceID == utteranceID, activeGenerationID == generationID else {
            stateCondition.unlock()
            return
        }

        pendingBufferCount = max(0, pendingBufferCount - 1)
        pendingSamples = max(0, pendingSamples - sampleCount)
        completedSamples += sampleCount
        lastReportedPlayedSamples = max(lastReportedPlayedSamples, min(completedSamples, scheduledSamples))

        if pendingBufferCount == 0 {
            if producerFinished {
                isPlaying = false
                isStarved = false
                playbackCompleted = true
                observerToRemove = activeCancellationObserverID
                tokenForObserver = activeCancellationToken
                activeUtteranceID = nil
                activeCancellationToken = nil
                activeCancellationObserverID = nil
            } else if !userPaused {
                isStarved = true
                starvationCount += 1
                starvationTriggeredCount = starvationCount
            }
        }
        stateCondition.broadcast()
        stateCondition.unlock()

        if let obs = observerToRemove {
            tokenForObserver?.removeCancellationHandler(obs)
        }

        if let count = starvationTriggeredCount {
            controlDispatchQueue.async { [weak self] in
                self?.pausePlayerOnStarvationIfStillStarved(
                    utteranceID: utteranceID,
                    generationID: generationID
                )
            }
            let (legacyCb, genCb) = callbackLock.withLock {
                ($0.onStarvationChanged, $0.onStarvationChangedWithGeneration)
            }
            if legacyCb != nil || genCb != nil {
                callbackQueue.async {
                    genCb?(utteranceID, generationID, true, count)
                    legacyCb?(utteranceID, true, count)
                }
            }
        }

        if playbackCompleted {
            let (legacyCb, genCb) = callbackLock.withLock {
                ($0.onPlaybackCompleted, $0.onPlaybackCompletedWithGeneration)
            }
            if legacyCb != nil || genCb != nil {
                callbackQueue.async {
                    genCb?(utteranceID, generationID)
                    legacyCb?(utteranceID)
                }
            }
        }
    }

    private func pausePlayerOnStarvationIfStillStarved(utteranceID: UUID, generationID: UInt64) {
        controlLock.lock()
        stateCondition.lock()
        let shouldPause = (activeUtteranceID == utteranceID)
            && (activeGenerationID == generationID)
            && isStarved
        if shouldPause, let rawSample = readRawPlayerSampleTimeLocked() {
            timelineBiasSamples = max(timelineBiasSamples, rawSample - completedSamples)
        }
        stateCondition.unlock()
        if shouldPause {
            playerNode.pause()
        }
        controlLock.unlock()
    }
}
