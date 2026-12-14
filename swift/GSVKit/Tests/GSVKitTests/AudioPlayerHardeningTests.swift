import AVFoundation
import Dispatch
import Foundation
@testable import GSVAudio
import GSVRuntime
import GSVTestSupport
import os
import XCTest

final class AudioPlayerHardeningTests: XCTestCase {
    private var tempDirs: [URL] = []

    override func tearDown() {
        for dir in tempDirs {
            try? FileManager.default.removeItem(at: dir)
        }
        tempDirs.removeAll()
        super.tearDown()
    }

    func testAudioSessionOwnershipSDKManagedVsHostManaged() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(sampleRate: 32_000, hopSamples: 640)
        tempDirs.append(bundleURL)

        let defaultManifestPlayer = try AudioStreamPlayer(manifest: manifest, mode: .manualRender)
        XCTAssertEqual(defaultManifestPlayer.sessionOwnership, .sdkManaged)

        let hostManifestPlayer = try AudioStreamPlayer(
            manifest: manifest,
            mode: .manualRender,
            sessionOwnership: .hostManaged
        )
        XCTAssertEqual(hostManifestPlayer.sessionOwnership, .hostManaged)

        let sdkCalls = OSAllocatedUnfairLock(initialState: 0)
        let sdkPlayer = try AudioStreamPlayer(
            sampleRate: 32_000,
            mode: .manualRender,
            sessionOwnership: .sdkManaged,
            sessionConfigurator: {
                sdkCalls.withLock { $0 += 1 }
            }
        )
        XCTAssertEqual(sdkPlayer.sessionOwnership, .sdkManaged)
        XCTAssertEqual(sdkCalls.withLock { $0 }, 1)

        try sdkPlayer.recoverAudioEngine()
        XCTAssertEqual(sdkCalls.withLock { $0 }, 2)

        let hostCalls = OSAllocatedUnfairLock(initialState: 0)
        let hostPlayer = try AudioStreamPlayer(
            sampleRate: 32_000,
            mode: .manualRender,
            sessionOwnership: .hostManaged,
            sessionConfigurator: {
                hostCalls.withLock { $0 += 1 }
            }
        )
        XCTAssertEqual(hostPlayer.sessionOwnership, .hostManaged)
        XCTAssertEqual(hostCalls.withLock { $0 }, 0)

        try hostPlayer.recoverAudioEngine()
        XCTAssertEqual(hostCalls.withLock { $0 }, 0)

        let configChangedExp = expectation(description: "Host-managed config change callback")
        hostPlayer.onEngineConfigurationChanged = {
            configChangedExp.fulfill()
        }
        hostPlayer.handleEngineConfigurationChange()
        wait(for: [configChangedExp], timeout: 2.0)
        Thread.sleep(forTimeInterval: 0.05)
        XCTAssertEqual(hostCalls.withLock { $0 }, 0)
    }

    func testEngineConfigurationChangeRecoveryResumesCleanPlayback() throws {
        let player = try AudioStreamPlayer(
            sampleRate: 24_000,
            mode: .manualRender,
            maxPendingChunks: 1,
            sessionOwnership: .hostManaged
        )

        let configChangedExp = expectation(description: "onEngineConfigurationChanged fired")
        let recoveryFailed = OSAllocatedUnfairLock(initialState: false)
        player.onEngineConfigurationChanged = {
            configChangedExp.fulfill()
        }
        player.onEngineRecoveryFailed = { _ in
            recoveryFailed.withLock { $0 = true }
        }

        // Block a producer thread on bounded backpressure (`maxPendingChunks == 1`) before config change.
        let staleID = UUID()
        let staleToken = GSVCancellationToken()
        let tokenCancelledExp = expectation(description: "Stale token cancelled by recovery")
        staleToken.addCancellationHandler {
            tokenCancelledExp.fulfill()
        }
        let genBefore = player.startUtterance(staleID, cancellationToken: staleToken)
        let dummySamples = [Float](repeating: 0.1, count: 512)
        try player.enqueueChunk(
            AudioChunk(utteranceID: staleID, index: 0, startSample: 0, sampleRate: 24_000, samples: dummySamples),
            cancellationToken: staleToken
        )

        let blockedEntered = expectation(description: "Blocked producer entered")
        let blockedExited = expectation(description: "Blocked producer unblocked on recovery")
        DispatchQueue.global(qos: .userInitiated).async {
            blockedEntered.fulfill()
            do {
                try player.enqueueChunk(
                    AudioChunk(utteranceID: staleID, index: 1, startSample: 512, sampleRate: 24_000, samples: dummySamples),
                    cancellationToken: staleToken
                )
                XCTFail("Expected pre-reset waiter to throw GSVError.cancelled")
            } catch let error as GSVError {
                XCTAssertEqual(error, .cancelled)
                blockedExited.fulfill()
            } catch {
                XCTFail("Unexpected error: \(error)")
            }
        }

        wait(for: [blockedEntered], timeout: 2.0)
        Thread.sleep(forTimeInterval: 0.03)

        player.handleEngineConfigurationChange()
        wait(for: [configChangedExp, blockedExited, tokenCancelledExp], timeout: 2.0)

        XCTAssertTrue(staleToken.isCancelled)
        XCTAssertFalse(recoveryFailed.withLock { $0 })
        XCTAssertGreaterThan(player.diagnosticsSnapshot().generationID, genBefore)
        XCTAssertEqual(player.diagnosticsSnapshot().pendingChunks, 0)

        // Ensure subsequent utterance plays cleanly after recovery.
        let nextID = UUID()
        let completedExp = expectation(description: "Post-recovery playback completed")
        player.onPlaybackCompleted = { uid in
            if uid == nextID {
                completedExp.fulfill()
            }
        }
        let genAfter = player.startUtterance(nextID)
        XCTAssertGreaterThan(genAfter, genBefore)

        var expected = [Float](repeating: 0, count: 1024)
        for i in 0..<1024 {
            expected[i] = 0.4 * sin(2.0 * Float.pi * 330.0 * Float(i) / 24_000.0)
        }
        try player.enqueueChunk(
            AudioChunk(utteranceID: nextID, index: 0, startSample: 0, sampleRate: 24_000, samples: expected)
        )
        player.markProducerFinished(utteranceID: nextID, generationID: genAfter)

        Thread.sleep(forTimeInterval: 0.01)
        var rendered: [Float] = []
        rendered.append(contentsOf: try player.renderManualFrames(512))
        rendered.append(contentsOf: try player.renderManualFrames(512))
        _ = try player.renderManualFrames(512)

        wait(for: [completedExp], timeout: 2.0)
        var maxErr: Float = 0
        for i in 0..<1024 {
            maxErr = max(maxErr, abs(rendered[i] - expected[i]))
        }
        XCTAssertLessThan(maxErr, 1e-4)
    }

    func testForcedRecoveryFailureNotifiesCallbackAndUnblocksWaiters() throws {
        let shouldFailStart = OSAllocatedUnfairLock(initialState: false)
        let player = try AudioStreamPlayer(
            sampleRate: 32_000,
            mode: .manualRender,
            maxPendingChunks: 1,
            sessionOwnership: .sdkManaged,
            sessionConfigurator: { },
            engineStarter: { engine in
                if shouldFailStart.withLock({ $0 }) {
                    throw GSVError.audioFailure("Simulated engine start failure")
                }
                try engine.start()
            }
        )

        let events = OSAllocatedUnfairLock(initialState: [String]())
        let failedExp = expectation(description: "onEngineRecoveryFailed fired")
        player.onEngineConfigurationChanged = {
            events.withLock { $0.append("changed") }
        }
        player.onEngineRecoveryFailed = { error in
            events.withLock { $0.append("failed:\(error.localizedDescription)") }
            failedExp.fulfill()
        }

        let uid = UUID()
        let token = GSVCancellationToken()
        let genBefore = player.startUtterance(uid, cancellationToken: token)
        let samples = [Float](repeating: 0.2, count: 512)
        try player.enqueueChunk(
            AudioChunk(utteranceID: uid, index: 0, startSample: 0, sampleRate: 32_000, samples: samples),
            cancellationToken: token
        )

        let waiterEntered = expectation(description: "Waiter entered")
        let waiterUnblocked = expectation(description: "Waiter unblocked despite recovery failure")
        DispatchQueue.global(qos: .userInitiated).async {
            waiterEntered.fulfill()
            do {
                try player.enqueueChunk(
                    AudioChunk(utteranceID: uid, index: 1, startSample: 512, sampleRate: 32_000, samples: samples),
                    cancellationToken: token
                )
                XCTFail("Expected waiter to exit with GSVError.cancelled")
            } catch let error as GSVError {
                XCTAssertEqual(error, .cancelled)
                waiterUnblocked.fulfill()
            } catch {
                XCTFail("Unexpected error: \(error)")
            }
        }

        wait(for: [waiterEntered], timeout: 2.0)
        Thread.sleep(forTimeInterval: 0.03)

        shouldFailStart.withLock { $0 = true }
        player.handleEngineConfigurationChange()
        wait(for: [failedExp, waiterUnblocked], timeout: 2.0)

        XCTAssertTrue(token.isCancelled)
        XCTAssertGreaterThan(player.diagnosticsSnapshot().generationID, genBefore)
        let recorded = events.withLock { $0 }
        XCTAssertEqual(recorded.first, "changed")
        XCTAssertEqual(recorded.count, 2)
        XCTAssertTrue(recorded[1].contains("Simulated engine start failure"))

        // Clearing fault allows subsequent explicit recovery to succeed.
        shouldFailStart.withLock { $0 = false }
        XCTAssertNoThrow(try player.recoverAudioEngine())
    }

    func testConcurrentStartStopPreemptionStressOnPlayerAndCoordinator() throws {
        // 1. Direct AudioStreamPlayer concurrent start/enqueue/pause/resume/stop/query stress.
        let stressPlayer = try AudioStreamPlayer(
            sampleRate: 32_000,
            mode: .manualRender,
            maxPendingChunks: 2,
            sessionOwnership: .hostManaged
        )
        let group = DispatchGroup()
        let samplePayload = [Float](repeating: 0.15, count: 256)

        for workerIdx in 0..<4 {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { group.leave() }
                for iter in 0..<30 {
                    let uid = UUID()
                    let token = GSVCancellationToken()
                    let gen = stressPlayer.startUtterance(uid, cancellationToken: token)
                    _ = stressPlayer.currentClockAnchor()
                    _ = try? stressPlayer.enqueueChunk(
                        AudioChunk(
                            utteranceID: uid,
                            index: 0,
                            startSample: 0,
                            sampleRate: 32_000,
                            samples: samplePayload
                        ),
                        cancellationToken: token
                    )
                    if iter % 3 == 0 {
                        stressPlayer.pause()
                        stressPlayer.resume()
                    }
                    if (iter + workerIdx) % 4 == 0 {
                        stressPlayer.stop()
                    } else {
                        stressPlayer.markProducerFinished(utteranceID: uid, generationID: gen)
                    }
                }
            }
        }

        XCTAssertEqual(group.wait(timeout: .now() + 10.0), .success)
        let genAfterStorm = stressPlayer.diagnosticsSnapshot().generationID
        stressPlayer.stop()
        let finalDiag = stressPlayer.diagnosticsSnapshot()
        XCTAssertGreaterThan(finalDiag.generationID, genAfterStorm)
        XCTAssertEqual(finalDiag.pendingChunks, 0)
        XCTAssertNil(stressPlayer.currentPlaybackSample())

        // 2. StreamingSynthesizerCoordinator rapid speak/stop preemption stress.
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            sampleRate: 32_000,
            hopSamples: 640,
            coreFrames: 8,
            haloFrames: 12,
            receptiveFieldFrames: 11
        )
        tempDirs.append(bundleURL)

        let pipeline = try MockFamilyPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: MockBackend(targetSemanticTokens: 12, hopSamples: 640, receptiveFieldFrames: 11),
            frontend: MockTextFrontend(phonesPerSegment: 6),
            memoryManager: MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
        )
        let worker = SerialSynthesisWorker(pipeline: pipeline)
        let coordPlayer = try AudioStreamPlayer(
            manifest: manifest,
            mode: .manualRender,
            maxPendingChunks: 2,
            sessionOwnership: .hostManaged
        )
        let coordinator = StreamingSynthesizerCoordinator(worker: worker, player: coordPlayer)

        let finishedIDs = OSAllocatedUnfairLock(initialState: Set<UUID>())
        coordinator.onSpeechFinished = { uid, _ in
            finishedIDs.withLock { _ = $0.insert(uid) }
        }

        let stormGroup = DispatchGroup()
        var stormIDs: [UUID] = []
        let stormIDLock = OSAllocatedUnfairLock(initialState: [UUID]())

        for t in 0..<3 {
            stormGroup.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { stormGroup.leave() }
                for i in 0..<15 {
                    let uid = coordinator.speak(text: "storm \(t)-\(i)", seed: UInt64(t * 100 + i))
                    stormIDLock.withLock { $0.append(uid) }
                    if i % 4 == 3 {
                        coordinator.stop()
                    }
                }
            }
        }
        XCTAssertEqual(stormGroup.wait(timeout: .now() + 10.0), .success)
        stormIDs = stormIDLock.withLock { $0 }

        coordinator.stop()
        let queueSettled = expectation(description: "Coordinator worker queue drained after storm")
        worker.inferenceQueue.async {
            queueSettled.fulfill()
        }
        wait(for: [queueSettled], timeout: 5.0)
        coordinator.flushCallbacks()

        XCTAssertNil(coordinator.activeUtteranceID())
        let strayFinished = finishedIDs.withLock { $0 }
        for id in stormIDs {
            XCTAssertFalse(strayFinished.contains(id), "Preempted/stopped storm utterance must not complete")
        }

        // Clean final utterance must still complete end-to-end after the storm.
        let finalID = UUID()
        let finalProducerExp = expectation(description: "Final producer finished")
        let finalSpeechExp = expectation(description: "Final speech finished")
        coordinator.onProducerFinished = { uid in
            if uid == finalID { finalProducerExp.fulfill() }
        }
        coordinator.onSpeechFinished = { uid, result in
            if uid == finalID {
                XCTAssertEqual(result?.sampleRate, 32_000)
                finalSpeechExp.fulfill()
            }
        }
        coordinator.speak(text: "final clean utterance", seed: 999, utteranceID: finalID)
        wait(for: [finalProducerExp], timeout: 5.0)

        for _ in 0..<24 {
            _ = try coordPlayer.renderManualFrames(4096)
        }
        wait(for: [finalSpeechExp], timeout: 5.0)
        XCTAssertNil(coordinator.activeUtteranceID())
    }

    func testSameUUIDABAPreemptionRejectsStaleCompletionStarvationAndInterruption() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            sampleRate: 32_000,
            hopSamples: 640,
            coreFrames: 8,
            haloFrames: 12,
            receptiveFieldFrames: 11
        )
        tempDirs.append(bundleURL)

        let pipeline = try MockFamilyPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: MockBackend(targetSemanticTokens: 12, hopSamples: 640, receptiveFieldFrames: 11),
            frontend: MockTextFrontend(phonesPerSegment: 6),
            memoryManager: MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
        )
        let worker = SerialSynthesisWorker(pipeline: pipeline)
        let player = try AudioStreamPlayer(
            manifest: manifest,
            mode: .manualRender,
            maxPendingChunks: 4,
            sessionOwnership: .hostManaged
        )
        let coordinator = StreamingSynthesizerCoordinator(worker: worker, player: player)

        let idA = UUID()
        let idB = UUID()

        let a1Entered = DispatchSemaphore(value: 0)
        let releaseA1 = DispatchSemaphore(value: 0)

        let a2ProducerExp = expectation(description: "A2 producer finished")
        let a2FinishedExp = expectation(description: "A2 playback finished")
        a2FinishedExp.assertForOverFulfill = true

        struct RecordedEvents: Sendable {
            var trackActive = false
            var starvationEvents: [(UUID, Bool, Int)] = []
            var finishedEvents: [(UUID, Int?)] = []
            var cancelledEvents: [UUID] = []
            var clockAnchors: [PlaybackClockAnchor] = []
        }
        let events = OSAllocatedUnfairLock(initialState: RecordedEvents())

        coordinator.onProducerFinished = { uid in
            let isTracking = events.withLock { $0.trackActive }
            if isTracking && uid == idA {
                a2ProducerExp.fulfill()
            }
        }
        coordinator.onStarvationChanged = { uid, starved, count in
            events.withLock { state in
                if state.trackActive {
                    state.starvationEvents.append((uid, starved, count))
                }
            }
        }
        coordinator.onClockAnchorUpdate = { anchor in
            events.withLock { state in
                if state.trackActive {
                    state.clockAnchors.append(anchor)
                }
            }
        }
        coordinator.onSpeechCancelled = { uid in
            events.withLock { state in
                if state.trackActive {
                    state.cancelledEvents.append(uid)
                }
            }
        }
        coordinator.onSpeechFinished = { uid, result in
            events.withLock { state in
                if state.trackActive {
                    state.finishedEvents.append((uid, result?.sampleRate))
                }
            }
            if uid == idA {
                a2FinishedExp.fulfill()
            }
        }

        // Start A (gen1) and pause its worker before chunk 0 enqueue.
        coordinator.speak(text: "utterance A1", seed: 1, utteranceID: idA) { _ in
            a1Entered.signal()
            _ = releaseA1.wait(timeout: .now() + 5.0)
        }
        XCTAssertEqual(a1Entered.wait(timeout: .now() + 5.0), .success)
        let genA1 = try XCTUnwrap(coordinator.activeGenerationID())

        // Preempt with B (gen2).
        coordinator.speak(text: "utterance B", seed: 2, utteranceID: idB)
        let genB = try XCTUnwrap(coordinator.activeGenerationID())
        XCTAssertGreaterThan(genB, genA1)

        // Restart with the EXACT SAME UUID `idA` (gen3).
        events.withLock { $0.trackActive = true }
        coordinator.speak(text: "utterance A2", seed: 3, utteranceID: idA)
        let genA2 = try XCTUnwrap(coordinator.activeGenerationID())
        XCTAssertGreaterThan(genA2, genB)
        XCTAssertEqual(coordinator.activeUtteranceID(), idA)

        // Release A1 so A1 & B exit cooperatively while A2 synthesizes to `.drainingTail`.
        releaseA1.signal()
        wait(for: [a2ProducerExp], timeout: 5.0)
        coordinator.flushCallbacks()

        // Reset tracked event counters now that A2 is cleanly in `.drainingTail`.
        events.withLock { state in
            state.starvationEvents.removeAll()
            state.finishedEvents.removeAll()
            state.cancelledEvents.removeAll()
            state.clockAnchors.removeAll()
        }
        XCTAssertEqual(coordinator.activeUtteranceID(), idA)
        XCTAssertEqual(coordinator.activeGenerationID(), genA2)
        XCTAssertGreaterThan(player.diagnosticsSnapshot().pendingChunks, 0)

        // Deterministically deliver stale callbacks tagged with (idA, genA1).
        player.onStarvationChangedWithGeneration?(idA, genA1, true, 1)
        player.onPlaybackCompletedWithGeneration?(idA, genA1)
        player.onPlaybackInterrupted?(idA, genA1)
        coordinator.flushCallbacks()

        // Coordinator must ignore all stale (idA, genA1) callbacks; A2 remains active.
        XCTAssertEqual(coordinator.activeUtteranceID(), idA)
        XCTAssertEqual(coordinator.activeGenerationID(), genA2)
        let staleSnapshot = events.withLock { $0 }
        XCTAssertTrue(staleSnapshot.starvationEvents.isEmpty, "Stale (A, gen1) starvation must be rejected")
        XCTAssertTrue(staleSnapshot.finishedEvents.isEmpty, "Stale (A, gen1) completion must be rejected")
        XCTAssertTrue(staleSnapshot.cancelledEvents.isEmpty, "Stale (A, gen1) interruption must be rejected")
        XCTAssertTrue(staleSnapshot.clockAnchors.isEmpty, "Stale (A, gen1) starvation must not emit clock anchors")

        let activeAnchor = try XCTUnwrap(coordinator.currentClockAnchor())
        XCTAssertEqual(activeAnchor.utteranceID, idA)
        XCTAssertEqual(activeAnchor.generationID, genA2)

        // Now drain A2 legitimately via manualRender and assert single completion.
        for _ in 0..<24 {
            _ = try player.renderManualFrames(4096)
        }
        wait(for: [a2FinishedExp], timeout: 5.0)
        coordinator.flushCallbacks()

        let finalSnapshot = events.withLock { $0 }
        XCTAssertEqual(finalSnapshot.finishedEvents.count, 1)
        XCTAssertEqual(finalSnapshot.finishedEvents.first?.0, idA)
        XCTAssertEqual(finalSnapshot.finishedEvents.first?.1, 32_000)
        XCTAssertTrue(finalSnapshot.cancelledEvents.isEmpty)
        XCTAssertNil(coordinator.activeUtteranceID())
        XCTAssertNil(coordinator.activeGenerationID())

        // Engine recovery while idle after normal completion must NOT fire spurious interruption/cancellation.
        try player.recoverAudioEngine()
        coordinator.flushCallbacks()
        XCTAssertTrue(events.withLock { $0.cancelledEvents }.isEmpty)
    }

    func testDrainingTailEngineRecoveryNotifiesTerminalCancellation() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            sampleRate: 32_000,
            hopSamples: 640,
            coreFrames: 8,
            haloFrames: 12,
            receptiveFieldFrames: 11
        )
        tempDirs.append(bundleURL)

        let pipeline = try MockFamilyPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: MockBackend(targetSemanticTokens: 12, hopSamples: 640, receptiveFieldFrames: 11),
            frontend: MockTextFrontend(phonesPerSegment: 6),
            memoryManager: MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
        )
        let worker = SerialSynthesisWorker(pipeline: pipeline)
        let player = try AudioStreamPlayer(
            manifest: manifest,
            mode: .manualRender,
            maxPendingChunks: 4,
            sessionOwnership: .hostManaged
        )
        let coordinator = StreamingSynthesizerCoordinator(worker: worker, player: player)

        struct Counts: Sendable {
            var cancelled: [UUID] = []
            var finished: [UUID] = []
            var failed: [UUID] = []
        }
        let counts = OSAllocatedUnfairLock(initialState: Counts())
        coordinator.onSpeechCancelled = { uid in counts.withLock { $0.cancelled.append(uid) } }
        coordinator.onSpeechFinished = { uid, _ in counts.withLock { $0.finished.append(uid) } }
        coordinator.onSpeechFailed = { uid, _ in counts.withLock { $0.failed.append(uid) } }

        // Case 1: Direct `recoverAudioEngine()` while in `.drainingTail`.
        let id1 = UUID()
        let prod1 = expectation(description: "Utterance 1 entered drainingTail")
        coordinator.onProducerFinished = { uid in
            if uid == id1 { prod1.fulfill() }
        }
        coordinator.speak(text: "draining tail direct recovery", seed: 11, utteranceID: id1)
        wait(for: [prod1], timeout: 5.0)
        coordinator.flushCallbacks()

        XCTAssertEqual(coordinator.activeUtteranceID(), id1)
        XCTAssertGreaterThan(player.diagnosticsSnapshot().pendingChunks, 0)

        try player.recoverAudioEngine()
        coordinator.flushCallbacks()

        let afterDirect = counts.withLock { $0 }
        XCTAssertEqual(afterDirect.cancelled, [id1], "Direct recovery in .drainingTail must emit exactly one cancellation")
        XCTAssertTrue(afterDirect.finished.isEmpty)
        XCTAssertTrue(afterDirect.failed.isEmpty)
        XCTAssertNil(coordinator.activeUtteranceID())
        XCTAssertNil(coordinator.activeGenerationID())

        // Case 2: Asynchronous `handleEngineConfigurationChange()` while in `.drainingTail`.
        let id2 = UUID()
        let prod2 = expectation(description: "Utterance 2 entered drainingTail")
        coordinator.onProducerFinished = { uid in
            if uid == id2 { prod2.fulfill() }
        }
        coordinator.speak(text: "draining tail config change", seed: 22, utteranceID: id2)
        wait(for: [prod2], timeout: 5.0)
        coordinator.flushCallbacks()

        XCTAssertEqual(coordinator.activeUtteranceID(), id2)
        XCTAssertGreaterThan(player.diagnosticsSnapshot().pendingChunks, 0)

        player.handleEngineConfigurationChange()
        player.flushControlQueue()
        coordinator.flushCallbacks()

        let afterConfigChange = counts.withLock { $0 }
        XCTAssertEqual(afterConfigChange.cancelled, [id1, id2], "Config-change recovery in .drainingTail must emit exactly one cancellation")
        XCTAssertTrue(afterConfigChange.finished.isEmpty)
        XCTAssertTrue(afterConfigChange.failed.isEmpty)
        XCTAssertNil(coordinator.activeUtteranceID())
        XCTAssertNil(coordinator.activeGenerationID())
    }

    func testMidStreamEngineRecoverySingleTerminalNotificationAndNoSpuriousStopInterrupt() throws {
        let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
            sampleRate: 32_000,
            hopSamples: 640,
            coreFrames: 8,
            haloFrames: 12,
            receptiveFieldFrames: 11
        )
        tempDirs.append(bundleURL)

        let pipeline = try MockFamilyPipeline(
            manifest: manifest,
            bundleURL: bundleURL,
            backend: MockBackend(targetSemanticTokens: 20, hopSamples: 640, receptiveFieldFrames: 11),
            frontend: MockTextFrontend(phonesPerSegment: 6),
            memoryManager: MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
        )
        let worker = SerialSynthesisWorker(pipeline: pipeline)
        let shouldFailRecovery = OSAllocatedUnfairLock(initialState: false)
        let player = try AudioStreamPlayer(
            sampleRate: manifest.audio.sampleRate,
            mode: .manualRender,
            maxPendingChunks: 4,
            sessionOwnership: .hostManaged,
            sessionConfigurator: { },
            engineStarter: { engine in
                if shouldFailRecovery.withLock({ $0 }) {
                    throw GSVError.audioFailure("Simulated mid-recovery start failure")
                }
                try engine.start()
            }
        )
        let coordinator = StreamingSynthesizerCoordinator(worker: worker, player: player)

        struct TerminalCounts: Sendable {
            var cancelled = 0
            var finished = 0
            var failed = 0
        }
        let counts = OSAllocatedUnfairLock(initialState: TerminalCounts())
        coordinator.onSpeechCancelled = { _ in counts.withLock { $0.cancelled += 1 } }
        coordinator.onSpeechFinished = { _, _ in counts.withLock { $0.finished += 1 } }
        coordinator.onSpeechFailed = { _, _ in counts.withLock { $0.failed += 1 } }

        // Pause worker mid-stream inside onBeforeEnqueueChunk so recovery & worker cancellation race.
        let enteredChunkHook = DispatchSemaphore(value: 0)
        let releaseChunkHook = DispatchSemaphore(value: 0)
        let hookInvoked = OSAllocatedUnfairLock(initialState: false)

        let id1 = UUID()
        coordinator.speak(text: "mid stream recovery", seed: 33, utteranceID: id1) { _ in
            let first = hookInvoked.withLock { seen -> Bool in
                if seen { return false }
                seen = true
                return true
            }
            if first {
                enteredChunkHook.signal()
                _ = releaseChunkHook.wait(timeout: .now() + 5.0)
            }
        }
        XCTAssertEqual(enteredChunkHook.wait(timeout: .now() + 5.0), .success)

        // Trigger engine recovery BEFORE releasing worker so `onPlaybackInterrupted` fires first.
        try player.recoverAudioEngine()
        coordinator.flushCallbacks()

        // Release worker; it will observe cancellation and run its completion closure.
        releaseChunkHook.signal()
        worker.inferenceQueue.sync {}
        coordinator.flushCallbacks()

        let midCounts = counts.withLock { $0 }
        XCTAssertEqual(midCounts.cancelled, 1, "Mid-stream recovery must deliver at-most-once terminal cancellation")
        XCTAssertEqual(midCounts.finished, 0)
        XCTAssertEqual(midCounts.failed, 0)
        XCTAssertNil(coordinator.activeUtteranceID())

        // Even when engine recovery throws during `.drainingTail`, active utterance still receives 1 terminal cancel.
        counts.withLock { $0 = TerminalCounts() }
        let id2 = UUID()
        let prod2 = expectation(description: "Utterance 2 entered drainingTail before failed recovery")
        coordinator.onProducerFinished = { uid in
            if uid == id2 { prod2.fulfill() }
        }
        coordinator.speak(text: "draining tail failed recovery", seed: 44, utteranceID: id2)
        wait(for: [prod2], timeout: 5.0)
        coordinator.flushCallbacks()

        shouldFailRecovery.withLock { $0 = true }
        XCTAssertThrowsError(try player.recoverAudioEngine())
        coordinator.flushCallbacks()

        let failedRecCounts = counts.withLock { $0 }
        XCTAssertEqual(failedRecCounts.cancelled, 1)
        XCTAssertEqual(failedRecCounts.finished, 0)
        XCTAssertEqual(failedRecCounts.failed, 0)
        XCTAssertNil(coordinator.activeUtteranceID())

        // Intentional stop() and cancelIfActive() must NOT emit onPlaybackInterrupted.
        shouldFailRecovery.withLock { $0 = false }
        try player.recoverAudioEngine()

        let directPlayer = try AudioStreamPlayer(sampleRate: 32_000, mode: .manualRender, sessionOwnership: .hostManaged)
        let interruptCount = OSAllocatedUnfairLock(initialState: 0)
        directPlayer.onPlaybackInterrupted = { _, _ in
            interruptCount.withLock { $0 += 1 }
        }
        let directID = UUID()
        let gen = directPlayer.startUtterance(directID)
        directPlayer.cancelIfActive(utteranceID: directID, generationID: gen)
        _ = directPlayer.startUtterance(directID)
        directPlayer.stop()
        directPlayer.flushCallbacks()
        XCTAssertEqual(interruptCount.withLock { $0 }, 0, "Intentional stop/cancelIfActive must not emit onPlaybackInterrupted")
    }

    func testCompletionSuccessObservingCancelledTokenClearsActiveStateBeforeCallback() throws {
        // Trigger 1: `handleEngineConfigurationChange()` right after the final chunk is scheduled,
        // while `player.callbackQueue` is paused inside `onEngineConfigurationChanged` so worker
        // `completion(.success)` runs before `onPlaybackInterrupted`.
        do {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                sampleRate: 32_000,
                hopSamples: 640,
                coreFrames: 8,
                haloFrames: 12,
                receptiveFieldFrames: 11
            )
            tempDirs.append(bundleURL)

            // Single-chunk utterance (`targetSemanticTokens: 8`, `coreFrames: 8`) so chunk 0 is the final chunk.
            let pipeline = try MockFamilyPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: MockBackend(targetSemanticTokens: 8, hopSamples: 640, receptiveFieldFrames: 11),
                frontend: MockTextFrontend(phonesPerSegment: 6),
                memoryManager: MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
            )
            let worker = SerialSynthesisWorker(pipeline: pipeline)
            let player = try AudioStreamPlayer(
                manifest: manifest,
                mode: .manualRender,
                maxPendingChunks: 4,
                sessionOwnership: .hostManaged
            )
            let coordinator = StreamingSynthesizerCoordinator(worker: worker, player: player)

            let pausePlayerCallbackQueue = DispatchSemaphore(value: 0)
            let playerCallbackPaused = DispatchSemaphore(value: 0)

            player.onEngineConfigurationChanged = {
                playerCallbackPaused.signal()
                _ = pausePlayerCallbackQueue.wait(timeout: .now() + 5.0)
            }

            let triggeredOnce = OSAllocatedUnfairLock(initialState: false)
            player.onPCMChunkScheduled = { _ in
                let shouldTrigger = triggeredOnce.withLock { seen -> Bool in
                    if seen { return false }
                    seen = true
                    return true
                }
                guard shouldTrigger else { return }
                player.handleEngineConfigurationChange()
                // Wait deterministically until `player.callbackQueue` is paused AND `recoverAudioEngine()` has
                // cancelled the token and enqueued `onPlaybackInterrupted` behind the paused callback.
                _ = playerCallbackPaused.wait(timeout: .now() + 5.0)
                player.flushControlQueue()
            }

            struct Observed: Sendable {
                var cancelCount = 0
                var finishCount = 0
                var failCount = 0
                var activeIDInsideCancel: [UUID?] = []
                var activeGenInsideCancel: [UInt64?] = []
            }
            let observed = OSAllocatedUnfairLock(initialState: Observed())
            let cancelExp = expectation(description: "Trigger 1 onSpeechCancelled fired while player.callbackQueue paused")

            coordinator.onSpeechCancelled = { _ in
                let activeID = coordinator.activeUtteranceID()
                let activeGen = coordinator.activeGenerationID()
                observed.withLock { state in
                    state.cancelCount += 1
                    state.activeIDInsideCancel.append(activeID)
                    state.activeGenInsideCancel.append(activeGen)
                }
                cancelExp.fulfill()
            }
            coordinator.onSpeechFinished = { _, _ in observed.withLock { $0.finishCount += 1 } }
            coordinator.onSpeechFailed = { _, _ in observed.withLock { $0.failCount += 1 } }

            let uid = UUID()
            coordinator.speak(text: "config change race after last chunk", seed: 101, utteranceID: uid)
            wait(for: [cancelExp], timeout: 5.0)

            // Verify inside-callback state before `onPlaybackInterrupted` even runs.
            let preDrain = observed.withLock { $0 }
            XCTAssertEqual(preDrain.cancelCount, 1)
            XCTAssertEqual(preDrain.activeIDInsideCancel, [nil], "activeUtteranceID must already be nil inside onSpeechCancelled")
            XCTAssertEqual(preDrain.activeGenInsideCancel, [nil], "activeGenerationID must already be nil inside onSpeechCancelled")

            // Unblock `player.callbackQueue` so queued `onPlaybackInterrupted` executes and must no-op.
            pausePlayerCallbackQueue.signal()
            worker.inferenceQueue.sync {}
            coordinator.flushCallbacks()

            let postDrain = observed.withLock { $0 }
            XCTAssertEqual(postDrain.cancelCount, 1, "Queued onPlaybackInterrupted must not double-emit cancellation")
            XCTAssertEqual(postDrain.finishCount, 0)
            XCTAssertEqual(postDrain.failCount, 0)
            XCTAssertNil(coordinator.activeUtteranceID())
            XCTAssertNil(coordinator.activeGenerationID())
        }

        // Trigger 2: Direct `coordinator.player.stop()` right after the final chunk is scheduled
        // (cancels token without firing `onPlaybackInterrupted`).
        do {
            let (bundleURL, manifest) = try MockBundleGenerator.createTemporaryVITSBundle(
                sampleRate: 32_000,
                hopSamples: 640,
                coreFrames: 8,
                haloFrames: 12,
                receptiveFieldFrames: 11
            )
            tempDirs.append(bundleURL)

            let pipeline = try MockFamilyPipeline(
                manifest: manifest,
                bundleURL: bundleURL,
                backend: MockBackend(targetSemanticTokens: 8, hopSamples: 640, receptiveFieldFrames: 11),
                frontend: MockTextFrontend(phonesPerSegment: 6),
                memoryManager: MemoryBudgetManager<MockBackend>(policy: manifest.memoryPolicy)
            )
            let worker = SerialSynthesisWorker(pipeline: pipeline)
            let player = try AudioStreamPlayer(
                manifest: manifest,
                mode: .manualRender,
                maxPendingChunks: 4,
                sessionOwnership: .hostManaged
            )
            let coordinator = StreamingSynthesizerCoordinator(worker: worker, player: player)

            let stoppedOnce = OSAllocatedUnfairLock(initialState: false)
            player.onPCMChunkScheduled = { _ in
                let shouldStop = stoppedOnce.withLock { seen -> Bool in
                    if seen { return false }
                    seen = true
                    return true
                }
                if shouldStop {
                    player.stop()
                }
            }

            struct DirectStopObserved: Sendable {
                var cancelCount = 0
                var finishCount = 0
                var failCount = 0
                var activeIDInsideCancel: [UUID?] = []
                var activeGenInsideCancel: [UInt64?] = []
            }
            let observed = OSAllocatedUnfairLock(initialState: DirectStopObserved())
            let cancelExp = expectation(description: "Trigger 2 onSpeechCancelled fired after direct player.stop()")

            coordinator.onSpeechCancelled = { _ in
                let activeID = coordinator.activeUtteranceID()
                let activeGen = coordinator.activeGenerationID()
                observed.withLock { state in
                    state.cancelCount += 1
                    state.activeIDInsideCancel.append(activeID)
                    state.activeGenInsideCancel.append(activeGen)
                }
                cancelExp.fulfill()
            }
            coordinator.onSpeechFinished = { _, _ in observed.withLock { $0.finishCount += 1 } }
            coordinator.onSpeechFailed = { _, _ in observed.withLock { $0.failCount += 1 } }

            let uid = UUID()
            coordinator.speak(text: "direct player stop after last chunk", seed: 202, utteranceID: uid)
            wait(for: [cancelExp], timeout: 5.0)
            worker.inferenceQueue.sync {}
            coordinator.flushCallbacks()

            let finalState = observed.withLock { $0 }
            XCTAssertEqual(finalState.cancelCount, 1)
            XCTAssertEqual(finalState.finishCount, 0)
            XCTAssertEqual(finalState.failCount, 0)
            XCTAssertEqual(finalState.activeIDInsideCancel, [nil])
            XCTAssertEqual(finalState.activeGenInsideCancel, [nil])
            XCTAssertNil(coordinator.activeUtteranceID(), "activeUtteranceID must not remain stuck after direct player.stop()")
            XCTAssertNil(coordinator.activeGenerationID())
        }
    }
}
