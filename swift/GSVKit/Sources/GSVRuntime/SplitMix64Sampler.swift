import Accelerate
import Foundation

/// Hyperparameters controlling autoregressive semantic token sampling.
public struct SamplerConfig: Sendable, Equatable {
    public let topK: Int
    public let topP: Double
    public let temperature: Float
    public let repetitionPenalty: Float
    /// Number of initial decode iterations (`0 ..< minTokens`) during which EOS is suppressed.
    public let minTokens: Int
    public let eosTokenID: Int

    /// Create an explicit token sampler configuration.
    ///
    /// - Parameters:
    ///   - topK: Maximum number of top-logit candidates retained before softmax (clamped `>= 1`).
    ///   - topP: Nucleus probability cutoff in `(0.0, 1.0]` (`1.0` disables nucleus truncation).
    ///   - temperature: Logit divisor prior to softmax (`> 0`).
    ///   - repetitionPenalty: Sign-aware penalty factor applied once per unique token ID in history (`>= 1.0`).
    ///   - minTokens: Initial decode steps (`iteration < minTokens`) where `eosTokenID` is suppressed.
    ///   - eosTokenID: End-of-sequence vocabulary ID from `pipeline.semantic.eos_token`.
    public init(
        topK: Int,
        topP: Double = 1.0,
        temperature: Float = 1.0,
        repetitionPenalty: Float = 1.0,
        minTokens: Int = 0,
        eosTokenID: Int
    ) {
        self.topK = max(1, topK)
        self.topP = min(max(topP, 1e-6), 1.0)
        self.temperature = max(temperature, 1e-5)
        self.repetitionPenalty = max(repetitionPenalty, 1.0)
        self.minTokens = max(0, minTokens)
        self.eosTokenID = eosTokenID
    }

    /// Build a ``SamplerConfig`` from `bundle_manifest.json`'s `pipeline.semantic` section.
    ///
    /// - Parameters:
    ///   - semantic: Decoded `SemanticStageConfig` from `VoiceBundleManifest`.
    ///   - minTokens: Optional minimum decode steps before EOS is permitted (default `0`).
    ///   - defaultRepetitionPenalty: Fallback penalty when `sampler_defaults.repetition_penalty` is omitted.
    public init(
        from semantic: VoiceBundleManifest.SemanticStageConfig,
        minTokens: Int = 0,
        defaultRepetitionPenalty: Float = 1.0
    ) {
        self.init(
            topK: semantic.samplerDefaults.topK,
            topP: semantic.samplerDefaults.topP,
            temperature: Float(semantic.samplerDefaults.temperature),
            repetitionPenalty: Float(semantic.samplerDefaults.repetitionPenalty ?? Double(defaultRepetitionPenalty)),
            minTokens: minTokens,
            eosTokenID: semantic.eosToken
        )
    }
}

/// Bit-exact SplitMix64 pseudo-random number generator supporting deterministic seeds and OS entropy.
///
/// Uses wrapping arithmetic (`&+`, `&*`) so PRNG state transitions are deterministic across Apple Silicon devices.
public struct SplitMix64RNG: Sendable {
    @usableFromInline internal var _state: UInt64

    /// Current 64-bit SplitMix64 internal state.
    @inlinable
    public var state: UInt64 { _state }

    /// Initialize SplitMix64 with an explicit 64-bit seed or fresh OS cryptographic entropy.
    ///
    /// - Parameters:
    ///   - seed: Optional 64-bit seed; `nil` draws entropy from `SystemRandomNumberGenerator`.
    public init(seed: UInt64? = nil) {
        if let seed {
            self._state = seed
        } else {
            var sysRNG = SystemRandomNumberGenerator()
            self._state = sysRNG.next()
        }
    }

    /// Advance the SplitMix64 state by one step and return the mixed 64-bit unsigned integer.
    ///
    /// - Returns: Next pseudo-random `UInt64`.
    @inlinable
    public mutating func nextUInt64() -> UInt64 {
        _state = _state &+ 0x9E3779B97F4A7C15
        var z = _state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        z = z ^ (z >> 31)
        return z
    }

    /// Draw a `Double` strictly inside the open unit interval `(0.0, 1.0)`.
    ///
    /// - Returns: Tuple `(rawU64, unit)` where `unit = ((rawU64 >> 11) + 0.5) * 2^-53`.
    @inlinable
    public mutating func nextUnitOpenInterval() -> (rawU64: UInt64, unit: Double) {
        let u64 = nextUInt64()
        // Exact IEEE-754 binary64 representation of 2^-53.
        let scale = 1.1102230246251565e-16
        let unit = (Double(u64 >> 11) + 0.5) * scale
        return (u64, unit)
    }

    /// Fill a preallocated `UnsafeMutableBufferPointer<Float>` with `N(0, 1)` variates
    /// via polar Box-Muller transform without performing any heap allocations.
    ///
    /// - Parameters:
    ///   - destination: Preallocated destination float buffer populated in place.
    @inlinable
    public mutating func fillNormalFloat32(_ destination: UnsafeMutableBufferPointer<Float>) {
        var idx = 0
        let count = destination.count
        // Generate two independent normal samples per Box-Muller pair.
        while idx < count {
            let u1 = nextUnitOpenInterval().unit
            let u2 = nextUnitOpenInterval().unit
            let radius = sqrt(-2.0 * log(u1))
            let theta = 2.0 * Double.pi * u2
            destination[idx] = Float(radius * cos(theta))
            if idx + 1 < count {
                destination[idx + 1] = Float(radius * sin(theta))
            }
            idx += 2
        }
    }
}

/// Preallocated contiguous scratch storage reused across GPT decode steps and I/O boundaries
/// so per-token sampling performs zero heap allocations.
///
/// Owned by a single `SynthesisContext` on the serial inference queue and shrinkable at safe points
/// by ``MemoryBudgetManager`` when `shrink_scratch` memory pressure actions fire.
public final class ScratchBufferPool: @unchecked Sendable {
    @usableFromInline internal var scores: UnsafeMutableBufferPointer<Float>
    @usableFromInline internal var topKValues: UnsafeMutableBufferPointer<Float>
    @usableFromInline internal var topKProbs: UnsafeMutableBufferPointer<Float>
    @usableFromInline internal var topKIndices: UnsafeMutableBufferPointer<Int32>
    @usableFromInline internal var heapValues: UnsafeMutableBufferPointer<Float>
    @usableFromInline internal var heapIndices: UnsafeMutableBufferPointer<Int32>
    @usableFromInline internal var seenStamp: UnsafeMutableBufferPointer<UInt32>
    @usableFromInline internal var ioFloatBuffer: UnsafeMutableBufferPointer<Float>
    @usableFromInline internal var ioInt32Buffer: UnsafeMutableBufferPointer<Int32>

    @usableFromInline internal var currentStamp: UInt32 = 0
    @usableFromInline internal var _vocabCapacity: Int
    @usableFromInline internal var _heapCapacity: Int
    @usableFromInline internal var _ioFloatCapacity: Int
    @usableFromInline internal var _ioInt32Capacity: Int
    public private(set) var shrinkCount: Int = 0

    /// Allocated vocabulary scratch capacity.
    public var vocabCapacity: Int { _vocabCapacity }
    /// Allocated top-k min-heap capacity.
    public var heapCapacity: Int { _heapCapacity }
    /// Allocated float I/O staging buffer capacity.
    public var ioFloatCapacity: Int { _ioFloatCapacity }
    /// Allocated `Int32` I/O staging buffer capacity.
    public var ioInt32Capacity: Int { _ioInt32Capacity }

    /// Total heap bytes currently held across all preallocated scratch buffers.
    public var allocatedBytes: Int {
        let floatBuffers = (_vocabCapacity * 3) + _heapCapacity + _ioFloatCapacity
        let int32Buffers = _vocabCapacity + _heapCapacity + _ioInt32Capacity
        return (floatBuffers * MemoryLayout<Float>.stride)
            + (int32Buffers * MemoryLayout<Int32>.stride)
            + (_vocabCapacity * MemoryLayout<UInt32>.stride)
    }

    /// Allocate initial scratch buffers sized for the bundle's vocabulary and I/O footprint.
    ///
    /// - Parameters:
    ///   - initialVocabCapacity: Vocabulary size capacity (e.g. `1025`).
    ///   - initialTopKCapacity: Maximum expected `top_k` heap capacity (default `64`).
    ///   - initialIOFloatCapacity: Preallocated float staging capacity (e.g. logits / PCM window).
    ///   - initialIOInt32Capacity: Preallocated `Int32` staging capacity (e.g. token history / buckets).
    public init(
        initialVocabCapacity: Int = 2048,
        initialTopKCapacity: Int = 64,
        initialIOFloatCapacity: Int = 65536,
        initialIOInt32Capacity: Int = 4096
    ) {
        let vCap = max(1, initialVocabCapacity)
        let hCap = max(1, initialTopKCapacity)
        let fCap = max(1, initialIOFloatCapacity)
        let iCap = max(1, initialIOInt32Capacity)

        self._vocabCapacity = vCap
        self._heapCapacity = hCap
        self._ioFloatCapacity = fCap
        self._ioInt32Capacity = iCap

        self.scores = Self.allocate(Float.self, count: vCap)
        self.topKValues = Self.allocate(Float.self, count: vCap)
        self.topKProbs = Self.allocate(Float.self, count: vCap)
        self.topKIndices = Self.allocate(Int32.self, count: vCap)
        self.heapValues = Self.allocate(Float.self, count: hCap)
        self.heapIndices = Self.allocate(Int32.self, count: hCap)
        self.seenStamp = Self.allocate(UInt32.self, count: vCap, zeroed: true)
        self.ioFloatBuffer = Self.allocate(Float.self, count: fCap)
        self.ioInt32Buffer = Self.allocate(Int32.self, count: iCap)
    }

    deinit {
        scores.deallocate()
        topKValues.deallocate()
        topKProbs.deallocate()
        topKIndices.deallocate()
        heapValues.deallocate()
        heapIndices.deallocate()
        seenStamp.deallocate()
        ioFloatBuffer.deallocate()
        ioInt32Buffer.deallocate()
    }

    /// Ensure vocabulary scratch buffers cover at least `requiredVocab` elements and `requiredTopK` heap slots.
    ///
    /// When preallocated to `>= requiredVocab` before the synthesis loop, this returns immediately
    /// without allocating.
    ///
    /// - Parameters:
    ///   - requiredVocab: Minimum vocabulary length needed.
    ///   - requiredTopK: Minimum `top_k` candidate heap capacity needed.
    @inlinable
    public func ensureVocabCapacity(_ requiredVocab: Int, requiredTopK: Int) {
        if requiredVocab > _vocabCapacity {
            resizeVocabBuffers(to: requiredVocab)
        }
        if requiredTopK > _heapCapacity {
            heapValues.deallocate()
            heapIndices.deallocate()
            _heapCapacity = requiredTopK
            heapValues = Self.allocate(Float.self, count: _heapCapacity)
            heapIndices = Self.allocate(Int32.self, count: _heapCapacity)
        }
    }

    /// Borrow a preallocated `UnsafeMutableBufferPointer<Float>` of at least `requiredCount` elements.
    ///
    /// - Parameters:
    ///   - requiredCount: Minimum number of `Float` elements needed.
    ///   - body: Closure receiving the writable buffer slice `0 ..< requiredCount`.
    /// - Returns: Value produced by `body`.
    @inlinable
    public func withIOFloatBuffer<Result>(
        count requiredCount: Int,
        _ body: (UnsafeMutableBufferPointer<Float>) throws -> Result
    ) rethrows -> Result {
        if requiredCount > _ioFloatCapacity {
            ioFloatBuffer.deallocate()
            _ioFloatCapacity = requiredCount
            ioFloatBuffer = Self.allocate(Float.self, count: _ioFloatCapacity)
        }
        let slice = UnsafeMutableBufferPointer(start: ioFloatBuffer.baseAddress, count: requiredCount)
        return try body(slice)
    }

    /// Borrow a preallocated `UnsafeMutableBufferPointer<Int32>` of at least `requiredCount` elements.
    ///
    /// - Parameters:
    ///   - requiredCount: Minimum number of `Int32` elements needed.
    ///   - body: Closure receiving the writable buffer slice `0 ..< requiredCount`.
    /// - Returns: Value produced by `body`.
    @inlinable
    public func withIOInt32Buffer<Result>(
        count requiredCount: Int,
        _ body: (UnsafeMutableBufferPointer<Int32>) throws -> Result
    ) rethrows -> Result {
        if requiredCount > _ioInt32Capacity {
            ioInt32Buffer.deallocate()
            _ioInt32Capacity = requiredCount
            ioInt32Buffer = Self.allocate(Int32.self, count: _ioInt32Capacity)
        }
        let slice = UnsafeMutableBufferPointer(start: ioInt32Buffer.baseAddress, count: requiredCount)
        return try body(slice)
    }

    /// Shrink scratch buffers down to the minimum sizes currently required (invoked on `shrink_scratch` pressure).
    ///
    /// - Parameters:
    ///   - minVocabCapacity: Minimum vocabulary capacity to preserve.
    ///   - minIOFloatCapacity: Minimum float I/O staging capacity to preserve.
    ///   - minIOInt32Capacity: Minimum `Int32` I/O staging capacity to preserve.
    public func shrink(
        minVocabCapacity: Int = 1025,
        minIOFloatCapacity: Int = 4096,
        minIOInt32Capacity: Int = 512
    ) {
        let targetVocab = max(1, minVocabCapacity)
        let targetFloat = max(1, minIOFloatCapacity)
        let targetInt32 = max(1, minIOInt32Capacity)

        if _vocabCapacity > targetVocab {
            resizeVocabBuffers(to: targetVocab)
        }
        if _ioFloatCapacity > targetFloat {
            ioFloatBuffer.deallocate()
            _ioFloatCapacity = targetFloat
            ioFloatBuffer = Self.allocate(Float.self, count: targetFloat)
        }
        if _ioInt32Capacity > targetInt32 {
            ioInt32Buffer.deallocate()
            _ioInt32Capacity = targetInt32
            ioInt32Buffer = Self.allocate(Int32.self, count: targetInt32)
        }
        shrinkCount += 1
    }

    @usableFromInline
    internal func nextStamp() -> UInt32 {
        if currentStamp == UInt32.max {
            // Reset generation stamps once every ~4.29 billion steps.
            seenStamp.update(repeating: 0)
            currentStamp = 1
        } else {
            currentStamp &+= 1
        }
        return currentStamp
    }

    @usableFromInline
    internal func resizeVocabBuffers(to newCapacity: Int) {
        scores.deallocate()
        topKValues.deallocate()
        topKProbs.deallocate()
        topKIndices.deallocate()
        seenStamp.deallocate()

        _vocabCapacity = newCapacity
        scores = Self.allocate(Float.self, count: newCapacity)
        topKValues = Self.allocate(Float.self, count: newCapacity)
        topKProbs = Self.allocate(Float.self, count: newCapacity)
        topKIndices = Self.allocate(Int32.self, count: newCapacity)
        seenStamp = Self.allocate(UInt32.self, count: newCapacity, zeroed: true)
        currentStamp = 0
    }

    @usableFromInline
    internal static func allocate<T>(_ type: T.Type, count: Int, zeroed: Bool = false) -> UnsafeMutableBufferPointer<T> {
        let buf = UnsafeMutableBufferPointer<T>.allocate(capacity: count)
        if zeroed, let base = buf.baseAddress {
            memset(base, 0, count * MemoryLayout<T>.stride)
        }
        return buf
    }
}

/// Zero-heap-allocation token sampler powered by `Accelerate` (`vDSP` / `vForce`) and ``ScratchBufferPool``.
public enum SplitMix64Sampler {
    /// Sample one semantic token from raw logits in place using preallocated ``ScratchBufferPool`` memory.
    ///
    /// Hot-path guarantees:
    /// - Zero Swift `Array`, `Set`, or `Dictionary` heap allocations when `scratch` is sized `>= logits.count`.
    /// - Uses `vDSP_maxvi` (argmax), `vDSP_vsdiv` (temperature scaling), `vDSP_vsadd` + `vvexpf` + `vDSP_sve`
    ///   (numerically stable softmax) from `Accelerate`.
    /// - Matches pinned upstream `GPT-SoVITS/AR/models/utils.py` (`logits_to_probs`) for both `top_p = 1.0`
    ///   and `top_p < 1.0` (`repetition_penalty -> top_p [full-vocab softmax, cum_probs > top_p, keep rank 0] -> temperature -> top_k -> softmax`).
    ///
    /// - Parameters:
    ///   - logits: Raw `Float` logits vector of length `V`.
    ///   - history: Previously generated + prompt token IDs used for sign-aware repetition penalty.
    ///   - iteration: Zero-based decode step index (EOS suppressed while `iteration < config.minTokens`).
    ///   - config: Sampling parameters (`topK`, `topP`, `temperature`, `repetitionPenalty`, `minTokens`, `eosTokenID`).
    ///   - scratch: Reusable preallocated ``ScratchBufferPool``.
    ///   - rng: In-out ``SplitMix64RNG`` advanced by one uniform draw.
    /// - Returns: Tuple `(token, finished)` where `finished` is `true` if `eosArgmax` or `token == config.eosTokenID`.
    /// - Throws: ``GSVError.emptyLogits`` or ``GSVError.nonFiniteValues``.
    @inlinable
    public static func sampleToken(
        logits: UnsafeBufferPointer<Float>,
        history: UnsafeBufferPointer<Int32>,
        iteration: Int,
        config: SamplerConfig,
        scratch: ScratchBufferPool,
        rng: inout SplitMix64RNG
    ) throws -> (token: Int32, finished: Bool) {
        let (activeCount, eosArgmax) = try computeCandidateDistribution(
            logits: logits,
            history: history,
            iteration: iteration,
            config: config,
            scratch: scratch
        )

        guard let topKIndicesPtr = scratch.topKIndices.baseAddress,
              let topKProbsPtr = scratch.topKProbs.baseAddress else {
            throw GSVError.emptyLogits
        }

        // Draw one uniform variate in (0, 1) and scan the candidate CDF (ascending vocab ID order).
        let (_, uVal) = rng.nextUnitOpenInterval()
        var cdf: Double = 0.0
        var chosenToken = topKIndicesPtr[activeCount - 1]
        for pos in 0..<activeCount {
            cdf += Double(topKProbsPtr[pos])
            if cdf >= uVal {
                chosenToken = topKIndicesPtr[pos]
                break
            }
        }

        let finished = eosArgmax || (Int(chosenToken) == config.eosTokenID)
        return (chosenToken, finished)
    }

    /// Compute the filtered candidate probability distribution into `scratch.topKIndices[0..<activeCount]`
    /// and `scratch.topKProbs[0..<activeCount]` in ascending vocabulary ID order with zero heap allocations.
    @inlinable
    internal static func computeCandidateDistribution(
        logits: UnsafeBufferPointer<Float>,
        history: UnsafeBufferPointer<Int32>,
        iteration: Int,
        config: SamplerConfig,
        scratch: ScratchBufferPool
    ) throws -> (activeCount: Int, eosArgmax: Bool) {
        let count = logits.count
        guard count > 0, let logitsBase = logits.baseAddress else {
            throw GSVError.emptyLogits
        }

        let k = min(max(1, config.topK), count)
        scratch.ensureVocabCapacity(count, requiredTopK: k)

        guard let scoresPtr = scratch.scores.baseAddress,
              let topKValuesPtr = scratch.topKValues.baseAddress,
              let topKProbsPtr = scratch.topKProbs.baseAddress,
              let topKIndicesPtr = scratch.topKIndices.baseAddress,
              let heapPtr = scratch.heapValues.baseAddress,
              let heapIdxPtr = scratch.heapIndices.baseAddress,
              let stampPtr = scratch.seenStamp.baseAddress else {
            throw GSVError.emptyLogits
        }

        // Copy raw logits [V] into scratch.scores [V] while verifying finiteness in one pass.
        for idx in 0..<count {
            let value = logitsBase[idx]
            if !value.isFinite {
                throw GSVError.nonFiniteValues("Non-finite logit at vocab index \(idx) step \(iteration)")
            }
            scoresPtr[idx] = value
        }

        // Suppress EOS during early iterations (`iteration < minTokens`) matching upstream
        // `t2s_model.py:900-901` (`logits = logits[:, :-1]`).
        let suppressEOS = (iteration < config.minTokens) && (config.eosTokenID >= 0) && (config.eosTokenID < count) && (count > 1)
        if suppressEOS {
            scoresPtr[config.eosTokenID] = -Float.greatestFiniteMagnitude
        }

        // Apply sign-aware repetition penalty once per unique token ID using generation stamps (zero Set allocations),
        // matching upstream `AR/models/utils.py:159-167`.
        let penalty = config.repetitionPenalty
        if penalty > 1.0 && !history.isEmpty, let historyBase = history.baseAddress {
            let stamp = scratch.nextStamp()
            for hIdx in 0..<history.count {
                let tokID = Int(historyBase[hIdx])
                if tokID >= 0 && tokID < count && !(suppressEOS && tokID == config.eosTokenID) {
                    if stampPtr[tokID] != stamp {
                        stampPtr[tokID] = stamp
                        let s = scoresPtr[tokID]
                        scoresPtr[tokID] = (s < 0.0) ? (s * penalty) : (s / penalty)
                    }
                }
            }
        }

        // `vDSP_maxvi` computes both the maximum scalar and its 0-based index in SIMD
        // on post-repetition-penalty logits (matching upstream `t2s_model.py:913`).
        var rawMax: Float = 0
        var maxIdx: vDSP_Length = 0
        vDSP_maxvi(scoresPtr, 1, &rawMax, &maxIdx, vDSP_Length(count))
        let eosArgmax = (!suppressEOS) && (Int(maxIdx) == config.eosTokenID)

        let effectiveK = suppressEOS ? min(k, count - 1) : k
        var divisor = max(config.temperature, 1e-5)

        if config.topP < 1.0 {
            // Exact upstream `AR/models/utils.py:169-189` path:
            // 1. Pack active vocabulary (excluding suppressed EOS) into preallocated vocab scratch buffers.
            var activeVocab = 0
            for idx in 0..<count {
                if suppressEOS && idx == config.eosTokenID {
                    continue
                }
                topKValuesPtr[activeVocab] = scoresPtr[idx]
                topKIndicesPtr[activeVocab] = Int32(idx)
                activeVocab += 1
            }

            if activeVocab <= 1 {
                if activeVocab == 0 {
                    topKIndicesPtr[0] = 0
                }
                topKProbsPtr[0] = 1.0
                return (1, eosArgmax)
            }

            // 2. Sort full active vocabulary descending by unscaled logit (ties broken by smaller token ID)
            //    using in-place heapsort (O(V log V) worst case, 0 heap allocations).
            sortDescendingByValueAscendingIndex(
                values: topKValuesPtr,
                indices: topKIndicesPtr,
                count: activeVocab
            )

            // 3. Full-vocabulary softmax over unscaled sorted logits (`utils.py:171`).
            var negMaxFull = -topKValuesPtr[0]
            vDSP_vsadd(topKValuesPtr, 1, &negMaxFull, topKProbsPtr, 1, vDSP_Length(activeVocab))
            var vocabCountInt32 = Int32(activeVocab)
            vvexpf(topKProbsPtr, topKProbsPtr, &vocabCountInt32)
            var fullProbSum: Float = 0
            vDSP_sve(topKProbsPtr, 1, &fullProbSum, vDSP_Length(activeVocab))
            if fullProbSum > 0 && fullProbSum.isFinite {
                vDSP_vsdiv(topKProbsPtr, 1, &fullProbSum, topKProbsPtr, 1, vDSP_Length(activeVocab))
            } else {
                let uniform = 1.0 / Float(activeVocab)
                for pos in 0..<activeVocab {
                    topKProbsPtr[pos] = uniform
                }
            }

            // 4. Upstream nucleus cutoff (`utils.py:172-173`):
            //    `sorted_indices_to_remove = cum_probs > top_p; sorted_indices_to_remove[:, 0] = False`
            //    (no right-shift: rank 0 is always kept; first rank >= 1 whose cum_prob > top_p is dropped).
            let topPThreshold = Float(config.topP)
            var cumProb: Float = topKProbsPtr[0]
            var kept = 1
            for pos in 1..<activeVocab {
                cumProb += topKProbsPtr[pos]
                if cumProb > topPThreshold {
                    break
                }
                kept += 1
            }

            // 5. Apply top_k truncation (`utils.py:183-186`) and temperature scaling (`utils.py:181`).
            //    Because `divisor > 0` preserves descending order on finite logits, the surviving top-k
            //    subset after `top_p -> / temperature -> top_k` is `0 ..< min(kept, effectiveK)`.
            let candidateCount = min(kept, effectiveK)
            if candidateCount <= 1 {
                topKProbsPtr[0] = 1.0
                return (1, eosArgmax)
            }

            vDSP_vsdiv(topKValuesPtr, 1, &divisor, topKValuesPtr, 1, vDSP_Length(candidateCount))
            let maxMasked = topKValuesPtr[0]

            // 6. Sort surviving candidates in ascending vocabulary ID order for deterministic CDF scan.
            sortAscendingByIndex(
                indices: topKIndicesPtr,
                values: topKValuesPtr,
                count: candidateCount
            )

            // 7. Final stable softmax over surviving candidates (`utils.py:188`).
            var negMax = -maxMasked
            vDSP_vsadd(topKValuesPtr, 1, &negMax, topKProbsPtr, 1, vDSP_Length(candidateCount))
            var candCountInt32 = Int32(candidateCount)
            vvexpf(topKProbsPtr, topKProbsPtr, &candCountInt32)
            var probSum: Float = 0
            vDSP_sve(topKProbsPtr, 1, &probSum, vDSP_Length(candidateCount))
            if probSum > 0 && probSum.isFinite {
                vDSP_vsdiv(topKProbsPtr, 1, &probSum, topKProbsPtr, 1, vDSP_Length(candidateCount))
            } else {
                let uniform = 1.0 / Float(candidateCount)
                for pos in 0..<candidateCount {
                    topKProbsPtr[pos] = uniform
                }
            }

            return (candidateCount, eosArgmax)
        }

        // Fast path for `top_p >= 1.0`: scale scores [V] in place by `1 / temperature` via `vDSP_vsdiv`.
        vDSP_vsdiv(scoresPtr, 1, &divisor, scoresPtr, 1, vDSP_Length(count))

        // Maintain a fixed-capacity min-heap of `(value, tokenIndex)` pairs of size `effectiveK`.
        // Ties break in favor of smaller `tokenIndex` (matching `torch.topk`), so the root holds
        // the worst candidate (`smaller value`, or on tie `larger tokenIndex`).
        // Even on uniform/all-tied logits, `candidateCount` is strictly bounded to `effectiveK`.
        var heapCount = 0
        for idx in 0..<count {
            if suppressEOS && idx == config.eosTokenID {
                continue
            }
            let val = scoresPtr[idx]
            let tokIdx = Int32(idx)
            if heapCount < effectiveK {
                var child = heapCount
                heapPtr[child] = val
                heapIdxPtr[child] = tokIdx
                heapCount += 1
                while child > 0 {
                    let parent = (child - 1) >> 1
                    let pVal = heapPtr[parent]
                    let pIdx = heapIdxPtr[parent]
                    let cVal = heapPtr[child]
                    let cIdx = heapIdxPtr[child]
                    // Sift child up if child is worse than parent (`cVal < pVal || (cVal == pVal && cIdx > pIdx)`).
                    if cVal < pVal || (cVal == pVal && cIdx > pIdx) {
                        heapPtr[parent] = cVal
                        heapIdxPtr[parent] = cIdx
                        heapPtr[child] = pVal
                        heapIdxPtr[child] = pIdx
                        child = parent
                    } else {
                        break
                    }
                }
            } else {
                let rootVal = heapPtr[0]
                let rootIdx = heapIdxPtr[0]
                // Replace root only when incoming candidate is strictly better than the worst root.
                if val > rootVal || (val == rootVal && tokIdx < rootIdx) {
                    heapPtr[0] = val
                    heapIdxPtr[0] = tokIdx
                    var parent = 0
                    while true {
                        let left = (parent << 1) + 1
                        if left >= heapCount { break }
                        let right = left + 1
                        var worst = left
                        if right < heapCount {
                            let lVal = heapPtr[left]
                            let lIdx = heapIdxPtr[left]
                            let rVal = heapPtr[right]
                            let rIdx = heapIdxPtr[right]
                            if rVal < lVal || (rVal == lVal && rIdx > lIdx) {
                                worst = right
                            }
                        }
                        let pVal = heapPtr[parent]
                        let pIdx = heapIdxPtr[parent]
                        let wVal = heapPtr[worst]
                        let wIdx = heapIdxPtr[worst]
                        if wVal < pVal || (wVal == pVal && wIdx > pIdx) {
                            heapPtr[parent] = wVal
                            heapIdxPtr[parent] = wIdx
                            heapPtr[worst] = pVal
                            heapIdxPtr[worst] = pIdx
                            parent = worst
                        } else {
                            break
                        }
                    }
                }
            }
        }

        // Copy the exact `heapCount` (`<= effectiveK`) winning candidates into `topKIndices` / `topKValues`.
        var candidateCount = heapCount
        var maxMasked = -Float.greatestFiniteMagnitude
        for pos in 0..<heapCount {
            let val = heapPtr[pos]
            topKValuesPtr[pos] = val
            topKIndicesPtr[pos] = heapIdxPtr[pos]
            if val > maxMasked {
                maxMasked = val
            }
        }

        // Sort the `<= k` candidates in ascending vocabulary ID order, preserving deterministic CDF scan order.
        if candidateCount > 1 {
            sortAscendingByIndex(
                indices: topKIndicesPtr,
                values: topKValuesPtr,
                count: candidateCount
            )
        }

        // Guard against pathological all-equal/degenerate edge cases.
        if candidateCount == 0 {
            topKIndicesPtr[0] = 0
            topKValuesPtr[0] = scoresPtr[0]
            maxMasked = scoresPtr[0]
            candidateCount = 1
        }

        // Stable softmax over top-k candidates [candidateCount]:
        // 1. Shift by -maxMasked via `vDSP_vsadd`
        // 2. Exponentiate via `vvexpf` (vForce)
        // 3. Sum via `vDSP_sve` and normalize via `vDSP_vsdiv`
        var negMax = -maxMasked
        vDSP_vsadd(topKValuesPtr, 1, &negMax, topKProbsPtr, 1, vDSP_Length(candidateCount))
        var candCountInt32 = Int32(candidateCount)
        vvexpf(topKProbsPtr, topKProbsPtr, &candCountInt32)
        var probSum: Float = 0
        vDSP_sve(topKProbsPtr, 1, &probSum, vDSP_Length(candidateCount))
        if probSum > 0 && probSum.isFinite {
            vDSP_vsdiv(topKProbsPtr, 1, &probSum, topKProbsPtr, 1, vDSP_Length(candidateCount))
        } else {
            let uniform = 1.0 / Float(candidateCount)
            for pos in 0..<candidateCount {
                topKProbsPtr[pos] = uniform
            }
        }

        return (candidateCount, eosArgmax)
    }

    /// In-place zero-allocation descending heapsort over parallel `(values, indices)` buffers.
    ///
    /// Orders elements descending by `value`, breaking ties by ascending `index` (`O(n log n)` worst case).
    @inlinable
    internal static func sortDescendingByValueAscendingIndex(
        values: UnsafeMutablePointer<Float>,
        indices: UnsafeMutablePointer<Int32>,
        count: Int
    ) {
        guard count > 1 else { return }

        // Build a min-heap where the root holds the worst element (`smaller value`, or on tie `larger index`).
        var start = (count >> 1) - 1
        while start >= 0 {
            siftDownWorst(values: values, indices: indices, start: start, count: count)
            start -= 1
        }

        // Repeatedly extract the worst element to the tail, leaving `0 ..< count` sorted best-to-worst.
        var end = count - 1
        while end > 0 {
            let tmpVal = values[0]
            let tmpIdx = indices[0]
            values[0] = values[end]
            indices[0] = indices[end]
            values[end] = tmpVal
            indices[end] = tmpIdx
            siftDownWorst(values: values, indices: indices, start: 0, count: end)
            end -= 1
        }
    }

    @inlinable
    internal static func siftDownWorst(
        values: UnsafeMutablePointer<Float>,
        indices: UnsafeMutablePointer<Int32>,
        start: Int,
        count: Int
    ) {
        var parent = start
        while true {
            let left = (parent << 1) + 1
            if left >= count { break }
            let right = left + 1
            var worst = left
            if right < count {
                let lVal = values[left]
                let lIdx = indices[left]
                let rVal = values[right]
                let rIdx = indices[right]
                if rVal < lVal || (rVal == lVal && rIdx > lIdx) {
                    worst = right
                }
            }
            let pVal = values[parent]
            let pIdx = indices[parent]
            let wVal = values[worst]
            let wIdx = indices[worst]
            if wVal < pVal || (wVal == pVal && wIdx > pIdx) {
                values[parent] = wVal
                indices[parent] = wIdx
                values[worst] = pVal
                indices[worst] = pIdx
                parent = worst
            } else {
                break
            }
        }
    }

    @inlinable
    internal static func sortAscendingByIndex(
        indices: UnsafeMutablePointer<Int32>,
        values: UnsafeMutablePointer<Float>,
        count: Int
    ) {
        guard count > 1 else { return }
        for i in 1..<count {
            let id = indices[i]
            let val = values[i]
            var j = i - 1
            while j >= 0 && indices[j] > id {
                indices[j + 1] = indices[j]
                values[j + 1] = values[j]
                j -= 1
            }
            indices[j + 1] = id
            values[j + 1] = val
        }
    }

    /// Convenience array wrapper forwarding to the zero-allocation buffer implementation.
    ///
    /// - Parameters:
    ///   - logits: Raw `Float` logits array of length `V`.
    ///   - history: Previously generated + prompt token IDs.
    ///   - iteration: Zero-based decode step index.
    ///   - config: Sampling configuration.
    ///   - scratch: Reusable ``ScratchBufferPool``.
    ///   - rng: In-out ``SplitMix64RNG``.
    /// - Returns: Tuple `(token, finished)`.
    /// - Throws: ``GSVError.emptyLogits`` or ``GSVError.nonFiniteValues``.
    @inlinable
    public static func sampleToken(
        logits: [Float],
        history: [Int32],
        iteration: Int,
        config: SamplerConfig,
        scratch: ScratchBufferPool,
        rng: inout SplitMix64RNG
    ) throws -> (token: Int32, finished: Bool) {
        try logits.withUnsafeBufferPointer { logitsBuf in
            try history.withUnsafeBufferPointer { historyBuf in
                try sampleToken(
                    logits: logitsBuf,
                    history: historyBuf,
                    iteration: iteration,
                    config: config,
                    scratch: scratch,
                    rng: &rng
                )
            }
        }
    }
}
