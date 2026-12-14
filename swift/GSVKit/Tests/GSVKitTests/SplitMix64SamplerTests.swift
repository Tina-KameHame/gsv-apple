import Darwin.malloc
import Foundation
@testable import GSVRuntime
import XCTest

final class SplitMix64SamplerTests: XCTestCase {
    func testDeterminismAndOSEntropySeeding() throws {
        let vocabSize = 1025
        var logits = [Float](repeating: -2.0, count: vocabSize)
        logits[10] = 6.0
        logits[20] = 5.5
        logits[30] = 5.0
        let history: [Int32] = [10, 42]
        let config = SamplerConfig(
            topK: 15,
            topP: 1.0,
            temperature: 1.0,
            repetitionPenalty: 1.35,
            minTokens: 4,
            eosTokenID: 1024
        )
        let poolA = ScratchBufferPool(initialVocabCapacity: vocabSize, initialTopKCapacity: 15)
        let poolB = ScratchBufferPool(initialVocabCapacity: vocabSize, initialTopKCapacity: 15)

        var rngA = SplitMix64RNG(seed: 123456789)
        var rngB = SplitMix64RNG(seed: 123456789)
        for iter in 0..<20 {
            let resA = try SplitMix64Sampler.sampleToken(
                logits: logits,
                history: history,
                iteration: iter,
                config: config,
                scratch: poolA,
                rng: &rngA
            )
            let resB = try SplitMix64Sampler.sampleToken(
                logits: logits,
                history: history,
                iteration: iter,
                config: config,
                scratch: poolB,
                rng: &rngB
            )
            XCTAssertEqual(resA.token, resB.token)
            XCTAssertEqual(resA.finished, resB.finished)
        }
        XCTAssertEqual(rngA.state, rngB.state)

        // OS entropy constructor should yield distinct states.
        let ent1 = SplitMix64RNG(seed: nil)
        let ent2 = SplitMix64RNG(seed: nil)
        XCTAssertNotEqual(ent1.state, ent2.state)
    }

    func testMinTokensEOSSuppressionAndNonFiniteRejection() throws {
        let vocabSize = 64
        var logits = [Float](repeating: -5.0, count: vocabSize)
        logits[63] = 50.0 // Huge EOS logit
        logits[7] = 1.0
        let config = SamplerConfig(
            topK: 5,
            topP: 1.0,
            temperature: 1.0,
            repetitionPenalty: 1.0,
            minTokens: 5,
            eosTokenID: 63
        )
        let pool = ScratchBufferPool(initialVocabCapacity: vocabSize, initialTopKCapacity: 5)
        var rng = SplitMix64RNG(seed: 77)

        for iter in 0..<5 {
            let step = try SplitMix64Sampler.sampleToken(
                logits: logits,
                history: [],
                iteration: iter,
                config: config,
                scratch: pool,
                rng: &rng
            )
            XCTAssertFalse(step.finished, "EOS must be suppressed while iteration \(iter) < minTokens")
            XCTAssertNotEqual(step.token, 63)
        }

        let allowed = try SplitMix64Sampler.sampleToken(
            logits: logits,
            history: [],
            iteration: 5,
            config: config,
            scratch: pool,
            rng: &rng
        )
        XCTAssertTrue(allowed.finished)
        XCTAssertEqual(allowed.token, 63)

        logits[3] = Float.nan
        XCTAssertThrowsError(
            try SplitMix64Sampler.sampleToken(
                logits: logits,
                history: [],
                iteration: 5,
                config: config,
                scratch: pool,
                rng: &rng
            )
        ) { err in
            guard case GSVError.nonFiniteValues = err else {
                XCTFail("Expected nonFiniteValues error, got \(err)")
                return
            }
        }
    }

    func testZeroHeapAllocationsPerSamplingStep() throws {
        let vocabSize = 1025
        var logits = [Float](repeating: -1.0, count: vocabSize)
        for i in 0..<15 {
            logits[i * 17 + 3] = Float(15 - i)
        }
        var history = [Int32](repeating: 0, count: 64)
        for i in 0..<history.count {
            history[i] = Int32((i * 13) % (vocabSize - 1))
        }

        let config = SamplerConfig(
            topK: 15,
            topP: 1.0,
            temperature: 1.0,
            repetitionPenalty: 1.35,
            minTokens: 11,
            eosTokenID: 1024
        )
        let scratch = ScratchBufferPool(initialVocabCapacity: vocabSize, initialTopKCapacity: 15)
        var rng = SplitMix64RNG(seed: 2026)

        try logits.withUnsafeBufferPointer { logitsBuf in
            try history.withUnsafeBufferPointer { historyBuf in
                // Warm up 5 steps outside the measurement window.
                for step in 0..<5 {
                    _ = try SplitMix64Sampler.sampleToken(
                        logits: logitsBuf,
                        history: historyBuf,
                        iteration: step,
                        config: config,
                        scratch: scratch,
                        rng: &rng
                    )
                }

                // Measure total malloc zone allocation delta across 500 sampling iterations for top_p = 1.0.
                var before = malloc_statistics_t()
                malloc_zone_statistics(nil, &before)

                for step in 0..<500 {
                    _ = try SplitMix64Sampler.sampleToken(
                        logits: logitsBuf,
                        history: historyBuf,
                        iteration: step + 5,
                        config: config,
                        scratch: scratch,
                        rng: &rng
                    )
                }

                var after = malloc_statistics_t()
                malloc_zone_statistics(nil, &after)

                XCTAssertLessThanOrEqual(after.blocks_in_use, before.blocks_in_use, "Live heap block count grew during top_p=1.0 sampler loop")
                XCTAssertEqual(after.size_allocated, before.size_allocated, "Heap bytes were allocated during top_p=1.0 sampler loop")

                // Repeat zero-allocation measurement for upstream-parity nucleus path (top_p = 0.8, temperature = 0.8).
                let nucleusConfig = SamplerConfig(
                    topK: 15,
                    topP: 0.8,
                    temperature: 0.8,
                    repetitionPenalty: 1.35,
                    minTokens: 11,
                    eosTokenID: 1024
                )
                for step in 0..<5 {
                    _ = try SplitMix64Sampler.sampleToken(
                        logits: logitsBuf,
                        history: historyBuf,
                        iteration: step,
                        config: nucleusConfig,
                        scratch: scratch,
                        rng: &rng
                    )
                }

                var beforeTopP = malloc_statistics_t()
                malloc_zone_statistics(nil, &beforeTopP)

                for step in 0..<500 {
                    _ = try SplitMix64Sampler.sampleToken(
                        logits: logitsBuf,
                        history: historyBuf,
                        iteration: step + 5,
                        config: nucleusConfig,
                        scratch: scratch,
                        rng: &rng
                    )
                }

                var afterTopP = malloc_statistics_t()
                malloc_zone_statistics(nil, &afterTopP)

                XCTAssertLessThanOrEqual(afterTopP.blocks_in_use, beforeTopP.blocks_in_use, "Live heap block count grew during top_p=0.8 sampler loop")
                XCTAssertEqual(afterTopP.size_allocated, beforeTopP.size_allocated, "Heap bytes were allocated during top_p=0.8 sampler loop")
            }
        }
    }

    /// Golden parity test verified directly against pinned upstream `GPT-SoVITS/AR/models/utils.py:147-189`
    /// (`logits_to_probs`, commit `b4570b876f5c086819ba84e3215472733c6a7b70`) and `t2s_model.py:900-916`.
    func testTopPUpstreamPyTorchGoldenParity() throws {
        struct GoldenCase {
            let name: String
            let logits: [Float]
            let history: [Int32]
            let iteration: Int
            let config: SamplerConfig
            let seed: UInt64
            let expectedEOSArgmax: Bool
            let expectedProbs: [(Int32, Float)]
            let expectedDraws: [(Int32, Bool)]
        }

        var logits32 = [Float](repeating: 0.0, count: 32)
        logits32[2] = 2.6
        logits32[5] = 2.1
        logits32[9] = 1.7
        logits32[14] = 1.4
        logits32[19] = 1.1
        logits32[25] = 0.9
        for i in 0..<32 where logits32[i] == 0.0 {
            logits32[i] = -0.3 - 0.05 * Float(i)
        }

        let exactLogits: [Float] = [log(0.5), log(0.25), log(0.125), log(0.125)]
        let negLogits: [Float] = [-1.5, -2.0, -2.2, -2.5, -3.0, -3.5, -4.0, -5.0, -6.0, -1.8]
        var logitsEOS = logits32
        logitsEOS[31] = 10.0
        let tiedLogits: [Float] = [3.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0]
        let orderLogits: [Float] = [2.0, 1.0, 0.0, -1.0]
        let denomLogits: [Float] = [2.0, 1.9] + [Float](repeating: 0.0, count: 100)

        let cases: [GoldenCase] = [
            GoldenCase(
                name: "default_topP1_temp1_topK15",
                logits: logits32,
                history: [],
                iteration: 15,
                config: SamplerConfig(topK: 15, topP: 1.0, temperature: 1.0, repetitionPenalty: 1.0, minTokens: 0, eosTokenID: 31),
                seed: 42,
                expectedEOSArgmax: false,
                expectedProbs: [
                    (0, 0.0177413), (1, 0.0168761), (2, 0.3224331), (3, 0.0152701), (4, 0.0145254),
                    (5, 0.1955656), (6, 0.0131431), (7, 0.0125021), (8, 0.0118924), (9, 0.1310915),
                    (10, 0.0107607), (11, 0.0102358), (14, 0.0971150), (19, 0.0719446), (25, 0.0589032),
                ],
                expectedDraws: [(9, false), (2, false), (2, false), (2, false), (2, false)]
            ),
            GoldenCase(
                name: "topP08_temp1_topK15",
                logits: logits32,
                history: [],
                iteration: 15,
                config: SamplerConfig(topK: 15, topP: 0.8, temperature: 1.0, repetitionPenalty: 1.0, minTokens: 0, eosTokenID: 31),
                seed: 42,
                expectedEOSArgmax: false,
                expectedProbs: [
                    (2, 0.3676324), (5, 0.2229803), (9, 0.1494682),
                    (14, 0.1107288), (19, 0.0820299), (25, 0.0671604),
                ],
                expectedDraws: [(14, false), (2, false), (2, false), (2, false), (2, false)]
            ),
            GoldenCase(
                name: "topP08_temp08_topK15",
                logits: logits32,
                history: [],
                iteration: 15,
                config: SamplerConfig(topK: 15, topP: 0.8, temperature: 0.8, repetitionPenalty: 1.0, minTokens: 0, eosTokenID: 31),
                seed: 42,
                expectedEOSArgmax: false,
                expectedProbs: [
                    (2, 0.4244785), (5, 0.2272070), (9, 0.1378080),
                    (14, 0.0947140), (19, 0.0650959), (25, 0.0506967),
                ],
                expectedDraws: [(9, false), (2, false), (2, false), (2, false), (2, false)]
            ),
            GoldenCase(
                name: "topP05_temp12_topK5",
                logits: logits32,
                history: [],
                iteration: 15,
                config: SamplerConfig(topK: 5, topP: 0.5, temperature: 1.2, repetitionPenalty: 1.0, minTokens: 0, eosTokenID: 31),
                seed: 42,
                expectedEOSArgmax: false,
                expectedProbs: [(2, 0.6026853), (5, 0.3973147)],
                expectedDraws: [(5, false), (2, false), (2, false), (2, false), (2, false)]
            ),
            GoldenCase(
                name: "topP001_temp1_topK15_single_nucleus",
                logits: logits32,
                history: [],
                iteration: 15,
                config: SamplerConfig(topK: 15, topP: 0.01, temperature: 1.0, repetitionPenalty: 1.0, minTokens: 0, eosTokenID: 31),
                seed: 42,
                expectedEOSArgmax: false,
                expectedProbs: [(2, 1.0)],
                expectedDraws: [(2, false), (2, false), (2, false), (2, false), (2, false)]
            ),
            GoldenCase(
                name: "boundary_exact_eq_topP075",
                logits: exactLogits,
                history: [],
                iteration: 5,
                config: SamplerConfig(topK: 4, topP: 0.75, temperature: 1.0, repetitionPenalty: 1.0, minTokens: 0, eosTokenID: 3),
                seed: 100,
                expectedEOSArgmax: false,
                expectedProbs: [(0, 0.6666667), (1, 0.3333333)],
                expectedDraws: [(0, false), (0, false), (0, false), (0, false), (1, false)]
            ),
            GoldenCase(
                name: "boundary_just_below_topP074",
                logits: exactLogits,
                history: [],
                iteration: 5,
                config: SamplerConfig(topK: 4, topP: 0.74, temperature: 1.0, repetitionPenalty: 1.0, minTokens: 0, eosTokenID: 3),
                seed: 100,
                expectedEOSArgmax: false,
                expectedProbs: [(0, 1.0)],
                expectedDraws: [(0, false), (0, false), (0, false), (0, false), (0, false)]
            ),
            GoldenCase(
                name: "all_negative_rp135_topP08_temp07",
                logits: negLogits,
                history: [0, 9, 0, 1],
                iteration: 10,
                config: SamplerConfig(topK: 8, topP: 0.8, temperature: 0.7, repetitionPenalty: 1.35, minTokens: 0, eosTokenID: 9),
                seed: 777,
                expectedEOSArgmax: false,
                expectedProbs: [(0, 0.3512666), (2, 0.2735667), (3, 0.1782120), (9, 0.1969548)],
                expectedDraws: [(2, false), (3, false), (0, false), (2, false), (0, false)]
            ),
            GoldenCase(
                name: "topK_ge_vocab_topP07_temp09",
                logits: negLogits,
                history: [],
                iteration: 10,
                config: SamplerConfig(topK: 50, topP: 0.7, temperature: 0.9, repetitionPenalty: 1.0, minTokens: 0, eosTokenID: 9),
                seed: 321,
                expectedEOSArgmax: false,
                expectedProbs: [(0, 0.4366269), (1, 0.2505162), (9, 0.3128569)],
                expectedDraws: [(9, true), (9, true), (9, true), (1, false), (1, false)]
            ),
            GoldenCase(
                name: "minTokens_eos_masked_topP08_temp08",
                logits: logitsEOS,
                history: [2, 5, 2],
                iteration: 3,
                config: SamplerConfig(topK: 15, topP: 0.8, temperature: 0.8, repetitionPenalty: 1.35, minTokens: 11, eosTokenID: 31),
                seed: 555,
                expectedEOSArgmax: false,
                expectedProbs: [
                    (0, 0.0166978), (1, 0.0156862), (2, 0.2698014), (3, 0.0138430), (5, 0.1698173),
                    (9, 0.2034212), (14, 0.1398092), (19, 0.0960894), (25, 0.0748345),
                ],
                expectedDraws: [(14, false), (19, false), (14, false), (2, false), (9, false)]
            ),
            GoldenCase(
                name: "minTokens_eos_allowed_topP08_temp08",
                logits: logitsEOS,
                history: [2, 5, 2],
                iteration: 11,
                config: SamplerConfig(topK: 15, topP: 0.8, temperature: 0.8, repetitionPenalty: 1.35, minTokens: 11, eosTokenID: 31),
                seed: 555,
                expectedEOSArgmax: true,
                expectedProbs: [(31, 1.0)],
                expectedDraws: [(31, true), (31, true), (31, true), (31, true), (31, true)]
            ),
            GoldenCase(
                name: "ties_within_topP085_topK5",
                logits: tiedLogits,
                history: [],
                iteration: 5,
                config: SamplerConfig(topK: 5, topP: 0.85, temperature: 0.8, repetitionPenalty: 1.0, minTokens: 0, eosTokenID: 7),
                seed: 888,
                expectedEOSArgmax: false,
                expectedProbs: [(0, 0.5), (1, 0.5)],
                expectedDraws: [(0, false), (1, false), (0, false), (1, false), (1, false)]
            ),
            GoldenCase(
                name: "order_topP_before_temp_highT",
                logits: orderLogits,
                history: [],
                iteration: 5,
                config: SamplerConfig(topK: 4, topP: 0.70, temperature: 3.0, repetitionPenalty: 1.0, minTokens: 0, eosTokenID: 3),
                seed: 123,
                expectedEOSArgmax: false,
                expectedProbs: [(0, 1.0)],
                expectedDraws: [(0, false), (0, false), (0, false), (0, false), (0, false)]
            ),
            GoldenCase(
                name: "full_vocab_softmax_denom_vs_topK",
                logits: denomLogits,
                history: [],
                iteration: 15,
                config: SamplerConfig(topK: 2, topP: 0.50, temperature: 1.0, repetitionPenalty: 1.0, minTokens: 0, eosTokenID: 101),
                seed: 456,
                expectedEOSArgmax: false,
                expectedProbs: [(0, 0.5249792), (1, 0.4750208)],
                expectedDraws: [(0, false), (0, false), (0, false), (1, false), (0, false)]
            ),
        ]

        let scratch = ScratchBufferPool(initialVocabCapacity: 1025, initialTopKCapacity: 64)
        for c in cases {
            try c.logits.withUnsafeBufferPointer { logitsBuf in
                try c.history.withUnsafeBufferPointer { historyBuf in
                    let (activeCount, eosArgmax) = try SplitMix64Sampler.computeCandidateDistribution(
                        logits: logitsBuf,
                        history: historyBuf,
                        iteration: c.iteration,
                        config: c.config,
                        scratch: scratch
                    )
                    XCTAssertEqual(eosArgmax, c.expectedEOSArgmax, "[\(c.name)] eosArgmax mismatch")
                    XCTAssertEqual(activeCount, c.expectedProbs.count, "[\(c.name)] candidate count mismatch")
                    for idx in 0..<min(activeCount, c.expectedProbs.count) {
                        XCTAssertEqual(
                            scratch.topKIndices[idx],
                            c.expectedProbs[idx].0,
                            "[\(c.name)] candidate token ID mismatch at position \(idx)"
                        )
                        XCTAssertEqual(
                            scratch.topKProbs[idx],
                            c.expectedProbs[idx].1,
                            accuracy: 1e-5,
                            "[\(c.name)] candidate prob mismatch for token \(c.expectedProbs[idx].0)"
                        )
                    }

                    var rng = SplitMix64RNG(seed: c.seed)
                    for (drawIdx, expectedDraw) in c.expectedDraws.enumerated() {
                        let actual = try SplitMix64Sampler.sampleToken(
                            logits: logitsBuf,
                            history: historyBuf,
                            iteration: c.iteration,
                            config: c.config,
                            scratch: scratch,
                            rng: &rng
                        )
                        XCTAssertEqual(actual.token, expectedDraw.0, "[\(c.name)] draw \(drawIdx) token mismatch")
                        XCTAssertEqual(actual.finished, expectedDraw.1, "[\(c.name)] draw \(drawIdx) finished mismatch")
                    }
                }
            }
        }
    }

    func testTiedUniformLogitsTruncatedToTopKWithZeroAllocations() throws {
        let vocabSize = 1025
        let topK = 15
        // Uniform all-equal logits: tie-breaking in favor of smaller token ID must keep strictly [0 ..< topK].
        let uniformLogits = [Float](repeating: 1.0, count: vocabSize)
        let configTopP = SamplerConfig(
            topK: topK,
            topP: 0.7,
            temperature: 1.0,
            repetitionPenalty: 1.0,
            minTokens: 0,
            eosTokenID: 1024
        )
        let scratch = ScratchBufferPool(initialVocabCapacity: vocabSize, initialTopKCapacity: topK)
        var rng = SplitMix64RNG(seed: 999)

        try uniformLogits.withUnsafeBufferPointer { logitsBuf in
            let emptyHistory = UnsafeBufferPointer<Int32>(start: nil, count: 0)
            // Warm up before malloc measurement.
            for i in 0..<5 {
                let step = try SplitMix64Sampler.sampleToken(
                    logits: logitsBuf,
                    history: emptyHistory,
                    iteration: i,
                    config: configTopP,
                    scratch: scratch,
                    rng: &rng
                )
                XCTAssertLessThan(Int(step.token), topK, "Tied logits must truncate strictly to topK=\(topK)")
            }

            var before = malloc_statistics_t()
            malloc_zone_statistics(nil, &before)

            for i in 0..<250 {
                let step = try SplitMix64Sampler.sampleToken(
                    logits: logitsBuf,
                    history: emptyHistory,
                    iteration: i + 5,
                    config: configTopP,
                    scratch: scratch,
                    rng: &rng
                )
                XCTAssertLessThan(Int(step.token), topK, "Tied logits overflowed topK=\(topK)")
            }

            var after = malloc_statistics_t()
            malloc_zone_statistics(nil, &after)

            XCTAssertLessThanOrEqual(after.blocks_in_use, before.blocks_in_use)
            XCTAssertEqual(after.size_allocated, before.size_allocated)
        }
    }
}
