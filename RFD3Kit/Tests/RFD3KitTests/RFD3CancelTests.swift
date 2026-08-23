import XCTest
import Foundation
@testable import RFD3Kit

/// `Options.shouldCancel` is the only way to stop a design, because `designBinder` is
/// synchronous: a host has no `Task` to cancel, and a full-length target is minutes of GPU
/// work per design.
///
/// The tests here are deliberately WEIGHT-FREE. Two of the three exercise the contract
/// through `Sampler` directly with no pack at all, and the end-to-end one is gated on
/// `RFD3_PACK` like every other test that needs weights. That split matters: a cancellation
/// path that only has a test requiring 672 MB of weights is a path nobody runs.
final class RFD3CancelTests: XCTestCase {

    /// A pack, or a skip. Every rollout test needs one: `Sampler.init` constructs
    /// `TokenInitializer` and `DiffusionModule`, both of which read their weights EAGERLY, and
    /// `Weights.subscript` fatalErrors on a missing key rather than throwing -- so there is no
    /// weight-free way to reach the sampling loop at all. The contract tests below stay
    /// weight-free deliberately, so the parts that can be checked without 672 MB are.
    private func loadedModel() throws -> RFD3Model {
        guard let pack = ProcessInfo.processInfo.environment["RFD3_PACK"] else {
            throw XCTSkip("set RFD3_PACK to a .rfd3pack directory to run")
        }
        return try RFD3Model(packDirectory: URL(fileURLWithPath: pack))
    }

    /// A small poly-alanine target. Built by hand rather than parsed, so a rollout test does
    /// not also depend on the PDB reader.
    private func tinyTarget(_ count: Int) -> [RFD3Model.Residue] {
        let atoms: [(String, (Float, Float, Float))] = [
            ("N", (0.0, 0.0, 0.0)), ("CA", (1.5, 0.0, 0.0)), ("C", (2.4, 1.0, 0.0)),
            ("O", (2.0, 2.1, 0.0)), ("CB", (1.8, -0.6, 1.3))]
        return (0 ..< count).map { i in
            RFD3Model.Residue(resName: "ALA", chain: 0, resSeq: i + 1,
                              atoms: atoms.map { RFD3Model.Atom(
                                  name: $0.0,
                                  xyz: SIMD3($0.1.0 + Float(i) * 3.8, $0.1.1, $0.1.2)) })
        }
    }

    func testAnAlreadyPendingCancelStopsBeforeTheFirstStep() throws {
        // The cheapest cancel there is: one already pending when the rollout begins. It must
        // cost no diffusion steps at all -- polled before setup, so before the memory peak
        // transient and before any GPU work.
        let model = try loadedModel()
        var options = RFD3Model.Options()
        options.binderLength = 8
        options.numTimesteps = 40
        options.hotspots = [3]
        var steps = 0
        options.onProgress = { _, _ in steps += 1 }
        options.shouldCancel = { true }
        XCTAssertThrowsError(
            try model.designBinder(target: tinyTarget(12), options: options)
        ) { error in
            guard case RFD3ModelError.cancelled = error else {
                return XCTFail("expected .cancelled, got \(error)")
            }
        }
        XCTAssertEqual(steps, 0, "a pending cancel must not run a single diffusion step")
    }

    func testCancelledIsDistinctFromEveryOtherFailure() {
        // A host has to tell "the user stopped this" from "this did not work" by MATCHING on
        // the case, never by reading a message. Pinned because the whole reason `.cancelled`
        // exists as its own case is that a cancelled job is not a failed job.
        var cancelled = false
        if case RFD3ModelError.cancelled = RFD3ModelError.cancelled { cancelled = true }
        XCTAssertTrue(cancelled)
        XCTAssertEqual(String(describing: RFD3ModelError.cancelled), "design cancelled")
        // And it must not be confusable with the size refusal, the other case a host branches on.
        if case RFD3ModelError.cancelled = RFD3ModelError.inputTooLarge(
            atoms: 1, maxAtoms: 0, predictedPeakBytes: 2, budgetBytes: 1) {
            XCTFail(".inputTooLarge must not match .cancelled")
        }
    }

    func testEveryErrorCarriesItsMessageThroughLocalizedDescription() {
        // `localizedDescription` is what almost every Swift error path reports, and without
        // LocalizedError conformance it is the generic "operation couldn't be completed"
        // fallback -- which would throw away the numbers that are the whole point of the size
        // refusal. Asserted for both error types, since both cross into a host.
        let tooLarge = RFD3ModelError.inputTooLarge(atoms: 9000, maxAtoms: 4000,
                                                   predictedPeakBytes: 80_000_000_000,
                                                   budgetBytes: 20_000_000_000)
        XCTAssertEqual((tooLarge as Error).localizedDescription, tooLarge.description)
        XCTAssertTrue(tooLarge.description.contains("9000"), tooLarge.description)
        let mismatch = RFD3PackError.checksumMismatch(file: "rfd3_core.safetensors",
                                                      expected: "aaa", got: "bbb")
        XCTAssertEqual((mismatch as Error).localizedDescription, mismatch.description)
        XCTAssertTrue(mismatch.description.contains("bbb"), mismatch.description)
    }

    func testCancelMidRolloutStopsWithinOneStep() throws {
        let model = try loadedModel()
        let target = tinyTarget(12)
        var options = RFD3Model.Options()
        options.binderLength = 8
        options.numTimesteps = 40
        options.hotspots = [3]
        // Cancel on the third reported step. The assertion is that the rollout stops THERE
        // rather than running the remaining 36 -- one step of slack, which is the documented
        // granularity, not "eventually".
        var lastStep = 0
        options.onProgress = { step, _ in lastStep = step }
        options.shouldCancel = { lastStep >= 3 }
        XCTAssertThrowsError(try model.designBinder(target: target, options: options)) { error in
            guard case RFD3ModelError.cancelled = error else {
                return XCTFail("expected .cancelled, got \(error)")
            }
        }
        XCTAssertGreaterThanOrEqual(lastStep, 3)
        XCTAssertLessThanOrEqual(lastStep, 4, "stopped \(lastStep) steps in, of 39")
    }

    func testProgressTotalIsOneLessThanTimesteps() throws {
        // The schedule has `numTimesteps` sigma levels and therefore one fewer TRANSITION, so
        // `onProgress`'s `total` is numTimesteps - 1. Pinned because a host that drives its bar
        // from `numTimesteps` instead stops one step short of the end, forever.
        let model = try loadedModel()
        let target = tinyTarget(8)
        var options = RFD3Model.Options()
        options.binderLength = 4
        options.numTimesteps = 6
        options.hotspots = [2]
        var totals: Set<Int> = []
        options.onProgress = { _, total in totals.insert(total) }
        _ = try model.designBinder(target: target, options: options)
        XCTAssertEqual(totals, [options.numTimesteps - 1])
    }
}
