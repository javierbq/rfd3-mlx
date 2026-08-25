import XCTest
import Foundation
@testable import RFD3Kit

/// The live-trajectory hooks. `origin` and `onStepDenoised` exist so a host can place a
/// mid-rollout frame: every coordinate the sampler produces is in a frame translated by
/// `origin`, and without it a frame lands tens of Angstrom from the target.
final class RFD3TrajectoryTests: XCTestCase {

    /// The same tiny target, in the public `RFD3Model.Residue` form the design API takes.
    private func tinyModelTarget(_ count: Int) -> [RFD3Model.Residue] {
        let atoms: [(String, (Float, Float, Float))] = [
            ("N", (0, 0, 0)), ("CA", (1.5, 0, 0)), ("C", (2.4, 1, 0)), ("O", (2, 2.1, 0))]
        return (0 ..< count).map { i in
            RFD3Model.Residue(resName: "GLY", chain: 0, resSeq: i + 1,
                              atoms: atoms.map { RFD3Model.Atom(
                                  name: $0.0,
                                  xyz: SIMD3($0.1.0 + Float(i) * 3.8, $0.1.1, $0.1.2)) })
        }
    }

    /// Largest side of the axis-aligned bounding box of a flat `[L, 3]` coordinate array.
    private static func extent(of flat: [Float]) -> Double {
        guard flat.count >= 3 else { return 0 }
        var lo = [Float](repeating: .greatestFiniteMagnitude, count: 3)
        var hi = [Float](repeating: -.greatestFiniteMagnitude, count: 3)
        for i in stride(from: 0, to: flat.count - 2, by: 3) {
            for a in 0 ..< 3 { lo[a] = min(lo[a], flat[i + a]); hi[a] = max(hi[a], flat[i + a]) }
        }
        return Double((0 ..< 3).map { hi[$0] - lo[$0] }.max() ?? 0)
    }

    private func tinyTarget(_ count: Int) -> [PDBResidue] {
        let atoms: [(String, (Float, Float, Float))] = [
            ("N", (0, 0, 0)), ("CA", (1.5, 0, 0)), ("C", (2.4, 1, 0)),
            ("O", (2, 2.1, 0)), ("CB", (1.8, -0.6, 1.3))]
        return (0 ..< count).map { i in
            PDBResidue(chain: "A", resSeq: i + 1, resName: "ALA",
                       atoms: atoms.map { PDBAtom(name: $0.0,
                                                  element: String($0.0.first!),
                                                  xyz: ($0.1.0 + Float(i) * 3.8,
                                                        $0.1.1, $0.1.2)) })
        }
    }

    /// `origin` must be the translation the featurizer actually applied, so that
    /// `motif_pos + origin` puts a target atom back where it was supplied.
    func testOriginIsTheTranslationTheFeaturizerApplied() {
        let target = tinyTarget(6)
        let fset = Featurizer.binderDesign(target: target, hotspots: [2], binderLen: 4)
        let motif = fset.feats["motif_pos"]!.asArray(Float.self)
        let a2t = fset.feats["atom_to_token_map"]!.asArray(Int32.self)
        let asym = fset.feats["asym_id"]!.asArray(Int32.self)
        // First TARGET atom (asym 1). Binder tokens come first, so this is past them.
        var found = false
        for a in 0 ..< a2t.count where asym[Int(a2t[a])] == 1 {
            let restored = SIMD3(motif[a * 3], motif[a * 3 + 1], motif[a * 3 + 2])
                + fset.origin
            // Target residue 0, atom N, is at (0,0,0) by construction above.
            XCTAssertEqual(restored.x, 0, accuracy: 1e-3)
            XCTAssertEqual(restored.y, 0, accuracy: 1e-3)
            XCTAssertEqual(restored.z, 0, accuracy: 1e-3)
            found = true
            break
        }
        XCTAssertTrue(found, "expected at least one target atom")
    }

    /// The stream fires once per step, carries the correct step index, and the caller
    /// controls which frames to materialise — only frames where `coords()` is called
    /// incur the GPU->CPU copy; frames that skip the call pay nothing for it.
    func testCoordinateStreamFiresPerStepAndCallerMaySkipFrames() throws {
        guard let pack = ProcessInfo.processInfo.environment["RFD3_PACK"] else {
            throw XCTSkip("set RFD3_PACK to a .rfd3pack directory to run")
        }
        let model = try RFD3Model(packDirectory: URL(fileURLWithPath: pack))
        let target = tinyModelTarget(8)
        var options = RFD3Model.Options()
        options.binderLength = 4
        options.numTimesteps = 6
        options.hotspots = [2]
        var steps: [Int] = []
        var materialised = 0
        var lastCount = 0
        options.onStepDenoised = { step, coords in
            steps.append(step)
            // Materialise only every other frame: the accessor must be what costs, not
            // the callback, or skipping would be pointless.
            if step % 2 == 0 {
                let flat = coords()
                materialised += 1
                lastCount = flat.count
            }
        }
        _ = try model.designBinder(target: target, options: options)
        XCTAssertEqual(steps, Array(1 ... (options.numTimesteps - 1)))
        XCTAssertEqual(materialised, steps.filter { $0 % 2 == 0 }.count)
        XCTAssertGreaterThan(lastCount, 0)
        XCTAssertEqual(lastCount % 3, 0, "a flat [L, 3] array")
    }

    /// A run with no stream installed must be byte-identical to one before this hook
    /// existed. Same discipline the cancel hook was held to; the golden test is the
    /// end-to-end proof and this is the cheap local one.
    func testAnUninstalledStreamCostsNothingAndChangesNothing() throws {
        guard let pack = ProcessInfo.processInfo.environment["RFD3_PACK"] else {
            throw XCTSkip("set RFD3_PACK to a .rfd3pack directory to run")
        }
        let model = try RFD3Model(packDirectory: URL(fileURLWithPath: pack))
        let target = tinyModelTarget(8)
        func run(withStream: Bool) throws -> String {
            var o = RFD3Model.Options()
            o.binderLength = 4
            o.numTimesteps = 6
            o.hotspots = [2]
            o.seed = 5
            if withStream { o.onStepDenoised = { _, _ in } }
            return try model.designBinder(target: target, options: o).binderSequence
        }
        XCTAssertEqual(try run(withStream: false), try run(withStream: true))
    }

    /// px0, NOT the raw EDM iterate — the whole point of the hook.
    ///
    /// A host installs this to DRAW the rollout, and the iterate is undrawable for most of
    /// one: it starts at the top of the noise schedule, `sigmaData`(16) x `sMax`(160) =
    /// 2560 Å, and measured on a real design of a 24-residue binder (~35 Å across) state 1
    /// spanned 153,687 Å, state 20 spanned 443 Å and state 30 still 65 Å. So the property
    /// that matters is that the FIRST streamed frame is ALREADY protein-scale; repoint this
    /// hook back at `X` and it fails by orders of magnitude: on this very target and config,
    /// step 1 measures 34 Å as px0 and 5,364 Å as the iterate.
    ///
    /// The bounds are ratios against two quantities the test does not get to pick — the
    /// schedule's first sigma (where the iterate lives) and the extent of the target the
    /// caller supplied (what protein-scale means here) — rather than a pinned number. The
    /// upper one (128 Å) sits ~4x above the measured px0 frame and ~42x below the iterate the
    /// hook must not carry; the lower one is there so a collapsed or all-zero frame — equally
    /// undrawable — cannot pass merely by being small.
    func testStreamedFrameIsTheDenoisedPredictionNotTheRawIterate() throws {
        guard let pack = ProcessInfo.processInfo.environment["RFD3_PACK"] else {
            throw XCTSkip("set RFD3_PACK to a .rfd3pack directory to run")
        }
        let model = try RFD3Model(packDirectory: URL(fileURLWithPath: pack))
        let target = tinyModelTarget(8)
        var options = RFD3Model.Options()
        options.binderLength = 4
        options.numTimesteps = 6
        options.hotspots = [2]
        options.seed = 5
        var firstFrame: [Float] = []
        options.onStepDenoised = { step, coords in
            if step == 1 { firstFrame = coords() }
        }
        _ = try model.designBinder(target: target, options: options)

        XCTAssertFalse(firstFrame.isEmpty, "step 1 never streamed")
        let firstExtent = Self.extent(of: firstFrame)
        let targetExtent = Self.extent(of: target.flatMap {
            $0.atoms.flatMap { [$0.xyz.x, $0.xyz.y, $0.xyz.z] } })
        let sigma0 = 16.0 * 160.0        // sigmaData * sMax: where the raw iterate starts

        XCTAssertLessThan(firstExtent, 0.05 * sigma0,
                          "frame 1 spans \(firstExtent) Å — that is iterate scale, not px0")
        XCTAssertLessThan(firstExtent, 10 * targetExtent,
                          "frame 1 (\(firstExtent) Å) is far larger than the target it was "
                          + "conditioned on (\(targetExtent) Å) — nothing a host could draw")
        XCTAssertGreaterThan(firstExtent, 0.25 * targetExtent,
                             "frame 1 collapsed to \(firstExtent) Å — nothing to draw either")
    }
}
