import XCTest
import Foundation
@testable import RFD3Kit

/// The live-trajectory hooks. `origin` and `onStepCoords` exist so a host can place a
/// mid-rollout frame: every coordinate the sampler produces is in a frame translated by
/// `origin`, and without it a frame lands tens of Angstrom from the target.
final class RFD3TrajectoryTests: XCTestCase {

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
        let atoms: [(String, (Float, Float, Float))] = [
            ("N", (0, 0, 0)), ("CA", (1.5, 0, 0)), ("C", (2.4, 1, 0)), ("O", (2, 2.1, 0))]
        let target = (0 ..< 8).map { i in
            RFD3Model.Residue(resName: "GLY", chain: 0, resSeq: i + 1,
                              atoms: atoms.map { RFD3Model.Atom(
                                  name: $0.0,
                                  xyz: SIMD3($0.1.0 + Float(i) * 3.8, $0.1.1, $0.1.2)) })
        }
        var options = RFD3Model.Options()
        options.binderLength = 4
        options.numTimesteps = 6
        options.hotspots = [2]
        var steps: [Int] = []
        var materialised = 0
        var lastCount = 0
        options.onStepCoords = { step, coords in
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
        let atoms: [(String, (Float, Float, Float))] = [
            ("N", (0, 0, 0)), ("CA", (1.5, 0, 0)), ("C", (2.4, 1, 0)), ("O", (2, 2.1, 0))]
        let target = (0 ..< 8).map { i in
            RFD3Model.Residue(resName: "GLY", chain: 0, resSeq: i + 1,
                              atoms: atoms.map { RFD3Model.Atom(
                                  name: $0.0,
                                  xyz: SIMD3($0.1.0 + Float(i) * 3.8, $0.1.1, $0.1.2)) })
        }
        func run(withStream: Bool) throws -> String {
            var o = RFD3Model.Options()
            o.binderLength = 4
            o.numTimesteps = 6
            o.hotspots = [2]
            o.seed = 5
            if withStream { o.onStepCoords = { _, _ in } }
            return try model.designBinder(target: target, options: o).binderSequence
        }
        XCTAssertEqual(try run(withStream: false), try run(withStream: true))
    }
}
