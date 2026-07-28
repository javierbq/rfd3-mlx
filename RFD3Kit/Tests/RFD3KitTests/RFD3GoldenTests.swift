import XCTest
import CryptoKit
import Foundation
@testable import RFD3Kit

/// CHARACTERIZATION TEST — deliberately not TDD.
///
/// Its job is to record what `designBinder` produces TODAY so that a later optimization cannot
/// change the output without someone noticing. The next planned change is row-blocking the motif
/// `SinusoidalDistEmbed` in `TokenInitializer`, which measured bit-identical but rewrites the
/// single largest tensor computation in the engine. The existing `rfd3-parity` harness checks
/// individual blocks against oracle fixtures at 1e-4 with an OR condition; it does not check that
/// a whole design is unchanged, and its fixture has 47.97% motif-atom sparsity against ~0.1% in
/// production — i.e. it exercises exactly the regime where that optimization matters least.
///
/// So this asserts the end-to-end result: the exact designed sequence, and a digest of the
/// coordinates quantised to 0.001 Å (tight enough to catch real drift, loose enough to tolerate
/// last-bit float noise).
///
/// Gated on a real pack, since weights are gitignored:
///   RFD3_PACK      — path to an RFD3.rfd3pack directory (e.g. dist/RFD3.rfd3pack)
///   RFD3_TEST_PDB  — path to a target PDB (e.g. albumin_binder.pdb)
/// Set RFD3_RECORD_GOLDEN=1 to (re)write the golden instead of asserting against it.
final class RFD3GoldenTests: XCTestCase {

    private struct Golden: Codable, Equatable {
        /// Which of the checkpoint's two nets this was recorded against. A golden is only
        /// meaningful for one weight set — 800 of 807 tensors differ between them — so comparing
        /// across sets would report a spurious regression (or, worse, hide a real one).
        var weightSet: String
        var binderSequence: String
        var coordinateDigest: String
        var binderCACAmeanA: Double
        var radiusOfGyrationA: Double
        var interfaceMinA: Double
    }

    // Fixed configuration — every field pinned, because all of them change the output.
    private let seed: UInt64 = 7
    private let binderLength = 40
    private let numTimesteps = 24
    private let nRecycle = 2

    private var goldenURL: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Goldens/designBinder_seed7_len40_t24_r2.json")
    }

    func testDesignBinderOutputIsUnchanged() throws {
        guard let packPath = ProcessInfo.processInfo.environment["RFD3_PACK"],
              let pdbPath = ProcessInfo.processInfo.environment["RFD3_TEST_PDB"] else {
            throw XCTSkip("set RFD3_PACK and RFD3_TEST_PDB to run the golden test")
        }

        let model = try RFD3Model(packDirectory: URL(fileURLWithPath: packPath))
        let pdb = try String(contentsOfFile: pdbPath, encoding: .utf8)
        var opts = RFD3Model.Options()
        opts.binderLength = binderLength
        opts.numTimesteps = numTimesteps
        opts.nRecycle = nRecycle
        opts.seed = seed

        let out = try model.designBinder(targetPDB: pdb, options: opts)
        let actual = Golden(weightSet: model.pack.manifest.weights.set,
                            binderSequence: out.binderSequence,
                            coordinateDigest: Self.digest(ofCoordinatesIn: out.pdb),
                            binderCACAmeanA: out.stats.binderCACAmeanA,
                            radiusOfGyrationA: out.stats.radiusOfGyrationA,
                            interfaceMinA: out.stats.interfaceMinA)

        // Physical invariants — these must hold on ANY weight set. If they move, the weights are
        // being loaded wrong rather than merely being different.
        XCTAssertEqual(out.stats.binderCACAmeanA, 3.82, accuracy: 0.06,
                       "CA-CA spacing left physical range — weights loaded incorrectly")
        XCTAssertLessThan(out.stats.targetDriftMaxA, 0.01, "target must be held fixed")

        if ProcessInfo.processInfo.environment["RFD3_RECORD_GOLDEN"] != nil {
            try FileManager.default.createDirectory(
                at: goldenURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            try enc.encode(actual).write(to: goldenURL)
            print("recorded golden → \(goldenURL.path)")
            return
        }

        guard let data = try? Data(contentsOf: goldenURL) else {
            throw XCTSkip("no golden at \(goldenURL.lastPathComponent); "
                          + "run once with RFD3_RECORD_GOLDEN=1 to record it")
        }
        let expected = try JSONDecoder().decode(Golden.self, from: data)

        // Refuse to compare across weight sets — that would be a meaningless diff.
        try XCTSkipIf(
            actual.weightSet != expected.weightSet,
            "golden was recorded against weight set '\(expected.weightSet)' but the pack is "
            + "'\(actual.weightSet)'. These are different models (800/807 tensors differ); "
            + "re-record with RFD3_RECORD_GOLDEN=1 rather than reading this as a regression."
        )

        XCTAssertEqual(actual.binderSequence, expected.binderSequence,
                       "designed sequence changed")
        XCTAssertEqual(actual.coordinateDigest, expected.coordinateDigest,
                       "coordinates changed (digest over values quantised to 0.001 Å)")
        // Redundant with the digest, but they name WHICH property moved when it fails.
        XCTAssertEqual(actual.binderCACAmeanA, expected.binderCACAmeanA, accuracy: 1e-3)
        XCTAssertEqual(actual.radiusOfGyrationA, expected.radiusOfGyrationA, accuracy: 1e-3)
        XCTAssertEqual(actual.interfaceMinA, expected.interfaceMinA, accuracy: 1e-3)
    }

    /// SHA-256 over every ATOM coordinate triple in PDB order, quantised to 0.001 Å.
    static func digest(ofCoordinatesIn pdb: String) -> String {
        var hasher = SHA256()
        for line in pdb.split(separator: "\n", omittingEmptySubsequences: true)
        where line.hasPrefix("ATOM") {
            let chars = Array(line)
            guard chars.count >= 54 else { continue }
            for range in [30..<38, 38..<46, 46..<54] {
                let field = String(chars[range]).trimmingCharacters(in: .whitespaces)
                let quantised = Int((Double(field) ?? 0) * 1000.0)
                hasher.update(data: withUnsafeBytes(of: quantised.littleEndian) { Data($0) })
            }
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// The digest must actually be sensitive to a coordinate change — otherwise the golden
    /// would pass no matter what the refactor did. Runs without weights.
    func testDigestChangesWhenACoordinateMoves() {
        let a = "ATOM      1  N   ALA A   1      12.345  23.456  34.567  1.00  0.00           N"
        let b = "ATOM      1  N   ALA A   1      12.346  23.456  34.567  1.00  0.00           N"
        XCTAssertNotEqual(Self.digest(ofCoordinatesIn: a), Self.digest(ofCoordinatesIn: b))
        XCTAssertEqual(Self.digest(ofCoordinatesIn: a), Self.digest(ofCoordinatesIn: a))
    }
}
