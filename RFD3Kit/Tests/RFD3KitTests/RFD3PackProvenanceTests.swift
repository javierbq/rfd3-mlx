import XCTest
import Foundation
@testable import RFD3Kit

/// Pack provenance.
///
/// WHY. The checkpoint holds two complete nets — a raw `model.*` and an EMA `shadow.*` copy — and
/// upstream inference executes the shadow. The exporter used to pick the raw one by accident, and
/// nothing in the pack recorded which set it contained, so a pack of the wrong provenance was
/// indistinguishable from a correct one. 800 of 807 tensors differ between the two sets (median
/// 4.5%, max 57.5%), so this is not a cosmetic distinction.
///
/// Format 2 therefore makes provenance REQUIRED: a manifest without it must fail to decode, and a
/// legacy format-1 pack — whose provenance is unknowable — must be refused rather than loaded.
final class RFD3PackProvenanceTests: XCTestCase {

    private func manifestJSON(format: String, weightsBlock: String?) -> Data {
        let weights = weightsBlock.map { "\"weights\": \($0)," } ?? ""
        return Data("""
        {
          "name": "RFdiffusion3",
          "version": "rfd3_latest",
          "format": "\(format)",
          "precision": "fp32",
          \(weights)
          "files": {"rfd3_core.safetensors": "abc123"}
        }
        """.utf8)
    }

    func testFormatTwoManifestExposesTheWeightSet() throws {
        let json = manifestJSON(format: "2", weightsBlock: """
        {"set": "shadow", "which": "shadow (EMA)",
         "sourceCheckpoint": "checkpoints/rfd3_latest.ckpt",
         "sourceCheckpointSHA256": "deadbeef", "exportedAt": "2026-07-28T00:00:00Z"}
        """)
        let man = try JSONDecoder().decode(RFD3Pack.Manifest.self, from: json)
        XCTAssertEqual(man.weights.set, "shadow")
        XCTAssertEqual(man.weights.which, "shadow (EMA)")
        XCTAssertEqual(man.weights.sourceCheckpointSHA256, "deadbeef")
    }

    func testManifestWithoutProvenanceFailsToDecode() {
        // A format-2 manifest that omits `weights` must not decode — provenance is not optional.
        XCTAssertThrowsError(
            try JSONDecoder().decode(RFD3Pack.Manifest.self,
                                     from: manifestJSON(format: "2", weightsBlock: nil))
        )
    }

    func testSupportedFormatIsTwo() {
        XCTAssertEqual(RFD3Pack.supportedFormat, "2")
    }

    /// A legacy pack carries no provenance, so its weight set is unknowable. Refusing it is the
    /// correct outcome: silently loading it is how a stale raw-weight pack would ship.
    func testLegacyFormatOnePackIsRefused() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("legacy-\(UUID().uuidString).rfd3pack")
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        try Data("stub".utf8).write(to: tmp.appendingPathComponent("rfd3_core.safetensors"))
        try manifestJSON(format: "1", weightsBlock: nil)
            .write(to: tmp.appendingPathComponent("manifest.json"))

        XCTAssertThrowsError(try RFD3Pack(directory: tmp)) { err in
            guard case RFD3PackError.unsupportedVersion(let v) = err else {
                return XCTFail("expected unsupportedVersion, got \(err)")
            }
            XCTAssertEqual(v, "1")
        }
    }

    /// The shipped pack must actually be the EMA set — this is the check that would have caught
    /// the original defect at the point where it mattered.
    func testShippedPackIsTheEMAWeightSet() throws {
        guard let packPath = ProcessInfo.processInfo.environment["RFD3_PACK"] else {
            throw XCTSkip("set RFD3_PACK to verify the shipped pack's provenance")
        }
        let manURL = URL(fileURLWithPath: packPath).appendingPathComponent("manifest.json")
        let man = try JSONDecoder().decode(RFD3Pack.Manifest.self, from: Data(contentsOf: manURL))
        XCTAssertEqual(man.weights.set, "shadow",
                       "shipped pack is not the EMA set that upstream inference executes")
        XCTAssertFalse(man.weights.sourceCheckpointSHA256.isEmpty)
    }
}
