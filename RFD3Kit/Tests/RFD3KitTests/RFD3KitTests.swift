import XCTest
import Foundation
@testable import RFD3Kit

/// Structural tests always run. The end-to-end design test needs weights, so it is gated on
/// environment variables (set them to run it locally / in CI with a real pack):
///   RFD3_PACK      — path to an RFD3.rfd3pack directory (built by port/build_rfd3pack.py)
///   RFD3_TEST_PDB  — path to a target PDB (e.g. oracle/targets/1AO6.pdb)
final class RFD3KitTests: XCTestCase {

    func testOptionDefaults() {
        let o = RFD3Model.Options()
        XCTAssertEqual(o.binderLength, 60)
        XCTAssertEqual(o.numTimesteps, 200)
        XCTAssertEqual(o.nRecycle, 2)
    }

    func testAutoTargetOnPDB() throws {
        guard let pdbPath = ProcessInfo.processInfo.environment["RFD3_TEST_PDB"] else {
            throw XCTSkip("set RFD3_TEST_PDB to a target PDB to run")
        }
        let pdb = try String(contentsOfFile: pdbPath, encoding: .utf8)
        let picked = RFD3Model.autoTarget(fromPDB: pdb)
        let t = try XCTUnwrap(picked, "autoTarget should find a protein target in \(pdbPath)")
        XCTAssertGreaterThanOrEqual(t.residues.count, 20)
        XCTAssertFalse(t.hotspots.isEmpty)
        XCTAssertTrue(t.residues.allSatisfy { !$0.atoms.isEmpty })
    }

    func testPackChecksumMismatchThrows() throws {
        // A pack whose manifest lists a wrong hash must be rejected (integrity gate).
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("bad.rfd3pack")
        try? FileManager.default.removeItem(at: tmp)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        try Data("not-real-weights".utf8).write(to: tmp.appendingPathComponent("rfd3_core.safetensors"))
        let man = #"{"name":"x","version":"v","format":"1","precision":"fp32","files":{"rfd3_core.safetensors":"deadbeef"}}"#
        try Data(man.utf8).write(to: tmp.appendingPathComponent("manifest.json"))
        XCTAssertThrowsError(try RFD3Pack(directory: tmp)) { err in
            guard case RFD3PackError.checksumMismatch = err else { return XCTFail("expected checksumMismatch, got \(err)") }
        }
    }

    func testDesignBinderEndToEnd() throws {
        guard let packPath = ProcessInfo.processInfo.environment["RFD3_PACK"],
              let pdbPath = ProcessInfo.processInfo.environment["RFD3_TEST_PDB"] else {
            throw XCTSkip("set RFD3_PACK and RFD3_TEST_PDB to run the end-to-end design test")
        }
        let model = try RFD3Model(packDirectory: URL(fileURLWithPath: packPath))
        let pdb = try String(contentsOfFile: pdbPath, encoding: .utf8)
        var opts = RFD3Model.Options()
        opts.binderLength = 40
        opts.numTimesteps = 40                 // short preview for the test
        let out = try model.designBinder(targetPDB: pdb, options: opts)
        XCTAssertEqual(out.binderSequence.count, 40)
        XCTAssertTrue(out.pdb.contains("ATOM"))
        XCTAssertLessThan(out.stats.targetDriftMaxA, 0.01, "target must be held fixed")
    }
}
