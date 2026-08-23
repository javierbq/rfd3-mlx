// RFD3Pack.swift — the installable, versioned model bundle. Code and weights are decoupled
// (same pattern as MPNNKit's .mpnnpack): a `.rfd3pack` directory holds the RFD3 weights plus a
// manifest that pins a version + a sha256 per file. Ship one inside the app bundle as a default
// and/or let users drop a newer pack into Application Support — new models load without a rebuild.
import Foundation
import CryptoKit
import MLX

public enum RFD3PackError: Error, CustomStringConvertible, LocalizedError {
    case missingManifest(URL)
    case missingFile(String)
    case checksumMismatch(file: String, expected: String, got: String)
    case unsupportedVersion(String)

    public var description: String {
        switch self {
        case .missingManifest(let u): return "no manifest.json in \(u.path)"
        case .missingFile(let f): return "pack file missing: \(f)"
        case .checksumMismatch(let f, let e, let g): return "sha256 mismatch for \(f): expected \(e), got \(g)"
        case .unsupportedVersion(let v): return "unsupported pack format version: \(v)"
        }
    }

    /// See `RFD3ModelError.errorDescription`: a host reporting `localizedDescription` must get
    /// the sha256 that mismatched, not a generic failure sentence.
    public var errorDescription: String? { description }
}

/// A validated `.rfd3pack`: manifest + sha256-checked weight file(s), loaded into MLX weights.
public struct RFD3Pack {
    /// Which of the checkpoint's two nets this pack contains.
    ///
    /// RFdiffusion3 checkpoints carry a raw `model.*` net AND an EMA `shadow.*` copy, and upstream
    /// inference executes the shadow (`foundry/training/EMA.py` dispatches on `self.training`, and
    /// inference never leaves eval). 800 of 807 tensors differ between them — median 4.5%, max
    /// 57.5% — so a pack built from the wrong branch produces a different model while looking
    /// identical. Required in format 2 precisely so that can never again be unknowable.
    public struct WeightProvenance: Codable {
        public let set: String                      // "shadow" (what inference runs) | "model"
        public let which: String                    // verbatim from the safetensors metadata
        public let sourceCheckpoint: String
        public let sourceCheckpointSHA256: String
        public let exportedAt: String
    }

    public struct Manifest: Codable {
        public let name: String            // e.g. "RFdiffusion3"
        public let version: String         // model/pack version, e.g. "rfd3_latest"
        public let format: String          // pack format version ("2")
        public let precision: String       // "fp32" (weights dtype as shipped)
        public let weights: WeightProvenance
        public let files: [String: String] // filename -> sha256 hex
    }

    /// Just enough of the manifest to reject an unsupported format with a clear message.
    private struct FormatProbe: Codable { let format: String }

    public let directory: URL
    public let manifest: Manifest
    let weights: Weights

    /// Bumped to "2" when weight provenance became required. The exact-match guard means every
    /// format-1 pack — whose weight set is unknowable — fails loudly rather than loading. That is
    /// the intended behaviour: a silently-stale raw-weight pack is the failure being prevented.
    public static let supportedFormat = "2"

    public init(directory: URL, verifyChecksums: Bool = true) throws {
        self.directory = directory
        let manURL = directory.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manURL.path) else { throw RFD3PackError.missingManifest(directory) }
        // Read the format version BEFORE decoding the whole manifest. A format-1 pack has no
        // `weights` block, so decoding it as a Manifest would surface a confusing
        // `keyNotFound: "weights"` instead of saying plainly that the pack format is too old.
        let data = try Data(contentsOf: manURL)
        let probe = try JSONDecoder().decode(FormatProbe.self, from: data)
        guard probe.format == Self.supportedFormat else {
            throw RFD3PackError.unsupportedVersion(probe.format)
        }
        let man = try JSONDecoder().decode(Manifest.self, from: data)
        self.manifest = man

        for (name, expected) in man.files {
            let url = directory.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else { throw RFD3PackError.missingFile(name) }
            if verifyChecksums {
                let got = try Self.sha256Hex(of: url)
                guard got == expected else { throw RFD3PackError.checksumMismatch(file: name, expected: expected, got: got) }
            }
        }
        self.weights = try Weights(contentsOf: directory.appendingPathComponent("rfd3_core.safetensors"))
    }

    /// Streamed sha256 (chunked) so a 672 MB weights file isn't fully resident just to hash it.
    static func sha256Hex(of url: URL) throws -> String {
        let fh = try FileHandle(forReadingFrom: url)
        defer { try? fh.close() }
        var hasher = SHA256()
        while case let chunk = try fh.read(upToCount: 8 << 20) ?? Data(), !chunk.isEmpty {
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
