// RFD3Pack.swift — the installable, versioned model bundle. Code and weights are decoupled
// (same pattern as MPNNKit's .mpnnpack): a `.rfd3pack` directory holds the RFD3 weights plus a
// manifest that pins a version + a sha256 per file. Ship one inside the app bundle as a default
// and/or let users drop a newer pack into Application Support — new models load without a rebuild.
import Foundation
import CryptoKit
import MLX

public enum RFD3PackError: Error, CustomStringConvertible {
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
}

/// A validated `.rfd3pack`: manifest + sha256-checked weight file(s), loaded into MLX weights.
public struct RFD3Pack {
    public struct Manifest: Codable {
        public let name: String            // e.g. "RFdiffusion3"
        public let version: String         // model/pack version, e.g. "rfd3_latest"
        public let format: String          // pack format version ("1")
        public let precision: String       // "fp32" (weights dtype as shipped)
        public let files: [String: String] // filename -> sha256 hex
    }

    public let directory: URL
    public let manifest: Manifest
    let weights: Weights

    public static let supportedFormat = "1"

    public init(directory: URL, verifyChecksums: Bool = true) throws {
        self.directory = directory
        let manURL = directory.appendingPathComponent("manifest.json")
        guard FileManager.default.fileExists(atPath: manURL.path) else { throw RFD3PackError.missingManifest(directory) }
        let man = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manURL))
        guard man.format == Self.supportedFormat else { throw RFD3PackError.unsupportedVersion(man.format) }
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
