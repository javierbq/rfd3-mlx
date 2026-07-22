// RFD3Model.swift — the public RFD3Kit API. Loads a `.rfd3pack` and designs a de-novo protein
// binder against a target the host (e.g. RayMol) already has in memory: featurize -> EDM
// diffusion rollout -> designed binder backbone + sequence. No MLX types leak through the public
// surface (target in as PDB text or `Residue` values, results out as a PDB `String` + stats).
//
// The heavy lifting (AtomWorks-subset featurizer, 18-block AF3-style diffusion transformer, EDM
// sampler with fixed-motif conditioning) lives in the internal engine files and is numerically
// faithful to the RFdiffusion3 PyTorch reference (verified feat-by-feat + golden-vector parity).
import Foundation
import MLX

public struct RFD3Model {

    // MARK: Input

    /// One atom of the (fixed) target: name (e.g. "CA"), Cartesian coordinate in Ångström.
    public struct Atom {
        public var name: String
        public var xyz: SIMD3<Float>
        public init(name: String, xyz: SIMD3<Float>) { self.name = name; self.xyz = xyz }
    }

    /// One residue of the target chain. `resName` is its (held-fixed) amino-acid identity;
    /// `atoms` are its resolved heavy atoms — the target's structure enters the model through them.
    public struct Residue {
        public var resName: String        // 3-letter, e.g. "ALA"
        public var chain: Int
        public var resSeq: Int
        public var atoms: [Atom]
        public init(resName: String, chain: Int, resSeq: Int, atoms: [Atom]) {
            self.resName = resName; self.chain = chain; self.resSeq = resSeq; self.atoms = atoms
        }
    }

    public struct Options {
        /// Number of residues in the generated binder.
        public var binderLength: Int = 60
        /// Indices (into the target `Residue` array) of interface hotspots the binder should engage.
        public var hotspots: [Int] = []
        /// EDM diffusion steps (200 = production; fewer = faster preview).
        public var numTimesteps: Int = 200
        /// Recycling iterations (2 = production).
        public var nRecycle: Int = 2
        /// RNG seed — different seeds give independent designs.
        public var seed: UInt64 = 0
        /// Per-step progress callback `(step, total)`, invoked on the calling (background) thread.
        public var onProgress: ((Int, Int) -> Void)? = nil
        public init() {}
    }

    // MARK: Output

    /// Geometry / interface metrics (CA–CA definitions; not a designability guarantee).
    public struct Stats {
        public let binderCACAmeanA: Double
        public let backboneValidPct: Double     // % of CA–CA in [3.6, 4.0] Å
        public let radiusOfGyrationA: Double
        public let interfaceMinA: Double         // min binder-CA ↔ target-CA distance
        public let contactsUnder8A: Int
        public let binderToHotspotMinA: Double
        public let targetDriftMaxA: Double       // should be ~0 (target held fixed)
    }

    public struct Result {
        public let pdb: String              // chain A = target (fixed), chain B = designed binder
        public let binderSequence: String   // 1-letter, binder residues in order
        public let stats: Stats
        public let seconds: Double
    }

    // MARK: Loading

    let pack: RFD3Pack
    public var name: String { pack.manifest.name }
    public var version: String { pack.manifest.version }

    /// Load + validate a `.rfd3pack` (manifest, sha256, weights). Do this once and reuse.
    public init(packDirectory: URL, verifyChecksums: Bool = true) throws {
        self.pack = try RFD3Pack(directory: packDirectory, verifyChecksums: verifyChecksums)
    }

    // MARK: Convenience — auto-target from a PDB string

    /// Parse a PDB string and auto-pick a compact target domain + a surface hotspot patch — the
    /// easiest entry when the host can already serialise a selection to PDB. Returns nil if no
    /// suitable protein target is found. Combine with `designBinder(target:options:)`.
    public static func autoTarget(fromPDB pdb: String) -> (residues: [Residue], hotspots: [Int])? {
        guard let tgt = PDBParse.selectTarget(PDBParse.residues(from: pdb)) else { return nil }
        let residues = tgt.residues.map { r in
            Residue(resName: r.resName, chain: 0, resSeq: r.resSeq,
                    atoms: r.atoms.map { Atom(name: $0.name, xyz: SIMD3($0.xyz.0, $0.xyz.1, $0.xyz.2)) })
        }
        return (residues, tgt.hotspots)
    }

    // MARK: Design

    /// Design one binder against `target`. Synchronous and compute-heavy — call off the main
    /// thread. A full-HSA-scale target is minutes on an A17-class GPU (fewer steps = faster).
    public func designBinder(target: [Residue], options: Options = Options()) throws -> Result {
        precondition(!target.isEmpty, "target has no residues")
        let pdbResidues = target.map { r -> PDBResidue in
            PDBResidue(chain: Character(UnicodeScalar(UInt8(65 + (r.chain % 26)))), resSeq: r.resSeq,
                       resName: r.resName,
                       atoms: r.atoms.map { PDBAtom(name: $0.name, element: String($0.name.first ?? "C"),
                                                    xyz: ($0.xyz.x, $0.xyz.y, $0.xyz.z)) })
        }
        let fset = Featurizer.binderDesign(target: pdbResidues, hotspots: options.hotspots,
                                           binderLen: options.binderLength)
        let t0 = Date()
        let r = Sampler(pack.weights, numTimesteps: options.numTimesteps, nRecycle: options.nRecycle,
                        seed: options.seed)
            .generate(fset.feats, coordToBeNoised: fset.coordToBeNoised,
                      onStep: { s, t in options.onProgress?(s, t) })
        eval(r.X, r.idx)
        let seconds = Date().timeIntervalSince(t0)
        let seqIdx = r.idx[0].asArray(Int32.self)
        let pdb = Self.makePDB(r.X, seqIdx, fset.feats)
        let stats = Self.computeStats(r.X, feats: fset.feats, coord: fset.coordToBeNoised,
                                      binderLen: options.binderLength, hotspots: options.hotspots)
        let aa = Array("ARNDCQEGHILKMFPSTWYV")
        let seq = String((0 ..< options.binderLength).map { seqIdx[$0] < 20 ? aa[Int(seqIdx[$0])] : "X" })
        return Result(pdb: pdb, binderSequence: seq, stats: stats, seconds: seconds)
    }

    /// Convenience: auto-target a PDB string and design in one call.
    public func designBinder(targetPDB pdb: String, options: Options = Options()) throws -> Result {
        guard let (residues, hotspots) = Self.autoTarget(fromPDB: pdb) else {
            throw RFD3ModelError.noTargetFound
        }
        var opts = options
        if opts.hotspots.isEmpty { opts.hotspots = hotspots }
        return try designBinder(target: residues, options: opts)
    }
}

public enum RFD3ModelError: Error, CustomStringConvertible {
    case noTargetFound
    public var description: String { "no suitable protein target found in the supplied PDB" }
}
