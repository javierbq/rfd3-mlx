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
        /// Memory the design may peak at, in bytes. `nil` uses `RFD3Budget.defaultBudgetBytes()`
        /// (a conservative fraction of physical memory). Hosts that hold a renderer and other
        /// models alongside this should pass their own figure — the design is refused rather
        /// than aborting the process. See `RFD3Budget`.
        public var memoryBudgetBytes: Int? = nil
        /// Per-step progress callback `(step, total)`, invoked on the calling (background)
        /// thread. NOTE that `total` is `numTimesteps - 1`: the EDM schedule has
        /// `numTimesteps` sigma levels and therefore one fewer transition between them. Drive a
        /// bar from the reported `total`, never from `numTimesteps`, or it stops one short.
        public var onProgress: ((Int, Int) -> Void)? = nil
        /// Polled once per diffusion step, and once after the one-time setup, on the calling
        /// thread. Returning true aborts the design with `RFD3ModelError.cancelled`.
        ///
        /// This is the ONLY way to stop a design in progress. `designBinder` is synchronous, so
        /// a host has no `Task` to cancel, and a full-length target is minutes of GPU work --
        /// long enough that "cancel" has to mean something. The granularity is one step, except
        /// during setup, which is not interruptible internally.
        public var shouldCancel: (() -> Bool)? = nil
        /// Called after each denoising step with the step index (1-based) and a LAZY
        /// accessor for the flat `[L, 3]` coordinate array, on the calling thread.
        ///
        /// What it carries is **px0** — the denoiser's prediction of the CLEAN structure
        /// at that step — NOT the raw diffusion iterate. That is the difference between a
        /// live view that draws and one that does not: the iterate starts at the top of
        /// the noise schedule (2560 Å) and, measured on a design of a 24-residue binder
        /// (~35 Å across), state 1 spanned 153,687 Å, state 20 spanned 443 Å and state 30
        /// still 65 Å — off screen for half the rollout, and too sparse for a viewer to
        /// even infer bonds early on. px0 is protein-scale at every step, so every frame a
        /// host keeps is renderable, and the design is seen wriggling into shape.
        ///
        /// Lazy on purpose. A host rendering a live view captures roughly one step in
        /// four; an eager `[Float]` would pay a GPU->CPU copy of up to 87 KB on every
        /// step to discard most of them. Calling the accessor is what costs, so the
        /// decision about which frames to keep stays with the host.
        ///
        /// Coordinates are in the featurizer's translated frame — add `FeatSet.origin`
        /// to place them beside the target that was supplied.
        public var onStepDenoised: ((Int, () -> [Float]) -> Void)? = nil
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
    /// Validate options, featurize, and refuse the design if its predicted peak allocation
    /// exceeds `budgetBytes`. Featurization is pure CPU array assembly, so this runs to
    /// completion without touching the GPU — which is the point: an over-budget design must be
    /// rejected *before* mlx can abort the process. See `RFD3Budget`.
    ///
    /// Static and weight-free so the guard is testable without a model pack.
    public static func preflight(target: [Residue], options: Options = Options(),
                                 budgetBytes: Int? = nil) throws -> FeatSet {
        try preflight(target: target.map(Self.pdbResidue), options: options,
                      budgetBytes: budgetBytes)
    }

    static func preflight(target: [PDBResidue], options: Options,
                          budgetBytes: Int?) throws -> FeatSet {
        guard !target.isEmpty else { throw RFD3ModelError.emptyTarget }
        try RFD3Budget.validate(options: options)
        let fset = Featurizer.binderDesign(target: target, hotspots: options.hotspots,
                                           binderLen: options.binderLength)
        try RFD3Budget.check(atoms: RFD3Budget.atomCount(of: fset),
                             budgetBytes: budgetBytes ?? RFD3Budget.defaultBudgetBytes())
        return fset
    }

    static func pdbResidue(_ r: Residue) -> PDBResidue {
        PDBResidue(chain: Character(UnicodeScalar(UInt8(65 + (r.chain % 26)))), resSeq: r.resSeq,
                   resName: r.resName,
                   atoms: r.atoms.map { PDBAtom(name: $0.name, element: String($0.name.first ?? "C"),
                                                xyz: ($0.xyz.x, $0.xyz.y, $0.xyz.z)) })
    }

    public func designBinder(target: [Residue], options: Options = Options()) throws -> Result {
        let fset = try Self.preflight(target: target, options: options,
                                      budgetBytes: options.memoryBudgetBytes)
        let t0 = Date()
        let r = try Sampler(pack.weights, numTimesteps: options.numTimesteps,
                            nRecycle: options.nRecycle, seed: options.seed)
            .generate(fset.feats, coordToBeNoised: fset.coordToBeNoised,
                      onStep: { s, t in options.onProgress?(s, t) },
                      shouldCancel: options.shouldCancel,
                      onStepDenoised: options.onStepDenoised)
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

public enum RFD3ModelError: Error, CustomStringConvertible, LocalizedError {
    case noTargetFound
    case emptyTarget
    /// The host's `Options.shouldCancel` returned true. Distinct from every other case
    /// because a cancelled design is not a failed one: a host must be able to tell "the user
    /// stopped this" from "this did not work" without matching on a message.
    case cancelled
    case invalidBinderLength(Int)
    case invalidTimesteps(Int)
    case invalidRecycles(Int)
    /// The design was refused before any GPU work because its predicted peak allocation exceeds
    /// the memory budget. See `RFD3Budget` for why this is a hard refusal and not a caught error.
    case inputTooLarge(atoms: Int, maxAtoms: Int, predictedPeakBytes: Int, budgetBytes: Int)

    public var description: String {
        switch self {
        case .noTargetFound:
            return "no suitable protein target found in the supplied PDB"
        case .emptyTarget:
            return "target has no residues"
        case .cancelled:
            return "design cancelled"
        case .invalidBinderLength(let n):
            return "binderLength must be at least 1, got \(n)"
        case .invalidTimesteps(let n):
            return "numTimesteps must be at least 2 (1 divides by zero in the EDM schedule), got \(n)"
        case .invalidRecycles(let n):
            return "nRecycle must be at least 1, got \(n)"
        case .inputTooLarge(let atoms, let maxAtoms, let predicted, let budget):
            let gb = { (b: Int) in String(format: "%.1f GB", Double(b) / 1e9) }
            return """
                design is too large to run safely: \(atoms) atoms would peak at ~\(gb(predicted)), \
                over the \(gb(budget)) budget (max ~\(maxAtoms) atoms). Reduce binderLength — a \
                binder residue costs 14 atoms versus ~5–8 for a target residue — or shrink the \
                target selection.
                """
        }
    }

    /// `LocalizedError`, so a host that reports `error.localizedDescription` — which is what
    /// almost every Swift error path does — gets `description` rather than the generic
    /// "The operation couldn\u{2019}t be completed" fallback. Without this the size refusal,
    /// whose whole value is the numbers in it, reaches the user as nothing at all.
    public var errorDescription: String? { description }
}
