// RFD3Budget.swift — pre-flight size guard for `designBinder`.
//
// WHY A GUARD AND NOT ERROR HANDLING. The diffusion rollout's peak allocation is quadratic in
// atom count, and when it exceeds what Metal can wire, mlx throws `std::runtime_error` from
// inside a Metal command-buffer completion handler (`eval.cpp` `check_error`). That thread has
// no handler on its stack, so it reaches `std::terminate` and the process dies with SIGABRT.
// A `do`/`catch` around `designBinder` does NOT catch it, and neither does mlx-c's `withError()`.
// Setting `Memory.memoryLimit` does not help either: mlx's Metal allocator reads `block_limit_`
// only to trigger cache reclaim, never to refuse an allocation. So the only defence available to
// a host application is to refuse the input before any GPU work begins.
//
// THE MODEL. Measured on the shipped GPU path (mlx-swift 0.31.6, M3 Pro 36 GiB, one
// `designBinder` per process, varying `binderLength` against a fixed target):
//
//     peak(A) = 995.5·A² − 524_880·A + 1.226e9        [bytes, A = atom count]
//
// Max residual 0.96% across seven sizes from 1668 to 7268 atoms. The peak is a ~140 ms transient
// inside `TokenInitializer` at t≈0.23 s and is exactly independent of `numTimesteps`, so this
// single number bounds a run of any length.
//
// A is the FEATURIZER's atom count, not a per-residue estimate: a binder residue costs exactly 14
// dense atom14 slots, while a target residue costs only its resolved heavy atoms (~4.9 for
// backbone+CB, ~7.8 all-atom). Binder length is therefore 2–3× more expensive per residue than
// target length. Always measure A from the built `FeatSet` — see `atomCount(of:)`.
import Foundation
import MLX

public enum RFD3Budget {

    // Measured coefficients of peak(A). See the file comment for provenance.
    static let quadratic = 995.5
    static let linear = -524_880.0
    static let constant = 1.226e9

    /// Fraction of physical memory a design run may claim by default. The host application holds
    /// a molecular renderer and its own structures alongside this, and the measured curve is from
    /// a bare CLI with none of that, so the default is deliberately conservative. Hosts that know
    /// their live footprint should pass an explicit budget instead.
    public static let defaultMemoryFraction = 0.60

    /// Predicted peak allocation, in bytes, for a design over `atoms` atoms.
    public static func predictedPeakBytes(atoms: Int) -> Int {
        let a = Double(atoms)
        return Int((quadratic * a * a + linear * a + constant).rounded())
    }

    /// Largest atom count whose predicted peak fits `budgetBytes`. Returns 0 if no size fits.
    public static func maxAtoms(budgetBytes: Int) -> Int {
        // Solve quadratic·A² + linear·A + (constant − budget) = 0 for the positive root.
        let discriminant = linear * linear - 4 * quadratic * (constant - Double(budgetBytes))
        guard discriminant >= 0 else { return 0 }
        let root = (-linear + discriminant.squareRoot()) / (2 * quadratic)
        return max(0, Int(root.rounded(.down)))
    }

    /// Default budget for this machine.
    public static func defaultBudgetBytes() -> Int {
        Int(Double(ProcessInfo.processInfo.physicalMemory) * defaultMemoryFraction)
    }

    /// The exact atom count the engine will run, read from a built `FeatSet`.
    public static func atomCount(of featSet: FeatSet) -> Int {
        featSet.feats["atom_to_token_map"]?.dim(0) ?? 0
    }

    /// Refuse a design whose predicted peak exceeds `budgetBytes`.
    public static func check(atoms: Int, budgetBytes: Int) throws {
        let predicted = predictedPeakBytes(atoms: atoms)
        guard predicted <= budgetBytes else {
            throw RFD3ModelError.inputTooLarge(atoms: atoms,
                                               maxAtoms: maxAtoms(budgetBytes: budgetBytes),
                                               predictedPeakBytes: predicted,
                                               budgetBytes: budgetBytes)
        }
    }

    /// Reject option values that produce garbage rather than an error further down: a
    /// non-positive binder length yields an empty design, and `numTimesteps == 1` divides by
    /// zero in the EDM schedule and returns all-NaN coordinates.
    public static func validate(options: RFD3Model.Options) throws {
        guard options.binderLength > 0 else {
            throw RFD3ModelError.invalidBinderLength(options.binderLength)
        }
        guard options.numTimesteps >= 2 else {
            throw RFD3ModelError.invalidTimesteps(options.numTimesteps)
        }
        guard options.nRecycle >= 1 else {
            throw RFD3ModelError.invalidRecycles(options.nRecycle)
        }
    }
}
