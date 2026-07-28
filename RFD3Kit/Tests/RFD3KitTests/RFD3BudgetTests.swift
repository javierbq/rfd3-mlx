import XCTest
import Foundation
@testable import RFD3Kit

/// Pre-flight size guard.
///
/// WHY THIS EXISTS. `designBinder` transiently allocates ~995 bytes per atom² inside
/// `TokenInitializer`, and when that exceeds what Metal can wire, mlx throws
/// `std::runtime_error` from inside a command-buffer completion handler — on a thread with no
/// handler on its stack. That reaches `std::terminate` and aborts the process with SIGABRT.
/// It cannot be caught: not by `do`/`catch` around `designBinder`, not by mlx-c's `withError()`.
/// So the only defence is to refuse the input before any GPU work starts.
///
/// The curve below was measured on the shipped GPU path (mlx-swift 0.31.6, M3 Pro 36 GiB,
/// one `designBinder` per process, `albumin_binder.pdb` target, varying `binderLength`).
/// These tests are the contract for that model; they need no weights and no GPU.
final class RFD3BudgetTests: XCTestCase {

    // Measured anchors. Atom count for the albumin fixture is A = 14·tokens − 502
    // (binder residues cost exactly 14 dense atom14 slots; the 55-residue backbone+CB
    // target contributes 268 resolved atoms).
    private let measured: [(atoms: Int, peakBytes: Double)] = [
        (1668, 3_154_300_000),   // 155 tokens
        (4468, 18_816_364_972),  // 355 tokens — exact byte figure from the sweep
    ]

    func testPredictedPeakReproducesMeasuredCurve() {
        for m in measured {
            let predicted = Double(RFD3Budget.predictedPeakBytes(atoms: m.atoms))
            let relErr = abs(predicted - m.peakBytes) / m.peakBytes
            XCTAssertLessThan(relErr, 0.02,
                "peak model off by \(String(format: "%.2f", relErr * 100))% at A=\(m.atoms): "
                + "predicted \(predicted), measured \(m.peakBytes)")
        }
    }

    func testMaxAtomsRoundTripsPredictedPeak() {
        // maxAtoms is the inverse of predictedPeakBytes, so feeding one into the other
        // must return the same atom count (allowing 1 atom of rounding).
        for atoms in [1000, 2000, 4468, 6000] {
            let budget = RFD3Budget.predictedPeakBytes(atoms: atoms)
            let recovered = RFD3Budget.maxAtoms(budgetBytes: budget)
            XCTAssertEqual(recovered, atoms, accuracy: 1,
                "maxAtoms(predictedPeakBytes(\(atoms))) = \(recovered)")
        }
    }

    func testMaxAtomsIsZeroWhenBudgetBelowFixedOverhead() {
        // Below the constant term there is no admissible size — must not return a
        // negative or garbage cap.
        XCTAssertEqual(RFD3Budget.maxAtoms(budgetBytes: 100_000_000), 0)
    }

    func testShippedDefaultFitsAnEightGigabyteBudget() {
        // binderLength 60 against a 95-residue all-atom target: the product's design point.
        // It must be admissible on the smallest machine we care about, or the default is a bug.
        let atoms = 741 + 14 * 60
        let peak = RFD3Budget.predictedPeakBytes(atoms: atoms)
        XCTAssertLessThan(peak, 8_000_000_000 * 6 / 10,
            "shipped default predicts \(peak) B, over a 60% share of 8 GB")
    }

    func testGuardAdmitsSizesUnderBudgetAndRefusesSizesOver() throws {
        let budget = RFD3Budget.predictedPeakBytes(atoms: 3000)
        XCTAssertNoThrow(try RFD3Budget.check(atoms: 2500, budgetBytes: budget))
        XCTAssertThrowsError(try RFD3Budget.check(atoms: 6000, budgetBytes: budget)) { err in
            guard case RFD3ModelError.inputTooLarge(let atoms, let maxAtoms, _, _) = err else {
                return XCTFail("expected inputTooLarge, got \(err)")
            }
            XCTAssertEqual(atoms, 6000)
            XCTAssertLessThan(maxAtoms, 6000)
        }
    }

    /// The guard has to run against the atom count the featurizer *actually* produces, not an
    /// estimate — target residues contribute only their resolved atoms, so any per-residue
    /// approximation drifts. This exercises the real featurizer (no weights, no GPU).
    func testFeaturizerAtomCountDrivesTheGuard() throws {
        let target = (0 ..< 40).map { i in
            PDBResidue(chain: "A", resSeq: i + 1, resName: "ALA",
                       atoms: ["N", "CA", "C", "O", "CB"].map {
                           PDBAtom(name: $0, element: String($0.first!),
                                   xyz: (Float(i) * 3.8, 0, 0))
                       })
        }
        let fset = Featurizer.binderDesign(target: target, hotspots: [], binderLen: 30)
        let atoms = RFD3Budget.atomCount(of: fset)

        // 40 residues × 5 resolved atoms + 30 binder residues × 14 dense slots.
        XCTAssertEqual(atoms, 40 * 5 + 30 * 14)

        // A budget sized just under this must refuse it, and a generous one must admit it.
        let tight = RFD3Budget.predictedPeakBytes(atoms: atoms) - 1
        XCTAssertThrowsError(try RFD3Budget.check(atoms: atoms, budgetBytes: tight))
        XCTAssertNoThrow(try RFD3Budget.check(atoms: atoms, budgetBytes: 32_000_000_000))
    }

    /// The guard has to sit on the path `designBinder` actually takes, and it has to run before
    /// any GPU work. `preflight` is that step, factored out so it is testable without weights:
    /// it featurizes (pure CPU array assembly) and then refuses or hands back the FeatSet.
    func testPreflightRefusesOversizedDesignBeforeTouchingTheGPU() throws {
        let target = (0 ..< 40).map { i in
            PDBResidue(chain: "A", resSeq: i + 1, resName: "ALA",
                       atoms: ["N", "CA", "C", "O", "CB"].map {
                           PDBAtom(name: $0, element: String($0.first!),
                                   xyz: (Float(i) * 3.8, 0, 0))
                       })
        }
        var opts = RFD3Model.Options()
        opts.binderLength = 600      // 40·5 + 600·14 = 8600 atoms ⇒ ~73 GB predicted

        XCTAssertThrowsError(
            try RFD3Model.preflight(target: target, options: opts, budgetBytes: 8_000_000_000)
        ) { err in
            guard case RFD3ModelError.inputTooLarge(let atoms, _, _, _) = err else {
                return XCTFail("expected inputTooLarge, got \(err)")
            }
            XCTAssertEqual(atoms, 40 * 5 + 600 * 14)
        }

        // A size that fits must come back featurized and ready to sample.
        opts.binderLength = 30
        let fset = try RFD3Model.preflight(target: target, options: opts,
                                          budgetBytes: 8_000_000_000)
        XCTAssertEqual(RFD3Budget.atomCount(of: fset), 40 * 5 + 30 * 14)
    }

    func testPreflightRejectsEmptyTargetInsteadOfTrapping() {
        // This used to be `precondition(!target.isEmpty)`, which traps in -O and takes the host
        // process down — the exact failure mode the guard exists to remove.
        XCTAssertThrowsError(
            try RFD3Model.preflight(target: [RFD3Model.Residue](),
                                    options: RFD3Model.Options(),
                                    budgetBytes: 8_000_000_000)
        ) { err in
            guard case RFD3ModelError.emptyTarget = err else {
                return XCTFail("expected emptyTarget, got \(err)")
            }
        }
    }

    func testDefaultBudgetIsAFractionOfPhysicalMemory() {
        let physical = Int(ProcessInfo.processInfo.physicalMemory)
        let budget = RFD3Budget.defaultBudgetBytes()
        XCTAssertGreaterThan(budget, 0)
        XCTAssertLessThan(budget, physical, "budget must leave headroom for the host app")
    }

    func testNonPositiveBinderLengthIsRefused() {
        var o = RFD3Model.Options()
        o.binderLength = 0
        XCTAssertThrowsError(try RFD3Budget.validate(options: o)) { err in
            guard case RFD3ModelError.invalidBinderLength = err else {
                return XCTFail("expected invalidBinderLength, got \(err)")
            }
        }
        o.binderLength = -5
        XCTAssertThrowsError(try RFD3Budget.validate(options: o))
        o.binderLength = 60
        XCTAssertNoThrow(try RFD3Budget.validate(options: o))
    }

    /// `numTimesteps == 1` makes the EDM schedule divide by zero and yields all-NaN
    /// coordinates rather than an error.
    func testNumTimestepsBelowTwoIsRefused() {
        var o = RFD3Model.Options()
        o.numTimesteps = 1
        XCTAssertThrowsError(try RFD3Budget.validate(options: o)) { err in
            guard case RFD3ModelError.invalidTimesteps = err else {
                return XCTFail("expected invalidTimesteps, got \(err)")
            }
        }
        o.numTimesteps = 2
        XCTAssertNoThrow(try RFD3Budget.validate(options: o))
    }
}
