import Foundation
import MLX
import MLXRandom

// EDM diffusion sampler (inference_sampler unconditional path) — mirrors sampler.py.
// Drives the verified DiffusionModule over the AF3 EDM schedule to generate a structure.
public struct Sampler {
    let ti: TokenInitializer, dm: DiffusionModule
    let schedule: [Float]
    let gamma0: Float, gammaMin: Float, noiseScale: Float, stepScale: Float
    let seed: UInt64

    public init(_ w: Weights, numTimesteps: Int = 200, nRecycle: Int = 2, sigmaData: Float = 16,
                gamma0: Float = 0.6, gammaMin: Float = 1.0, noiseScale: Float = 1.003,
                stepScale: Float = 1.5, sMin: Float = 4e-4, sMax: Float = 160, p: Float = 7,
                seed: UInt64 = 0) {
        ti = TokenInitializer(w)
        dm = DiffusionModule(w, sigmaData: sigmaData, nRecycle: nRecycle)
        self.gamma0 = gamma0; self.gammaMin = gammaMin
        self.noiseScale = noiseScale; self.stepScale = stepScale; self.seed = seed
        let a = powf(sMax, 1 / p), b = powf(sMin, 1 / p)
        schedule = (0..<numTimesteps).map { i -> Float in
            let t = Float(i) / Float(numTimesteps - 1)
            return sigmaData * powf(a + t * (b - a), p)
        }
    }

    public struct Result { public let X: MLXArray, logits: MLXArray, idx: MLXArray }

    /// coordToBeNoised: [L,3] or [D,L,3] input coords — target motif atoms sit at their real
    /// coords and are never noised (binder design); diffused atoms start from 0 + noise.
    /// onStep(done, total) is called after each denoising step (background thread) so the UI
    /// can drive a progress bar + ETA. `phase` reports the one-time setup vs the sampling loop.
    ///
    /// `shouldCancel` is polled once per step, on this thread, and throws
    /// `RFD3ModelError.cancelled` when it returns true. It is the ONLY way to stop a rollout:
    /// this method is synchronous, so there is no `Task` for a host to cancel, and a
    /// full-length target is minutes of GPU work per design. Polled at the top of each step so
    /// the worst case is one step rather than the whole run — and once after the one-time
    /// setup, which is the single longest uninterruptible span (the peak transient lives there).
    ///
    /// `onStepDenoised(step, coords)` streams px0 — the denoiser's prediction of the CLEAN
    /// structure at that step, i.e. `xOut` in the Euler update below — once per step, 1-based,
    /// with the flat `[L, 3]` coordinates behind a LAZY closure so a frame the host skips
    /// materialises nothing.
    ///
    /// px0 RATHER THAN THE ITERATE `X`, deliberately. `X` starts at the top of the noise
    /// schedule, `sigmaData`(16) × `sMax`(160) = 2560 Å, so its early states are enormous.
    /// Measured on a real design of a 24-residue binder (~35 Å across): state 1 spans
    /// 153,687 Å, state 20 spans 443 Å, state 30 spans 65 Å, and only by state 50 is it
    /// 18.7 Å. A host rendering `X` sees an off-screen cloud for roughly the first half of the
    /// rollout, and nothing renderable at all early on — PyMOL will not even infer bonds at
    /// that scale. px0 is protein-scale at EVERY step, because the EDM output preconditioning
    /// (`DiffusionModule.scaleOut`) scales the network's output by `sigmaData`, not by sigma.
    /// So every captured frame draws, and what the host shows is a structure wriggling into
    /// shape — the conventional RFdiffusion trajectory view — rather than a cloud collapsing.
    ///
    /// There is deliberately NO second hook carrying the raw `X`. This hook exists solely for
    /// visualisation, a raw-iterate stream has no demonstrated use, and two hooks is public
    /// surface nobody needs. Coordinates are in the featurizer's translated frame — a host
    /// adds `FeatSet.origin` to place them beside the target it supplied.
    ///
    /// UNGUARDED. This is the engine entry point and it does not check input size: peak
    /// allocation is quadratic in atom count, and exceeding what Metal can wire aborts the
    /// PROCESS with SIGABRT from a Metal completion handler — uncatchably. Callers must
    /// pre-flight, which `RFD3Model.designBinder` does via `RFD3Model.preflight`. Prefer that
    /// entry point; if you call this directly, run `RFD3Budget.check` first.
    public func generate(_ feats: [String: MLXArray], D: Int = 1,
                         coordToBeNoised: MLXArray? = nil,
                         onPhase: ((String) -> Void)? = nil,
                         onStep: ((Int, Int) -> Void)? = nil,
                         shouldCancel: (() -> Bool)? = nil,
                         onStepDenoised: ((Int, () -> [Float]) -> Void)? = nil) throws -> Result {
        // MLX's cache/memory limits are process-global; set them only for the duration of this
        // rollout so the host's other MLX workloads (MPNNKit, Boltz-2) keep their own tuning.
        try MLXLimits.withLimits(cacheLimit: MLXLimits.samplingCacheLimit,
                                 memoryLimit: MLXLimits.samplingMemoryLimit) {
            try rollout(feats, D: D, coordToBeNoised: coordToBeNoised,
                        onPhase: onPhase, onStep: onStep, shouldCancel: shouldCancel,
                        onStepDenoised: onStepDenoised)
        }
    }

    private func rollout(_ feats: [String: MLXArray], D: Int,
                         coordToBeNoised: MLXArray?,
                         onPhase: ((String) -> Void)?,
                         onStep: ((Int, Int) -> Void)?,
                         shouldCancel: (() -> Bool)?,
                         onStepDenoised: ((Int, () -> [Float]) -> Void)?) throws -> Result {
        // Before ANYTHING, including the weight reads inside `TokenInitializer`: a cancel that
        // is already pending must cost nothing at all. This is the only poll that is reached
        // without touching the pack, which is what lets the contract be tested weight-free.
        if shouldCancel?() == true { throw RFD3ModelError.cancelled }
        MLXRandom.seed(seed)
        let L = feats["atom_to_token_map"]!.dim(0)
        let ca = caIndices(feats["is_ca"]!)
        let lay = AtomTokenLayout(feats["atom_to_token_map"]!)
        // keep=1 for diffused atoms, 0 for fixed motif (target) atoms
        let keep = (1 - feats["is_motif_atom_with_fixed_coord"]!.asType(.float32)).reshaped([1, L, 1])
        onPhase?("Embedding target…")
        let io = ti(feats)
        // Force token_init to evaluate (and free its intermediates) before the sampling loop.
        eval(io["Q_L_init"]!, io["C_L"]!, io["P_LL"]!, io["S_I"]!, io["Z_II"]!)
        var base = MLXArray.zeros([D, L, 3])
        if let c = coordToBeNoised { base = c.ndim == 2 ? c.expandedDimensions(axis: 0) : c }
        var X = base + (MLXRandom.normal([D, L, 3]) * schedule[0]) * keep
        var res = Result(X: X, logits: X, idx: X)
        let nSteps = schedule.count - 1
        onPhase?("Diffusing…")
        // Again after setup: `TokenInitializer` is the longest single uninterruptible span in a
        // rollout and where the memory peak lives, so a cancel that arrived DURING it is
        // observed here rather than after the first denoising step.
        if shouldCancel?() == true { throw RFD3ModelError.cancelled }
        for i in 0..<nSteps {
            if shouldCancel?() == true { throw RFD3ModelError.cancelled }
            let c0 = schedule[i], c1 = schedule[i + 1]
            let gamma: Float = c1 > gammaMin ? gamma0 : 0
            let tHat = c0 * (gamma + 1)
            let epsScale = noiseScale * (max(tHat * tHat - c0 * c0, 0)).squareRoot()
            let Xn = X + (epsScale * MLXRandom.normal([D, L, 3])) * keep
            let attnIdx = createAttentionIndices(feats, nKeys: 128, nSeq: 2, X: Xn)
            let t = MLXArray([Float](repeating: tHat, count: D))
            let (xOut, logits, idx) = dm(Xn, t, feats: feats,
                qLInit: io["Q_L_init"]!, cL0: io["C_L"]!, pLL: io["P_LL"]!, sI0: io["S_I"]!,
                zII0: io["Z_II"]!, attnIdx: attnIdx, caIdx: ca, lay: lay)
            X = Xn + (stepScale * (c1 - tHat) / tHat) * (Xn - xOut)
            eval(X)                              // force this step to complete before reporting
            res = Result(X: X, logits: logits, idx: idx)
            onStep?(i + 1, nSteps)
            // AFTER onStep. The cancel poll at the top of each iteration means a cancelled
            // run throws before this step computes or emits at all, so no frame is produced
            // that nothing will draw.
            //
            // px0 is `xOut`, and `xOut` is an INPUT to the `X` update above — so the eval(X)
            // on that line has ALREADY computed it. No eval of its own is added here, which
            // is what keeps a nil hook free, and the accessor stays a copy rather than a GPU
            // sync, exactly as it was when this streamed `X`.
            if let onStepDenoised {
                onStepDenoised(i + 1, { xOut[0].asArray(Float.self) })
            }
        }
        return res
    }
}
