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
    public func generate(_ feats: [String: MLXArray], D: Int = 1,
                         coordToBeNoised: MLXArray? = nil,
                         onPhase: ((String) -> Void)? = nil,
                         onStep: ((Int, Int) -> Void)? = nil) -> Result {
        MLXRandom.seed(seed)
        let L = feats["atom_to_token_map"]!.dim(0)
        let ca = caIndices(feats["is_ca"]!)
        let lay = AtomTokenLayout(feats["atom_to_token_map"]!)
        // keep=1 for diffused atoms, 0 for fixed motif (target) atoms
        let keep = (1 - feats["is_motif_atom_with_fixed_coord"]!.asType(.float32)).reshaped([1, L, 1])
        // Cap the Metal buffer cache: token_init builds many dense [L,L,c] pair tensors, and
        // MLX otherwise caches freed buffers, ballooning the footprint (~7 GB) past the iOS
        // per-app limit. A small cache keeps peak near the live set (fits an 8 GB phone).
        GPU.set(cacheLimit: 96 * 1024 * 1024)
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
        for i in 0..<nSteps {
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
        }
        return res
    }
}
