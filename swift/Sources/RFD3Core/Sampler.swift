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

    public func generate(_ feats: [String: MLXArray], D: Int = 1) -> Result {
        MLXRandom.seed(seed)
        let L = feats["atom_to_token_map"]!.dim(0), I = feats["restype"]!.dim(0)
        let ca = caIndices(feats["is_ca"]!)
        let dtIdx = broadcast(MLXArray(Int32(0)..<Int32(I)).reshaped([1, 1, I]), to: [1, I, I])
        let io = ti(feats)
        var X = MLXRandom.normal([D, L, 3]) * schedule[0]
        var res = Result(X: X, logits: X, idx: X)
        for i in 0..<(schedule.count - 1) {
            let c0 = schedule[i], c1 = schedule[i + 1]
            let gamma: Float = c1 > gammaMin ? gamma0 : 0
            let tHat = c0 * (gamma + 1)
            let epsScale = noiseScale * (max(tHat * tHat - c0 * c0, 0)).squareRoot()
            let Xn = X + epsScale * MLXRandom.normal([D, L, 3])
            let attnIdx = createAttentionIndices(feats, nKeys: 128, nSeq: 2, X: Xn)
            let t = MLXArray([Float](repeating: tHat, count: D))
            let (xOut, logits, idx) = dm(Xn, t, feats: feats,
                qLInit: io["Q_L_init"]!, cL0: io["C_L"]!, pLL: io["P_LL"]!, sI0: io["S_I"]!,
                zII0: io["Z_II"]!, attnIdx: attnIdx, dtIdx: dtIdx, caIdx: ca)
            X = Xn + (stepScale * (c1 - tHat) / tHat) * (Xn - xOut)
            eval(X)
            res = Result(X: X, logits: logits, idx: idx)
        }
        return res
    }
}
