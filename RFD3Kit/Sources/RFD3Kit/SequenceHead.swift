import MLX

// blocks.LinearSequenceHead — logits = Linear(768->32); indices = argmax(softmax*mask).
public struct SequenceHead {
    let lw: MLXArray, lb: MLXArray, validMask: MLXArray

    public init(_ w: Weights, _ p: String = "diffusion_module.sequence_head") {
        lw = w["\(p).linear.weight"]
        lb = w["\(p).linear.bias"]
        validMask = w["\(p).valid_out_mask"].asType(.float32)   // [32] bool->f32
    }

    /// A_I: [D, I, 768] -> (logits [D,I,32], indices [D,I])
    public func callAsFunction(_ aI: MLXArray) -> (MLXArray, MLXArray) {
        let logits = linear(aI, lw, lb)
        var probs = softmax(logits.asType(.float32), axis: -1)
        probs = probs * validMask.reshaped([1, 1, validMask.dim(0)])
        probs = probs / (sum(probs, axis: -1, keepDims: true) + 1e-8)
        let indices = argMax(probs, axis: -1)
        return (logits, indices)
    }
}
