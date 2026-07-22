import Foundation
import MLX

// Foundational ops — transcribed from mlx_port/rfd3_mlx.py.
// PyTorch/MLX Linear weight is [out, in]; y = x @ w.T (+ b).

public let RMS_EPS: Float = 1.1920928955078125e-07
public let A_PER_TOK = 14   // atom14: exactly 14 atoms per token (uniform grouping)

// layer_utils.Transition — RMSNorm -> SwiGLU (l1,l2 -> l3).
public struct Transition {
    let ln, l1, l2, l3: MLXArray
    public init(_ w: Weights, _ p: String) {
        ln = w["\(p).layer_norm_1.weight"]; l1 = w["\(p).linear_1.weight"]
        l2 = w["\(p).linear_2.weight"]; l3 = w["\(p).linear_3.weight"]
    }
    public func callAsFunction(_ x: MLXArray) -> MLXArray {
        let xn = rmsNorm(x, ln)
        return linear(silu(linear(xn, l1)) * linear(xn, l2), l3)
    }
}

@inlinable
public func linear(_ x: MLXArray, _ w: MLXArray, _ b: MLXArray? = nil) -> MLXArray {
    var y = matmul(x, w.T)
    if let b { y = y + b }
    return y
}

/// nn.RMSNorm over the last dim. weight == nil => elementwise_affine=false.
@inlinable
public func rmsNorm(_ x: MLXArray, _ weight: MLXArray? = nil, eps: Float = RMS_EPS) -> MLXArray {
    let xf = x.asType(.float32)
    let v = mean(xf * xf, axis: -1, keepDims: true)
    var xn = xf * rsqrt(v + eps)
    if let weight { xn = xn * weight.asType(.float32) }
    return xn.asType(x.dtype)
}

@inlinable public func silu(_ x: MLXArray) -> MLXArray { x * sigmoid(x) }
@inlinable public func relu(_ x: MLXArray) -> MLXArray { maximum(x, MLXArray(Float(0))) }

/// A loaded weight set (safetensors) + convenience lookup.
public struct Weights {
    public var arrays: [String: MLXArray]
    public init(_ arrays: [String: MLXArray]) { self.arrays = arrays }
    public init(contentsOf url: URL) throws { self.arrays = try loadArrays(url: url) }
    public subscript(_ key: String) -> MLXArray {
        guard let a = arrays[key] else { fatalError("missing weight: \(key)") }
        return a
    }
    public func has(_ key: String) -> Bool { arrays[key] != nil }
}
