import Foundation
import MLX

// Foundational ops — transcribed from mlx_port/rfd3_mlx.py.
// PyTorch/MLX Linear weight is [out, in]; y = x @ w.T (+ b).

public let RMS_EPS: Float = 1.1920928955078125e-07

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
