// MLXLimits.swift — scoped, restoring control of MLX's process-global allocator limits.
//
// `Memory.cacheLimit` and `Memory.memoryLimit` are global to the process, not to a model or a
// call. Setting them and walking away changes the behaviour of every other MLX workload in the
// host application for the rest of its lifetime — in RayMol that means MPNNKit and Boltz-2.
// Always set them inside a scope that restores the previous values.
//
// On `memoryLimit`: it does NOT bound allocation. mlx's Metal allocator reads `block_limit_`
// only to decide when to reclaim cached buffers (a `gpu::finalize` + `wait_for_one` drain), and
// `malloc()` never consults it. So a low limit reduces the peak by forcing harder reclaim — a
// measured 15–35% at large sizes, at no measurable time cost — but it cannot prevent an
// out-of-memory abort. Refusing oversized input is the only thing that does; see `RFD3Budget`.
import Foundation
import MLX

enum MLXLimits {

    /// Cache ceiling during sampling. The rollout builds many dense pair tensors and MLX would
    /// otherwise retain freed buffers, inflating the footprint well past an iOS per-app limit.
    static let samplingCacheLimit = 96 * 1024 * 1024

    /// Memory limit during sampling. 4 GB is the measured knee: it cuts the setup peak
    /// substantially at no time cost, whereas 2 GB or below buys no further memory and costs
    /// ~40% wall-clock in the sampling loop. Do not lower this without re-measuring both.
    static let samplingMemoryLimit = 4 * 1024 * 1024 * 1024

    /// Run `body` with the given limits in force, restoring the previous values on every exit
    /// path — including a thrown error.
    @discardableResult
    static func withLimits<T>(cacheLimit: Int, memoryLimit: Int,
                              _ body: () throws -> T) rethrows -> T {
        let previousCache = Memory.cacheLimit
        let previousMemory = Memory.memoryLimit
        Memory.cacheLimit = cacheLimit
        Memory.memoryLimit = memoryLimit
        defer {
            Memory.cacheLimit = previousCache
            Memory.memoryLimit = previousMemory
        }
        return try body()
    }
}
