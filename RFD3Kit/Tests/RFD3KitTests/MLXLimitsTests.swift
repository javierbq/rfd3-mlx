import XCTest
import MLX
@testable import RFD3Kit

/// MLX's cache and memory limits are PROCESS-GLOBAL. `Sampler.generate` used to set
/// `cacheLimit` to 96 MB and never restore it, so every later MLX workload in the host
/// process — MPNNKit, Boltz-2, anything — inherited a 96 MB cache for the rest of the
/// session. These tests pin the save/restore contract.
final class MLXLimitsTests: XCTestCase {

    func testLimitsAreRestoredAfterTheBodyRuns() {
        let cacheBefore = Memory.cacheLimit
        let memoryBefore = Memory.memoryLimit

        MLXLimits.withLimits(cacheLimit: 32 * 1024 * 1024,
                             memoryLimit: 4 * 1024 * 1024 * 1024) {
            XCTAssertEqual(Memory.cacheLimit, 32 * 1024 * 1024)
            XCTAssertEqual(Memory.memoryLimit, 4 * 1024 * 1024 * 1024)
        }

        XCTAssertEqual(Memory.cacheLimit, cacheBefore, "cacheLimit leaked to the host process")
        XCTAssertEqual(Memory.memoryLimit, memoryBefore, "memoryLimit leaked to the host process")
    }

    func testLimitsAreRestoredWhenTheBodyThrows() {
        let cacheBefore = Memory.cacheLimit
        let memoryBefore = Memory.memoryLimit
        struct Boom: Error {}

        XCTAssertThrowsError(
            try MLXLimits.withLimits(cacheLimit: 16 * 1024 * 1024,
                                     memoryLimit: 2 * 1024 * 1024 * 1024) {
                throw Boom()
            }
        )

        XCTAssertEqual(Memory.cacheLimit, cacheBefore, "cacheLimit leaked on the error path")
        XCTAssertEqual(Memory.memoryLimit, memoryBefore, "memoryLimit leaked on the error path")
    }

    func testBodyReturnValueIsPassedThrough() {
        let n = MLXLimits.withLimits(cacheLimit: 8 * 1024 * 1024,
                                     memoryLimit: 1024 * 1024 * 1024) { 42 }
        XCTAssertEqual(n, 42)
    }

    /// 4 GB is the measured knee: it cuts the setup peak substantially at no time cost, while
    /// going to 2 GB or below buys no further memory and costs ~40% wall-clock in the sampling
    /// loop. Guard the constant so it is not "tuned" downward without re-measuring.
    func testSamplingMemoryLimitIsFourGigabytes() {
        XCTAssertEqual(MLXLimits.samplingMemoryLimit, 4 * 1024 * 1024 * 1024)
    }
}
