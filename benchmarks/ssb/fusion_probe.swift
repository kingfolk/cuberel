// Experimental resident star-schema kernel. The SQL adapter is not involved.
// The host prepares one dense integer lookup per selected dimension; the
// kernel filters, computes a mixed-radix group key and aggregates each row.
import Foundation
import Metal

struct Query: Decodable {
    let name: String
    let groups: Int
    let mask: Int32
    let profit: Bool
    let bases: [Int32]
    let lengths: [Int32]
    let expected: [String: [Int64]]
    let prepare_ms: Double
}
struct Manifest: Decodable {
    let rows: Int
    let queries: [Query]
}

let source = """
#include <metal_stdlib>
using namespace metal;

kernel void star(
    device const int *date [[buffer(0)]],
    device const int *cust [[buffer(1)]],
    device const int *supp [[buffer(2)]],
    device const int *part [[buffer(3)]],
    device const int *revenue [[buffer(4)]],
    device const int *cost [[buffer(5)]],
    device const int *date_map [[buffer(6)]],
    device const int *cust_map [[buffer(7)]],
    device const int *supp_map [[buffer(8)]],
    device const int *part_map [[buffer(9)]],
    device atomic_uint *out [[buffer(10)]],
    constant int *p [[buffer(11)]],
    uint row [[thread_position_in_grid]]) {
    if (row >= uint(p[12])) return;
    uint group = 0;
    // Test dimensions before reading the measure columns. Negative map
    // entries represent absent or filtered keys. Every surviving entry
    // contributes its dimension's packed group coordinate.
    #define LOOKUP(BIT, KEY, MAP, N) \\
        if (p[10] & BIT) { \\
            int at = KEY[row] - p[N]; \\
            if (at < 0 || at >= p[4 + N]) return; \\
            int code = MAP[at]; \\
            if (code < 0) return; \\
            group += uint(code); \\
        }
    LOOKUP(1, date, date_map, 0)
    LOOKUP(2, cust, cust_map, 1)
    LOOKUP(4, supp, supp_map, 2)
    LOOKUP(8, part, part_map, 3)
    #undef LOOKUP
    if (group >= uint(p[8])) return;
    uint shard = (row / 256) % uint(p[9]);
    uint offset = (shard * uint(p[8]) + group) * 3;
    long value = long(revenue[row]) - (p[11] != 0 ? long(cost[row]) : 0L);
    ulong bits = as_type<ulong>(value);
    uint low = uint(bits);
    uint old = atomic_fetch_add_explicit(out + offset, low, memory_order_relaxed);
    uint carry = uint(old + low < old);
    atomic_fetch_add_explicit(out + offset + 1, uint(bits >> 32) + carry, memory_order_relaxed);
    atomic_fetch_add_explicit(out + offset + 2, 1, memory_order_relaxed);
}
"""

let arguments = CommandLine.arguments
precondition(arguments.count == 4, "usage: fusion_probe DATA ROUNDS SHARDS")
let directory = URL(fileURLWithPath: arguments[1], isDirectory: true)
let rounds = Int(arguments[2])!
let shards = Int(arguments[3])!
precondition(rounds > 0 && shards > 0)
let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: directory.appendingPathComponent("manifest.json")))
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let compileStart = DispatchTime.now().uptimeNanoseconds
let library = try device.makeLibrary(source: source, options: nil)
let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "star")!)
let compileMs = Double(DispatchTime.now().uptimeNanoseconds - compileStart) / 1e6
let width = min(256, pipeline.maxTotalThreadsPerThreadgroup)

func load(_ name: String, _ count: Int) throws -> MTLBuffer {
    let data = try Data(contentsOf: directory.appendingPathComponent(name), options: .mappedIfSafe)
    precondition(data.count == count * 4)
    return data.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}
let fact = try (0..<6).map { try load("fact-\($0).i32", manifest.rows) }
for query in manifest.queries {
    let mapStart = DispatchTime.now().uptimeNanoseconds
    let maps = try (0..<4).map { try load("\(query.name)-map-\($0).i32", Int(query.lengths[$0])) }
    let mapLoadMs = Double(DispatchTime.now().uptimeNanoseconds - mapStart) / 1e6
    let words = query.groups * shards * 3
    let output = device.makeBuffer(length: words * 4, options: .storageModeShared)!
    let params = query.bases + query.lengths + [Int32(query.groups), Int32(shards), query.mask, query.profit ? 1 : 0, Int32(manifest.rows)]
    var wall = [Double](), gpu = [Double]()
    for _ in 0...rounds {
        let start = DispatchTime.now().uptimeNanoseconds
        memset(output.contents(), 0, output.length)
        let command = queue.makeCommandBuffer()!
        let encoder = command.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pipeline)
        for (index, buffer) in (fact + maps + [output]).enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: index)
        }
        params.withUnsafeBytes { encoder.setBytes($0.baseAddress!, length: $0.count, index: 11) }
        encoder.dispatchThreads(MTLSize(width: manifest.rows, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        precondition(command.status == .completed, "\(String(describing: command.error))")
        let result = output.contents().bindMemory(to: UInt32.self, capacity: words)
        var sums = [UInt64](repeating: 0, count: query.groups)
        var counts = [Int64](repeating: 0, count: query.groups)
        for shard in 0..<shards {
            for group in 0..<query.groups {
                let at = (shard * query.groups + group) * 3
                sums[group] &+= (UInt64(result[at+1]) << 32) | UInt64(result[at])
                counts[group] += Int64(result[at+2])
            }
        }
        let actual = Dictionary(uniqueKeysWithValues: (0..<query.groups).compactMap { group -> (String, [Int64])? in
            counts[group] == 0 ? nil : (String(group), [Int64(bitPattern: sums[group]), counts[group]])
        })
        wall.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
        gpu.append((command.gpuEndTime - command.gpuStartTime) * 1e3)
        precondition(actual == query.expected, "\(query.name): wrong groups or sums")
    }
    let record: [String: Any] = ["query": query.name, "first_ms": wall[0], "wall_ms": Array(wall.dropFirst()), "gpu_ms": Array(gpu.dropFirst()), "prepare_ms": query.prepare_ms, "map_load_ms": mapLoadMs, "compile_ms": compileMs, "correct": true, "groups": query.groups, "shards": shards]
    let bytes = try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
    print(String(data: bytes, encoding: .utf8)!)
}
