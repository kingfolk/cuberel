// Experimental resident star-schema kernel. The SQL adapter is not involved.
// The host prepares one dense integer lookup per selected dimension; the
// kernel filters, computes a mixed-radix group key and aggregates each row.
//
// With --best-order the kernel gets what the tuned CPU control has as well: maps
// of 16 bits, and the dimensions in the order that is the fastest of all when
// tried. The buffers below are then bound in that order, whatever their names
// say.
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
    device const CODE *date_map [[buffer(6)]],
    device const CODE *cust_map [[buffer(7)]],
    device const CODE *supp_map [[buffer(8)]],
    device const CODE *part_map [[buffer(9)]],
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

// Each dimension addresses the same dense Int32 map as the compute kernel.
// The shared buffers remain read-only throughout the synchronous CPU pass.
struct Dimension {
    let keys: UnsafePointer<Int32>
    let codes: UnsafePointer<Int32>
    let base: Int
    let length: Int

    @inline(__always) func lookup(_ row: Int) -> Int {
        let index = Int(keys[row]) &- base
        guard UInt(bitPattern: index) < UInt(length) else { return -1 }
        return Int(codes[index])
    }
}

struct Total {
    var sum: Int64 = 0
    var count: Int64 = 0
}

// The pointers borrow the caller's MTLBuffers. Each task exclusively writes
// its own padded slice until concurrentPerform joins all tasks.
struct CPUScan: @unchecked Sendable {
    let date, customer, supplier, part: Dimension
    let revenue, cost: UnsafePointer<Int32>
    let mask: Int32
    let profit: Bool
    let groups, rows, partitions: Int
    let totals: UnsafeMutablePointer<Total>
    var stride: Int { groups + 8 }

    func run(_ partition: Int) {
        let output = totals.advanced(by: partition * stride)
        let lo = rows * partition / partitions
        let hi = rows * (partition + 1) / partitions
        for row in lo..<hi {
            var group = 0
            if mask & 1 != 0 {
                let code = date.lookup(row)
                if code < 0 { continue }
                group &+= code
            }
            if mask & 2 != 0 {
                let code = customer.lookup(row)
                if code < 0 { continue }
                group &+= code
            }
            if mask & 4 != 0 {
                let code = supplier.lookup(row)
                if code < 0 { continue }
                group &+= code
            }
            if mask & 8 != 0 {
                let code = part.lookup(row)
                if code < 0 { continue }
                group &+= code
            }
            if group >= groups { continue }
            let value = Int64(revenue[row]) &- (profit ? Int64(cost[row]) : 0)
            output[group].sum &+= value
            output[group].count &+= 1
        }
    }

    func collect() -> [String: [Int64]] {
        totals.initialize(repeating: Total(), count: partitions * stride)
        defer { totals.deinitialize(count: partitions * stride) }
        DispatchQueue.concurrentPerform(iterations: partitions) { run($0) }
        var result = [String: [Int64]]()
        for group in 0..<groups {
            var merged = Total()
            for partition in 0..<partitions {
                let part = totals[partition * stride + group]
                merged.sum &+= part.sum
                merged.count &+= part.count
            }
            if merged.count > 0 { result[String(group)] = [merged.sum, merged.count] }
        }
        return result
    }
}

let bestOrder = CommandLine.arguments.contains("--best-order")
let arguments = CommandLine.arguments.filter { $0 != "--best-order" }
precondition((4...5).contains(arguments.count), "usage: fusion_probe DATA ROUNDS SHARDS [CPU_PARTITIONS] [--best-order]")
let partitions = arguments.count == 5 ? Int(arguments[4])! : 0
precondition(arguments.count == 4 || (1...256).contains(partitions))
let directory = URL(fileURLWithPath: arguments[1], isDirectory: true)
let rounds = Int(arguments[2])!
let shards = Int(arguments[3])!
precondition(rounds > 0 && shards > 0)
let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: directory.appendingPathComponent("manifest.json")))
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let compileStart = DispatchTime.now().uptimeNanoseconds
let options = MTLCompileOptions()
options.preprocessorMacros = ["CODE": (bestOrder ? "short" : "int") as NSString]
let library = try device.makeLibrary(source: source, options: options)
let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "star")!)
let compileMs = Double(DispatchTime.now().uptimeNanoseconds - compileStart) / 1e6
let width = min(256, pipeline.maxTotalThreadsPerThreadgroup)

func permutations(_ items: [Int]) -> [[Int]] {
    if items.isEmpty { return [[]] }
    return items.flatMap { first in permutations(items.filter { $0 != first }).map { [first] + $0 } }
}

func load(_ name: String, _ count: Int) throws -> MTLBuffer {
    let data = try Data(contentsOf: directory.appendingPathComponent(name), options: .mappedIfSafe)
    precondition(data.count == count * 4)
    return data.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}
let fact = try (0..<6).map { try load("fact-\($0).i32", manifest.rows) }
for (index, query) in manifest.queries.enumerated() {
    let mapStart = DispatchTime.now().uptimeNanoseconds
    let maps = try (0..<4).map { try load("\(query.name)-map-\($0).i32", Int(query.lengths[$0])) }
    let mapLoadMs = Double(DispatchTime.now().uptimeNanoseconds - mapStart) / 1e6
    let words = query.groups * shards * 3
    let output = device.makeBuffer(length: words * 4, options: .storageModeShared)!
    var bound = maps
    if bestOrder {
        bound = maps.map { map in
            let codes = UnsafeBufferPointer(start: map.contents().bindMemory(to: Int32.self, capacity: map.length / 4),
                                            count: map.length / 4)
            let short = codes.map { Int16(exactly: $0)! }
            return device.makeBuffer(bytes: short, length: short.count * 2, options: .storageModeShared)!
        }
    }
    var inputs = [MTLBuffer](), params = [Int32]()
    // The dimensions of the query come first if they are tested in another order.
    func test(_ order: [Int], _ mask: Int32) {
        inputs = order.map { fact[$0] } + Array(fact[4...]) + order.map { bound[$0] }
        params = order.map { query.bases[$0] } + order.map { query.lengths[$0] }
            + [Int32(query.groups), Int32(shards), mask, query.profit ? 1 : 0, Int32(manifest.rows)]
    }
    test(Array(0..<4), query.mask)
    var wall = [Double](), gpu = [Double]()
    func metalPass() {
        let start = DispatchTime.now().uptimeNanoseconds
        memset(output.contents(), 0, output.length)
        let command = queue.makeCommandBuffer()!
        let encoder = command.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pipeline)
        for (index, buffer) in (inputs + [output]).enumerated() {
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
    var order = (0..<4).filter { query.mask >> $0 & 1 != 0 }
    if bestOrder {
        let rest = (0..<4).filter { !order.contains($0) }
        let mask = Int32((1 << order.count) - 1)
        let tried = permutations(order).map { order -> (Double, [Int]) in
            test(order + rest, mask)
            for _ in 0..<4 { metalPass() }
            defer { wall = []; gpu = [] }
            return (wall.min()!, order)
        }
        order = tried.min { $0.0 < $1.0 }!.1
        test(order + rest, mask)
    }
    var cpu = [Double]()
    if partitions > 0 {
        let columns = (fact + maps).map {
            UnsafePointer($0.contents().bindMemory(to: Int32.self, capacity: $0.length / 4))
        }
        func dim(_ i: Int) -> Dimension {
            Dimension(keys: columns[i], codes: columns[i+6], base: Int(query.bases[i]),
                      length: Int(query.lengths[i]))
        }
        let totals = UnsafeMutablePointer<Total>.allocate(capacity: partitions * (query.groups + 8))
        defer { totals.deallocate() }
        let scan = CPUScan(date: dim(0), customer: dim(1), supplier: dim(2), part: dim(3),
                           revenue: columns[4], cost: columns[5], mask: query.mask,
                           profit: query.profit, groups: query.groups, rows: manifest.rows,
                           partitions: partitions, totals: totals)
        func cpuPass() {
            let start = DispatchTime.now().uptimeNanoseconds
            let actual = scan.collect()
            cpu.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
            precondition(actual == query.expected, "\(query.name): CPU groups or sums differ")
        }
        withExtendedLifetime((fact, maps)) {
            for round in 0...rounds {
                if (index + round) % 2 == 0 {
                    cpuPass()
                    metalPass()
                } else {
                    metalPass()
                    cpuPass()
                }
            }
        }
    } else {
        for _ in 0...rounds { metalPass() }
    }
    var record: [String: Any] = ["query": query.name, "first_ms": wall[0], "wall_ms": Array(wall.dropFirst()), "gpu_ms": Array(gpu.dropFirst()), "prepare_ms": query.prepare_ms, "map_load_ms": mapLoadMs, "compile_ms": compileMs, "correct": true, "groups": query.groups, "shards": shards, "best_order": bestOrder, "order": order]
    if partitions > 0 {
        record["cpu_partitions"] = partitions
        record["cpu_first_ms"] = cpu[0]
        record["cpu_ms"] = Array(cpu.dropFirst())
    }
    let bytes = try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
    print(String(data: bytes, encoding: .utf8)!)
}
