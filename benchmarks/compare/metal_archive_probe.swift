// Measures cross-process Metal binary archive hits for generated MSL kernels.
// Use fresh processes for plain, fill, and hit; hit must not recompile.
import Foundation
import Metal

func milliseconds(_ since: UInt64) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds - since) / 1e6
}
let args = CommandLine.arguments
precondition(args.count == 4, "usage: metal_archive_probe plain|fill|hit SOURCE_DIR ARCHIVE_DIR")
let mode = args[1]
precondition(["plain", "fill", "hit"].contains(mode))
let sources = URL(fileURLWithPath: args[2], isDirectory: true)
let archives = URL(fileURLWithPath: args[3], isDirectory: true)
let device = MTLCreateSystemDefaultDevice()!
let files = try FileManager.default.contentsOfDirectory(at: sources, includingPropertiesForKeys: nil)
    .filter { $0.pathExtension == "msl" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
precondition(!files.isEmpty)
for file in files {
    try autoreleasepool {
        let source = try String(contentsOf: file, encoding: .utf8)
        let options = MTLCompileOptions()
        options.fastMathEnabled = !source.hasPrefix("#pragma STDC FP_CONTRACT OFF\n")
        let libraryStart = DispatchTime.now().uptimeNanoseconds
        let library = try device.makeLibrary(source: source, options: options)
        let libraryMs = milliseconds(libraryStart)
        for name in library.functionNames.sorted() {
            guard let function = library.makeFunction(name: name), function.functionType == .kernel else { continue }
            let descriptor = MTLComputePipelineDescriptor()
            descriptor.computeFunction = function
            descriptor.supportIndirectCommandBuffers = true
            let archiveFile = archives.appendingPathComponent(file.deletingPathExtension().lastPathComponent + "-" + name + ".metallib")
            var archive: MTLBinaryArchive? = nil
            var archiveMs = 0.0
            if mode != "plain" {
                let start = DispatchTime.now().uptimeNanoseconds
                let config = MTLBinaryArchiveDescriptor()
                if mode == "hit" { config.url = archiveFile }
                let opened = try device.makeBinaryArchive(descriptor: config)
                if mode == "fill" { try opened.addComputePipelineFunctions(descriptor: descriptor) }
                descriptor.binaryArchives = [opened]
                archive = opened
                archiveMs = milliseconds(start)
            }
            let start = DispatchTime.now().uptimeNanoseconds
            let state = try device.makeComputePipelineState(descriptor: descriptor,
                options: mode == "plain" ? [] : [.failOnBinaryArchiveMiss], reflection: nil)
            let pipelineMs = milliseconds(start)
            var serializeMs = 0.0
            if mode == "fill", let archive {
                let start = DispatchTime.now().uptimeNanoseconds
                try archive.serialize(to: archiveFile)
                serializeMs = milliseconds(start)
            }
            let record: [String: Any] = ["mode": mode, "source": file.lastPathComponent, "function": name,
                "library_ms": libraryMs, "archive_ms": archiveMs, "pipeline_ms": pipelineMs,
                "serialize_ms": serializeMs, "max_threads": state.maxTotalThreadsPerThreadgroup]
            let json = try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys])
            print(String(data: json, encoding: .utf8)!)
        }
    }
}
