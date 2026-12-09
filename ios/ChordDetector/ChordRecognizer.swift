import CoreML
import Foundation

/// One analysis result.
struct ChordResult: Sendable {
    /// (chord name, score 0-100), highest first.
    var ranked: [(name: String, score: Float)]
    /// 12-note profile, C..B.
    var chroma: [Float]

    var best: (name: String, score: Float) { ranked[0] }
}

/// Runs ChordModel.mlpackage on a rolling one-second window of audio.
///
/// Feed it samples from any thread with `append(_:)`. Every `updateInterval`
/// seconds of new audio it runs the model on its own queue and reports back.
nonisolated final class ChordRecognizer: @unchecked Sendable {
    // Must match ios/model/chord_model.py.
    static let windowSamples = 11025
    static let labels = ["C major", "E major", "G major", "D major", "E minor"]
    static let pitchClasses = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

    /// Below this RMS the window counts as silence (same as main.py's live mode).
    static let silenceRMS: Float = 0.005

    enum ModelError: LocalizedError {
        case missing
        case badOutput

        var errorDescription: String? {
            switch self {
            case .missing: return "ChordModel.mlpackage is not in the app bundle."
            case .badOutput: return "ChordModel returned unexpected output."
            }
        }
    }

    /// Seconds of new audio between analyses.
    var updateInterval: Double = 0.25

    /// Called on the main queue. `result` is nil when the input is silent.
    var onResult: (@MainActor (_ result: ChordResult?, _ rms: Float) -> Void)?

    private let model: MLModel
    private let queue = DispatchQueue(label: "chord.recognizer")
    private var window = [Float](repeating: 0, count: ChordRecognizer.windowSamples)
    private var writeIndex = 0
    private var filled = 0
    private var samplesSinceUpdate = 0
    private var busy = false

    init() throws {
        let config = MLModelConfiguration()
        config.computeUnits = .all
        // Xcode compiles ChordModel.mlpackage into ChordModel.mlmodelc in the bundle.
        guard let url = Bundle(for: ChordRecognizer.self).url(forResource: "ChordModel", withExtension: "mlmodelc")
            ?? Bundle.main.url(forResource: "ChordModel", withExtension: "mlmodelc") else {
            throw ModelError.missing
        }
        model = try MLModel(contentsOf: url, configuration: config)
    }

    func reset() {
        queue.async {
            self.window = [Float](repeating: 0, count: Self.windowSamples)
            self.writeIndex = 0
            self.filled = 0
            self.samplesSinceUpdate = 0
        }
    }

    func append(_ samples: [Float]) {
        queue.async { self.ingest(samples) }
    }

    /// Runs the model once on exactly `windowSamples` samples (used by tests).
    func analyze(_ samples: [Float]) throws -> ChordResult {
        precondition(samples.count == Self.windowSamples)
        let input = try MLMultiArray(shape: [1, NSNumber(value: Self.windowSamples)], dataType: .float32)
        let pointer = input.dataPointer.bindMemory(to: Float.self, capacity: Self.windowSamples)
        samples.withUnsafeBufferPointer { pointer.update(from: $0.baseAddress!, count: Self.windowSamples) }

        // Feature names must match INPUT_NAME / OUTPUT_* in chord_model.py.
        let features = try MLDictionaryFeatureProvider(dictionary: ["audio": input])
        let output = try model.prediction(from: features)
        guard let scoreArray = output.featureValue(for: "scores")?.multiArrayValue,
              let chromaArray = output.featureValue(for: "chroma")?.multiArrayValue,
              scoreArray.count == Self.labels.count else {
            throw ModelError.badOutput
        }
        let scores = Self.floats(scoreArray)
        let chroma = Self.floats(chromaArray)

        let ranked = zip(Self.labels, scores)
            .map { (name: $0.0, score: $0.1) }
            .sorted { $0.score > $1.score }
        return ChordResult(ranked: ranked, chroma: chroma)
    }

    // MARK: - Private (runs on `queue`)

    private func ingest(_ samples: [Float]) {
        for s in samples {
            window[writeIndex] = s
            writeIndex = (writeIndex + 1) % Self.windowSamples
        }
        filled = min(Self.windowSamples, filled + samples.count)
        samplesSinceUpdate += samples.count

        let updateSamples = Int(updateInterval * AudioCapture.sampleRate)
        guard filled == Self.windowSamples, samplesSinceUpdate >= updateSamples, !busy else { return }
        samplesSinceUpdate = 0

        // Unroll the ring buffer, oldest sample first.
        let ordered = Array(window[writeIndex...] + window[..<writeIndex])
        let rms = sqrt(ordered.reduce(0) { $0 + $1 * $1 } / Float(ordered.count))

        guard rms >= Self.silenceRMS else {
            deliver(nil, rms)
            return
        }

        busy = true
        DispatchQueue.global(qos: .userInitiated).async {
            let result = try? self.analyze(ordered)
            self.queue.async { self.busy = false }
            self.deliver(result, rms)
        }
    }

    private func deliver(_ result: ChordResult?, _ rms: Float) {
        let callback = onResult
        Task { @MainActor in callback?(result, rms) }
    }

    private static func floats(_ array: MLMultiArray) -> [Float] {
        (0..<array.count).map { array[$0].floatValue }
    }
}
