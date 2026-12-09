import XCTest
@testable import ChordDetector

/// Runs the bundled Core ML model on synthetic guitar chords (same voicings as
/// ios/model/test_model.py) and checks it names each one correctly.
final class ChordRecognizerTests: XCTestCase {
    private let voicings: [String: [Double]] = [
        "C major": [48, 52, 55, 60, 64],
        "E major": [40, 47, 52, 56, 59, 64],
        "G major": [43, 47, 50, 55, 59, 67],
        "D major": [50, 57, 62, 66],
        "E minor": [40, 47, 52, 55, 59, 64],
    ]

    private func guitarChord(_ notes: [Double]) -> [Float] {
        let n = ChordRecognizer.windowSamples
        let sr = AudioCapture.sampleRate
        var y = [Double](repeating: 0, count: n)
        for midi in notes {
            let f = 440 * pow(2, (midi - 69) / 12)
            for h in 1...7 where f * Double(h) < sr / 2 {
                let amp = pow(0.6, Double(h - 1))
                for i in 0..<n {
                    let t = Double(i) / sr
                    y[i] += amp * sin(2 * .pi * f * Double(h) * t) * exp(-1.5 * t)
                }
            }
        }
        let peak = y.map(abs).max() ?? 1
        return y.map { Float($0 / peak * 0.1) }
    }

    func testDetectsEachChord() throws {
        let recognizer = try ChordRecognizer()
        for (name, notes) in voicings {
            let result = try recognizer.analyze(guitarChord(notes))
            XCTAssertEqual(result.best.name, name, "ranked: \(result.ranked)")
            XCTAssertGreaterThanOrEqual(result.best.score, 65, "\(name) scored too low")
        }
    }

    func testSilenceIsBelowGate() {
        let silence = [Float](repeating: 0, count: ChordRecognizer.windowSamples)
        let rms = sqrt(silence.reduce(0) { $0 + $1 * $1 } / Float(silence.count))
        XCTAssertLessThan(rms, ChordRecognizer.silenceRMS)
    }
}
