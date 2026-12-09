import SwiftUI
import UIKit

/// UI state. Owns the mic capture and the recognizer.
@MainActor
final class DetectorViewModel: ObservableObject {
    /// Same as CHORD_THRESHOLD in main.py.
    static let threshold: Float = 65

    enum Status: Equatable {
        case idle
        case listening
        case permissionDenied
        case error(String)
    }

    @Published var status: Status = .idle
    @Published var result: ChordResult?
    @Published var level: Float = 0   // 0...1

    private let capture = AudioCapture()
    private var recognizer: ChordRecognizer?

    var isRunning: Bool { status == .listening }

    func toggle() {
        if isRunning { stop() } else { Task { await start() } }
    }

    func start() async {
        guard await AudioCapture.requestPermission() else {
            status = .permissionDenied
            return
        }
        do {
            let recognizer = try self.recognizer ?? ChordRecognizer()
            self.recognizer = recognizer
            recognizer.reset()
            recognizer.onResult = { [weak self] result, rms in
                self?.result = result
                self?.level = Self.meter(rms)
            }
            capture.onSamples = { [weak recognizer] samples in
                recognizer?.append(samples)
            }
            try capture.start()
            status = .listening
        } catch {
            status = .error(error.localizedDescription)
        }
    }

    func stop() {
        capture.stop()
        status = .idle
        level = 0
    }

    /// Map roughly -60 dB...0 dB onto 0...1.
    private static func meter(_ rms: Float) -> Float {
        let db = 20 * log10(max(rms, 1e-6))
        return min(max((db + 60) / 60, 0), 1)
    }
}

struct ContentView: View {
    @StateObject private var model = DetectorViewModel()

    var body: some View {
        VStack(spacing: 24) {
            Text("Chord Detector")
                .font(.headline)
                .foregroundStyle(.secondary)

            chordDisplay
                .frame(maxHeight: .infinity)

            if let result = model.result {
                ScoreBars(ranked: result.ranked, threshold: DetectorViewModel.threshold)
            }

            ProgressView(value: Double(model.level))
                .tint(.green)

            statusText

            Button(action: model.toggle) {
                Label(model.isRunning ? "Stop" : "Start listening",
                      systemImage: model.isRunning ? "stop.fill" : "mic.fill")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
        }
        .padding()
    }

    @ViewBuilder private var chordDisplay: some View {
        if model.isRunning, let best = model.result?.best {
            VStack(spacing: 8) {
                Text(best.score >= DetectorViewModel.threshold ? best.name : "?")
                    .font(.system(size: 64, weight: .bold, design: .rounded))
                Text(best.score >= DetectorViewModel.threshold
                     ? String(format: "%.0f%%", best.score)
                     : String(format: "closest: %@ (%.0f%%)", best.name, best.score))
                    .font(.title3)
                    .foregroundStyle(.secondary)
            }
        } else if model.isRunning {
            Text("Play a chord…")
                .font(.title)
                .foregroundStyle(.secondary)
        } else {
            Image(systemName: "guitars")
                .font(.system(size: 64))
                .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder private var statusText: some View {
        switch model.status {
        case .idle, .listening:
            EmptyView()
        case .permissionDenied:
            VStack(spacing: 8) {
                Text("Microphone access is off. Turn it on in Settings to detect chords.")
                    .multilineTextAlignment(.center)
                Button("Open Settings") {
                    if let url = URL(string: UIApplication.openSettingsURLString) {
                        UIApplication.shared.open(url)
                    }
                }
            }
            .font(.footnote)
        case .error(let message):
            Text(message)
                .font(.footnote)
                .foregroundStyle(.red)
        }
    }
}

struct ScoreBars: View {
    let ranked: [(name: String, score: Float)]
    let threshold: Float

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(ranked, id: \.name) { item in
                HStack {
                    Text(item.name)
                        .font(.callout.monospaced())
                        .frame(width: 90, alignment: .leading)
                    GeometryReader { geo in
                        Capsule()
                            .fill(item.score >= threshold ? Color.accentColor : Color.gray.opacity(0.4))
                            .frame(width: geo.size.width * CGFloat(item.score / 100))
                    }
                    .frame(height: 10)
                    Text(String(format: "%3.0f", item.score))
                        .font(.callout.monospacedDigit())
                        .frame(width: 34, alignment: .trailing)
                }
            }
        }
    }
}

#Preview {
    ContentView()
}
