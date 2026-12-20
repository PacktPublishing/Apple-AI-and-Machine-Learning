import CoreGraphics

/// A classifier for SwiftUI previews: no model, no Core AI.
struct PreviewClassifier: ImageClassifying {
    var prepareError: (any Error)?
    var prediction = Prediction.preview

    func prepare() async throws {
        if let prepareError {
            throw prepareError
        }
    }

    func classify(_ image: CGImage) async throws -> Prediction {
        try await Task.sleep(for: .milliseconds(300))
        return prediction
    }

    func releaseResources() async {}
}

extension Prediction {
    static let preview = Prediction(scores: [
        Score(category: .shoe, probability: 0.08),
        Score(category: .bag, probability: 0.12),
        Score(category: .watch, probability: 0.71),
        Score(category: .glasses, probability: 0.09),
    ])
}
