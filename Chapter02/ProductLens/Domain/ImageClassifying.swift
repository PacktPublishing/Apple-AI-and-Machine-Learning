import CoreGraphics

/// What the presentation layer needs from a classifier.
///
/// The app uses `InferenceService` (Core AI); previews use
/// `PreviewClassifier`. Neither the protocol nor its callers mention a
/// Core AI type.
protocol ImageClassifying: Sendable {
    /// Loads the model so that the first classification is fast.
    func prepare() async throws

    /// Classifies one image.
    func classify(_ image: CGImage) async throws -> Prediction

    /// Drops the loaded model. The next call loads it again.
    func releaseResources() async
}
