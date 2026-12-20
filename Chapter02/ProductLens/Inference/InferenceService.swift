#if canImport(CoreAI)
import CoreAI
import CoreGraphics

/// The only type the rest of the app talks to. It owns the loaded model,
/// shares a single load between concurrent callers, and runs inference.
actor InferenceService: ImageClassifying {
    private let loader = ModelLoader()
    private let inputProcessor = ImageInputProcessor()
    private let outputProcessor = LogitsOutputProcessor()

    /// The one load in flight or done. Cleared on failure so the next
    /// call can try again, and by `releaseResources()`.
    private var loadTask: Task<InferenceFunction, any Error>?

    func prepare() async throws {
        _ = try await function()
    }

    func classify(_ image: CGImage) async throws -> Prediction {
        let function = try await function()
        let input = try inputProcessor.makeInput(from: image)

        try Task.checkCancellation()
        var outputs = try await function.run(inputs: [ImageClassifierContract.inputName: input])

        let name = ImageClassifierContract.outputName
        guard let logits = outputs.remove(name)?.ndArray else {
            throw InferenceError.missingOutput(name: name)
        }
        return try outputProcessor.prediction(from: logits)
    }

    func releaseResources() {
        loadTask = nil
    }

    private func function() async throws -> InferenceFunction {
        if let loadTask {
            return try await loadTask.value
        }
        let task = Task { try await loader.load() }
        loadTask = task
        do {
            return try await task.value
        } catch {
            if loadTask == task {
                loadTask = nil
            }
            throw error
        }
    }
}
#endif
