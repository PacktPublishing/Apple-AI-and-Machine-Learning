import Foundation
import os
#if canImport(CoreAI)
import CoreAI
#endif

/// Errors raised while locating, loading, or validating the model.
enum ModelLoadingError: Error, LocalizedError {
    case assetNotFound(name: String)
    case functionNotFound(name: String)
    case contractMismatch(String)
    case coreAIUnavailable

    var errorDescription: String? {
        switch self {
        case .assetNotFound(let name):
            "\(name).aimodel is not in the app bundle. Run sync_model.sh, then build again."
        case .functionNotFound(let name):
            "The model has no function named \"\(name)\"."
        case .contractMismatch(let details):
            "The model does not match its contract: \(details)."
        case .coreAIUnavailable:
            "Core AI is not available on this platform. Run Product Lens on an iOS 27 device."
        }
    }
}

#if canImport(CoreAI)
/// Finds ImageClassifier.aimodel in the bundle, loads it, and checks it
/// against `ImageClassifierContract`.
struct ModelLoader {
    let options = SpecializationOptions.default
    private let logger = Logger(subsystem: "ProductLens", category: "ModelLoader")

    /// Xcode compiles the .aimodel in Compile Sources into a
    /// ImageClassifier.aimodel at the root of the app bundle.
    func assetURL() throws(ModelLoadingError) -> URL {
        let name = ImageClassifierContract.modelName
        guard let url = Bundle.main.url(forResource: name, withExtension: "aimodel") else {
            throw .assetNotFound(name: name)
        }
        return url
    }

    /// Whether a specialized copy of the model is already in the cache.
    /// The first load on a device specializes the model, which takes longer.
    func isSpecialized() throws -> Bool {
        try AIModelCache.default.model(for: assetURL(), options: options) != nil
    }

    func load() async throws -> InferenceFunction {
        let url = try assetURL()
        let cached = (try? isSpecialized()) ?? false
        logger.info("Loading \(url.lastPathComponent), specialized copy in cache: \(cached)")

        let model = try await AIModel(contentsOf: url, options: options)
        // loadFunction(named:) throws on failure and returns nil for an unknown name.
        guard let function = try model.loadFunction(named: ImageClassifierContract.functionName) else {
            throw ModelLoadingError.functionNotFound(name: ImageClassifierContract.functionName)
        }
        try validate(function.descriptor)
        return function
    }

    private func validate(_ descriptor: InferenceFunctionDescriptor) throws(ModelLoadingError) {
        let name = ImageClassifierContract.inputName
        guard case .ndArray(let input)? = descriptor.inputDescriptor(of: name) else {
            throw .contractMismatch("no NDArray input named \"\(name)\"")
        }
        guard input.scalarType == ImageClassifierContract.scalarType,
              input.shape == ImageClassifierContract.inputShape else {
            throw .contractMismatch("input \"\(name)\" is \(input.scalarType) \(input.shape)")
        }
    }
}
#endif
