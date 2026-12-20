import Foundation

/// Errors raised while preparing an input, running the model, or reading
/// its output.
enum InferenceError: Error, LocalizedError {
    case invalidImage
    case missingOutput(name: String)
    case unexpectedOutput(String)

    var errorDescription: String? {
        switch self {
        case .invalidImage:
            "The photo could not be converted into a model input."
        case .missingOutput(let name):
            "The model did not return the output \"\(name)\"."
        case .unexpectedOutput(let details):
            "The model returned an unexpected output: \(details)."
        }
    }
}
