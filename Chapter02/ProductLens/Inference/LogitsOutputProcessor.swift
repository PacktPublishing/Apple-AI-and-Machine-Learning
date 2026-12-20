#if canImport(CoreAI)
import CoreAI
import Foundation

/// Turns the logits output into a `Prediction`.
struct LogitsOutputProcessor {
    func prediction(from logits: NDArray) throws(InferenceError) -> Prediction {
        guard logits.scalarType == ImageClassifierContract.scalarType,
              logits.shape == ImageClassifierContract.outputShape else {
            throw .unexpectedOutput("\(logits.scalarType) \(logits.shape)")
        }
        let probabilities = Self.softmax(try scores(in: logits))
        let scores = probabilities.enumerated().compactMap { index, probability in
            ProductCategory(rawValue: index).map {
                Prediction.Score(category: $0, probability: probability)
            }
        }
        return Prediction(scores: scores)
    }

    /// Copies the raw scores out of the array.
    func scores(in logits: NDArray) throws(InferenceError) -> [Float] {
        let view = logits.view(as: Float.self)
        guard let elements = view.contiguousElements else {
            throw .unexpectedOutput("non-contiguous logits")
        }
        var scores: [Float] = []
        scores.reserveCapacity(elements.count)
        for index in elements.indices {
            scores.append(elements[index])
        }
        return scores
    }

    /// Numerically stable softmax: subtracting the largest score keeps
    /// every exponent at or below zero.
    static func softmax(_ logits: [Float]) -> [Float] {
        guard let largest = logits.max() else { return [] }
        let exponentials = logits.map { exp($0 - largest) }
        let sum = exponentials.reduce(0, +)
        return exponentials.map { $0 / sum }
    }
}
#endif
