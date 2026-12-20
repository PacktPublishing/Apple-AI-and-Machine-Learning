import Foundation
import Testing
@testable import ProductLens
#if canImport(CoreAI)
import CoreAI
#endif

struct ProductCategoryTests {
    @Test func rawValuesMatchTheContract() {
        // Contract: 0 = shoe, 1 = bag, 2 = watch, 3 = glasses
        #expect(ProductCategory.allCases.map(\.rawValue) == [0, 1, 2, 3])
        #expect(ProductCategory(rawValue: 2) == .watch)
        #expect(ProductCategory(rawValue: 4) == nil)
    }
}

#if canImport(CoreAI)
// Core AI is not in the iOS Simulator SDK: run these tests on a device.
struct LogitsOutputProcessorTests {
    @Test func softmaxSumsToOneAndKeepsOrder() {
        let probabilities = LogitsOutputProcessor.softmax([1, 2, 3, 4])
        #expect(abs(probabilities.reduce(0, +) - 1) < 1e-6)
        #expect(probabilities == probabilities.sorted())
    }

    @Test func softmaxIsStableForLargeLogits() {
        let probabilities = LogitsOutputProcessor.softmax([1000, 1000, -1000, 0])
        #expect(probabilities.allSatisfy { $0.isFinite })
        #expect(abs(probabilities[0] - 0.5) < 1e-6)
    }

    @Test func mapsIndicesToCategories() throws {
        let logits = NDArray(scalars: [Float(0), 0, 5, 0], shape: [1, 4])
        let prediction = try LogitsOutputProcessor().prediction(from: logits)
        #expect(prediction.scores.map(\.category) == ProductCategory.allCases)
        #expect(prediction.top?.category == .watch)
    }
}

/// Replays Chapter01/build/ImageClassifier.references.json, which
/// sync_model.sh copies next to this file.
struct ReferenceReplayTests {
    struct Tensor: Decodable { let shape: [Int]; let data: [Float] }
    struct Reference: Decodable { let image: Tensor; let logits: Tensor; let argmax: Int }

    @Test func matchesPyTorchWithinTolerance() async throws {
        let bundle = Bundle(for: BundleToken.self)
        let url = try #require(bundle.url(forResource: "ImageClassifier.references", withExtension: "json"),
                               "Run sync_model.sh to copy the references")
        let references = try JSONDecoder().decode([Reference].self, from: Data(contentsOf: url))
        let function = try await ModelLoader().load()
        let output = LogitsOutputProcessor()

        for reference in references {
            let input = NDArray(scalars: reference.image.data, shape: reference.image.shape)
            var outputs = try await function.run(inputs: [ImageClassifierContract.inputName: input])
            guard let logits = outputs.remove(ImageClassifierContract.outputName)?.ndArray else {
                Issue.record("Missing logits output")
                return
            }
            let scores = try output.scores(in: logits)
            let maxDiff = zip(scores, reference.logits.data).map { abs($0 - $1) }.max() ?? .infinity
            #expect(maxDiff < 1e-3)
            #expect(scores.indices.max { scores[$0] < scores[$1] } == reference.argmax)
        }
    }

    private final class BundleToken {}
}
#endif
