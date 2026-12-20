#if canImport(CoreAI)
import CoreAI

/// The model contract from Chapter01/contracts/ImageClassifier.contract.txt.
///
/// Every name, shape, and type the app relies on is written once, here.
enum ImageClassifierContract {
    /// The asset name in the app bundle: ImageClassifier.aimodel.
    static let modelName = "ImageClassifier"
    static let functionName = "main"

    /// float32 [1, 3, 128, 128], RGB, NCHW, values in [0, 1].
    /// Mean/std normalization happens inside the model.
    static let inputName = "image"
    static let imageSize = 128
    static let inputShape = [1, 3, imageSize, imageSize]

    /// float32 [1, 4], raw scores: apply softmax.
    static let outputName = "logits"
    static let outputShape = [1, ProductCategory.allCases.count]

    static let scalarType = NDArray.ScalarType.float32
}
#endif
