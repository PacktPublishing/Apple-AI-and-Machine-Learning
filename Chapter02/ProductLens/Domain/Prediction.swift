/// The result of one classification: one probability per category.
struct Prediction: Sendable, Equatable {
    struct Score: Sendable, Equatable, Identifiable {
        let category: ProductCategory
        let probability: Float

        var id: ProductCategory { category }
    }

    /// One score per category, in contract order.
    let scores: [Score]

    /// The most likely category.
    var top: Score? {
        scores.max { $0.probability < $1.probability }
    }
}
