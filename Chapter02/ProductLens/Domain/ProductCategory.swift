/// The four product categories the model knows about.
///
/// The raw values are the class indices from the model contract
/// (Chapter01/contracts/ImageClassifier.contract.txt), so index `i` of
/// the logits maps to `ProductCategory(rawValue: i)`.
enum ProductCategory: Int, CaseIterable, Sendable {
    case shoe = 0
    case bag = 1
    case watch = 2
    case glasses = 3

    var title: String {
        switch self {
        case .shoe: "Shoe"
        case .bag: "Bag"
        case .watch: "Watch"
        case .glasses: "Glasses"
        }
    }
}
