import SwiftUI

/// One probability bar per category, the most likely one highlighted.
struct ResultSection: View {
    let phase: ClassifierViewModel.Phase

    var body: some View {
        switch phase {
        case .idle:
            EmptyView()
        case .classifying:
            ProgressView("Classifying…")
        case .result(let prediction):
            results(prediction)
        case .failed(let message):
            Label(message, systemImage: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
        }
    }

    private func results(_ prediction: Prediction) -> some View {
        let top = prediction.top?.category
        return VStack(alignment: .leading, spacing: 12) {
            ForEach(prediction.scores) { score in
                let isTop = score.category == top
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text(score.category.title)
                        Spacer()
                        Text(score.probability, format: .percent.precision(.fractionLength(1)))
                            .monospacedDigit()
                    }
                    .fontWeight(isTop ? .semibold : .regular)
                    ProgressView(value: score.probability)
                        .tint(isTop ? .accentColor : .secondary)
                }
            }
            Text("The model has untrained weights: these numbers are not meaningful.")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
    }
}

#Preview {
    ResultSection(phase: .result(.preview))
        .padding()
}
