import SwiftUI
import UIKit

/// The single screen: model status, photo, Classify button, results.
struct ContentView: View {
    let viewModel: ClassifierViewModel

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 24) {
                    ModelStatusBadge(status: viewModel.modelStatus)

                    ImageCard(image: viewModel.image) { item in
                        await viewModel.loadPhoto(from: item)
                    }

                    Button("Classify", systemImage: "sparkle.magnifyingglass") {
                        viewModel.classify()
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(!viewModel.canClassify)

                    ResultSection(phase: viewModel.phase)
                }
                .padding()
            }
            .navigationTitle("Product Lens")
        }
        .task {
            await viewModel.loadModel()
        }
        .onReceive(NotificationCenter.default.publisher(
            for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
            Task { await viewModel.releaseResources() }
        }
    }
}

#Preview("Ready") {
    ContentView(viewModel: ClassifierViewModel(classifier: PreviewClassifier()))
}

#Preview("Missing model") {
    ContentView(viewModel: ClassifierViewModel(classifier: PreviewClassifier(
        prepareError: ModelLoadingError.assetNotFound(name: "ImageClassifier"))))
}
