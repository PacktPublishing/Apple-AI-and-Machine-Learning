import SwiftUI

/// The composition root: the only place that picks concrete types.
/// One `InferenceService` serves the whole app.
@main
struct ProductLensApp: App {
    @State private var viewModel = ClassifierViewModel(classifier: makeClassifier())

    var body: some Scene {
        WindowGroup {
            ContentView(viewModel: viewModel)
        }
    }

    private static func makeClassifier() -> any ImageClassifying {
        #if canImport(CoreAI)
        InferenceService()
        #else
        // The iOS Simulator SDK has no Core AI: the app runs, and says so.
        PreviewClassifier(prepareError: ModelLoadingError.coreAIUnavailable)
        #endif
    }
}
