import SwiftUI

/// Shows whether the model is ready.
struct ModelStatusBadge: View {
    let status: ClassifierViewModel.ModelStatus

    var body: some View {
        Label {
            Text(title)
        } icon: {
            if status == .loading {
                ProgressView()
            } else {
                Image(systemName: symbol)
            }
        }
        .font(.subheadline)
        .foregroundStyle(color)
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(color.opacity(0.12), in: .rect(cornerRadius: 12))
    }

    private var title: String {
        switch status {
        case .notLoaded: "ImageClassifier not loaded"
        case .loading: "Loading ImageClassifier…"
        case .ready: "ImageClassifier ready"
        case .failed(let message): message
        }
    }

    private var symbol: String {
        switch status {
        case .notLoaded: "moon.zzz"
        case .loading: "hourglass"
        case .ready: "checkmark.circle.fill"
        case .failed: "exclamationmark.triangle.fill"
        }
    }

    private var color: Color {
        switch status {
        case .notLoaded, .loading: .secondary
        case .ready: .green
        case .failed: .red
        }
    }
}

#Preview {
    VStack(spacing: 12) {
        ModelStatusBadge(status: .notLoaded)
        ModelStatusBadge(status: .loading)
        ModelStatusBadge(status: .ready)
        ModelStatusBadge(status: .failed(
            ModelLoadingError.assetNotFound(name: "ImageClassifier").localizedDescription))
    }
    .padding()
}
