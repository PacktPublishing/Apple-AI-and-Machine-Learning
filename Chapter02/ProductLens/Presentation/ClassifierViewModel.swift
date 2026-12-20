import CoreGraphics
import Observation
import PhotosUI
import SwiftUI

/// The state of the screen. It only knows `ImageClassifying`, never Core AI.
@MainActor
@Observable
final class ClassifierViewModel {
    enum ModelStatus: Equatable {
        case notLoaded
        case loading
        case ready
        case failed(String)
    }

    enum Phase: Equatable {
        case idle
        case classifying
        case result(Prediction)
        case failed(String)
    }

    private(set) var modelStatus = ModelStatus.notLoaded
    private(set) var phase = Phase.idle
    private(set) var image: CGImage?

    /// A released model (`.notLoaded`) loads again on the next classification.
    var canClassify: Bool {
        image != nil && phase != .classifying
            && (modelStatus == .ready || modelStatus == .notLoaded)
    }

    private let classifier: any ImageClassifying
    private var classification: Task<Void, Never>?

    init(classifier: any ImageClassifying) {
        self.classifier = classifier
    }

    func loadModel() async {
        modelStatus = .loading
        do {
            try await classifier.prepare()
            modelStatus = .ready
        } catch {
            modelStatus = .failed(error.localizedDescription)
        }
    }

    func loadPhoto(from item: PhotosPickerItem?) async {
        cancelClassification()
        phase = .idle
        guard let item else {
            image = nil
            return
        }
        do {
            guard let data = try await item.loadTransferable(type: Data.self) else {
                throw PhotoDecoder.DecodingError.unreadableImage
            }
            image = try await PhotoDecoder.decode(data)
        } catch {
            image = nil
            phase = .failed(error.localizedDescription)
        }
    }

    /// Starts a classification and cancels the previous one, so a stale
    /// result never replaces a newer one.
    func classify() {
        guard let image else { return }
        cancelClassification()
        phase = .classifying
        classification = Task {
            do {
                let prediction = try await classifier.classify(image)
                guard !Task.isCancelled else { return }
                modelStatus = .ready
                phase = .result(prediction)
            } catch is CancellationError {
                return
            } catch {
                guard !Task.isCancelled else { return }
                phase = .failed(error.localizedDescription)
            }
        }
    }

    /// Called on a memory warning. The model loads again on next use.
    func releaseResources() async {
        cancelClassification()
        if phase == .classifying {
            phase = .idle
        }
        await classifier.releaseResources()
        if modelStatus == .ready {
            modelStatus = .notLoaded
        }
    }

    private func cancelClassification() {
        classification?.cancel()
        classification = nil
    }
}
