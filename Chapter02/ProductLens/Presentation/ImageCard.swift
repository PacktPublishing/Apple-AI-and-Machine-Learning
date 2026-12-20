import PhotosUI
import SwiftUI

/// The selected photo, and the button that picks it.
struct ImageCard: View {
    let image: CGImage?
    let onSelect: (PhotosPickerItem?) async -> Void

    @State private var item: PhotosPickerItem?

    var body: some View {
        VStack(spacing: 12) {
            preview
                .frame(maxWidth: .infinity)
                .frame(height: 280)
                .background(.quaternary, in: .rect(cornerRadius: 16))
                .clipShape(.rect(cornerRadius: 16))

            PhotosPicker(selection: $item, matching: .images) {
                Label(image == nil ? "Choose a photo" : "Choose another photo",
                      systemImage: "photo.on.rectangle")
            }
            .buttonStyle(.bordered)
        }
        .task(id: item) {
            guard let item else { return }
            await onSelect(item)
        }
    }

    @ViewBuilder
    private var preview: some View {
        if let image {
            Image(decorative: image, scale: 1)
                .resizable()
                .scaledToFill()
        } else {
            ContentUnavailableView("No photo", systemImage: "photo",
                                   description: Text("Pick a shoe, bag, watch, or pair of glasses."))
        }
    }
}

#Preview {
    ImageCard(image: nil) { _ in }
        .padding()
}
