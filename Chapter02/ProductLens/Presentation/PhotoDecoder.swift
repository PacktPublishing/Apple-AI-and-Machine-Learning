import Foundation
import ImageIO

/// Decodes the bytes of a picked photo into a CGImage.
enum PhotoDecoder {
    enum DecodingError: Error, LocalizedError {
        case unreadableImage

        var errorDescription: String? {
            "This photo could not be read."
        }
    }

    /// Decodes a thumbnail no larger than `maxPixelSize` on its long side,
    /// with the EXIF orientation applied. `@concurrent` keeps the decoding
    /// off the main actor.
    @concurrent
    static func decode(_ data: Data, maxPixelSize: Int = 1024) async throws -> CGImage {
        let sourceOptions = [kCGImageSourceShouldCache: false] as CFDictionary
        guard let source = CGImageSourceCreateWithData(data as CFData, sourceOptions) else {
            throw DecodingError.unreadableImage
        }
        let thumbnailOptions = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
        ] as CFDictionary
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbnailOptions) else {
            throw DecodingError.unreadableImage
        }
        return image
    }
}
