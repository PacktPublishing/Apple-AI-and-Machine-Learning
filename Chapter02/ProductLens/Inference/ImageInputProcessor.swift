#if canImport(CoreAI)
import CoreAI
import CoreGraphics

/// Turns a photo into the model input: center crop, resize to 128 x 128,
/// then planar RGB floats in [0, 1] with shape [1, 3, 128, 128].
struct ImageInputProcessor {
    let size = ImageClassifierContract.imageSize

    func makeInput(from image: CGImage) throws(InferenceError) -> NDArray {
        let rgba = try render(image)
        return NDArray(scalars: planarFloats(fromRGBA: rgba),
                       shape: ImageClassifierContract.inputShape)
    }

    /// Center crop and resize in one draw: the image is scaled so that its
    /// short side fills the context, and the overflow is clipped.
    /// The result is interleaved RGBA, 8 bits per channel, in sRGB.
    func render(_ image: CGImage) throws(InferenceError) -> [UInt8] {
        let side = CGFloat(min(image.width, image.height))
        guard side > 0, let sRGB = CGColorSpace(name: CGColorSpace.sRGB) else {
            throw .invalidImage
        }
        let scale = CGFloat(size) / side
        let width = CGFloat(image.width) * scale
        let height = CGFloat(image.height) * scale
        let rect = CGRect(x: (CGFloat(size) - width) / 2,
                          y: (CGFloat(size) - height) / 2,
                          width: width, height: height)

        var pixels = [UInt8](repeating: 0, count: size * size * 4)
        let drawn = pixels.withUnsafeMutableBytes { buffer in
            guard let context = CGContext(
                data: buffer.baseAddress,
                width: size, height: size,
                bitsPerComponent: 8, bytesPerRow: size * 4,
                space: sRGB,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            ) else { return false }
            context.interpolationQuality = .high
            context.draw(image, in: rect)
            return true
        }
        guard drawn else { throw .invalidImage }
        return pixels
    }

    /// Interleaved RGBA (HWC) to planar RGB (CHW), dropping alpha.
    func planarFloats(fromRGBA rgba: [UInt8]) -> [Float] {
        let plane = size * size
        var planar = [Float](repeating: 0, count: 3 * plane)
        for pixel in 0..<plane {
            planar[pixel] = Float(rgba[4 * pixel]) / 255
            planar[plane + pixel] = Float(rgba[4 * pixel + 1]) / 255
            planar[2 * plane + pixel] = Float(rgba[4 * pixel + 2]) / 255
        }
        return planar
    }
}
#endif
