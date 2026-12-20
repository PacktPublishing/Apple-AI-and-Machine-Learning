# Chapter 2 – Integrating Core AI Models into Swift Applications

This folder contains the code for Chapter 2. Product Lens is a small SwiftUI
app that loads the `ImageClassifier.aimodel` produced in Chapter 1, lets you
pick a product photo, and shows one probability per category (shoe, bag,
watch, glasses).

The model from Chapter 1 has random weights, so its predictions are not
meaningful. The chapter is about the integration, not the accuracy.

## Requirements

- Xcode 27 or later, with the Metal Toolchain component installed
  (Xcode needs it to package `.aimodel` assets):
  `xcodebuild -downloadComponent MetalToolchain`
- An iOS 27 device. Core AI is not part of the iOS Simulator SDK: in the
  Simulator, the app builds and runs but reports that Core AI is unavailable.
- The Chapter 1 model, generated with `python convert.py --out build` in
  `Chapter01` (see the Chapter 1 README for its Python setup)

## Setup

Run every command from this `Chapter02` folder.

First, generate the model in Chapter 1 (once):

```bash
(cd ../Chapter01 && source .venv/bin/activate && python convert.py --out build && python validate.py)
```

Then bring it into the app, using either option:

- **With the script**

  ```bash
  ./sync_model.sh
  ```

  `sync_model.sh` copies `ImageClassifier.aimodel` into `ProductLens/Resources/`
  and, for the optional tests, `ImageClassifier.references.json` into
  `ProductLensTests/Resources/`.

- **By hand.** Copy `../Chapter01/build/ImageClassifier.aimodel` into
  `ProductLens/Resources/`, in Finder or by dragging it onto the `Resources`
  folder in Xcode. For the optional tests, also copy
  `../Chapter01/build/ImageClassifier.references.json` into
  `ProductLensTests/Resources/`.

Both files are generated and are not committed. Because the app uses a
file-system synchronized folder, the model needs no project edit: Xcode picks
it up on the next build.

Then open `ProductLens.xcodeproj`, choose your team under Signing &
Capabilities, and select your device.

## Contents

| Path | Section of the chapter |
|------|------------------------|
| `ProductLens.xcodeproj` | Setting up the project |
| `sync_model.sh` | Bringing the model into the app |
| `ProductLens/Inference/ImageClassifierContract.swift` | Turning the contract sheet into code |
| `ProductLens/Inference/ModelLoader.swift` | Loading and validating the model |
| `ProductLens/Inference/ImageInputProcessor.swift` | Preparing the input |
| `ProductLens/Inference/LogitsOutputProcessor.swift` | Reading the output |
| `ProductLens/Inference/InferenceError.swift` | Reading the output |
| `ProductLens/Inference/InferenceService.swift` | Running inference; sharing a single load |
| `ProductLens/Domain/` | Keeping Core AI out of the views |
| `ProductLens/Presentation/ClassifierViewModel.swift` | Connecting the model to the interface; cancelling stale requests |
| `ProductLens/Presentation/PhotoDecoder.swift` | Decoding photos off the main actor |
| `ProductLens/Presentation/ContentView.swift`, `ImageCard.swift`, `ModelStatusBadge.swift`, `ResultSection.swift` | Building the interface |
| `ProductLens/Presentation/PreviewClassifier.swift` | Previews without the model |
| `ProductLens/App/ProductLensApp.swift` | The composition root; releasing memory |
| `ProductLensTests/` | Optional: testing softmax, the class mapping, and parity with PyTorch |
| `ARCHITECTURE.md` | Layers, data flow, and concurrency |

## Running

```bash
# Build for a device, without signing
xcodebuild -project ProductLens.xcodeproj -scheme ProductLens \
  -destination 'generic/platform=iOS' CODE_SIGNING_ALLOWED=NO build

# Run the tests on a connected device (the Core AI tests need a device)
xcodebuild -project ProductLens.xcodeproj -scheme ProductLens \
  -destination 'platform=iOS,name=<your device>' test
```

On the device, the app shows "ImageClassifier ready" once the model has
loaded. Pick a photo and tap Classify: four bars appear, the top one
highlighted, and the probabilities add up to 100%. Without `sync_model.sh`,
the app still launches and shows why the model is missing.

The first launch on a device specializes the model for that device, which
takes longer; later launches load the specialized copy from the Core AI cache.

## Project settings

- One app target, iOS 27.0 deployment target, no third-party dependencies
- Swift 6 language mode, default actor isolation `nonisolated` (every
  `@MainActor` in the code is written out), approachable concurrency on
- `ProductLens/` is a file-system synchronized folder
- Only the files in `Inference/` import Core AI, each inside
  `#if canImport(CoreAI)` so that the Simulator build and SwiftUI previews work
