# Product Lens architecture

Product Lens has three layers and one composition root. Only `Inference/`
knows about Core AI.

```
App/            ProductLensApp           picks the concrete classifier
                       │
Presentation/   ContentView ── ClassifierViewModel (@MainActor @Observable)
                ImageCard, ModelStatusBadge,     │
                ResultSection, PhotoDecoder,     │ any ImageClassifying
                PreviewClassifier                │
Domain/         ImageClassifying, Prediction, ProductCategory
                                                 │
Inference/      InferenceService (actor) ── ModelLoader
   (CoreAI)          │                      ImageInputProcessor
                     │                      LogitsOutputProcessor
                     └── ImageClassifierContract, InferenceError
```

## Layers

**Domain** holds the types every layer shares, with no framework other than
CoreGraphics. `ProductCategory` raw values are the contract's class indices.
`Prediction` is `Sendable` so it can leave the inference actor.
`ImageClassifying` is the only thing the view model depends on:
`prepare()`, `classify(_: CGImage) -> Prediction`, `releaseResources()`.

**Inference** turns the contract sheet from Chapter 1 into code.

| Type | Role |
|------|------|
| `ImageClassifierContract` | Names, shapes, and scalar type from `ImageClassifier.contract.txt` |
| `ModelLoader` | Finds `ImageClassifier.aimodel` in the bundle, `AIModel(contentsOf:options:)` with `SpecializationOptions.default`, `loadFunction(named: "main")`, checks the input descriptor; `isSpecialized()` asks `AIModelCache.default` |
| `ImageInputProcessor` | Center crop and resize to 128 x 128 in one `CGContext` draw (8-bit sRGB, `noneSkipLast`), then interleaved RGBA to planar NCHW floats in [0, 1], `NDArray(scalars:shape:)` |
| `LogitsOutputProcessor` | Checks shape and type, reads `view(as: Float.self).contiguousElements`, stable softmax, index to `ProductCategory` |
| `InferenceService` | Actor; one shared load, `function.run(inputs:)`, `outputs.remove("logits")?.ndArray` |

Mean/std normalization is inside the model, so the app only scales to [0, 1].

**Presentation** never sees a Core AI type. `ClassifierViewModel` exposes a
`ModelStatus` (not loaded, loading, ready, failed) and a `Phase` (idle,
classifying, result, failed). Errors from the inference layer reach it
unchanged and are shown with their `localizedDescription`.

**App** is the composition root. It creates one `InferenceService` for the
whole app. In the iOS Simulator, where Core AI does not exist, it uses
`PreviewClassifier` set to fail with `ModelLoadingError.coreAIUnavailable`.

## Data flow

1. Launch: `ContentView.task` calls `loadModel()`, which calls `prepare()`.
   The badge goes from "Loading ImageClassifier…" to "ImageClassifier ready",
   or shows the `ModelLoadingError` message.
2. A photo is picked: `PhotosPickerItem` → `Data` → `PhotoDecoder.decode`,
   an ImageIO thumbnail of at most 1024 px with the EXIF orientation applied.
3. Classify: `CGImage` → `ImageInputProcessor` → `NDArray [1, 3, 128, 128]`
   → `run` → `logits [1, 4]` → `LogitsOutputProcessor` → `Prediction`.

## Concurrency and memory

- **Isolation is explicit.** The target's default isolation is `nonisolated`;
  `ClassifierViewModel` is `@MainActor`, `InferenceService` is an actor, and
  `PhotoDecoder.decode` is `@concurrent` so decoding leaves the main actor.
- **One load.** `InferenceService` stores a `Task<InferenceFunction, any Error>`.
  Concurrent callers await the same task. A failed task is cleared so the
  next call can retry.
- **Stale requests.** A new classification or a new photo cancels the
  previous classification task. `InferenceService` calls
  `Task.checkCancellation()` before `run`. `run(inputs:)` itself does not stop
  when its task is cancelled, so the view model also drops any result that
  arrives after cancellation.
- **Memory warnings.** On `UIApplication.didReceiveMemoryWarningNotification`
  the view model calls `releaseResources()`, which drops the loaded function.
  The status goes back to "not loaded" and the next classification loads the
  model again, from the specialization cache.
