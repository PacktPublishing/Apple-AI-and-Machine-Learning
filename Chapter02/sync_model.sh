#!/bin/sh
# Copies the model produced in Chapter 1 into the app's resources.
# Run Chapter01's `python convert.py --out build` first.
set -eu
cd "$(dirname "$0")"

BUILD=../Chapter01/build
SOURCE=$BUILD/ImageClassifier.aimodel
DEST=ProductLens/Resources
TESTS=ProductLensTests/Resources

if [ ! -e "$SOURCE" ]; then
    echo "error: $SOURCE not found." >&2
    echo "Run 'python convert.py --out build' in Chapter01 first." >&2
    exit 1
fi

mkdir -p "$DEST"
rm -rf "$DEST/ImageClassifier.aimodel"
cp -R "$SOURCE" "$DEST/"
echo "Copied ImageClassifier.aimodel to $DEST/"

# Reference outputs for the optional replay test
if [ -e "$BUILD/ImageClassifier.references.json" ]; then
    mkdir -p "$TESTS"
    cp "$BUILD/ImageClassifier.references.json" "$TESTS/"
    echo "Copied ImageClassifier.references.json to $TESTS/"
fi
