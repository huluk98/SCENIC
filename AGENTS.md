# SCENIC Agent Notes

SCENIC is a consolidated research repository. Keep edits scoped to code that supports the encoder-decoder, decoder-only, or encoder-only tracks.

Do not add checkpoints, ONNX files, generated logs, cache folders, `.pt`, `.bin`, `.safetensors`, `.npy`, or bulky results. Keep reproducibility metadata in `docs/` and small fixtures in `examples/data/`.

Use the top-level wrappers in `scripts/` for user-facing commands, and keep architecture-specific preserved code under `scenic/architectures/`.
