# Consolidation Report

## Files Kept

- `scenic/architectures/encoder_decoder/`: encoder-decoder SFT, legacy evaluation, pruning/evaluation, ONNX precision, and result aggregation helpers from `scenic-ED`.
- `scenic/architectures/decoder_only/`: decoder package modules, SFT, legacy evaluation, pruning, ONNX export, tokenizer/data/model utilities from `Decoder-Chinese-SLM`.
- `scenic/architectures/encoder_only/`: encoder package modules, SCENIC SFT, legacy evaluation, pruning, ONNX export, sparsity utilities from `Encoder-Chinese-SLM`.
- `scenic/evaluation/`: new standardized EM@1/EM@5, JSONL/JSON/CSV output, aggregation, and LaTeX table utilities.
- `scripts/`: top-level train/evaluate/prune/deploy/table/data wrappers.
- `configs/`: architecture-specific configs grouped under `encoder_decoder`, `decoder_only`, and `encoder_only`.
- `examples/data/`: one deduplicated copy of the shared SCENIC datasets.
- `licenses/`: MIT license and citation files found in the decoder-only and encoder-only repos.

## Files Removed Or Ignored

- `.git` histories from source repositories.
- Checkpoints, model weights, ONNX files, TensorRT engines, generated logs, `eval_results`, `onnx_eval_outputs`, and cache folders.
- Host-specific shell launchers where equivalent Python entry points or configs are now present.
- Notebook-only, generated-result-only, or exploratory scripts not needed for the three architecture tracks.
- Duplicated copies of the SCENIC JSON files.

## Import And Path Changes

- `chatlm_decoder.*` imports now point to `scenic.architectures.decoder_only.*`.
- `chatlm_encoder.*` imports now point to `scenic.architectures.encoder_only.*`.
- Encoder-decoder internal script imports now point to `scenic.architectures.encoder_decoder.*`.
- Preserved modules compute `PROJECT_ROOT` from the new package location.
- Shared data defaults now point to `examples/data/`.
- Decoder pruning still reads YAML by default, with an added optional `--sparsity` override for the 30% and 50% grid.

## Functionality Preserved

- Encoder-decoder regular SFT and contrastive triplet SFT.
- Decoder-only regular/contrastive SFT, command canonicalization, pruning, and ONNX export.
- Encoder-only SCENIC response-selection SFT, top-1/top-5 evaluation, pruning, and ONNX export.
- ONNX FP16/INT8-oriented deployment utilities where source support existed.
- Dataset build/audit utilities needed to reproduce the SCENIC datasets.
- Result aggregation and LaTeX table generation.

## Standardized Evaluation

The new evaluators expose a common contract:

- `--max-input-length 64`
- `--max-new-tokens 32`
- `--dataset training` or `--dataset benchmark`
- `--limit 5` smoke runs
- normalized EM@1 and EM@5
- per-sample `predictions.jsonl`
- aggregate `summary.json`
- tabular `predictions.csv`

The underlying architecture logic is not hidden:

- encoder-decoder and decoder-only use generation.
- encoder-only uses response-classifier top-k selection.

## Missing Pieces

- No source checkpoint or trained model weight was copied.
- Full training/evaluation cannot be completed without local model checkpoints and the appropriate GPU/runtime stack.
- `scenic-ED` did not include a source license file in the inspected checkout.
- TensorRT sparse-kernel speedup is not claimed here; pruning outputs indicate sparsity readiness and compression behavior unless backend evidence proves sparse kernel use.

## Risks

- Some preserved scripts are large research scripts and may still encode H20-specific assumptions in optional branches.
- ONNX/TensorRT behavior is sensitive to installed CUDA, ONNX Runtime, Optimum, and TensorRT versions.
- The standardized evaluator intentionally changes output format while retaining architecture-specific legacy evaluators for comparison.
