# Repository Inventory

Source checkouts were cloned into `/private/tmp/scenic-consolidation-sources` and inspected before consolidation.

## Source Commits

| Source repo | Commit |
| --- | --- |
| `https://github.com/huluk98/scenic-ED` | `2e4f117e09beb04b1c0d7fd20fda22e38ae34b18` |
| `https://github.com/huluk98/Decoder-Chinese-SLM` | `17ed0b60afbecf634ad9f6d7a6168e18b6f5334b` |
| `https://github.com/huluk98/Encoder-Chinese-SLM` | `dc93b09f336a9159c891efd0a955ce1b1ea7fff4` |

## `scenic-ED`

- Architecture type: encoder-decoder / seq2seq.
- Model loading code: `scenic_train_chatlm_sft.py`, `evaluation.py`, `scenic_prune_eval.py`, and `benchmark_onnx_precision.py` load `AutoTokenizer` and `AutoModelForSeq2SeqLM` with `trust_remote_code` support.
- Training/SFT code kept: `scenic/architectures/encoder_decoder/training.py`.
- Evaluation code kept: legacy evaluator in `scenic/architectures/encoder_decoder/evaluate_legacy.py`; standardized evaluator in `scenic/architectures/encoder_decoder/evaluate.py`.
- Pruning code kept: `scenic/architectures/encoder_decoder/prune_eval.py`.
- ONNX/export/deployment code kept: `scenic/architectures/encoder_decoder/onnx_precision.py`.
- Dataset utilities kept: `scenic/data/build_scenic_full_training_and_contrastive.py`, `scenic/data/build_iot_instruction_benchmark_200.py`, `scenic/data/analyze_iot_dataset.py`, `scenic/data/audit_smart_home_dataset.py`, `scenic/data/clean_smart_home_dataset.py`.
- Result/table code kept: `aggregate_prune_eval_reports.py`, `aggregate_multi_model_prune_eval_reports.py`, `build_revision_final_summary.py`, `plot_sparsity_results.py`.
- Dependencies observed: PyTorch, Transformers, Accelerate, ONNX, ONNX Runtime GPU, Optimum, pandas, tabulate, pytest, tqdm.
- Files removed/ignored: run shell launchers, generated ONNX outputs, logs, cache discovery helpers, exploratory data expansion scripts not needed for the final package entry points, and generated artifacts.
- License/citation: no license file was present in this source checkout; this is recorded as a risk in the consolidation report.

## `Decoder-Chinese-SLM`

- Architecture type: decoder-only / causal LM.
- Model loading code: `src/chatlm_decoder/model.py`, `tokenizer.py`, `scripts/sft.py`, `scripts/prune.py`, `scripts/eval_iot_benchmark.py`, `scripts/export_decoder_onnx.py`.
- Training/SFT code kept: `scenic/architectures/decoder_only/training.py`, plus package modules copied from `src/chatlm_decoder`.
- Evaluation code kept: legacy IoT evaluator in `evaluate_legacy.py`; standardized EM@1/EM@5 evaluator in `evaluate.py`.
- Pruning code kept: `scenic/architectures/decoder_only/prune.py` and `pruning.py`; added optional `--sparsity` override while preserving YAML defaults.
- ONNX/export/deployment code kept: `export_onnx.py`, `scenic/deployment/decoder_onnx_precision.py`, `scenic/deployment/format_decoder_onnx_table.py`.
- Dataset utilities kept: decoder SFT dataset loaders in `sft_data.py` and tokenizer/data preprocessing modules.
- Result/table code kept: ONNX table formatter and shared aggregation/table scripts.
- Dependencies observed: PyTorch, Transformers, Datasets, Hugging Face Hub, Tokenizers, Accelerate, ONNX, ONNX Runtime, safetensors, sentencepiece, matplotlib.
- Files removed/ignored: local checkpoint assumptions, C-Eval result artifacts, launch scripts tied to one H20 host, generated results, TensorRT engines, checkpoints, and caches.
- License/citation kept: `licenses/Decoder-Chinese-SLM-LICENSE`, `licenses/Decoder-Chinese-SLM-CITATION.cff`.

## `Encoder-Chinese-SLM`

- Architecture type: encoder-only / BERT-style response selection for SCENIC SFT.
- Model loading code: `src/chatlm_encoder/model.py`, `tokenizer.py`, `scenic_sft.py`, `scripts/train_scenic_sft.py`, `scripts/eval_scenic_sft_local.py`.
- Training/SFT code kept: `scenic/architectures/encoder_only/training.py`, plus package modules copied from `src/chatlm_encoder`.
- Evaluation code kept: legacy local evaluator in `evaluate_legacy.py`; standardized EM@1/EM@5 response-selection evaluator in `evaluate.py`.
- Pruning code kept: `scenic/architectures/encoder_only/prune.py` and `linear_sparsity.py`.
- ONNX/export/deployment code kept: `export_onnx.py`, `scenic/deployment/encoder_onnx_precision.py`.
- Dataset utilities kept: encoder data/preprocess/tokenizer modules.
- Result/table code kept: shared aggregation/table scripts; encoder references retained in `docs/encoder_only_references.md`.
- Dependencies observed: PyTorch, Transformers, Datasets, Hugging Face Hub, Tokenizers, Accelerate, safetensors, sentencepiece, matplotlib, DeepSpeed optional.
- Files removed/ignored: pretraining launchers not directly needed for SCENIC SFT entry points, C-Eval result artifacts, full pipeline shell launchers, generated results, checkpoints, and caches.
- License/citation kept: `licenses/Encoder-Chinese-SLM-LICENSE`, `licenses/Encoder-Chinese-SLM-CITATION.cff`.

## Shared Dataset Inventory

The three shared SCENIC JSON files had matching SHA-256 hashes across the source repos, so only one copy was retained under `examples/data/`.

| File | Purpose |
| --- | --- |
| `examples/data/SCENIC_full_training_dataset.json` | regular prompt/response SFT and training-set evaluation |
| `examples/data/SCENIC_full_anchor_positive_negative.json` | contrastive SFT data |
| `examples/data/iot_instruction_benchmark_200.json` | 200-sample IoT benchmark |
