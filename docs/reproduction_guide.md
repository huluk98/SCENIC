# Reproduction Guide

Commands assume you are in the repository root.

## Setup

```bash
python -m pip install -U pip
python -m pip install -r requirements.txt
```

For H20/ONNX GPU/TensorRT workflows:

```bash
python -m pip install -e ".[h20,trt]"
```

## Encoder-Decoder Track

Dry-run the regular dataset:

```bash
python scripts/train/encoder_decoder.py --mode regular --dry-run
```

Train regular SFT:

```bash
python scripts/train/encoder_decoder.py \
  --mode regular \
  --model charent/ChatLM-mini-Chinese \
  --train-json examples/data/SCENIC_full_training_dataset.json \
  --output-dir runs/encoder-decoder-regular-sft \
  --epochs 5
```

Train contrastive SFT:

```bash
python scripts/train/encoder_decoder.py \
  --mode contrastive \
  --model charent/ChatLM-mini-Chinese \
  --train-json examples/data/SCENIC_full_anchor_positive_negative.json \
  --output-dir runs/encoder-decoder-contrastive-sft \
  --epochs 5
```

Evaluate the 200-sample benchmark:

```bash
python scripts/evaluate/encoder_decoder.py \
  --model-path runs/encoder-decoder-contrastive-sft \
  --dataset benchmark \
  --max-input-length 64 \
  --max-new-tokens 32
```

Evaluate the training set:

```bash
python scripts/evaluate/encoder_decoder.py \
  --model-path runs/encoder-decoder-contrastive-sft \
  --dataset training \
  --output-dir outputs/evaluation/encoder_decoder_training
```

Pruning dry-run smoke:

```bash
python scripts/prune/encoder_decoder.py \
  --model runs/encoder-decoder-contrastive-sft \
  --method magnitude \
  --sparsity 0.5 \
  --max-train-examples 5 \
  --max-benchmark-examples 5 \
  --dry-run
```

## Decoder-Only Track

Train SFT from a local causal checkpoint:

```bash
python scripts/train/decoder_only.py \
  --config configs/decoder_only/sft.yaml \
  --checkpoint /path/to/decoder-checkpoint \
  --data-path examples/data/SCENIC_full_training_dataset.json \
  --output-dir runs/decoder-only-sft
```

Evaluate benchmark:

```bash
python scripts/evaluate/decoder_only.py \
  --model-path runs/decoder-only-sft \
  --dataset benchmark \
  --max-input-length 64 \
  --max-new-tokens 32
```

Prune at 30%:

```bash
python scripts/prune/decoder_only.py \
  --config configs/decoder_only/prune_30.yaml \
  --checkpoint runs/decoder-only-sft \
  --method magnitude \
  --sparsity 0.3 \
  --output-dir runs/decoder-only-pruned-30
```

Prune at 50%:

```bash
python scripts/prune/decoder_only.py \
  --config configs/decoder_only/prune_50_scenic.yaml \
  --checkpoint runs/decoder-only-sft \
  --method magnitude \
  --sparsity 0.5 \
  --output-dir runs/decoder-only-pruned-50
```

Export ONNX:

```bash
python scripts/deploy/decoder_only_onnx.py \
  --model-path runs/decoder-only-sft \
  --onnx-dir outputs/onnx/decoder_only \
  --seq-len 64
```

## Encoder-Only Track

Train SCENIC SFT:

```bash
python scripts/train/encoder_only.py \
  --config configs/encoder_only/scenic_sft_training_dataset_8gpu.yaml
```

Evaluate benchmark:

```bash
python scripts/evaluate/encoder_only.py \
  --checkpoint runs/scenic-sft-training-dataset/latest \
  --dataset benchmark \
  --max-input-length 64
```

Prune at 30%:

```bash
python scripts/prune/encoder_only.py \
  --checkpoint runs/scenic-sft-training-dataset/latest \
  --sparsity 0.3 \
  --output runs/scenic-sft-training-dataset-pruned30
```

Prune at 50%:

```bash
python scripts/prune/encoder_only.py \
  --checkpoint runs/scenic-sft-training-dataset/latest \
  --sparsity 0.5 \
  --output runs/scenic-sft-training-dataset-pruned50
```

Export ONNX FP16 or INT8:

```bash
python scripts/deploy/encoder_only_onnx.py \
  --checkpoint runs/scenic-sft-training-dataset/latest \
  --precision fp16 \
  --output outputs/onnx/encoder_only/model_fp16.onnx
```

## Tables

Aggregate summaries:

```bash
python scripts/tables/aggregate_eval.py outputs/evaluation \
  --json-output outputs/tables/evaluation_summary.json \
  --csv-output outputs/tables/evaluation_summary.csv
```

Render LaTeX:

```bash
python scripts/tables/make_latex_tables.py \
  --csv outputs/tables/evaluation_summary.csv \
  --output outputs/tables/evaluation_summary.tex
```
