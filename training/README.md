# Training InterActR1

This directory contains image-only SFT and GRPO with Qwen2.5-VL. The implementation is adapted from VideoRFT; see [code provenance](../NOTICE.md). It supports full-parameter training, FSDP, and an optional LoRA path.

## Install

From the repository root, install a PyTorch build for your accelerator, then:

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Prepare inputs

The converter accepts `train.jsonl`, `test.jsonl`, and `cot_train.jsonl` inside a release directory or its `data/` subdirectory. Gzip files and the legacy names `qa_train.jsonl.gz` / `qa_test.jsonl.gz` are also supported. Provide `sha256.json` (a filename-to-SHA-256 mapping) or `MANIFEST.sha256` for the actual input files. Multiple versions of the same split are rejected.

```bash
python -m training.interactr1.data \
  --release-dir data/InterActQA \
  --image-root data/InterActQA/images \
  --output-dir runs/prepared
```

Before writing `sft.jsonl` and `rl.jsonl`, preparation checks checksums, unique QA IDs, split membership, cross-split image IDs, paths and byte hashes, and exact CoT-to-training-QA consistency. QA records need `qa_id`, `image_id`, `source_image`, `split`, `level`, `question`, A-D `choices`, `answer_letter`, and question-specific `evidence`. CoT records additionally need `cot.answer_letter` and `cot.response_text` with `<think>...</think><answer>A</answer>` format. The converter preserves the original rationale; it does not generate replacement CoTs.

The image root resolves `source_image` paths against the verified split files.

## SFT

```bash
ACCELERATE_USE_FSDP=true torchrun --standalone --nproc_per_node=8 -m training.interactr1.train \
  --stage sft --model Qwen/Qwen2.5-VL-7B-Instruct \
  --data runs/prepared/sft.jsonl --output checkpoints/interactr1-sft \
  --tuning full --fsdp --epochs 1 --max-image-tokens 16384
```

## GRPO

```bash
ACCELERATE_USE_FSDP=true torchrun --standalone --nproc_per_node=8 -m training.interactr1.train \
  --stage rl --model Qwen/Qwen2.5-VL-7B-Instruct \
  --sft-checkpoint checkpoints/interactr1-sft/final \
  --data runs/prepared/rl.jsonl --output checkpoints/interactr1-rl \
  --tuning full --fsdp --max-steps 1000 --max-image-tokens 16384
```

For a quick local sanity check, run with `python -m` instead of `torchrun`, omit `--fsdp`, and use `--tuning lora --max-steps 2 --max-examples 8 --max-image-tokens 256`. Use `--local-files-only` for an offline model cache.

## Rewards and implementation choices

Four equal-weight rewards measure answer accuracy, response format, entity grounding, and interaction consistency. Grounding uses Hungarian IoU matching; interaction matching uses an IoU threshold of 0.7. Labels and graph evidence are reward-side metadata and never enter the RL prompt.

The defaults follow the paper's setup: group size 8, PPO clipping 0.2, KL coefficient 0.04, learning rate 1e-6, and sampling with `temperature=1` and `top_p=1`. Full-parameter fine-tuning is used by default, and LoRA is available as a lightweight option. Each run saves its full resolved configuration alongside the output checkpoints.

```bash
python -m training.interactr1.train --help
python -m pip install pytest
python -m pytest tests -q
```

For inference and scoring, see [evaluation](../evaluation/README.md).
