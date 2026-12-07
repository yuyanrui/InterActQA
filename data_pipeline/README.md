# Data preparation pipeline

These modules implement the automated interaction scene graph (ISG), QA, and CoT annotation pipeline described in the paper: **ASMv2** for initial ISG generation, **GPT-4o** for interaction-centric captioning and sentence–subgraph fusion (with **SBERT** embeddings and expansion threshold `delta = 0.75`), and **Claude-Sonnet-4.5** for Explanation/Prediction answer generation, confidence filtering (`> 0.6`), and grounded CoT annotation.

Run from the repository root. Configure relative data and output directories and per-stage model endpoints (`provider`, `model`, `base_url`, and `api_key_env`) in [configs/data_pipeline.json](../configs/data_pipeline.json). To use another config, set `INTERACTQA_PIPELINE_CONFIG` to its filename.

By default, `OpenGVLab/ASMv2` connects to a local OpenAI-compatible server (`http://127.0.0.1:8000/v1`, port overridable via `--port`), `gpt-4o` calls the OpenAI Chat Completions API (`https://api.openai.com/v1/chat/completions`, requiring `OPENAI_API_KEY`), and `claude-sonnet-4-5` calls the Anthropic Messages API (`https://api.anthropic.com/v1/messages`, requiring `ANTHROPIC_API_KEY`). To route any stage through a custom OpenAI-compatible gateway or snapshot ID, update that stage's `provider`, `model`, `base_url`, and `api_key_env` in the config file. API keys are read strictly from environment variables and never written to run outputs.

The input manifest is JSONL. Each row requires a hexadecimal `image_id`, `split` (`train` or `test`), relative `image_path`, and the original image `sha256`. Paths resolve under `data_root`. Assign images to `train` and `test` splits before generating questions so that all downstream stages preserve split membership.

```bash
python -m data_pipeline.generate_graphs --manifest data/images.jsonl
python -m data_pipeline.fuse_graphs --manifest data/images.jsonl
python -m data_pipeline.generate_qa --manifest data/images.jsonl
python -m data_pipeline.build_answer_pools --manifest data/images.jsonl
python -m data_pipeline.verify_qa --manifest data/images.jsonl
python -m data_pipeline.generate_cot --manifest data/images.jsonl
```

The stages construct complementary graphs and captions, fuse them, instantiate question templates, build split-local distractor pools, verify candidate answers, and generate CoTs for training images only. Taxonomy and question templates are in [reference](../reference). Outputs are written to the configured run directory. Parallel shards are available through `--shards` and `--shard`.

Following the automated pipeline, the retained `test` QA pairs undergo two-round human verification and revision (with sampled blind quality assessment across both splits), as detailed in the paper.
