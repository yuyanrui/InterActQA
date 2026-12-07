# Evaluation

Inference and scoring are separate. Inference sends only the image, question, and options to an OpenAI-compatible endpoint. It never sends answer labels, evidence graphs, or teacher CoTs. Scoring reads references only after predictions have been saved.

## Generate predictions

Start your chosen model server separately. Its served model identifier must match `--model`.

```bash
python -m evaluation.evaluate \
  --data data/InterActQA/data/test.jsonl \
  --image-root data/InterActQA/images \
  --base-url http://localhost:8000/v1 \
  --model InterActR1 \
  --answer-format tagged --max-tokens 1024 \
  --output runs/evaluation/predictions.jsonl
```

Use `--answer-format letter` for direct A-D responses. Tagged responses must contain one final `<answer>...</answer>` block, optionally preceded by a `<think>...</think>` block. The strict parser treats refusals, ambiguous outputs and malformed answers as invalid.

`OPENAI_API_KEY` is read from the environment only when the endpoint requires authentication; it is never written to the run configuration. The default maximum image side is 1536 pixels; set `--max-image-side 0` to preserve source resolution. Keep image, prompt, and decoding settings consistent when comparing models.

Only transport and transient HTTP failures are retried. A returned answer is never retried because it is incorrect or malformed. Existing output files are not overwritten. Duplicate QA IDs are rejected before inference. Use a validated data release.

## Score predictions

```bash
python -m evaluation.score \
  --references data/InterActQA/data/test.jsonl \
  --predictions runs/evaluation/predictions.jsonl \
  --output runs/evaluation/metrics.json
```

The scorer requires complete, unique ID coverage and reports Description, Explanation, Prediction, their unweighted macro average, and overall question-weighted accuracy. Invalid and technical-failure responses count as incorrect. All scores use percent units. Macro accuracy is the benchmark aggregate; it differs from question-weighted accuracy when task sizes differ.
