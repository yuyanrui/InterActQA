<div align="center">

# InterActQA & InterActR1
### Benchmarking and Reinforcing MLLMs for Human Interaction Understanding

**Yanrui Yu · Qi Wang · Shiyu Hou · Laihan Qu · Ye Yuan · Guoren Wang · Tianfei Zhou**  
Beijing Institute of Technology

[![Dataset](https://img.shields.io/badge/🤗_Dataset-InterActQA-FFD21E)](https://huggingface.co/datasets/xiaoyu123hhh/InterActQA)
[![Model](https://img.shields.io/badge/🤗_Model-InterActR1-93C5FD)](https://huggingface.co/xiaoyu123hhh/InterActR1)
[![Status](https://img.shields.io/badge/Release-in_preparation-6875D9)](#release-status)
[![Tasks](https://img.shields.io/badge/Tasks-Description_·_Explanation_·_Prediction-299D8F)](#interactqa)

**What are people doing? What do their interactions mean? What might happen next?**

</div>

![InterActQA tasks and visually grounded annotations](images/overview.png)

InterActQA studies human interaction understanding beyond naming an action. It combines physical interactions with nonverbal cues such as gaze, gesture, posture, touch, and facial expression, and asks multimodal models to describe, explain, and predict interactions in images.

InterActR1 is our reinforcement fine-tuning approach for this benchmark. It connects reasoning to the people and objects in an image through **entity grounding** and **interaction-aware rewards**.

> **Release status:** Training, evaluation, and data preparation code are now available. The InterActQA dataset and InterActR1 checkpoints will be uploaded to Hugging Face soon.

[Dataset](#interactqa) · [Dataset comparison](#comparison-with-related-datasets) · [Method](#interactr1) · [🏆 Leaderboard](#leaderboard) · [Code](#code-organization) · [Release status](#release-status)

## InterActQA

InterActQA is a benchmark for understanding physical and social interactions in images. It combines multiple-choice questions with structured visual evidence and grounded reasoning annotations, supporting both MLLM evaluation and training.

<p align="center">
  🖼️ <strong>17,135</strong> images &nbsp; · &nbsp;
  🤝 <strong>139</strong> interaction categories &nbsp; · &nbsp;
  💬 <strong>232K</strong> QA pairs &nbsp; · &nbsp;
  🧠 <strong>57K</strong> grounded CoTs
</p>

- **Interaction coverage.** Images are collected from HICO-DET, V-COCO, and NVI, with single-person images excluded. The unified taxonomy covers physical human-object interactions and five groups of nonverbal cues: facial expression, gesture, posture, touch, and gaze.
- **Question diversity.** A set of **60 templates** spans Description, Explanation, and Prediction (**42 / 9 / 9** templates). Questions ask models to identify visible interactions, interpret intentions and social context, and anticipate plausible next interactions.
- **Structured visual evidence.** Each image has an interaction scene graph (ISG), averaging **4.8 nodes and 13.7 edges**. Each QA pair is linked to a question-specific subgraph that identifies the relevant entities and relations.
- **Grounded reasoning.** The **57K CoT annotations** link entities mentioned in the rationale to bounding boxes in the image. They enrich training QA pairs rather than adding to the 232K QA total.

### Comparison with related datasets

**Comparison of InterActQA to related datasets.** InterActQA provides broader interaction coverage with 139 fine-grained categories and richer QA and CoT annotations for studying complex human interaction understanding.

![Dataset comparison: images, interaction categories, QA annotations, CoT annotations, and task](images/table1.png)

*Counts are rounded as in the manuscript; InterActQA contains 17,135 images. VQA: visual question answering.*

### Annotation pipeline

![InterActQA annotation pipeline](images/pipeline.png)

The pipeline builds an **interaction scene graph (ISG)** for each image using complementary visual and language branches. Question templates draw on the graph to construct QA pairs, followed by automated filtering and the verification and revision stages described in the manuscript. Question-specific graph evidence links the queried people, objects, and interactions to the corresponding visual regions.

## InterActR1

![InterActR1 reinforcement fine-tuning and reward design](images/method.png)

InterActR1 uses Qwen2.5-VL **3B and 7B** backbones and a two-stage training recipe:

1. **Supervised fine-tuning:** initialize visually grounded reasoning with CoT annotations.
2. **Reinforcement fine-tuning:** optimize the model with GRPO and verifiable rewards.

Alongside answer accuracy and response format, two rewards target human interaction understanding:

- **Entity grounding reward:** matches the entities localized in the reasoning trace to annotated image regions.
- **Interaction-aware reward:** checks the semantic agreement of the predicted interactions with question-specific graph evidence, while accounting for entity localization.

The goal is to make the reasoning trace refer to the relevant visual evidence and the interactions that support the answer.

## Leaderboard

**Benchmark results on InterActQA test.** The manuscript reports multiple-choice accuracy (%) for 20+ MLLMs. InterActR1-3B surpasses all evaluated open-source baselines, while InterActR1-7B ranks first among evaluated MLLMs. **Avg.** is the macro average over Description, Explanation, and Prediction. **†** denotes thinking MLLMs.

![InterActQA leaderboard: human reference, text-only baseline, proprietary MLLMs, open-source MLLMs, and InterActR1](images/table2.png)

For inference and scoring code, see the [evaluation guide](evaluation/README.md).

## Release status

| Resource | Status | Location |
| --- | --- | --- |
| Project overview and figures | Available | This repository |
| InterActQA dataset | In preparation | [Hugging Face](https://huggingface.co/datasets/xiaoyu123hhh/InterActQA) |
| SFT and GRPO training code | Available | [training/](training/README.md) |
| Evaluation code and prompts | Available | [evaluation/](evaluation/README.md) |
| Machine-assisted data preparation | Available | [data_pipeline/](data_pipeline/README.md) |
| InterActR1 checkpoints | In preparation | [Hugging Face](https://huggingface.co/xiaoyu123hhh/InterActR1) |
| Public manuscript and citation | In preparation | Links will be added when available |

Dataset licensing and the applicable terms for source images will be documented with the downloadable release.

## Code organization

```text
training/        SFT, GRPO, rewards, and validated training-data conversion
evaluation/      Model inference and independent metric computation
data_pipeline/   Interaction graphs, QA generation, verification, and CoTs
configs/         Data pipeline configuration
reference/       Interaction taxonomy and question templates
tests/           Data, reward, training, and evaluation checks
```

Install an accelerator-appropriate PyTorch build, then `python -m pip install -r requirements.txt` and `python -m spacy download en_core_web_sm`. Start with the [training guide](training/README.md), [evaluation guide](evaluation/README.md), or [data preparation guide](data_pipeline/README.md).

See [NOTICE.md](NOTICE.md) for code provenance and license details.

## Contact

For project questions, please [open an issue](https://github.com/yuyanrui/InterActQA/issues) or contact **Yanrui Yu** at [yanruiyu@bit.edu.cn](mailto:yanruiyu@bit.edu.cn).
