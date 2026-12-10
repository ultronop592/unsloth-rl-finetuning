Qwen3-1.7B Math Reasoning with GRPO
Fine-tuning a compact Qwen3 model for GSM8K mathematical word problems
using Unsloth, TRL, and GRPO in Google Colab.
Project summary
- Base model: unsloth/Qwen3-1.7B
- Dataset: openai/gsm8k (main configuration)
- Training method: GRPO with trainable LoRA adapters
- Environment: Google Colab Free, NVIDIA Tesla T4
- Best observed experiment: Experiment 4
- Diagnostic evaluation: 25/30 (83.33%) on a fixed 30-question
  sample
The 30-question score is preliminary. It should not be presented as
the model's verified accuracy across the full GSM8K test set.

What this project covers
1. Loading a 4-bit Qwen3 model with Unsloth.
2. Preparing GSM8K prompts and reference answers.
3. Extracting final numerical answers.
4. Creating correctness and format reward functions.
5. Training with GRPO.
6. Saving and reloading checkpoints.
7. Evaluating model outputs and auditing reasoning errors.
Best checkpoint
qwen3-gsm8k-grpo-exp4/checkpoint-50
Keep this checkpoint safe. Later experiments did not outperform it on
the available 30-question evaluation.
Environment
Recorded versions:
- Unsloth 2026.12.5
- PyTorch 2.14.1+cu130
- Transformers 5.17.0
- TRL 1.15.0
- Datasets 4.8.5
- BitsAndBytes 0.50.2
The T4 run used FP16 because BF16 was not supported by the available
GPU. The model was loaded in 4-bit.
Dataset
from datasets import load_dataset

dataset = load_dataset("openai/gsm8k", "main")
Recorded sizes: 7,473 training examples and 1,319 test examples.
Reward design
Two reward functions were used:
- correctness_reward: 1.0 when the extracted final answer matches
  the GSM8K reference answer; otherwise 0.0.
- format_reward: 0.2 when the completion ends with a valid
  Final Answer: <number> format; otherwise 0.0.
Reward weights: [1.0, 0.2].

The reward functions do not directly verify intermediate reasoning
steps.
Experiment results
  Experiment     Correct / 30     Accuracy
  2                        20       66.67%
3                        23       76.67%
4                    25   83.33%
5                    20 raw       66.67%
6                    23 raw       76.67%
7                    23 raw       76.67%

Experiment 1 did not produce a useful reward signal. Experiment 2's
reported result followed an improved answer extractor and a new
generation run. Scores are diagnostic and prompts varied between
experiments.
Key lessons
- A longer prompt does not automatically improve reasoning.
- Final-answer-only rewards can miss errors in intermediate reasoning.
- Truncated completions can look like reasoning failures.
- Dataset reference answers should be audited when the arithmetic
  conflicts with the question.
- Continued fine-tuning can reduce performance on some examples.
- Compare checkpoints using identical questions, prompts, and decoding
  settings.
Files
Suggested repository structure:
.
├── README.md
├── PROJECT_REPORT.md
└── notebooks/
    └── gsm8k_grpo_training.ipynb
Add your actual Colab notebook to notebooks/ if you want the
repository to be reproducible.
Future improvements
- Evaluate on at least 200--300 fixed test questions.
- Keep the evaluation prompt and decoding configuration identical
  across checkpoints.
- Add targeted examples for unit conversion, reference quantities, and
  sequential changes.
- Improve reward design to assess calculation validity, not only the
  final answer.
- Preserve Experiment 4 as the current champion checkpoint.
Notes
This repository documents an experimental learning project on a free
Colab T4 GPU. Runtime package versions and hardware availability may
change. See PROJECT_REPORT.md for the experiment history, failure
analysis, evaluation caveats, and detailed notes.
