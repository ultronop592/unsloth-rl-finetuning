# Qwen3-1.7B Math Reasoning Fine-Tuning with GRPO

## Project overview

This project explored fine-tuning `unsloth/Qwen3-1.7B` for mathematical
word-problem solving using Group Relative Policy Optimization (GRPO),
Unsloth, TRL, and the GSM8K dataset.

Training was performed in Google Colab Free on an NVIDIA Tesla T4 GPU.
The work consisted of seven experiments that tested prompt designs,
completion lengths, reward functions, and continued fine-tuning from
earlier checkpoints.

The best observed result was **25 correct answers out of 30 (83.33%)**
in Experiment 4. This is a small diagnostic evaluation, not a reliable
estimate of accuracy across the full GSM8K test set.

## Goals

-   Load a compact Qwen model in a resource-constrained GPU environment.
-   Prepare GSM8K examples for conversational instruction tuning.
-   Define reward functions for answer correctness and output format.
-   Fine-tune the model using GRPO.
-   Compare experiment checkpoints using greedy generation on a fixed
    sample.
-   Inspect errors to identify recurring reasoning weaknesses.

## Environment

The recorded Colab environment was:

  Component                 Version / configuration
  ------------------------- -------------------------------------------
  GPU                       NVIDIA Tesla T4, approximately 15 GB VRAM
  PyTorch                   2.14.1+cu130
  Unsloth                   2026.12.5
  Transformers              5.17.0
  TRL                       1.15.0
  Datasets                  4.8.5
  BitsAndBytes              0.50.2
  Precision                 FP16
  Model loading             4-bit
  Maximum sequence length   1024
  Training mode             LoRA / QLoRA-style adapter training

BF16 was unavailable on the T4, so training used FP16. The optional
`xformers` package was unavailable; Unsloth used PyTorch attention
instead. This was not a blocker.

A package compatibility issue involving `fsspec` and `gcsfs` was
resolved with:

``` bash
pip install -q "fsspec[http]==2026.2.0" "gcsfs==2026.2.0" jedi
```

Avoid reinstalling or downgrading packages without a specific
compatibility reason.

## Model loading

The base model was loaded with Unsloth:

``` python
from unsloth import FastLanguageModel
import torch

max_seq_length = 1024
dtype = torch.float16
load_in_4bit = True

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-1.7B",
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
)
```

The model loaded successfully and a basic inference test worked.

## Dataset

The dataset was GSM8K:

``` python
from datasets import load_dataset

dataset = load_dataset("openai/gsm8k", "main")
```

Recorded split sizes:

-   Training: 7,473 examples
-   Test: 1,319 examples
-   Fields: `question` and `answer`

GSM8K reference answers commonly include a final answer marker such as
`#### 72`.

## Answer extraction and reward functions

The GSM8K reference answer extractor:

``` python
import re

def extract_gsm8k_answer(text):
    match = re.search(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", text)
    if match:
        return match.group(1).replace(",", "")
    return None
```

The completion extractor was improved during the experiments to handle
boxed answers and several final-answer formats:

``` python
import re

def extract_final_answer(text):
    if not isinstance(text, str):
        return None

    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)

    if boxed:
        return boxed[-1].replace(",", "").strip()

    text = text.replace("**", "").strip()

    number = r"-?\d+(?:,\d{3})*(?:\.\d+)?"

    patterns = [
        rf"Final Answer:\s*(?:<number>\s*)?\$?\s*({number})",
        rf"####\s*({number})"
    ]

    for pattern in patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            return matches[-1].replace(",", "").strip()

    return None
```

The reward functions used in the later experiments were:

``` python
def get_completion_text(completion):
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        return " ".join(
            item.get("content", "")
            for item in completion
            if isinstance(item, dict)
        )
    if isinstance(completion, dict):
        return completion.get("content", "")
    return ""

def correctness_reward(completions, answer, **kwargs):
    rewards = []
    for completion, expected in zip(completions, answer):
        text = get_completion_text(completion)
        predicted = extract_final_answer(text)
        expected = extract_gsm8k_answer(expected)

        if predicted is not None and expected is not None:
            rewards.append(1.0 if predicted == expected else 0.0)
        else:
            rewards.append(0.0)

    return rewards

def format_reward(completions, **kwargs):
    rewards = []
    number = r"-?\d+(?:,\d{3})*(?:\.\d+)?"
    pattern = rf"Final Answer:\s*\$?\s*({number})\s*$"

    for completion in completions:
        text = get_completion_text(completion).strip()
        valid_format = bool(re.search(pattern, text, re.IGNORECASE))
        rewards.append(0.2 if valid_format else 0.0)

    return rewards
```

The combined reward weights were `[1.0, 0.2]`: correctness had the
larger weight, with a smaller formatting reward.

**Reward limitation:** these rewards score the extracted final answer
and its format. They do not directly verify the correctness of
intermediate reasoning steps.

## Experiment history

All experiments used a 50-step training run in the later stages, with
four generations per prompt and a low learning rate. The experiments
were conducted in a resource-constrained Colab session.

  -------------------------------------------------------------------------
  Experiment            Starting point /                  Evaluation result
                        change                 
  --------------------- ---------------------- ----------------------------
  1                     Initial prompt,           No useful measured result
                        256-token completion   
                        limit; reward signal   
                        was ineffective        

  2                     Shorter `/no_think`            20/30 after improved
                        prompt, 160-token              extraction and a new
                        training completion         generation run (66.67%)
                        limit                  

  3                     Continued from                       23/30 (76.67%)
                        Experiment 2;          
                        256-token completion   
                        limit and truncation   
                        masking                

  4                     More structured                  **25/30 (83.33%)**
                        prompt; 384-token      
                        training completion    
                        limit and truncation   
                        masking                

  5                     Prompt included a         20/30 raw (66.67%); 21/30
                        numeric example            after accounting for the
                        (`Final Answer: 93`)           known Q1 label issue
                        and 512-token limit    

  6                     Reloaded Experiment 4  23/30 raw (76.67%); 24/30 if
                        checkpoint; more         Q1 is manually accepted as
                        detailed reasoning                          correct
                        prompt                 

  7                     Reloaded Experiment 4  23/30 raw (76.67%); Q1 again
                        checkpoint; detailed                appears to be a
                        instructions for                dataset-label issue
                        units, reference       
                        quantities, and        
                        sequential changes     
  -------------------------------------------------------------------------

The scores are from the same 30-question diagnostic sample where
applicable. Some experiments used different prompts and training
completion limits, so the table is an end-to-end comparison of each
experiment's prompt/model combination, not a perfectly controlled
comparison of model weights alone.

### Experiment 4: best observed checkpoint

Experiment 4 used a structured prompt asking the model to identify
quantities, understand the requested result, show necessary
calculations, check its work, and provide one numerical final answer.

Recorded evaluation:

-   Correct answers: 25/30
-   Raw accuracy: 83.33%
-   Format failures: 2
-   Greedy decoding with `max_new_tokens=512`
-   Checkpoint: `qwen3-gsm8k-grpo-exp4/checkpoint-50`

This is the current project champion based on the available 30-question
evaluation.

### Experiment 7: failure audit

Experiment 7 scored 23/30 (76.67%) with one format failure. The
incorrect or unmatched cases were inspected:

  -------------------------------------------------------------------------
  Question                    Expected            Predicted Diagnosis
  --------------- -------------------- -------------------- ---------------
  Q1                              2280                 2180 The model's
                                                            arithmetic
                                                            matches the
                                                            stated amounts;
                                                            the official
                                                            reference
                                                            answer appears
                                                            inconsistent

  Q4                                12                 1.20 Assumed one
                                                            candle per
                                                            child instead
                                                            of using both
                                                            ages to
                                                            calculate
                                                            candle count

  Q12                               80                  100 Failed to
                                                            subtract the
                                                            teacher's 20
                                                            burritos from
                                                            the original
                                                            total

  Q15                                5                 0.35 Divided the
                                                            weekly amount
                                                            by the number
                                                            of ducks
                                                            instead of
                                                            scaling to the
                                                            flock and
                                                            converting to
                                                            daily

  Q20                               40                   55 Used Trixie's
                                                            12 kittens as
                                                            the reference
                                                            for "thrice"
                                                            instead of the
                                                            7 adopted
                                                            kittens

  Q28                               18           Incomplete Reasoning was
                                                            progressing,
                                                            but generation
                                                            ended before
                                                            the final
                                                            result

  Q29                               14                    5 Failed to
                                                            reverse the
                                                            sequence of
                                                            people getting
                                                            on and off the
                                                            bus
  -------------------------------------------------------------------------

This audit suggests recurring weaknesses in: - identifying exactly what
the question asks; - tracking all relevant quantities; - distinguishing
per-item and group quantities; - identifying the reference quantity in
comparative statements; - reversing sequential changes; - completing
long calculations before the generation limit.

## Important evaluation caveats

1.  **Small sample:** 30 questions are not enough to establish robust
    GSM8K performance. Each question changes the score by about 3.33
    percentage points.
2.  **Dataset label issue:** In Q1, the model calculated
    `430 + 750 + 700 + 300 = 2180`, while the supplied reference
    expects 2280. Based on the stated quantities, 2180 is the consistent
    sum.
3.  **Prompt differences:** Experiment prompts changed across runs. A
    score difference cannot be attributed only to the model weights.
4.  **Generation truncation:** Some completions hit their token limits.
    A missing final answer may reflect truncation rather than a fully
    incorrect solution.
5.  **Reward design:** The reward functions do not assess the validity
    of each reasoning step.
6.  **Continued fine-tuning:** Training from an already fine-tuned
    checkpoint can improve some behaviors while degrading others.

## Current conclusion

Experiment 4 is the best observed checkpoint in this project. It should
be preserved as the champion rather than overwritten by later
experimental runs.

The project demonstrates a complete small-scale GRPO workflow: model
loading, dataset preparation, reward engineering, adapter fine-tuning,
checkpoint handling, evaluation, and error analysis.

## Suggested future work

-   Preserve Experiment 4 and keep experimental checkpoints separate.
-   Evaluate on a larger fixed test sample, ideally 200--300 questions
    or more.
-   Use the same prompt, decoding settings, and exact question IDs for
    every checkpoint comparison.
-   Manually inspect questionable dataset labels.
-   Add targeted training examples for unit conversion, reference
    quantities, and sequential changes.
-   Consider reward improvements that assess intermediate calculations,
    while avoiding brittle rules that reward superficial reasoning text.
-   Record random seeds, model checkpoint, prompt version, training
    configuration, and evaluation settings for every run.

## Reproducibility notes

The recorded project used Google Colab Free and a T4 GPU. Runtime
package versions and hardware availability can change. The exact
training notebook should be retained alongside this report to reproduce
the full sequence of experiments.

The results in this document are based on the recorded notebook outputs
and experiment notes. Where full configuration details were not
preserved in the notes, this report does not invent them.
