# Fine-tuning Llama 2 7B Chat with QLoRA

This notebook fine-tunes **Llama 2 7B Chat** on a small instruction dataset using **QLoRA**: the base model is loaded in 4-bit precision, and only small LoRA adapter weights are trained. This lets a 7B model be fine-tuned on a single consumer or free-tier GPU (for example a 16 GB T4 on Kaggle or Colab).

When training finishes, the notebook compares the base model with the fine-tuned model on the same prompt.

## What's inside

| Step | Cell(s) | What it does |
|---|---|---|
| 1. Setup | 1–3 | Pins the run to GPU 0, installs libraries, and imports everything |
| 2. Prompt format | 4–6 | Shows the Llama 2 chat template the data follows |
| 3. Configuration | 7 | All hyperparameters in one place |
| 4. Train | 8 | Loads the dataset, the 4-bit model and the tokenizer, then trains with `SFTTrainer` and saves the LoRA adapter |
| 5. Monitor | 9–11 | Opens TensorBoard to view the training loss |
| 6. Evaluate | 12 | Generates an answer with the adapter switched off (base) and on (fine-tuned) |

## Model and data

- **Base model:** [`NousResearch/Llama-2-7b-chat-hf`](https://huggingface.co/NousResearch/Llama-2-7b-chat-hf), an ungated copy of Meta's Llama 2 7B Chat
- **Dataset:** [`mlabonne/guanaco-llama2-1k`](https://huggingface.co/datasets/mlabonne/guanaco-llama2-1k), 1,000 samples from OpenAssistant Guanaco, already formatted in the Llama 2 prompt template
- **Output:** a LoRA adapter saved to `./Llama-2-7b-chat-finetune`

### Prompt template

Llama 2 Chat models expect this format:

```
<s>[INST] <<SYS>>
System prompt
<</SYS>>

User prompt [/INST] Model answer </s>
```

The dataset's `text` column already follows it, so no reformatting is needed. At inference time the notebook uses `[INST] {prompt} [/INST]` and leaves out `<s>`, because the tokenizer adds it.

## Requirements

- A CUDA GPU with about **16 GB of VRAM** (a T4 works). The 4-bit model takes roughly 4 GB, and activations, LoRA weights and optimizer state use the rest.
- Python 3.10+
- Libraries:

```bash
pip install -q accelerate peft bitsandbytes transformers trl datasets tensorboard
```

> **Version note:** the notebook uses the newer TRL/Transformers API (`SFTConfig`, `processing_class=`, `max_length=`, `train_sampling_strategy=`). Older versions expect `tokenizer=`, `max_seq_length=` and `group_by_length=` and will raise errors. Install recent versions of `trl` and `transformers`.

## How to run

1. Open the notebook on a GPU machine (Kaggle, Colab or local).
2. *(Optional)* Set an `HF_TOKEN` environment variable. You don't need it for these public repos, but it avoids Hub rate-limit warnings.
3. Run all cells from top to bottom.
4. Training runs for one epoch over 1,000 samples, which is 250 steps at batch size 4.
5. Look at the loss curve in TensorBoard (cell 10), then at the base vs. fine-tuned comparison (cell 12).

Cell 8 frees any `model` and `trainer` from a previous run before loading again, so you can re-run it after changing hyperparameters without running out of GPU memory.

## Configuration

All settings are in cell 7.

### QLoRA (quantization)

| Parameter | Value | Meaning |
|---|---|---|
| `use_4bit` | `True` | Load base weights in 4-bit |
| `bnb_4bit_quant_type` | `nf4` | NormalFloat4 quantization |
| `bnb_4bit_compute_dtype` | `float16` | Dtype used for matrix multiplications |
| `use_nested_quant` | `False` | Double quantization switched off |

### LoRA

| Parameter | Value | Meaning |
|---|---|---|
| `lora_r` | 64 | Rank of the adapter matrices |
| `lora_alpha` | 16 | Scaling factor (effective scale = alpha / r = 0.25) |
| `lora_dropout` | 0.1 | Dropout on the LoRA layers |

### Training

| Parameter | Value |
|---|---|
| Epochs | 1 |
| Batch size (per device) | 4 |
| Gradient accumulation | 1 |
| Learning rate | 2e-4, cosine schedule |
| Warmup | 3% of steps |
| Optimizer | `paged_adamw_32bit` |
| Weight decay | 0.001 |
| Max grad norm | 0.3 |
| Max sequence length | 512 tokens |
| Gradient checkpointing | On |
| Group by length | On (batches similar-length samples to cut padding) |
| Packing | Off |
| Mixed precision (fp16/bf16) | Off |
| Logging | Every 25 steps, to TensorBoard |
| Checkpoints | None (`save_strategy="no"`); only the final adapter is saved |

## Outputs

```
results/
└── runs/                       # TensorBoard logs
Llama-2-7b-chat-finetune/       # Trained LoRA adapter
├── adapter_config.json
└── adapter_model.safetensors
```

Only the adapter is saved, not a full copy of the model. It is small (a few hundred MB) and must be loaded on top of the base model.

## Using the trained adapter

Load it in a new session:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_name = "NousResearch/Llama-2-7b-chat-hf"
adapter_dir = "Llama-2-7b-chat-finetune"

base = AutoModelForCausalLM.from_pretrained(
    base_name, torch_dtype=torch.float16, device_map="auto"
)
model = PeftModel.from_pretrained(base, adapter_dir)
tokenizer = AutoTokenizer.from_pretrained(base_name)

prompt = "[INST] What is a large language model? [/INST]"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=200)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

To get a standalone model without PEFT at inference time, merge the adapter into the base weights. Load the base in fp16, not 4-bit, before merging:

```python
merged = model.merge_and_unload()
merged.save_pretrained("Llama-2-7b-chat-finetune-merged")
tokenizer.save_pretrained("Llama-2-7b-chat-finetune-merged")
```

## Sample result

Prompt: *"What is a large language model?"* (greedy decoding, 200 new tokens)

- **Base model:** gives a correct but slightly rambling answer and starts a numbered list of examples (BERT, …).
- **Fine-tuned model:** gives a similar, more compact definition, uses a bulleted list in the Guanaco style, and names LLaMA among the examples.

With only 1,000 samples and one epoch, expect the fine-tuning to mostly change **style and format**, not to add new knowledge.

## Notes and troubleshooting

- **"Could not find cuda drivers"**: this log line comes from TensorFlow/absl at import time and doesn't affect PyTorch. Check the real GPU status with `torch.cuda.is_available()`.
- **Out of memory:** lower `per_device_train_batch_size` (and raise `gradient_accumulation_steps` to keep the same effective batch size), or reduce `max_length`.
- **Padding:** the tokenizer uses `eos_token` as the pad token, with right padding during training.
- **Cache:** `use_cache` is turned off for training (it doesn't work with gradient checkpointing) and back on in cell 12 for faster generation.

## License

The base model is under the [Llama 2 Community License](https://ai.meta.com/llama/license/). The dataset follows the license of OpenAssistant Guanaco. Check both before using the fine-tuned model commercially.
