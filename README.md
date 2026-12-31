# Unsloth 8GB Starter

A beginner-friendly QLoRA fine-tuning starter template for 8B models tested on an RTX 3070 (8GB VRAM) + 16GB DDR4 RAM on Linux Mint.

## RTX 3070 (8GB VRAM) Test Run Benchmark

* **Model:** `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` (4-bit QLoRA)
* **Hardware & OS:** NVIDIA GeForce RTX 3070 (~7.66 GB usable VRAM), 16 GB RAM, Linux Mint
* **Training config:** Batch size `1`, gradient accumulation `4`, `max_seq_length` `1024`, `adamw_8bit`, 60 steps on `data/sample_dataset.jsonl` (4 examples)
* **Observed results:** `41,943,040` trainable parameters (`0.52%` of 8.07B), `94.35s` total runtime (`~1.57` steps/sec, `~2.54` samples/sec), adapter saved to `outputs/test_run`

## Scope & Limitations

* Starter template for experimenting with 4-bit QLoRA fine-tuning on 8GB VRAM GPUs
* Small sample/custom datasets are for testing and learning; real tasks need more varied examples and evaluation
* Large outputs and local caches are excluded via `.gitignore`
