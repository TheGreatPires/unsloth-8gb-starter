import argparse
from pathlib import Path
import yaml
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel


def format_row(example):
    instruction = example.get("instruction", "")
    inp = example.get("input", "")
    output = example.get("output", "")
    if inp:
        text = (
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{inp}\n\n"
            f"### Response:\n{output}"
        )
    else:
        text = (
            f"### Instruction:\n{instruction}\n\n"
            f"### Response:\n{output}"
        )
    return {"text": text}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/rtx3070_8gb.yaml")
    parser.add_argument("--data", default="data/sample_dataset.jsonl")
    parser.add_argument("--output-dir", default="outputs/lora_adapter")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    lora_cfg = cfg["lora"]
    train_cfg = cfg["training"]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model_name"],
        max_seq_length=cfg["max_seq_length"],
        load_in_4bit=cfg["load_in_4bit"],
        dtype=None,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        use_gradient_checkpointing=train_cfg["use_gradient_checkpointing"],
        random_state=42,
    )

    dataset = load_dataset("json", data_files=args.data, split="train")
    dataset = dataset.map(format_row)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field="text",
            max_length=cfg["max_seq_length"],
            per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
            gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
            max_steps=train_cfg["max_steps"],
            learning_rate=train_cfg["learning_rate"],
            optim=train_cfg["optim"],
            output_dir=args.output_dir,
            logging_steps=10,
            save_strategy="no",
            fp16=True,
            bf16=False,
            report_to="none",
        ),
    )

    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved LoRA adapter to {args.output_dir}")


if __name__ == "__main__":
    main()
