import argparse
from unsloth import FastLanguageModel


def main():
    parser = argparse.ArgumentParser(description="Run inference with a saved LoRA adapter.")
    parser.add_argument("--adapter-dir", default="outputs/test_run", help="Path to saved LoRA adapter")
    parser.add_argument("--instruction", required=True, help="Instruction prompt")
    parser.add_argument("--input", default="", help="Optional input context")
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.adapter_dir,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )
    FastLanguageModel.for_inference(model)

    if args.input:
        prompt = (
            f"### Instruction:\n{args.instruction}\n\n"
            f"### Input:\n{args.input}\n\n"
            f"### Response:\n"
        )
    else:
        prompt = (
            f"### Instruction:\n{args.instruction}\n\n"
            f"### Response:\n"
        )

    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    outputs = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        do_sample=True,
    )
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
