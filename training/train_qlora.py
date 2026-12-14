"""QLoRA fine-tuning for Nibble's SLM (docs/MILESTONE2.md section 5): TRL SFTTrainer + PEFT LoRA on a 4-bit base model.

Pilot run (week 12, Qwen3.5-0.8B, a few thousand examples, on the RTX 3070 Ti):
    python training/train_qlora.py --limit 2000 --run pilot-0.8b
Full run (winter break, Qwen3.5-4B, all examples):
    python training/train_qlora.py --model Qwen/Qwen3.5-4B --run full-4b --batch 1 --grad-accum 16
Check the data and the token lengths only (no model weights, runs anywhere):
    python training/train_qlora.py --dry-run
Smoke test without a CUDA GPU (plain LoRA, no 4-bit; e.g. on a Mac):
    python training/train_qlora.py --no-quant --limit 40 --max-steps 5 --max-length 768 --run smoke

Input: JSONL files whose rows have "messages" = [system?, user, assistant] (data/train_examples.jsonl and
data/val_examples.jsonl from scripts/build_train.py). Every message before the last is the prompt; the last assistant
message is the completion, and only its tokens are trained on. The prompt is rendered with the model's chat template and
thinking disabled, exactly as Ollama serves the model in the pipeline (agent/llm.py), so training and inference match.
Examples longer than --max-length tokens are dropped, not truncated: a truncated recipe would teach broken JSON.

Output in training/runs/<run>/: adapter/ (LoRA weights and tokenizer), checkpoints, run_info.json (settings,
library versions, data statistics, losses, peak GPU memory, duration).
"""
import argparse
import json
import platform
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Qwen3.5 mixes full attention (q/k/v/o_proj) with Gated DeltaNet linear attention (in_proj_qkv, in_proj_z, out_proj);
# LoRA goes on both and on the MLP. The small gating projections (in_proj_a, in_proj_b) and lm_head stay frozen.
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                  "gate_proj", "up_proj", "down_proj"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="Qwen/Qwen3.5-0.8B", help="Hugging Face model id or local path")
    p.add_argument("--train", default="data/train_examples.jsonl")
    p.add_argument("--val", default="data/val_examples.jsonl")
    p.add_argument("--run", default="pilot", help="run name; output goes to training/runs/<run>")
    p.add_argument("--limit", type=int, default=None, help="use only this many training examples (random sample)")
    p.add_argument("--val-limit", type=int, default=200, help="validation examples used for the eval loss")
    p.add_argument("--max-length", type=int, default=1024, help="tokens; longer examples are dropped")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1, help="stop after this many optimizer steps (overrides epochs)")
    p.add_argument("--batch", type=int, default=4, help="examples per device per step")
    p.add_argument("--grad-accum", type=int, default=4, help="effective batch = batch x grad-accum")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--r", type=int, default=16, help="LoRA rank")
    p.add_argument("--alpha", type=int, default=32, help="LoRA alpha")
    p.add_argument("--dropout", type=float, default=0.05, help="LoRA dropout")
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--no-quant", action="store_true", help="plain LoRA without 4-bit loading (no CUDA needed)")
    p.add_argument("--hub-kernels", action="store_true",
                   help="let transformers download optimized layer kernels from the Hub (off: plain PyTorch layers)")
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint of this run")
    p.add_argument("--dry-run", action="store_true", help="only build the data and print token lengths")
    return p.parse_args(argv)


def load_rows(path, limit=None, seed=11):
    rows = [json.loads(line) for line in open(ROOT / path, encoding="utf-8") if line.strip()]
    if limit is not None and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def to_prompt_completion(messages, tokenizer):
    """Split a conversation into (prompt text, completion text) as the chat template renders them, thinking off."""
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("the last message must be the assistant's answer")
    prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    full = tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)
    if full.startswith(prompt):
        completion = full[len(prompt):]
    else:   # a template that renders past turns differently: fall back to answer + end-of-turn
        completion = messages[-1]["content"] + (tokenizer.eos_token or "")
    # TRL appends the EOS token to a completion that does not end with it; strip the template's trailing newline so the
    # completion ends with the end-of-turn token and none is added twice.
    return prompt, completion.rstrip("\n")


def build_dataset(rows, tokenizer, max_length):
    """-> (list of {"prompt", "completion"}, stats). Drops examples longer than max_length tokens."""
    kept, lengths, dropped = [], [], 0
    for row in rows:
        prompt, completion = to_prompt_completion(row["messages"], tokenizer)
        n = len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) + \
            len(tokenizer(completion, add_special_tokens=False)["input_ids"]) + 1
        if n > max_length:
            dropped += 1
            continue
        kept.append({"prompt": prompt, "completion": completion})
        lengths.append(n)
    stats = {"examples": len(kept), "dropped_too_long": dropped}
    if lengths:
        q = sorted(lengths)
        stats.update(tokens_median=int(statistics.median(q)), tokens_p95=q[int(0.95 * (len(q) - 1))],
                     tokens_max=q[-1], tokens_total=sum(q))
    return kept, stats


def versions():
    import importlib.metadata as md
    out = {"python": platform.python_version()}
    for pkg in ("torch", "transformers", "trl", "peft", "bitsandbytes", "datasets", "accelerate"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return out


def main(argv=None):
    args = parse_args(argv)
    out_dir = ROOT / "training" / "runs" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train, train_stats = build_dataset(load_rows(args.train, args.limit, args.seed), tokenizer, args.max_length)
    val, val_stats = build_dataset(load_rows(args.val, args.val_limit, args.seed), tokenizer, args.max_length)
    print(f"train: {train_stats}\nval:   {val_stats}")
    info = {"args": vars(args), "versions": versions(), "data": {"train": train_stats, "val": val_stats}}
    if args.dry_run:
        print("example prompt + completion:\n" + train[0]["prompt"] + train[0]["completion"])
        (out_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
        return info

    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    cuda = torch.cuda.is_available()
    if not args.no_quant and not cuda:
        sys.exit("4-bit QLoRA needs a CUDA GPU (bitsandbytes). On this machine use --no-quant for a smoke test.")
    bf16 = cuda and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float32

    # transformers 5 downloads kernels from the Hub at load time when the `kernels` package is installed; they need
    # Triton and fail or fall back on some setups (WSL), so they are off unless asked for.
    load = {"dtype": dtype, "use_kernels": args.hub_kernels}
    if not args.no_quant:
        load["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        load["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, **load)
    model.config.use_cache = False   # the cache is useless in training and conflicts with gradient checkpointing
    if not args.no_quant:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})

    lora = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none", task_type="CAUSAL_LM",
                      target_modules=[m for m in TARGET_MODULES
                                      if any(n.endswith("." + m) for n, _ in model.named_modules())])
    config = SFTConfig(
        output_dir=str(out_dir), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch, per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, lr_scheduler_type="cosine",
        warmup_steps=0.03, weight_decay=0.0, optim="paged_adamw_8bit" if not args.no_quant else "adamw_torch",
        bf16=bf16, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length, packing=False, completion_only_loss=True,
        eval_strategy="steps", eval_steps=args.eval_steps, save_strategy="steps", save_steps=args.eval_steps,
        save_total_limit=2, logging_steps=10, report_to="none", seed=args.seed)

    trainer = SFTTrainer(model=model, args=config, train_dataset=Dataset.from_list(train),
                         eval_dataset=Dataset.from_list(val), processing_class=tokenizer, peft_config=lora)
    trainer.model.print_trainable_parameters()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    result = trainer.train(resume_from_checkpoint=True if args.resume else None)
    final_eval = trainer.evaluate()

    trainer.save_model(str(out_dir / "adapter"))
    tokenizer.save_pretrained(str(out_dir / "adapter"))
    info.update(lora_target_modules=sorted(lora.target_modules), seconds=round(time.time() - start),
                train_loss=result.training_loss, eval_loss=final_eval.get("eval_loss"),
                steps=result.global_step, log=trainer.state.log_history,
                peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None,
                gpu=torch.cuda.get_device_name(0) if cuda else None)
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"adapter saved to {out_dir / 'adapter'}; eval loss {info['eval_loss']}; "
          f"peak GPU memory {info['peak_gpu_memory_gb']} GB; {info['seconds']} s")
    return info


if __name__ == "__main__":
    main()
