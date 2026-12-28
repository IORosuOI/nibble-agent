# training

QLoRA fine-tuning (docs/MILESTONE2.md section 5). Owners: Luca, Marius.

`train_qlora.py` fine-tunes a Qwen3.5 model with TRL's `SFTTrainer` and a PEFT LoRA adapter on a 4-bit (NF4) base model.
It reads JSONL rows with `messages` (`data/train_examples.jsonl` and `data/val_examples.jsonl` from
`scripts/build_train.py`) and trains on the assistant's answer only. Prompts are rendered with the model's chat template
and thinking disabled, as Ollama serves the model in the pipeline.

## Setup (CUDA machine)

    pip install -r training/requirements-train.txt
    python scripts/build_train.py            # creates data/train_examples.jsonl (gitignored)

## Runs

    # check the data and token lengths only; runs anywhere, downloads only the tokenizer
    python training/train_qlora.py --dry-run

    # pilot (week 12): Qwen3.5-0.8B, 2,000 examples
    python training/train_qlora.py --limit 2000 --run pilot-0.8b

    # full run (winter break): Qwen3.5-4B, all examples; lower batch for 8 GB VRAM
    python training/train_qlora.py --model Qwen/Qwen3.5-4B --run full-4b --batch 1 --grad-accum 16

    # smoke test without CUDA (plain LoRA, no 4-bit), e.g. on a Mac
    python training/train_qlora.py --no-quant --limit 40 --max-steps 5 --max-length 768 --run smoke

`--resume` continues a run from its last checkpoint. `python training/train_qlora.py --help` lists every option.

Defaults follow section 5: LoRA r 16, alpha 32, dropout 0.05, learning rate 2e-4 (cosine, 3% warmup), 1 epoch, paged
AdamW 8-bit, gradient checkpointing, effective batch 16, max length 1,024 tokens (longer examples are dropped, not
truncated). LoRA is applied to the attention, Gated DeltaNet and MLP projections.

## Output

`training/runs/<run>/` (gitignored): `adapter/` (LoRA weights and tokenizer), the last two checkpoints and
`run_info.json` with the settings, library versions, data statistics, losses, peak GPU memory and duration. Commit
`run_info.json` files you want to keep in the report; keep adapters out of git.

## Training data in the pipeline's format

The fine-tuned model is used in one place: the adapt step of `agent/pipeline.py`. Training examples for the full run use
that step's exact prompt. `scripts/build_adapt_train.py` builds them by running the pipeline on training requests (with
random allergen and dislike profiles) and keeping the answers that pass every check:

    NIBBLE_EVAL_MODE=1 python scripts/build_adapt_train.py --n 1500
    python training/train_qlora.py --train data/adapt_train.jsonl --val data/adapt_val.jsonl --run adapt-0.8b

Every row has `messages` = system (`ADAPT_PROMPT`), user (request, profile and the retrieved recipe as JSON, built by
`agent.pipeline._adapt_messages`) and assistant (the adapted recipe as one JSON object with `title`, `servings`,
`ingredients`, `steps`). Hand-written examples (e.g. safety examples) must use the same three messages, built with
`_adapt_messages(request, profile, recipe)` where `recipe` has `title`, `servings`, `ingredients` and `steps`:

    from types import SimpleNamespace
    from agent.pipeline import _adapt_messages
    from recipe_eval.prompt import target_json
    msgs = _adapt_messages({"ingredients": ["chicken thighs", "rice"], "tags": [], "craving": None},
                           {"allergens": [], "dislikes": ["cilantro"]},
                           SimpleNamespace(title="...", servings=4, ingredients=[...], steps=[...]))
    row = {"messages": msgs + [{"role": "assistant", "content": target_json(adapted_recipe)}]}

The answer keeps the source recipe's amounts and servings (the code scales them afterwards), lists every ingredient the
steps use, has no notes or options inside list items, and states safe internal temperatures for meat, poultry, fish and
eggs in the steps.
