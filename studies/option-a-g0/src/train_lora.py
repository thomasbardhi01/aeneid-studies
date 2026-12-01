"""LoRA SFT trainer for Option A Gate G0 (reads ``configs/lora.yaml`` directly).

Verifies the frozen pre-registration SHA-256 on startup, trains MLP-only LoRA
adapters using either the pinned ``primary`` (r=8, steps=300) or ``backup``
(r=4, steps=150) recipe from ``configs/lora.yaml``, saves PEFT weights, and
automatically runs ``locality.py`` after saving each adapter.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from peft import LoraConfig as PeftLoraConfig
from peft import get_peft_model
from pydantic import BaseModel, ConfigDict

from config import (
    ALL_ADAPTER_IDS,
    AdapterId,
    LoraRecipe,
    apply_chat_template_no_thinking,
    assert_no_thinking_tags,
    extract_token_ids,
    load_lora_config,
    verify_prereg_sha256,
)
from data_gen import BaseRateReport, SFTExample
from locality import measure_peft_model_locality
from scorer import (
    AdapterLocalityInput,
    LocalityAttemptInput,
    score_locality_attempt,
)


class SimpleByteTokenizer:
    """Minimal zero-download byte tokenizer for CPU unit tests on tiny Qwen3 models."""

    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    sep_token_id: int = 3

    def encode_pair(
        self, user_text: str, assistant_text: str, max_length: int
    ) -> tuple[list[int], list[int]]:
        user_ids = [self.bos_token_id] + [
            4 + b for b in user_text.encode("utf-8")
        ] + [self.sep_token_id]
        asst_ids = [4 + b for b in assistant_text.encode("utf-8")] + [
            self.eos_token_id
        ]

        # Reserve room for assistant tokens if needed
        if len(user_ids) + len(asst_ids) > max_length:
            max_user = max(4, max_length // 2)
            user_ids = user_ids[:max_user]
            asst_ids = asst_ids[: max(1, max_length - len(user_ids))]

        input_ids = user_ids + asst_ids
        labels = ([-100] * len(user_ids)) + asst_ids
        return input_ids, labels


def _encode_sft_example(
    tokenizer: Any,
    example: SFTExample,
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    user_text = example.messages[0].content
    asst_text = example.messages[1].content
    assert_no_thinking_tags(user_text)
    assert_no_thinking_tags(asst_text)

    if hasattr(tokenizer, "encode_pair"):
        return tokenizer.encode_pair(user_text, asst_text, max_length=max_seq_len)

    if hasattr(tokenizer, "apply_chat_template"):
        prompt_only = extract_token_ids(
            apply_chat_template_no_thinking(
                tokenizer,
                [{"role": "user", "content": user_text}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        full = extract_token_ids(
            apply_chat_template_no_thinking(
                tokenizer,
                [
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": asst_text},
                ],
                tokenize=True,
                add_generation_prompt=False,
            )
        )
        if full[: len(prompt_only)] != prompt_only:
            raise ValueError(
                "Chat template boundary mismatch: prompt_only token IDs are not an exact "
                "prefix of full conversation token IDs (check enable_thinking=False)"
            )
        input_ids = full[:max_seq_len]
        prompt_len = min(len(prompt_only), len(input_ids))
        labels = ([-100] * prompt_len) + input_ids[prompt_len:]
        return input_ids, labels

    # Generic tokenizer fallback
    prompt_ids = tokenizer.encode(f"User: {user_text}\nAssistant: ", add_special_tokens=True)
    asst_ids = tokenizer.encode(asst_text, add_special_tokens=False)
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is not None:
        asst_ids = asst_ids + [int(eos)]
    input_ids = (prompt_ids + asst_ids)[:max_seq_len]
    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = ([-100] * prompt_len) + input_ids[prompt_len:]
    return input_ids, labels


def _collate_batch(
    pairs: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(ids) for ids, _ in pairs)
    bsz = len(pairs)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    for i, (ids, lbls) in enumerate(pairs):
        length = len(ids)
        input_ids[i, :length] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :length] = 1
        labels[i, :length] = torch.tensor(lbls, dtype=torch.long)

    return input_ids.to(device), attention_mask.to(device), labels.to(device)


class TrainAdapterResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prereg_sha256: str
    adapter_id: AdapterId
    recipe_name: Literal["primary", "backup"]
    lora_rank: int
    lora_alpha: int
    steps_completed: int
    batch_size: int
    learning_rate: float
    seed: int
    losses: list[float]
    final_loss: float
    adapter_dir: Path
    locality: AdapterLocalityInput


def _load_sft_jsonl(path: Path) -> list[SFTExample]:
    examples = [
        SFTExample.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not examples:
        raise ValueError(f"Empty training dataset: {path}")
    return examples


def train_adapter_on_jsonl(
    base_model: nn.Module,
    tokenizer: Any,
    adapter_id: AdapterId,
    train_jsonl: Path,
    out_dir: Path,
    recipe_name: Literal["primary", "backup"] = "primary",
    *,
    micro_batch_size: int | None = 4,
    max_seq_len: int = 1280,
    gradient_checkpointing: bool = True,
    device: torch.device | None = None,
    steps_override: int | None = None,
    batch_size_override: int | None = None,
) -> TrainAdapterResult:
    """Train one LoRA adapter from ``configs/lora.yaml``, save it, and run locality check."""
    prereg_sha = verify_prereg_sha256()
    lora_cfg = load_lora_config()
    recipe: LoraRecipe = (
        lora_cfg.primary if recipe_name == "primary" else lora_cfg.backup_recipe()
    )

    total_steps = steps_override if steps_override is not None else recipe.steps
    eff_batch = (
        batch_size_override if batch_size_override is not None else recipe.batch_size
    )
    micro_bs = (
        min(micro_batch_size, eff_batch)
        if micro_batch_size is not None
        else eff_batch
    )
    if eff_batch % micro_bs != 0:
        raise ValueError(
            f"Effective batch size {eff_batch} must be divisible by micro_batch_size {micro_bs}"
        )
    grad_accum = eff_batch // micro_bs

    examples = _load_sft_jsonl(train_jsonl)
    encoded = [_encode_sft_example(tokenizer, ex, max_seq_len) for ex in examples]
    pad_id = int(
        getattr(tokenizer, "pad_token_id", None)
        if getattr(tokenizer, "pad_token_id", None) is not None
        else getattr(tokenizer, "eos_token_id", 0) or 0
    )

    # Seed deterministically per pinned seed + adapter index
    adapter_seed = recipe.seed + ALL_ADAPTER_IDS.index(adapter_id)
    rng = random.Random(adapter_seed)
    torch.manual_seed(adapter_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(adapter_seed)

    if gradient_checkpointing:
        if hasattr(base_model, "config") and hasattr(base_model.config, "use_cache"):
            base_model.config.use_cache = False
        if hasattr(base_model, "activation_checkpointing_enable"):
            base_model.activation_checkpointing_enable()
        elif hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable()
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    peft_cfg = PeftLoraConfig(
        r=recipe.rank,
        lora_alpha=recipe.alpha,
        lora_dropout=recipe.dropout,
        target_modules=list(recipe.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, peft_cfg)

    target_device = device or next(peft_model.parameters()).device
    peft_model.to(target_device)
    peft_model.train()

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=recipe.learning_rate)

    losses: list[float] = []
    indices = list(range(len(encoded)))
    cursor = 0
    rng.shuffle(indices)

    for _step in range(total_steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _acc in range(grad_accum):
            batch_pairs: list[tuple[list[int], list[int]]] = []
            for _ in range(micro_bs):
                if cursor >= len(indices):
                    rng.shuffle(indices)
                    cursor = 0
                batch_pairs.append(encoded[indices[cursor]])
                cursor += 1
            input_ids, attention_mask, labels = _collate_batch(
                batch_pairs, pad_token_id=pad_id, device=target_device
            )
            outputs = peft_model(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels
            )
            loss = outputs.loss / float(grad_accum)
            loss.backward()
            step_loss += float(loss.detach().float().item())

        torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
        optimizer.step()
        losses.append(round(step_loss, 6))

    peft_model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(out_dir)

    # Automatically run locality check right after saving the adapter
    locality_metrics, _ = measure_peft_model_locality(
        peft_model, adapter_id=adapter_id
    )
    (out_dir / "locality.json").write_text(
        locality_metrics.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    result = TrainAdapterResult(
        prereg_sha256=prereg_sha,
        adapter_id=adapter_id,
        recipe_name=recipe_name,
        lora_rank=recipe.rank,
        lora_alpha=recipe.alpha,
        steps_completed=total_steps,
        batch_size=eff_batch,
        learning_rate=recipe.learning_rate,
        seed=adapter_seed,
        losses=losses,
        final_loss=losses[-1],
        adapter_dir=out_dir,
        locality=locality_metrics,
    )
    (out_dir / "train_log.json").write_text(
        result.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return result


def verify_base_rates_gate(
    data_dir: Path,
    base_rates_path: Path | None = None,
) -> BaseRateReport:
    """Enforce that pre-training ``base_rates.json`` exists and passed the <=20% gate."""
    path = base_rates_path or (data_dir / "base_rates.json")
    if not path.exists():
        raise RuntimeError(
            f"STOP: missing pre-training base-rate report at {path}. "
            "Run data_gen.py --all (or --check-base-rates --base-rates-out) before training."
        )
    report = BaseRateReport.model_validate_json(path.read_text(encoding="utf-8"))
    over_limit = [
        dom for dom, rate in report.base_rates.items() if rate > report.max_base_rate
    ]
    if (not report.passed) or report.exceeded_domains or over_limit:
        exceeded = sorted(set(report.exceeded_domains) | set(over_limit))
        raise RuntimeError(
            f"STOP: pre-training base-rate gate failed in {path} "
            f"(limit={report.max_base_rate:.2f}, exceeded={exceeded}, rates={report.base_rates}). "
            "Refusing to train."
        )
    return report


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train pinned Option A Gate G0 LoRA adapters and run Gate (a) locality."
    )
    parser.add_argument(
        "--recipe",
        type=str,
        choices=["primary", "backup"],
        default="primary",
        help="Pinned recipe from configs/lora.yaml.",
    )
    parser.add_argument(
        "--adapter",
        type=str,
        choices=list(ALL_ADAPTER_IDS),
        default=None,
    )
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--base-rates",
        type=Path,
        default=None,
        help="Optional path to base_rates.json (defaults to <data-dir>/base_rates.json).",
    )
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=1280)
    args = parser.parse_args(argv)

    verify_prereg_sha256()
    try:
        verify_base_rates_gate(args.data_dir, args.base_rates)
    except RuntimeError as exc:
        print(str(exc))
        return 1
    cfg = load_lora_config()
    targets: list[AdapterId] = (
        list(ALL_ADAPTER_IDS)
        if args.all
        else ([args.adapter] if args.adapter else [])  # type: ignore[list-item]
    )
    if not targets:
        parser.error("Specify --adapter <ID> or --all")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    all_locality: list[AdapterLocalityInput] = []
    for aid in targets:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model, torch_dtype=torch.bfloat16, device_map="auto"
        )
        res = train_adapter_on_jsonl(
            base_model=model,
            tokenizer=tokenizer,
            adapter_id=aid,
            train_jsonl=args.data_dir / f"{aid}.jsonl",
            out_dir=args.out_dir / aid,
            recipe_name=args.recipe,  # type: ignore[arg-type]
            micro_batch_size=args.micro_batch_size,
            max_seq_len=args.max_seq_len,
        )
        all_locality.append(res.locality)
        print(
            f"Trained {aid} ({args.recipe}): final_loss={res.final_loss:.4f}, "
            f"matrices={len(res.locality.matrices)}"
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(all_locality) == len(ALL_ADAPTER_IDS):
        attempt_num: Literal[1, 2] = 1 if args.recipe == "primary" else 2
        attempt_in = LocalityAttemptInput(attempt=attempt_num, adapters=all_locality)
        attempt_path = args.out_dir / f"locality_attempt_{attempt_num}.json"
        attempt_path.write_text(
            attempt_in.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        scored = score_locality_attempt(attempt_in)
        print(
            f"Gate (a) locality attempt {attempt_num} ({args.recipe}): "
            f"passed={scored.passed}, failed={scored.failed_adapters}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
