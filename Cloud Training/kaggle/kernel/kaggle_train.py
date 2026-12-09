import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

# Kaggle T4 x2: P2P over NCCL can hang on some instances; disabling it is safe.
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Install dependencies only once, in the launcher process (not in the worker processes).
if "LOCAL_RANK" not in os.environ:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "transformers>=5.17,<6",
            "peft",
            "bitsandbytes",
            "accelerate",
            "sacrebleu",
            "tqdm",
            "flash-linear-attention",  # fast kernels for Qwen3.5 linear-attention layers
        ],
        check=True,
    )

import torch
import torch.distributed as dist
import torch.nn.functional as F
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from sacrebleu.metrics import BLEU, CHRF
from tqdm.auto import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)


WORK_DIR = Path("/kaggle/working")
INPUT_ROOT = Path("/kaggle/input")
DATA_DIR = WORK_DIR / "data"
MODEL_NAME = "Qwen/Qwen3.5-0.8B"
END_TOKEN = "<|im_end|>"
IGNORE = -100
CITIES = ["CAI", "DOH", "BEI", "TUN", "RAB"]
CITY_NAMES = {
    "CAI": "اللهجة المصرية (القاهرة)",
    "DOH": "اللهجة القطرية (الدوحة)",
    "BEI": "اللهجة اللبنانية (بيروت)",
    "TUN": "(تونس) اللهجة التونسية",
    "RAB": "اللهجة المغربية (الرباط)",
}
BASELINE_CITY_NAMES = {
    "CAI": "مصرية",
    "DOH": "خليجية",
    "BEI": "شامية",
    "TUN": "تونسية",
    "RAB": "مغربية",
}
BASELINE_SYSTEM = """أنت محول متخصص باللهجات العربية.

الهدف: تحويل الجملة العربية العامية إلى العربية الفصحى الحديثة.

القواعد:
- حافظ على المعنى بالكامل والأسماء والأرقام والنفي والزمن ونوع الجملة.
- استخدم صياغة فصحى حديثة طبيعية، ولا تجعلها ترجمة حرفية.
- لا تنقل العامية إلى المخرج إذا أمكن استبدالها بلفظ فصيح.
- لا تضف أو تحذف معلومات.
- أخرج جملة واحدة فقط، بلا علامات اقتباس وبلا شرح وبلا تسمية.
"""
SHORT_SYSTEM = "حوّل الجملة من اللهجة العربية إلى الفصحى الحديثة. أخرج الجملة الفصحى فقط."

# Distributed state (filled by setup_distributed()).
RANK = 0
WORLD = 1
LOCAL_RANK = 0


def log(*args):
    if RANK == 0:
        print(*args, flush=True)


def barrier():
    if WORLD > 1:
        dist.barrier()


def setup_distributed():
    global RANK, WORLD, LOCAL_RANK
    if "LOCAL_RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        LOCAL_RANK = int(os.environ["LOCAL_RANK"])
        RANK = int(os.environ["RANK"])
        WORLD = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(LOCAL_RANK)
        dist.init_process_group(backend="nccl", timeout=timedelta(hours=3))
    else:
        torch.cuda.set_device(0)


def launch_multi_gpu_if_needed():
    """If several GPUs are visible and we are not already under torchrun, re-launch with torchrun."""
    if "LOCAL_RANK" in os.environ:
        return
    gpus = torch.cuda.device_count()
    if gpus < 2:
        return
    print(f"Detected {gpus} GPUs -> launching distributed training", flush=True)
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={gpus}",
        os.path.abspath(__file__),
        *sys.argv[1:],
    ]
    sys.exit(subprocess.call(command))


def shard(items):
    """Give each rank an equally sized slice (extra items are dropped so step counts match)."""
    if WORLD == 1:
        return list(items)
    usable = len(items) // WORLD * WORLD
    if usable == 0:
        raise ValueError(f"Need at least {WORLD} items to shard across {WORLD} GPUs")
    return list(items[:usable][RANK::WORLD])


def sync_grads(params):
    """Average gradients of the (small) trainable LoRA parameters across GPUs."""
    if WORLD == 1:
        return
    flat = torch.cat(
        [
            (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float()
            for p in params
        ]
    )
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat /= WORLD
    offset = 0
    for p in params:
        count = p.numel()
        p.grad = flat[offset : offset + count].view_as(p).to(p.dtype).clone()
        offset += count


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def write_jsonl(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_prompt(tokenizer, city, sentence, profile):
    if profile == "baseline":
        system = BASELINE_SYSTEM
        instruction = (
            f"أعد كتابة الجملة التالية، المكتوبة بلهجة {BASELINE_CITY_NAMES[city]}، بالعربية الفصحى الحديثة "
            "مع الحفاظ على المعنى والأسماء ومستوى الأدب. اكتب الجملة الفصحى فقط بدون أي شرح."
        )
        user_content = f"{instruction}\n\nالجملة: {sentence}"
    elif profile == "short":
        system = SHORT_SYSTEM
        user_content = f"حوّل إلى الفصحى ({CITY_NAMES[city]}):\n{sentence}"
    else:
        raise ValueError(f"Unknown prompt profile: {profile}")

    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def encode(tokenizer, city, source, response, profile, max_len=192):
    prompt = tokenizer(
        build_prompt(tokenizer, city, source, profile),
        add_special_tokens=False,
    )["input_ids"]
    answer = tokenizer(response + END_TOKEN, add_special_tokens=False)["input_ids"]
    answer = answer[: max_len - 1]
    prompt = prompt[-(max_len - len(answer)) :]
    ids = prompt + answer
    labels = [IGNORE] * len(prompt) + answer
    if not any(label != IGNORE for label in labels[1:]):
        raise ValueError("An example has no target tokens after sequence truncation")
    return ids, labels


def collate(batch, pad_id):
    length = max(len(ids) for ids, _ in batch)
    ids = torch.tensor([tokens + [pad_id] * (length - len(tokens)) for tokens, _ in batch])
    labels = torch.tensor(
        [target + [IGNORE] * (length - len(target)) for _, target in batch]
    )
    attention = torch.tensor(
        [[1] * len(tokens) + [0] * (length - len(tokens)) for tokens, _ in batch]
    )
    return ids, attention, labels


def balanced_subset(rows, limit, seed=0):
    """City-balanced subset. Uses its own RNG so every rank gets the identical subset."""
    # limit=None (or >= len(rows)) means "use everything".
    if limit is None or limit >= len(rows):
        return rows
    rng = random.Random(seed)
    groups = {city: [row for row in rows if row["city"] == city] for city in CITIES}
    for group in groups.values():
        rng.shuffle(group)
    quota, remainder = divmod(limit, len(CITIES))
    selected = []
    for index, city in enumerate(CITIES):
        selected.extend(groups[city][: quota + (index < remainder)])
    rng.shuffle(selected)
    return selected


def load_dataset():
    input_dir = next(
        (
            path.parent
            for path in INPUT_ROOT.rglob("train.jsonl")
            if (path.parent / "dev.jsonl").is_file()
        ),
        None,
    )
    if input_dir is None:
        raise FileNotFoundError(
            f"Could not find train.jsonl and dev.jsonl anywhere under {INPUT_ROOT}"
        )
    if RANK == 0:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for name in ("train.jsonl", "dev.jsonl"):
            shutil.copy2(input_dir / name, DATA_DIR / name)
    # Every rank reads straight from the (read-only) input dir: no copy race.
    train = read_jsonl(input_dir / "train.jsonl")
    dev = read_jsonl(input_dir / "dev.jsonl")
    if not train or not dev:
        raise ValueError("Training and development data must both contain examples")
    return train, dev


def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU is unavailable; enable GPU before starting training.")
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map={"": LOCAL_RANK},  # each process keeps its own full copy on its own GPU
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        ),
    )
    return prepare_model_for_kbit_training(model)


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.convert_tokens_to_ids(END_TOKEN) is None:
        raise ValueError(f"Tokenizer does not recognize the required end token {END_TOKEN}")
    return tokenizer


def dev_loss(model, data, tokenizer, batch_size):
    model.eval()
    local_data = data[RANK::WORLD]
    total_loss, batches = 0.0, 0
    with torch.no_grad():
        for start in tqdm(
            range(0, len(local_data), batch_size),
            desc="Validation",
            leave=False,
            disable=RANK != 0,
        ):
            ids, attention, labels = [
                tensor.cuda()
                for tensor in collate(
                    local_data[start : start + batch_size], tokenizer.pad_token_id
                )
            ]
            loss = model(
                input_ids=ids,
                attention_mask=attention,
                labels=labels,
            ).loss.item()
            if not math.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite validation loss at batch {batches + 1}"
                )
            total_loss += loss
            batches += 1
    stats = torch.tensor([total_loss, float(batches)], device="cuda", dtype=torch.float64)
    if WORLD > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    return (stats[0] / stats[1].clamp(min=1)).item()


def eval_and_save(model, val_data, tokenizer, args, best_loss, tag):
    """Validate, keep the adapter if it is the best so far, then return to train mode."""
    loss = dev_loss(model, val_data, tokenizer, args.bs)
    log(f"{tag} dev loss: {loss:.4f}")
    if loss < best_loss:
        best_loss = loss
        if RANK == 0:
            Path(args.sft_out).mkdir(parents=True, exist_ok=True)
            model.save_pretrained(args.sft_out)
            tokenizer.save_pretrained(args.sft_out)
            print(f"saved best SFT adapter -> {args.sft_out}", flush=True)
    barrier()
    model.train()
    return best_loss


def run_sft(args, train_rows, dev_rows, tokenizer):
    model = load_model()
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.1,
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        ),
    )
    if RANK == 0:
        model.print_trainable_parameters()

    train = [
        encode(tokenizer, row["city"], row["src"], row["ref"], args.prompt_profile)
        for row in train_rows
    ]
    # Smaller fixed, city-balanced validation subset so mid-epoch checks stay cheap.
    val_rows = balanced_subset(dev_rows, args.val_samples, seed=123)
    val_data = [
        encode(tokenizer, row["city"], row["src"], row["ref"], args.prompt_profile)
        for row in val_rows
    ]
    log(
        f"SFT train={len(train)} val={len(val_data)} profile={args.prompt_profile} "
        f"gpus={WORLD} effective_batch={args.bs * args.accum * WORLD}"
    )

    # Make sure all ranks start from identical LoRA weights.
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if WORLD > 1:
        for parameter in trainable:
            dist.broadcast(parameter.data, src=0)

    from bitsandbytes.optim import PagedAdamW8bit

    optimizer = PagedAdamW8bit(trainable, lr=args.lr, weight_decay=0.0)
    local_len = len(train) // WORLD
    batches = math.ceil(local_len / args.bs)
    total_steps = args.epochs * math.ceil(batches / args.accum)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(0.05 * total_steps), total_steps
    )

    best_loss = float("inf")
    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        order = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(order)  # identical on every rank
        local = [train[index] for index in shard(order)]
        progress = tqdm(
            range(0, len(local), args.bs),
            desc=f"SFT {epoch + 1}/{args.epochs}",
            unit="batch",
            disable=RANK != 0,
        )
        for batch_index, start in enumerate(progress):
            ids, attention, labels = [
                tensor.cuda()
                for tensor in collate(
                    local[start : start + args.bs], tokenizer.pad_token_id
                )
            ]
            loss = model(
                input_ids=ids,
                attention_mask=attention,
                labels=labels,
            ).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite SFT loss at epoch {epoch + 1}, batch {batch_index + 1}"
                )
            (loss / args.accum).backward()
            if (batch_index + 1) % args.accum == 0 or start + args.bs >= len(local):
                sync_grads(trainable)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                if args.eval_every and global_step % args.eval_every == 0:
                    best_loss = eval_and_save(
                        model, val_data, tokenizer, args, best_loss, f"step {global_step}"
                    )
            progress.set_postfix(
                loss=f"{loss.item():.3f}",
                lr=f"{scheduler.get_last_lr()[0]:.1e}",
            )

        best_loss = eval_and_save(
            model, val_data, tokenizer, args, best_loss, f"epoch {epoch + 1}"
        )
    log("SFT done, best dev loss", round(best_loss, 4))
    del model
    torch.cuda.empty_cache()


def generate(tokenizer, model, rows, batch_size, profile, do_sample=False, n=1):
    outputs = []
    eos_id = tokenizer.convert_tokens_to_ids(END_TOKEN)
    tokenizer.padding_side = "left"
    for start in tqdm(
        range(0, len(rows), batch_size), desc="Generate", disable=RANK != 0
    ):
        batch = rows[start : start + batch_size]
        prompts = [
            build_prompt(tokenizer, row["city"], row["src"], profile) for row in batch
        ]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(model.device)
        generation_args = {
            "do_sample": do_sample,
            "num_return_sequences": n,
            "max_new_tokens": 96,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": eos_id,
        }
        if do_sample:
            generation_args.update(temperature=1.0, top_p=0.95)
        with torch.no_grad():
            generated = model.generate(**encoded, **generation_args)
        decoded = [
            tokenizer.decode(
                sequence[encoded["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ).strip()
            for sequence in generated
        ]
        if n == 1:
            outputs.extend(decoded)
        else:
            outputs.extend(
                [decoded[index * n : (index + 1) * n] for index in range(len(batch))]
            )
    tokenizer.padding_side = "right"
    return outputs


def build_pairs(args, train_rows, tokenizer):
    rows = list(train_rows)
    random.Random(args.seed).shuffle(rows)  # identical on every rank
    rows = rows[: args.max_pair_samples]
    if not rows:
        raise ValueError("No training examples available for preference-pair generation")
    rows = rows[RANK::WORLD]  # each GPU generates for its own share

    model = load_model()
    model = PeftModel.from_pretrained(model, args.sft_out)
    model.eval()
    sampled = generate(
        tokenizer,
        model,
        rows,
        args.pair_batch_size,
        args.prompt_profile,
        do_sample=True,
        n=args.samples_per_prompt,
    )
    greedy = generate(
        tokenizer, model, rows, args.pair_batch_size, args.prompt_profile
    )

    # Rejected answers come only from the SFT model's own mistakes (no zero-shot base outputs),
    # so DPO learns "be more accurate" instead of "don't sound like the untuned model".
    chrf = CHRF(word_order=2)
    pairs = []
    counts = {"model_hard": 0, "synthetic_copy": 0, "skipped": 0}
    for index, row in enumerate(rows):
        reference = " ".join(row["ref"].split())
        source = " ".join(row["src"].split())
        candidates = [
            ("model_hard", candidate)
            for candidate in sampled[index] + [greedy[index]]
        ]
        candidates = [
            (kind, candidate)
            for kind, candidate in candidates
            if candidate and " ".join(candidate.split()) != reference
        ]
        scored = sorted(
            (
                chrf.sentence_score(candidate, [row["ref"]]).score,
                kind,
                candidate,
            )
            for kind, candidate in candidates
        )
        if scored and scored[0][0] < args.tau:
            _, kind, rejected = scored[0]
        elif source != reference:
            kind, rejected = "synthetic_copy", row["src"]
        else:
            counts["skipped"] += 1
            continue
        counts[kind] += 1
        pairs.append(
            {
                "id": row.get("id"),
                "city": row["city"],
                "src": row["src"],
                "chosen": row["ref"],
                "rejected": rejected,
                "kind": kind,
            }
        )

    # Gather every GPU's pairs on all ranks, rank 0 writes the file.
    if WORLD > 1:
        gathered = [None] * WORLD
        dist.all_gather_object(gathered, (pairs, counts))
        pairs = [pair for part_pairs, _ in gathered for pair in part_pairs]
        counts = {
            key: sum(part_counts[key] for _, part_counts in gathered) for key in counts
        }
    if not pairs:
        raise ValueError("Preference-pair generation produced no usable pairs")
    if RANK == 0:
        write_jsonl(pairs, Path(args.pairs_out))
        print(f"Saved {len(pairs)} preference pairs to {args.pairs_out}: {counts}", flush=True)
    barrier()
    del model
    torch.cuda.empty_cache()


def sequence_logp(model, batch):
    ids, attention, labels = [tensor.cuda() for tensor in batch]
    logits = model(input_ids=ids, attention_mask=attention).logits[:, :-1].float()
    targets = labels[:, 1:]
    mask = targets != IGNORE
    token_logp = torch.gather(
        F.log_softmax(logits, dim=-1),
        2,
        targets.clamp(min=0).unsqueeze(-1),
    ).squeeze(-1)
    return (token_logp * mask).sum(-1), mask.sum(-1)


def run_dpo(args, tokenizer):
    pairs = read_jsonl(Path(args.pairs_out))
    if args.max_dpo_samples is not None:
        pairs = pairs[: args.max_dpo_samples]
    if not pairs:
        raise ValueError(f"No DPO preference pairs found in {args.pairs_out}")
    pairs = shard(pairs)  # each GPU trains on its own share
    data = [
        (
            encode(tokenizer, row["city"], row["src"], row["chosen"], args.prompt_profile),
            encode(tokenizer, row["city"], row["src"], row["rejected"], args.prompt_profile),
        )
        for row in pairs
    ]
    log(
        f"DPO pairs per GPU={len(data)} gpus={WORLD} "
        f"effective_batch={args.dpo_batch_size * args.dpo_accum * WORLD}"
    )

    model = load_model()
    model = PeftModel.from_pretrained(model, args.sft_out, is_trainable=True)
    model.config.use_cache = False
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]

    reference_logps = []
    model.eval()
    with torch.no_grad():
        for start in tqdm(
            range(0, len(data), args.dpo_batch_size),
            desc="DPO reference",
            disable=RANK != 0,
        ):
            batch = data[start : start + args.dpo_batch_size]
            chosen_batch = collate(
                [example[0] for example in batch], tokenizer.pad_token_id
            )
            rejected_batch = collate(
                [example[1] for example in batch], tokenizer.pad_token_id
            )
            chosen_logp, _ = sequence_logp(model, chosen_batch)
            rejected_logp, _ = sequence_logp(model, rejected_batch)
            reference_logps.extend(
                zip(chosen_logp.tolist(), rejected_logp.tolist())
            )

    from bitsandbytes.optim import PagedAdamW8bit

    optimizer = PagedAdamW8bit(trainable, lr=args.dpo_lr)
    batches = math.ceil(len(data) / args.dpo_batch_size)
    total_steps = args.dpo_epochs * math.ceil(batches / args.dpo_accum)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / max(1, int(0.1 * total_steps))),
    )
    indices = list(range(len(data)))
    for epoch in range(args.dpo_epochs):
        model.train()
        random.Random(args.seed + 1000 * (RANK + 1) + epoch).shuffle(indices)
        progress = tqdm(
            range(0, len(indices), args.dpo_batch_size),
            desc=f"DPO {epoch + 1}/{args.dpo_epochs}",
            disable=RANK != 0,
        )
        for batch_index, start in enumerate(progress):
            batch_indices = indices[start : start + args.dpo_batch_size]
            chosen = collate(
                [data[index][0] for index in batch_indices], tokenizer.pad_token_id
            )
            rejected = collate(
                [data[index][1] for index in batch_indices], tokenizer.pad_token_id
            )
            ref_chosen = torch.tensor(
                [reference_logps[index][0] for index in batch_indices],
                device="cuda",
            )
            ref_rejected = torch.tensor(
                [reference_logps[index][1] for index in batch_indices],
                device="cuda",
            )
            chosen_logp, chosen_tokens = sequence_logp(model, chosen)
            rejected_logp, _ = sequence_logp(model, rejected)
            margin = args.beta * (
                (chosen_logp - ref_chosen) - (rejected_logp - ref_rejected)
            )
            loss = (
                -F.logsigmoid(margin)
                + args.alpha * (-chosen_logp / chosen_tokens.clamp(min=1))
            ).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite DPO loss at epoch {epoch + 1}, batch {batch_index + 1}"
                )
            (loss / args.dpo_accum).backward()
            if (
                (batch_index + 1) % args.dpo_accum == 0
                or start + args.dpo_batch_size >= len(indices)
            ):
                sync_grads(trainable)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            progress.set_postfix(
                loss=f"{loss.item():.3f}",
                accuracy=f"{(margin > 0).float().mean().item():.2f}",
            )

    if RANK == 0:
        Path(args.dpo_out).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(args.dpo_out)
        tokenizer.save_pretrained(args.dpo_out)
        print(f"Saved DPO adapter to {args.dpo_out}", flush=True)
    barrier()
    del model
    torch.cuda.empty_cache()


def run_eval(args, dev_rows, tokenizer):
    """Generate on dev with each saved adapter and report chrF++/BLEU/copy-rate (overall and per city)."""
    rows = balanced_subset(dev_rows, args.eval_samples, seed=7)
    local = rows[RANK::WORLD]
    for name, path in (("sft", args.sft_out), ("dpo", args.dpo_out)):
        if not Path(path).is_dir():
            log(f"[{name}] adapter not found at {path}, skipping")
            continue
        model = PeftModel.from_pretrained(load_model(), path)
        model.eval()
        hyps = generate(tokenizer, model, local, args.eval_batch_size, args.prompt_profile)
        part = list(zip(local, hyps))
        if WORLD > 1:
            gathered = [None] * WORLD
            dist.all_gather_object(gathered, part)
            part = [item for group in gathered for item in group]
        if RANK == 0:
            refs = [[row["ref"] for row, _ in part]]
            hyp = [h for _, h in part]
            chrf = CHRF(word_order=2).corpus_score(hyp, refs).score
            bleu = BLEU().corpus_score(hyp, refs).score
            copy_rate = sum(h.strip() == r["src"].strip() for r, h in part) / len(part)
            print(
                f"[{name}] n={len(part)} chrF++={chrf:.2f} BLEU={bleu:.2f} "
                f"copy_rate={copy_rate:.2%}",
                flush=True,
            )
            for city in CITIES:
                sub = [(r, h) for r, h in part if r["city"] == city]
                if sub:
                    score = (
                        CHRF(word_order=2)
                        .corpus_score([h for _, h in sub], [[r["ref"] for r, _ in sub]])
                        .score
                    )
                    print(f"   {city}: chrF++={score:.2f}", flush=True)
            write_jsonl(
                [
                    {"src": r["src"], "ref": r["ref"], "hyp": h, "city": r["city"]}
                    for r, h in part
                ],
                WORK_DIR / f"eval_{name}.jsonl",
            )
        barrier()
        del model
        torch.cuda.empty_cache()


def parse_args():
    parser = argparse.ArgumentParser(
        description="SFT and DPO fine-tuning for Qwen3.5-0.8B on MADAR (multi-GPU)"
    )
    parser.add_argument("--stage", choices=("all", "sft", "dpo", "eval"), default="all")
    parser.add_argument("--sft-out", default=str(WORK_DIR / "ckpt" / "sft_qwen3.5-0.8b"))
    parser.add_argument("--dpo-out", default=str(WORK_DIR / "ckpt" / "dpo_qwen3.5-0.8b"))
    parser.add_argument("--pairs-out", default=str(DATA_DIR / "pairs.jsonl"))
    # One fully annealed epoch: dev loss in the previous run was best after epoch 1 and rose after.
    parser.add_argument("--epochs", type=int, default=1)
    # Per-GPU values. Effective batch = bs * accum * num_gpus.
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prompt-profile", choices=("baseline", "short"), default="baseline"
    )
    # Default None = use ALL data. Pass a number only to subsample (balanced across the 5 cities).
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-dev-samples", type=int, default=None)
    # Checkpoint selection during SFT (optimizer steps between validations; 0 = epoch end only).
    parser.add_argument("--eval-every", type=int, default=400)
    parser.add_argument("--val-samples", type=int, default=None)  # None = full dev for loss
    # Generation-based evaluation (--stage eval).
    parser.add_argument("--eval-samples", type=int, default=600)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    # Preference pairs / DPO.
    parser.add_argument("--max-pair-samples", type=int, default=4000)
    parser.add_argument("--samples-per-prompt", type=int, default=2)
    parser.add_argument("--pair-batch-size", type=int, default=2)
    parser.add_argument("--tau", type=float, default=80.0)
    parser.add_argument("--dpo-epochs", type=int, default=1)
    parser.add_argument("--dpo-batch-size", type=int, default=1)
    parser.add_argument("--dpo-accum", type=int, default=8)
    parser.add_argument("--dpo-lr", type=float, default=3e-5)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--max-dpo-samples", type=int, default=4000)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.epochs < 1 or args.dpo_epochs < 1:
        raise ValueError("Epoch counts must be at least one")
    if args.bs < 1 or args.accum < 1 or args.dpo_batch_size < 1 or args.dpo_accum < 1:
        raise ValueError("Batch sizes and gradient accumulation counts must be positive")
    if args.samples_per_prompt < 1 or args.max_pair_samples < 1:
        raise ValueError("Pair sample limits must be positive")
    if args.eval_every < 0:
        raise ValueError("--eval-every must be zero or positive")
    if args.val_samples is not None and args.val_samples < 1:
        raise ValueError("--val-samples must be positive")
    if args.eval_samples < 1 or args.eval_batch_size < 1:
        raise ValueError("Validation/eval sample counts and batch size must be positive")
    if args.max_train_samples is not None and args.max_train_samples < 1:
        raise ValueError("--max-train-samples must be positive")
    if args.max_dev_samples is not None and args.max_dev_samples < 1:
        raise ValueError("--max-dev-samples must be positive")
    if args.max_dpo_samples is not None and args.max_dpo_samples < 1:
        raise ValueError("--max-dpo-samples must be positive")

    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU is unavailable; enable GPU before starting training.")

    # Several GPUs and not yet under torchrun: re-launch this script with one process per GPU.
    launch_multi_gpu_if_needed()
    setup_distributed()

    random.seed(args.seed)
    torch.manual_seed(args.seed + RANK)  # different sampling noise per GPU
    log(f"Using {WORLD} GPU(s): {torch.cuda.get_device_name(LOCAL_RANK)}")

    all_train_rows, all_dev_rows = load_dataset()
    # Use all data unless a limit was explicitly passed on the command line.
    train_rows = balanced_subset(all_train_rows, args.max_train_samples)
    dev_rows = balanced_subset(all_dev_rows, args.max_dev_samples)
    tokenizer = load_tokenizer()
    log(
        f"Available train={len(all_train_rows)} dev={len(all_dev_rows)}; "
        f"selected train={len(train_rows)} dev={len(dev_rows)}"
    )

    if args.stage in ("all", "sft"):
        run_sft(args, train_rows, dev_rows, tokenizer)
    if args.stage in ("all", "dpo"):
        sft_adapter = Path(args.sft_out)
        if not sft_adapter.is_dir():
            raise FileNotFoundError(
                f"SFT adapter not found at {sft_adapter}; run with --stage sft or --stage all first"
            )
        pairs_path = Path(args.pairs_out)
        if args.stage == "all" or not pairs_path.is_file():
            build_pairs(args, train_rows, tokenizer)
        run_dpo(args, tokenizer)
    if args.stage in ("all", "eval"):
        run_eval(args, dev_rows, tokenizer)

    if WORLD > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()