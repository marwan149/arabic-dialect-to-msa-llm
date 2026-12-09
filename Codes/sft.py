# SFT: teach the model the dialect -> MSA mapping from MADAR pairs (loss only on MSA tokens).
import argparse, math, random, torch
from transformers import (AutoModelForCausalLM, BitsAndBytesConfig,
                          get_cosine_schedule_with_warmup, AutoTokenizer)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from tqdm.auto import tqdm
from Comman import *

IGNORE = -100


def encode(tok, ex, profile, max_len=192):
    p = tok(build_prompt(tok, ex["city"], ex["src"], profile), add_special_tokens=False)["input_ids"]
    a = tok(ex["ref"] + END_TOKEN, add_special_tokens=False)["input_ids"]
    a = a[:max_len - 1]
    p = p[-(max_len - len(a)):]
    ids, labels = p + a, [IGNORE] * len(p) + a
    if not any(label != IGNORE for label in labels[1:]):
        raise ValueError(f"Example {ex.get('id', '<unknown>')} has no supervised target tokens")
    return ids, labels


def collate(batch, pad_id):
    L = max(len(i) for i, _ in batch)
    ids = torch.tensor([i + [pad_id] * (L - len(i)) for i, _ in batch])
    lab = torch.tensor([l + [IGNORE] * (L - len(l)) for _, l in batch])
    att = torch.tensor([[1] * len(i) + [0] * (L - len(i)) for i, _ in batch])
    return ids, att, lab


def dev_loss(model, data, tok, bs, dev):
    model.eval(); tot, n = 0.0, 0
    with torch.no_grad():
        for i in tqdm(range(0, len(data), bs), desc="Validation", leave=False):
            ids, att, lab = [t.to(dev) for t in collate(data[i:i + bs], tok.pad_token_id)]
            tot += model(input_ids=ids, attention_mask=att, labels=lab).loss.item(); n += 1
    return tot / n


def balanced_subset(rows, limit, seed=0):
    """City-balanced subset; limit=None (or >= len) means use everything."""
    if limit is None or limit >= len(rows):
        return rows
    rng = random.Random(seed)
    groups = {c: [r for r in rows if r["city"] == c] for c in cities}
    for g in groups.values():
        rng.shuffle(g)
    quota, rem = divmod(limit, len(cities))
    sel = []
    for k, c in enumerate(cities):
        sel += groups[c][:quota + (k < rem)]
    rng.shuffle(sel)
    return sel


def eval_and_save(model, dev_d, tok, a, dev, best, tag):
    """Validate, keep the adapter if it is the best so far, then go back to train mode."""
    dl = dev_loss(model, dev_d, tok, a.bs, dev)
    tqdm.write(f"{tag} dev loss: {dl:.4f}")
    if dl < best:
        best = dl
        model.save_pretrained(a.out); tok.save_pretrained(a.out)
        tqdm.write(f"saved best -> {a.out}")
    model.train()
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ckpt/sft")
    ap.add_argument("--epochs", type=int, default=1)          # 1 fully-annealed epoch (dev loss rose after epoch 1 before)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=8)          # effective batch = bs*accum = 32
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt-profile", default="baseline", choices=["short", "baseline"])
    ap.add_argument("--max_train_samples", type=int, default=None)   # None = ALL training data
    ap.add_argument("--max_dev_samples", type=int, default=None)     # None = full dev for checkpoint selection
    ap.add_argument("--eval_every", type=int, default=400)           # optimizer steps between dev checks (0 = epoch end only)
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(Model_name)
    if dev == "cuda":
        cd = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            Model_name, device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=cd))
        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForCausalLM.from_pretrained(Model_name, torch_dtype=torch.float32).to(dev)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.1, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    all_train_rows = read_jsonl("data/train.jsonl")
    train_rows = balanced_subset(all_train_rows, a.max_train_samples)
    dev_rows = balanced_subset(read_jsonl("data/dev.jsonl"), a.max_dev_samples, seed=123)
    train = [encode(tok, r, a.prompt_profile) for r in train_rows]
    dev_d = [encode(tok, r, a.prompt_profile) for r in dev_rows]   # dev = monitoring only
    print(f"train={len(train)} dev={len(dev_d)} profile={a.prompt_profile}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    if dev == "cuda":
        from bitsandbytes.optim import PagedAdamW8bit
        opt = PagedAdamW8bit(trainable, lr=a.lr, weight_decay=0.0)
    else:
        opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=0.0)
    nb = math.ceil(len(train) / a.bs)
    steps = a.epochs * math.ceil(nb / a.accum)
    sch = get_cosine_schedule_with_warmup(opt, int(0.05 * steps), steps)

    best = float("inf")
    global_step = 0
    for ep in range(a.epochs):
        model.train(); random.shuffle(train)
        bar = tqdm(range(0, len(train), a.bs), desc=f"Train {ep + 1}/{a.epochs}", unit="batch")
        for k, i in enumerate(bar):
            ids, att, lab = [t.to(dev) for t in collate(train[i:i + a.bs], tok.pad_token_id)]
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite training loss at epoch {ep + 1}, batch {k + 1}"
                )
            (loss / a.accum).backward()
            if (k + 1) % a.accum == 0 or i + a.bs >= len(train):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); sch.step(); opt.zero_grad()
                global_step += 1
                if a.eval_every and global_step % a.eval_every == 0:
                    best = eval_and_save(model, dev_d, tok, a, dev, best, f"step {global_step}")
            bar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{sch.get_last_lr()[0]:.1e}")
        best = eval_and_save(model, dev_d, tok, a, dev, best, f"epoch {ep + 1}")
    print("done, best dev loss", round(best, 4))