import argparse, math, random, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, prepare_model_for_kbit_training
from tqdm.auto import tqdm
from Comman import *

IGNORE = -100


def enc(tok, city, src, resp, profile, max_len=192):
    p = tok(build_prompt(tok, city, src, profile), add_special_tokens=False)["input_ids"]
    r = tok(resp + END_TOKEN, add_special_tokens=False)["input_ids"]
    r = r[:max_len - 1]                      # never cut the <|im_end|> of a short answer
    p = p[-(max_len - len(r)):]
    return p + r, [IGNORE] * len(p) + r


def pad(items, pad_id):
    L = max(len(i) for i, _ in items)
    ids = torch.tensor([i + [pad_id] * (L - len(i)) for i, _ in items])
    lab = torch.tensor([l + [IGNORE] * (L - len(l)) for _, l in items])
    att = torch.tensor([[1] * len(i) + [0] * (L - len(i)) for i, _ in items])
    return ids, att, lab


def seq_logp(model, ids, att, lab):
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
    tgt = lab[:, 1:]
    mask = tgt != IGNORE
    lp = torch.gather(F.log_softmax(logits, -1), 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * mask).sum(-1), mask.sum(-1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default="ckpt/sft")
    ap.add_argument("--pairs", default="data/pairs.jsonl")
    ap.add_argument("--out", default="ckpt/dpo")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of NLL on chosen (RPO-style)")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--prompt-profile", default="baseline", choices=["short", "baseline"])
    ap.add_argument("--max_samples", type=int, default=4000)
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(Model_name)
    if dev == "cuda":
        cd = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        base = AutoModelForCausalLM.from_pretrained(
            Model_name, device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=cd))
        base = prepare_model_for_kbit_training(base)
    else:
        base = AutoModelForCausalLM.from_pretrained(Model_name, torch_dtype=torch.float32).to(dev)
    model = PeftModel.from_pretrained(base, a.sft, is_trainable=True)
    model.config.use_cache = False
    for m in model.modules():                      # policy and reference must match -> no LoRA dropout
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0

    rows = read_jsonl(a.pairs)[: a.max_samples]
    data = [(enc(tok, r["city"], r["src"], r["chosen"], a.prompt_profile),
             enc(tok, r["city"], r["src"], r["rejected"], a.prompt_profile)) for r in rows]

    # reference log-probs = the SFT policy before any DPO update
    model.eval(); ref = []
    with torch.no_grad():
        for i in tqdm(range(0, len(data), a.bs), desc="DPO reference"):
            b = data[i:i + a.bs]
            w = [t.to(dev) for t in pad([x[0] for x in b], tok.pad_token_id)]
            l = [t.to(dev) for t in pad([x[1] for x in b], tok.pad_token_id)]
            ref += list(zip(seq_logp(model, *w)[0].tolist(), seq_logp(model, *l)[0].tolist()))

    trainable = [p for p in model.parameters() if p.requires_grad]
    if dev == "cuda":
        from bitsandbytes.optim import PagedAdamW8bit
        opt = PagedAdamW8bit(trainable, lr=a.lr)
    else:
        opt = torch.optim.AdamW(trainable, lr=a.lr)
    nb = math.ceil(len(data) / a.bs)
    total = a.epochs * math.ceil(nb / a.accum)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.1 * total))))

    idx = list(range(len(data)))
    for ep in range(a.epochs):
        model.train(); random.shuffle(idx)
        bar = tqdm(range(0, len(idx), a.bs), desc=f"DPO {ep + 1}/{a.epochs}")
        for k, i in enumerate(bar):
            bi = idx[i:i + a.bs]
            w = [t.to(dev) for t in pad([data[j][0] for j in bi], tok.pad_token_id)]
            l = [t.to(dev) for t in pad([data[j][1] for j in bi], tok.pad_token_id)]
            rw = torch.tensor([ref[j][0] for j in bi], device=dev)
            rl = torch.tensor([ref[j][1] for j in bi], device=dev)
            pw, nw = seq_logp(model, *w)
            pl, _ = seq_logp(model, *l)
            margin = a.beta * ((pw - rw) - (pl - rl))
            # NLL term keeps chosen likelihood from collapsing (plain DPO often lowers both)
            loss = (-F.logsigmoid(margin) + a.alpha * (-pw / nw)).mean()
            (loss / a.accum).backward()
            if (k + 1) % a.accum == 0 or i + a.bs >= len(idx):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); sch.step(); opt.zero_grad()
            bar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{(margin > 0).float().mean().item():.2f}")
    model.save_pretrained(a.out); print("saved", a.out)