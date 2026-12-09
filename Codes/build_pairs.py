"""Preference pairs from TRAIN data only.
chosen   = MSA reference
rejected = hardest wrong output among the SFT model's own sampled + greedy outputs
           (zero-shot base-model outputs are NOT used: they are trivially bad), else the copied input.
Greedy SFT outputs on train data are often == ref (model memorised them), so we sample."""
import argparse, random, torch
from tqdm import tqdm
from sacrebleu.metrics import CHRF
from Comman import *
from generate_eval import load_model, generate


@torch.no_grad()
def sample(tok, model, rows, k, bs, profile, temperature=1.0):
    outs, eos = [], tok.convert_tokens_to_ids(END_TOKEN)
    for i in tqdm(range(0, len(rows), bs), desc="sampling"):
        batch = rows[i:i + bs]
        prompts = [build_prompt(tok, r["city"], r["src"], profile=profile) for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, do_sample=True, temperature=temperature, top_p=0.95,
                             num_return_sequences=k, max_new_tokens=decoding["max_new_tokens"],
                             pad_token_id=tok.pad_token_id, eos_token_id=eos)
        texts = [clean_output(tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True)) for g in gen]
        outs += [texts[j * k:(j + 1) * k] for j in range(len(batch))]
    return outs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="ckpt/sft")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--tau", type=float, default=80.0)   # reject only if sentence chrF++ < tau
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--prompt-profile", choices=["short", "baseline"], default="baseline")
    ap.add_argument("--out", default="data/pairs.jsonl")
    a = ap.parse_args()

    random.seed(0)
    train = read_jsonl("data/train.jsonl")       # never touches dev/test
    random.shuffle(train); train = train[: a.n]
    tok, model = load_model(a.adapter)
    samples = sample(tok, model, train, a.k, a.bs, a.prompt_profile)
    greedy = generate(tok, model, train, bs=a.bs, prompt_profile=a.prompt_profile)

    chrf = CHRF(word_order=2)
    pairs, stats = [], {"model_hard": 0, "synthetic_copy": 0, "skipped": 0}
    for n, r in enumerate(train):
        ref, src = norm(r["ref"]), norm(r["src"])
        cands = [("model_hard", c) for c in samples[n] + [greedy[n]]]
        cands = [(k, c) for k, c in cands if c and norm(c) != ref]
        scored = sorted(((chrf.sentence_score(c, [ref]).score, k, c) for k, c in cands))
        if scored and scored[0][0] < a.tau:
            _, kind, rej = scored[0]
        elif src != ref:
            kind, rej = "synthetic_copy", r["src"]
        else:
            stats["skipped"] += 1; continue
        stats[kind] += 1
        pairs.append({"city": r["city"], "src": r["src"], "chosen": r["ref"], "rejected": rej, "kind": kind})
    write_jsonl(pairs, a.out); print(len(pairs), "pairs", stats)