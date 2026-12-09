import argparse, json, os, torch
from tqdm import tqdm
from Comman import *
from metrics import evaluate


def load_model(adapter=None):
    """Load the base model consistently for zero-shot and adapted evaluations."""
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(Model_name, padding_side="left")
    if torch.cuda.is_available():
        cd = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            Model_name, device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=cd))
    else:
        model = AutoModelForCausalLM.from_pretrained(Model_name, torch_dtype=torch.float32)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return tok, model.eval()


@torch.no_grad()
def generate(tok, model, rows, bs=8, prompt_profile="baseline"):
    outs = []
    eos = tok.convert_tokens_to_ids(END_TOKEN)      # stop at <|im_end|> even for base checkpoints
    # sort by length to reduce padding, restore order afterwards
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["src"]))
    res = {}
    for s in tqdm(range(0, len(order), bs), desc="generate"):
        ids = order[s:s + bs]
        prompts = [build_prompt(tok, rows[i]["city"], rows[i]["src"], profile=prompt_profile) for i in ids]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, pad_token_id=tok.pad_token_id, eos_token_id=eos, **decoding)
        for i, g in zip(ids, gen):
            res[i] = clean_output(tok.decode(g[enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return [res[i] for i in range(len(rows))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument(
        "--system",
        choices=["identity", "zeroshot", "model"],
        required=True,
        help="identity copies the source; zeroshot runs the base model; model runs an optional adapter",
    )
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--data", default="data/test.jsonl")
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--prompt-profile", choices=["baseline", "short"], default=None)
    a = ap.parse_args()
    if a.system == "zeroshot" and a.adapter:
        ap.error("--adapter cannot be used with --system zeroshot")
    if a.system == "identity" and a.adapter:
        ap.error("--adapter cannot be used with --system identity")
    # sft.py / Dpo.py / build_pairs.py all default to the "baseline" prompt -> evaluate with it
    # (pass --prompt-profile short only if you trained with --prompt-profile short)
    profile = a.prompt_profile or "baseline"

    rows = read_jsonl(a.data)[: a.limit]
    if not rows:
        ap.error(f"No evaluation rows found in {a.data}")
    if a.system == "identity":
        hyps = [r["src"] for r in rows]
    else:
        tok, model = load_model(a.adapter)
        hyps = generate(tok, model, rows, bs=a.batch_size, prompt_profile=profile)

    res = evaluate([r["src"] for r in rows], hyps, [r["ref"] for r in rows], [r["city"] for r in rows])
    res["system"] = a.name
    is_model = a.system in ("zeroshot", "model")
    res["decoding"] = decoding if is_model else "n/a"
    res["prompt_profile"] = profile if is_model else "n/a"
    if is_model:
        res["model_path"] = str(Model_name)
    os.makedirs(a.output_dir, exist_ok=True)
    json.dump(res, open(os.path.join(a.output_dir, f"{a.name}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    write_jsonl(
        [{**r, "hyp": h} for r, h in zip(rows, hyps)],
        os.path.join(a.output_dir, f"{a.name}_preds.jsonl"),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))