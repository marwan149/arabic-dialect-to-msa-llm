import glob, json
from pathlib import Path

res = {}
files = list(glob.glob("results/*.json"))
files += [str(p) for p in Path("results").rglob("*.json") if p.is_file()]
for f in sorted(set(files)):
    d = json.load(open(f, encoding="utf-8")); res[d["system"]] = d
first = ["identity", "zeroshot", "sft", "sft_dpo"]
order = [s for s in first if s in res] + [s for s in res if s not in first]
M = ["BLEU", "chrF++", "BLEU_norm", "chrF++_norm", "BERTScore_F1", "copy_rate"]

print("\n## Overall\n| system | " + " | ".join(M) + " |\n|---|" + "---|" * len(M))
for s in order:
    print(f"| {s} | " + " | ".join(str(res[s]["overall"][m]) for m in M) + " |")

cities = list(res[order[0]]["per_dialect"])
for m in M:
    print(f"\n## Per dialect: {m}\n| system | " + " | ".join(cities) + " |\n|---|" + "---|" * len(cities))
    for s in order:
        print(f"| {s} | " + " | ".join(str(res[s]["per_dialect"][c][m]) for c in cities) + " |")

print("\n## ref == src (% of sentences where copying is correct)\n" +
      ", ".join(f"{c}: {v['ref_equals_src']}%" for c, v in res[order[0]]["per_dialect"].items()))
print("\nBLEU signature:", res[order[0]]["bleu_signature"])
print("chrF signature:", res[order[0]]["chrf_signature"])
print("BERTScore model:", res[order[0]]["bertscore_model"])