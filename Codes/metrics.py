import os
import numpy as np
from sacrebleu.metrics import BLEU, CHRF

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from Comman import norm, eval_norm


def evaluate(srcs, hyps, refs, cities, bertscore_model="bert-base-multilingual-cased"):
    from bert_score import score as bs_score
    bleu, chrf = BLEU(), CHRF(word_order=2)
    _, _, f1 = bs_score(hyps, refs, model_type=bertscore_model, batch_size=32, verbose=True)
    f1 = f1.numpy()

    hn = [eval_norm(h) for h in hyps]
    rn = [eval_norm(r) for r in refs]
    sn = [eval_norm(s) for s in srcs]
    copy = np.array([norm(h) == norm(s) for h, s in zip(hyps, srcs)], dtype=float)
    copy_n = np.array([a == b for a, b in zip(hn, sn)], dtype=float)
    oracle = np.array([norm(r) == norm(s) for r, s in zip(refs, srcs)], dtype=float)

    def block(idx):
        idx = list(idx)
        h = [hyps[i] for i in idx]; r = [refs[i] for i in idx]
        h2 = [hn[i] for i in idx]; r2 = [rn[i] for i in idx]
        return {
            "n": len(idx),
            "BLEU": round(bleu.corpus_score(h, [r]).score, 2),
            "chrF++": round(chrf.corpus_score(h, [r]).score, 2),
            "BLEU_norm": round(bleu.corpus_score(h2, [r2]).score, 2),
            "chrF++_norm": round(chrf.corpus_score(h2, [r2]).score, 2),
            "BERTScore_F1": round(float(f1[idx].mean()) * 100, 2),
            "copy_rate": round(float(copy[idx].mean()) * 100, 2),
            "copy_rate_norm": round(float(copy_n[idx].mean()) * 100, 2),
            "ref_equals_src": round(float(oracle[idx].mean()) * 100, 2),
        }

    out = {"overall": block(range(len(hyps))), "per_dialect": {},
           "bleu_signature": str(bleu.get_signature()),
           "chrf_signature": str(chrf.get_signature()),
           "bertscore_model": bertscore_model,
           "note": "*_norm = punctuation spacing + alef/yaa/diacritic normalisation applied to hyp and ref"}
    for c in sorted(set(cities)):
        out["per_dialect"][c] = block([i for i, x in enumerate(cities) if x == c])
    return out