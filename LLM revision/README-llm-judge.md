# LangChain LLM judge

This evaluates the prediction JSONL files in this folder using either local
Ollama inference or the hosted Gemini Developer API:

- **Meaning preservation:** 1 (mostly incorrect) to 5 (fully preserved); passing is 4 or 5.
- **Dialect residue:** 1 (no clear residue) to 5 (mostly dialect); clean is 1 or 2.
- **Combined pass:** both conditions above.

The judge compares each `src` directly with its `hyp`. It deliberately does not
use `ref`: the references in the supplied files do not consistently correspond
to their source sentences. Each returned judgment is validated against a
Pydantic schema before it is saved. Known high-confidence dialect markers are
also checked against the selected dialect, and must be cited if present in an
output. Before scoring the datasets, the selected model must pass eight
controls: one dialect-copy control per dialect, faithful formalization,
negation-reversal detection, and unrelated-meaning detection. If explicit
Arabic negation markers appear in only one of source/output, a deterministic
guard caps the meaning score at 2; both the raw model score and guarded score
are recorded.

## Free hosted API (no model download)

Gemini Developer API currently offers a free tier for selected models. Free-tier
limits apply and can change. Google states that free-tier content may be used
to improve its products, so do not send private or sensitive text. The input
corpus and outputs are sent to Google when you run with this provider. Review
[current pricing and free-tier eligibility](https://ai.google.dev/gemini-api/docs/pricing)
and [API terms](https://ai.google.dev/gemini-api/docs/terms) for your model and
region before running.

1. Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Install dependencies:

```bash
python -m pip install -r requirements-llm-judge.txt
```

3. Set the key in your shell (do not put it in the script or commit it):

```bash
export GEMINI_API_KEY='your-key'
```

4. Validate all input files, then run the calibration-backed evaluation on all
   rows:

```bash
python llm_judge.py --validate-only
python llm_judge.py --provider gemini
```

Gemini uses `gemini-3.5-flash-lite` by default; override it with `--model`.
The default input directory is the project's
`results/Qwen3.5-0.8b/` directory, which contains all four 1,000-row prediction
files. No row limit is applied. Existing per-row checkpoints are resumed, and
the default output directory remains this folder's `LLMJudge/` directory.

To judge the small paired sample (one sentence for each dialect from each
system) instead of all predictions, run:

```bash
python "LLM revision/llm_judge.py" --provider gemini --input-file "LLM revision/one_per_country_for_llm_judge.json"
```

The sample has 20 entries: 5 dialects x 4 systems. The judge writes
`one_per_country_for_llm_judge_judged.jsonl` and adds per-system comparisons to
the summary.

## Local Ollama

To avoid sending text to an API, install/start Ollama with a local model and run:

```bash
ollama pull qwen3:14b
ollama serve
python llm_judge.py --provider ollama --model qwen3:14b
```

The default provider is local Ollama; use `--provider gemini` to explicitly
enable hosted API calls. The script discovers all `*_preds.jsonl` files under
the input directory. Results are saved under
`LLMJudge/<provider>_<model>/`; judgments are checkpointed per row, so an
interrupted run can be resumed with the same provider, model, and prompt version.
If a model response still fails validation after one corrective retry, that row
is saved as rejected, listed in `summary.json`, and excluded from score
denominators; the command exits non-zero so the failure is not mistaken for a
complete clean evaluation.

Each input receives a `*_judged.jsonl` file, and `summary.json` contains overall
and per-dialect scores for each system. Set `--base-url` to use an Ollama server
at a non-default address, or `--output-dir` to choose another output folder.
Gemini sends source and output text to Google's hosted API; Ollama keeps
inference local.
