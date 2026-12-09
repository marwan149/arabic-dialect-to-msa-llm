# Arabic Dialect-to-MSA Conversion with a Small LLM

This project compares zero-shot prompting, supervised fine-tuning (SFT), and
DPO-style preference optimization for converting five Arabic dialects to
Modern Standard Arabic using Qwen3.5-0.8B.

## Results

The report and aggregate test metrics are in [`report/`](report/) and
[`results/`](results/). On the 1,000-row test set, SFT achieved BLEU 14.94 and
chrF++ 35.87; DPO did not improve on SFT (BLEU 14.55, chrF++ 35.68). See
[`report/report.pdf`](report/report.pdf) for methodology and further analysis.

## Project layout

- [`Codes/`](Codes/) contains data preparation, training, generation, and
  evaluation scripts.
- [`Cloud Training/`](Cloud%20Training/) contains the Kaggle training script
  and dev-set aggregate results.
- [`LLM revision/`](LLM%20revision/) contains the optional LLM-judge script and
  usage instructions.
- [`report/`](report/) contains the project report and figure.

## Data and model files

MADAR source files, generated JSONL splits, and prediction JSONL files are not
included because they contain dataset text and redistribution rights are not
established here. Obtain the MADAR data under its applicable terms. To create
the splits, place the `MADAR.corpus.*.tsv` files in `Data/MADAR/` and run:

```bash
python Codes/prepare_data.py --raw_dir Data/MADAR --out_dir Data
```

Large base-model weight files (`.safetensors` and `.gguf`) are excluded because
they exceed GitHub's file limit. The fine-tuned SFT and DPO LoRA adapters are
included. Download the relevant base model from its model publisher to use
them. The `Models/llama.cpp`
upstream checkout is also not included; see
[`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp).

The scripts expect their Python dependencies and model checkpoints to be
installed or downloaded separately. The LLM-judge instructions explain how to
configure its optional Gemini API key without committing credentials.
