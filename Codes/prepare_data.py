import argparse
from pathlib import Path

import pandas as pd
from Comman import cities, norm, write_jsonl


SPLITS = {
    "train": {"corpus-6-train", "corpus-6-test-corpus-26-train"},
    "dev": {"corpus-6-dev", "corpus-6-test-corpus-26-dev"},
    "test": {"corpus-6-test-corpus-26-test"},
}
REQUIRED_COLUMNS = {"sentID.BTEC", "split", "lang", "sent"}


def read_raw(path):
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing MADAR columns: {', '.join(sorted(missing))}")
    df["sent"] = df["sent"].map(norm)
    return df


def build_split(dialect_df, msa_df, split_labels):
    dialect_rows = dialect_df[dialect_df["split"].isin(split_labels)]
    msa_rows = msa_df[msa_df["split"].isin(split_labels)][["sentID.BTEC", "split", "sent"]]
    msa_rows = msa_rows.rename(columns={"sent": "ref"})
    if msa_rows.duplicated(["sentID.BTEC", "split"]).any():
        raise ValueError("The MSA corpus has duplicate sentence IDs within a split")

    aligned = dialect_rows.merge(
        msa_rows,
        on=["sentID.BTEC", "split"],
        how="inner",
        validate="many_to_one",
    )
    rows = []
    for row in aligned.to_dict("records"):
        rows.append({
            "id": row["sentID.BTEC"],
            "city": row["lang"],
            "src": row["sent"],
            "ref": row["ref"],
        })
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", default="Data/MADAR")
    ap.add_argument("--msa_file", default=None)
    ap.add_argument("--out_dir", default="data")
    a = ap.parse_args()

    raw_dir = Path(a.raw_dir)
    msa_path = Path(a.msa_file) if a.msa_file else raw_dir / "MADAR.corpus.MSA.tsv"
    if not msa_path.is_file():
        raise FileNotFoundError(
            f"MSA reference corpus not found: {msa_path}. "
            "The dialect TSVs alone cannot be used for supervised training or reference-based evaluation."
        )

    msa_df = read_raw(msa_path)
    msa_df = msa_df[msa_df["lang"] == "MSA"]
    if msa_df.empty:
        raise ValueError(f"{msa_path} contains no rows labeled with lang=MSA")

    dialect_frames = [
        read_raw(path)
        for path in sorted(raw_dir.glob("MADAR.corpus.*.tsv"))
        if path.resolve() != msa_path.resolve()
    ]
    dialect_frames = [
        df[df["lang"].isin(cities)]
        for df in dialect_frames
    ]
    dialect_frames = [df for df in dialect_frames if not df.empty]
    if not dialect_frames:
        raise ValueError(f"No dialect files for selected cities {cities} found in {raw_dir}")
    dialect_df = pd.concat(dialect_frames, ignore_index=True)

    splits = {
        name: build_split(dialect_df, msa_df, labels)
        for name, labels in SPLITS.items()
    }
    if any(not rows for rows in splits.values()):
        raise ValueError(
            "At least one output split has no aligned dialect/MSA pairs. "
            "Check that the MSA file uses matching sentence IDs and split labels."
        )

    # text-level leakage guard: drop train/dev rows whose source (same city) or MSA reference
    # also appears in the test set under a different sentence ID
    test_src = {(r["city"], r["src"]) for r in splits["test"]}
    test_ref = {r["ref"] for r in splits["test"]}
    for name in ("train", "dev"):
        kept = [r for r in splits[name] if (r["city"], r["src"]) not in test_src and r["ref"] not in test_ref]
        print(f"{name}: dropped {len(splits[name]) - len(kept)} rows duplicated in test")
        splits[name] = kept

    train_ids = {row["id"] for row in splits["train"]}
    test_ids = {row["id"] for row in splits["test"]}
    if train_ids & test_ids:
        raise ValueError("Sentence IDs overlap between training and test splits")

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for s, rows in splits.items():
        write_jsonl(rows, out_dir / f"{s}.jsonl")
        by = pd.Series([row["city"] for row in rows]).value_counts().to_dict()
        print(s, len(rows), by)