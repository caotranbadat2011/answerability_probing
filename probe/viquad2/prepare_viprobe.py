"""Resolve ViProbe index rows into passage/question pairs for probe training."""

import argparse
import hashlib
import json
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download


DATASET = "namviet157/VietDoc"
REVISION = "0bfdfa425ea6a2a7aa92b969ca9546d5d79c5bb9"
VIQUAD = "taidng/UIT-ViQuAD2.0"
VIMQA = "nguyenlab/vimqa"


@lru_cache
def source_index(repo, revision, split):
    path = hf_hub_download(
        repo, f"data/{split}-00000-of-00001.parquet",
        repo_type="dataset", revision=revision,
    )
    source = load_dataset("parquet", data_files=path, split="train")
    index = {str(example["id"]): example for example in source}
    if len(index) != len(source):
        raise ValueError(f"Duplicate source IDs in {repo}@{revision}/{split}")
    return index


def resolve(row, split):
    repo, revision, source_split, example_id, variant = (
        row[key] for key in (
            "source_repo", "source_revision", "source_split", "example_id", "variant"
        )
    )
    key = (repo, revision, source_split, example_id, variant)
    if not all(isinstance(value, str) and value.strip() for value in key):
        raise ValueError(f"Invalid source reference: {key!r}")
    if repo not in (VIQUAD, VIMQA):
        raise ValueError(f"Unsupported ViProbe source: {repo}")
    source = source_index(repo, revision, source_split).get(example_id)
    if source is None:
        raise ValueError(f"ViProbe source example not found: {key!r}")
    label = row["context_sufficient"]
    if not isinstance(label, bool):
        raise ValueError(f"Expected a boolean context_sufficient: {key!r}")

    context = source["context"]
    if repo == VIMQA:
        titles, sentences = context["title"], context["sentences"]
        indices = row["passage_indices"]
        if (len(titles) != len(sentences) or not indices
                or any(type(i) is not int or not 0 <= i < len(titles) for i in indices)
                or len(indices) != len(set(indices))):
            raise ValueError(f"Invalid VIMQA passage indices for {key!r}: {indices!r}")
        context = "\n\n".join(
            titles[i] + "\n" + " ".join(sentences[i]) for i in indices
        )
    question = source["question"]
    if not all(isinstance(value, str) and value.strip() for value in (question, context)):
        raise ValueError(f"Blank or invalid question/context: {key!r}")
    row_id = hashlib.sha256(json.dumps(key).encode("utf-8")).hexdigest()
    return dict(
        id=row_id, split=split, context=context, question=question, answerable=int(label),
        source_repo=repo, source_revision=revision, source_split=source_split,
        example_id=example_id, variant=variant,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-per-split", type=int, default=0)
    args = parser.parse_args()
    if args.limit_per_split != 0 and args.limit_per_split < 2:
        parser.error("--limit-per-split must be zero or at least two")

    dataset = load_dataset(DATASET, "ViProbe", revision=args.revision)
    groups = {}
    ids = set()
    prepared = {}
    for split in ("train", "validation"):
        rows = []
        for row in dataset[split]:
            group = (row["source_repo"], row["source_split"], row["example_id"])
            if groups.setdefault(group, split) != split:
                raise ValueError(f"Source example crosses train/validation: {group!r}")
            example = resolve(row, split)
            if example["id"] in ids:
                raise ValueError(f"Duplicate ViProbe variant for {group!r}: {example['variant']}")
            ids.add(example["id"])
            rows.append(example)
        if args.limit_per_split:
            random.Random(42).shuffle(rows)
            pilot = []
            for label in (0, 1):
                pilot.extend([row for row in rows if row["answerable"] == label]
                             [: (args.limit_per_split + label) // 2])
            rows = pilot
        if {row["answerable"] for row in rows} != {0, 1}:
            raise ValueError(f"ViProbe {split} must contain both labels")
        prepared[split] = rows

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = dict(dataset=DATASET, config="ViProbe", revision=args.revision, splits={})
    for split, rows in prepared.items():
        counts = Counter(row["answerable"] for row in rows)
        path = args.output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["splits"][split] = dict(
            rows=len(rows), sufficient=counts[1], insufficient=counts[0],
            source_variants=dict(Counter(f"{row['source_repo']}:{row['variant']}" for row in rows)),
        )
        print(f"{split}: {len(rows):,} rows, sufficient={counts[1]:,}, insufficient={counts[0]:,}",
              flush=True)
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
