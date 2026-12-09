"""Evaluate the shipped frozen 4B paper probe on Vietnamese datasets."""

import argparse
import hashlib
import io
import json
import math
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_probe import auroc, binary_metrics, load_cache, predict


HF = {
    "viquad2": "taidng/UIT-ViQuAD2.0",
    "vihealthqa": "tarudesu/ViHealthQA",
    "vimedaqa": "tmnam20/ViMedAQA",
}
SPLITS = {
    "viquad2": ("train", "validation", "test"),
    "vihealthqa": ("train", "test"),
    "vimedaqa": ("train", "validation", "test"),
    "r2gqa": ("train", "validation", "test"),
    "vibidlqa": ("train", "test"),
    "alqac": ("train", "test"),
}
SOURCES = {
    "viquad2": "provided_passage",
    "vihealthqa": "gold_answer_as_context",
    "vimedaqa": "provided_passage",
    "r2gqa": "provided_passage",
    "vibidlqa": "provided_passage",
    "alqac": "gold_relevant_articles",
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def alqac_rows(laws, questions, missing_evidence):
    index = {}
    for law in laws:
        law_id = law.get("id", law.get("law_id"))
        articles = law.get("articles", law.get("items"))
        if law_id is None or not isinstance(articles, list):
            raise ValueError(f"Unknown ALQAC law schema: {list(law)}")
        for article in articles:
            aid = article.get("article_id", article.get("aid", article.get("id")))
            body = article.get("text", article.get("content", article.get("content_Article")))
            if aid is None or not isinstance(body, str) or not body.strip():
                raise ValueError(f"Unknown or empty ALQAC article schema: {list(article)}")
            key = str(law_id), str(aid)
            if key in index and index[key] != body:
                raise ValueError(f"Conflicting ALQAC article IDs: {key}")
            index[key] = body
    for row in questions:
        refs = row["relevant_articles"]
        keys = [(str(ref["law_id"]), str(ref["article_id"])) for ref in refs]
        missing = [key for key in keys if key not in index]
        if not keys or missing:
            missing_evidence.append(dict(source_id=row["question_id"], missing_articles=missing))
            continue
        context = "\n\n".join(index[key] for key in keys)
        question = row["text"]
        if choices := row.get("choices"):
            question += "\n" + "\n".join(f"{key}. {value}" for key, value in choices.items())
        yield row["question_id"], question, context, 1


def load_rows(name, split, missing_evidence):
    if name == "alqac":
        from huggingface_hub import hf_hub_download

        def download(filename):
            return read_json(hf_hub_download(
                "nguyenlab/ALQAC", f"ALQAC_2025/{filename}", repo_type="dataset"
            ))

        question_file = {"train": "train.json", "test": "private_test_GOLD.json"}[split]
        yield from alqac_rows(download("law.json"), download(question_file), missing_evidence)
        return
    if name == "r2gqa":
        from openpyxl import load_workbook

        url = "https://raw.githubusercontent.com/DoPhamPhucTinh/R2GQA/main/ViRHE4QA.zip"
        with urlopen(url, timeout=60) as response, ZipFile(io.BytesIO(response.read())) as archive:
            sheet = "val" if split == "validation" else split
            workbook = load_workbook(io.BytesIO(archive.read(f"raw_excel/{sheet}.xlsx")),
                                     read_only=True, data_only=True)
            try:
                values = workbook.active.values
                columns = next(values)
                for cells in values:
                    row = dict(zip(columns, cells))
                    if row["index"] is not None:
                        yield row["index"], row["question"], row["context"], 1
            finally:
                workbook.close()
        return
    if name == "vibidlqa":
        import csv
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("ntphuc149/ViBidLQA", f"ViBiDLQA_{split}.csv", repo_type="dataset")
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                yield index, row["question"], row["context"], 1
        return

    from datasets import load_dataset

    options = {"name": "all"} if name == "vimedaqa" else {}
    for row in load_dataset(HF[name], split=split, **options):
        if name == "viquad2":
            if not isinstance(row["is_impossible"], bool):
                raise ValueError("ViQuAD2 requires a Boolean is_impossible")
            yield row["id"], row["question"], row["context"], int(not row["is_impossible"])
        elif name == "vihealthqa":
            yield row["id"], row["question"], row["answer"], 1
        else:
            yield row["question_idx"], row["question"], row["context"], 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=SOURCES)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--prepare-only", action="store_true")
    split_option = parser.add_mutually_exclusive_group()
    split_option.add_argument("--split", choices=["train", "validation", "test", "all"])
    split_option.add_argument("--viquad-split", choices=SPLITS["viquad2"])
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit cannot be negative")

    if args.viquad_split and args.dataset != "viquad2":
        parser.error("--viquad-split only applies to viquad2")
    available = SPLITS[args.dataset]
    split = args.split or args.viquad_split or (
        "validation" if args.dataset == "viquad2" else "test"
    )
    if split == "all":
        print(f"Available splits for {args.dataset}: {', '.join(available)}", flush=True)
        for name in available:
            command = [
                sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                args.dataset, "--split", name, "--out", str(args.out / name),
                "--limit", str(args.limit),
            ]
            if args.prepare_only:
                command.append("--prepare-only")
            subprocess.run(command, check=True)
        return
    if split not in available:
        parser.error(f"{args.dataset} provides these splits: {', '.join(available)}")

    here = Path(__file__).resolve().parent
    artifact = here.parent.parent / "artifacts/qwen3-4b-paper-probe"
    config = read_json(artifact / "config.json")
    rows = []
    skipped = 0
    missing_evidence = []
    for index, (source_id, question, context, label) in enumerate(load_rows(args.dataset, split, missing_evidence)):
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Missing question for source ID {source_id}")
        if not isinstance(context, str) or not context.strip():
            if args.dataset == "viquad2":
                raise ValueError(f"Missing ViQuAD2 context for {source_id}")
            skipped += 1
            continue
        rows.append(dict(id=str(index), source_id=str(source_id), question=question,
                         context=context, answerable=label, split=split))
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No usable rows")
    args.out.mkdir(parents=True, exist_ok=True)
    prepared = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    cache_key = hashlib.sha256(prepared.encode("utf-8")).hexdigest()[:16]
    input_path = args.out / f"input-{cache_key}.jsonl"
    input_path.write_text(prepared, encoding="utf-8")
    print(f"Prepared {len(rows)} rows at {input_path}; skipped {skipped} empty contexts",
          flush=True)
    if args.dataset == "alqac":
        print(f"Skipped {len(missing_evidence)} ALQAC rows without complete gold evidence",
              flush=True)
    if args.prepare_only:
        return
    cache = args.out / f"activations-{cache_key}"
    max_len = str(config["max_len"])
    subprocess.run([
        sys.executable, "-u", str(here / "extract_activations.py"),
        "--input", str(input_path), "--out", str(cache), "--model", config["model"],
        "--max-len", max_len, "--token-budget", "4096", "--require-gpu",
    ], check=True)
    cache_config, meta, activations = load_cache(cache)
    for key in ("model", "hidden_size", "prompt_style", "pooling", "max_len"):
        if config[key] != cache_config[key]:
            raise ValueError(f"Probe/cache mismatch: {key}")
    # Artifact stores the hidden_states index. This cache starts at block 0.
    layer = int(config["hidden_state_index"]) - 1
    if not 0 <= layer < cache_config["n_layers"]:
        raise ValueError(f"Probe layer outside cache: {layer}")
    by_id = {row["id"]: row for row in rows}
    if len(meta) != len(by_id) or {row["id"] for row in meta} != set(by_id):
        raise ValueError("Activation cache does not cover the input exactly")
    with np.load(artifact / "probe.npz") as archive:
        params = {key: archive[key] for key in ("weight", "bias", "mean", "scale")}
        scores = predict(params, activations[:, layer, :])
    labels = np.asarray([by_id[row["id"]]["answerable"] for row in meta])
    threshold = config["threshold"]
    metrics = binary_metrics(scores, labels, threshold)
    both_classes = len(set(labels)) == 2
    if both_classes:
        roc = auroc(scores, labels)
        metrics["auroc"] = roc if math.isfinite(roc) else None
    else:
        for key in ("auroc", "refusal_recall", "refusal_f1", "balanced_accuracy"):
            metrics[key] = None
    if metrics["refusal_correct"] + metrics["answerable_missed"] == 0:
        metrics["refusal_precision"] = None
    report = dict(dataset=args.dataset, split=split, context_source=SOURCES[args.dataset],
                  model=config["model"], hidden_state_index=config["hidden_state_index"],
                  threshold=threshold, skipped_empty_context=skipped, rows=len(rows),
                  truncated_contexts=sum(row["context_truncated"] for row in meta)
                  if all("context_truncated" in row for row in meta) else None,
                  limit=args.limit, metrics=metrics)
    if args.dataset == "alqac":
        report["skipped_missing_evidence"] = len(missing_evidence)
        report["missing_evidence"] = missing_evidence
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row, score, label in zip(meta, scores, labels):
            result = dict(id=by_id[row["id"]]["source_id"], question=row["question"],
                          answerable=int(label), prob_answerable=float(score),
                          context_truncated=row.get("context_truncated"),
                          pred_answerable=bool(score >= threshold))
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    summary = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (args.out / "report.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
