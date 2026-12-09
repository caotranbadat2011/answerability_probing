# Frozen Qwen3-4B probe on Vietnamese datasets

This workflow uses the shipped TyDiQA + UDHR artifact at
`artifacts/qwen3-4b-paper-probe`. It reads hidden_states[21] (block 20),
uses the bare prompt and 1024-token budget, and keeps the artifact threshold
0.45405974088596857. It does not fit parameters or thresholds on these datasets.

| CLI dataset | Split and context source | Label |
| --- | --- | --- |
| viquad2 | validation by default; optional official test; provided context | inverse of is_impossible |
| vihealthqa | test; reference answer used as oracle context | answerable |
| r2gqa | ViRHE4QA.zip raw_excel/test.xlsx; context column | answerable |
| alqac | ALQAC 2025 private_test_GOLD.json; join relevant_articles to law.json; include options in MCQ question | answerable |
| vibidlqa | ViBiDLQA_test.csv; context column | answerable |
| vimedaqa | all config, test split; context column | answerable |

Single-class datasets measure acceptance and false refusals on supplied
evidence. Refusal recall, refusal F1, balanced accuracy and AUROC are null when
only one class is present. The ViHealthQA reference-answer condition is an oracle
diagnostic, not retrieval evaluation. Empty evidence in positive-only datasets
is skipped and counted. ALQAC missing article references fail explicitly.

Accept the ALQAC and ViBidLQA access terms on Hugging Face and set HF_TOKEN in
Molab Secrets. Use a GPU runtime for extraction. Example from the repository root:

```bash
uv venv --python 3.12 .venv-eval
uv pip install --python .venv-eval/bin/python -r requirements-probe.txt
.venv-eval/bin/python -B probe/viquad2/evaluate_external.py viquad2 \
  --out outputs/probe-eval/viquad2-smoke --limit 20
```

Use `--prepare-only` for a data-only check. Omit `--limit` for the full split.
Pass `--split all` to run every published split and write reports to split-specific
subdirectories under `--out`. ViQuAD2, ViMedAQA and R2GQA run train, validation
and test. ViHealthQA, ViBidLQA and ALQAC 2025 run train and test.
Use `--split train`, `--split validation` or `--split test` for a single split.
Choose separate output directories for different datasets and conditions.
The runner exports report.json and predictions.jsonl next to its activation cache.
See context_truncated in predictions and truncated_contexts in the report.
