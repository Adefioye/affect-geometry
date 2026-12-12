# Same-gold donor retrieval and neuron transfer

## EXP7 donor retrieval

Use each model’s completed EXP6 cohorts of 200 GoEmotions validation and 200 test
comments. For each recipient, use its gold emotion to restrict retrieval to
strictly correct EXP2 training comments for that model with the same gold
emotion. All strictly correct training comments enter the bank, including those
outside the original neuron-discovery panels. Jaccard similarity of normalized
character 5-grams excludes near-duplicates at 0.90 or above for both methods.

- TF-IDF ranks eligible comments using cosine similarity of word unigrams and
  bigrams fitted on the full donor bank.
- Semantic retrieval ranks the same candidates by cosine similarity of
  [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
  embeddings computed locally from the raw comments.

Each method saves one donor ID per recipient in `outputs/exp7/<model>/donors.parquet`.
The table keeps the original GoEmotions comment IDs and the EXP2 sample IDs used for joins.
Ties go to the first donor in sample ID order. A missing donor is recorded as
null. The manifest records the source hashes, donor bank size, and encoder revision.
The recipient’s gold label guides donor selection, so the results are an oracle
evaluation of transfer.

## EXP8 neuron transfer

| Model | Saved top-five neuron union |
| --- | --- |
| Gemma 2 9B | EXP6 Gemma training mask |
| OLMo 2 7B Instruct | EXP5 OLMo v3 fidelity training attribution |
| Apertus 8B Instruct | EXP6 Apertus training mask |

Revalidate each frozen donor with the recipient’s label-menu order, as in EXP5.
If the donor fails strict revalidation or EXP7 found no eligible donor, keep the
baseline result for that method and record the abstention. Capture the donor’s
activation at every coordinate in the saved union. Edit the recipient’s MLP
activations at its final prompt token using
\(a_{\mathrm{edited}} = a_{\mathrm{recipient}} +
\alpha(a_{\mathrm{donor}} - a_{\mathrm{recipient}})\).
At \(\alpha=1\), the edit replaces the recipient value with the donor’s value.

For each method and model, evaluate validation strengths 0.50, 0.75, 1.00, 1.25,
1.50, 1.75, and 2.00 against a shared unedited baseline. Maximize the mean of
strict and membership top-1 accuracy. Break ties by higher membership top-1,
then by smaller distance from 1.00, then by smaller strength. Freeze both
strengths in `selected_gains.json` before running test. Evaluate only the baseline
and the two frozen interventions on test.

The default output is `outputs/exp8/<model>/`. It includes validation grid
metrics, selected-arm metrics for both splits, predictions, and all 28
label-plus-stop path scores. Predictions include the frozen donor ID and any
abstention reason. The metrics include coverage and paired changes from baseline.

## Run

Run from the repository root with the project environment and Hugging Face
dataset access configured. Gemma native inference also requires model access.

```bash
for model in gemma2 olmo2 apertus; do
  python script/run_donor_retrieval.py --model "$model"
  python script/run_donor_transfer.py --model "$model"
done
```

Use `--dry-run` to check input files without inference. Both commands accept
`--classification-dir`, `--exp6-dir`, and `--exp6-revision`. EXP8 also accepts
`--exp7-dir` and, for OLMo, `--exp5-dir` or `--exp5-revision`.
`--validation-only` stops EXP8 after freezing the validation selections. Run
the same command again without that flag to resume on test.
