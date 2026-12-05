# EXP2 test-set accuracy and archive comparison

The completed `membership-top1-test-v1` run and each model’s pinned Hugging Face archive cover the same 4,590 single-label GoEmotions test samples. Pairing by unique sample ID confirmed that gold labels, source rows, text hashes, and rendered prompts matched. All fresh generation and membership scores were complete.

## Test accuracy

Each cell shows accuracy and the number correct out of 4,590. Changes are fresh minus archived in percentage points, calculated before rounding.

| Model | Metric | Fresh | Hugging Face archive | Change (pp) |
| --- | --- | ---: | ---: | ---: |
| Gemma 2 9B | Strict | 8.63% (396) | 8.37% (384) | +0.26 |
| Gemma 2 9B | Relaxed | 17.30% (794) | 17.15% (787) | +0.15 |
| Gemma 2 9B | Membership top-1 | 23.46% (1,077) | Unavailable | — |
| OLMo 2 7B Instruct | Strict | 26.64% (1,223) | 26.64% (1,223) | 0.00 |
| OLMo 2 7B Instruct | Relaxed | 26.64% (1,223) | 26.64% (1,223) | 0.00 |
| OLMo 2 7B Instruct | Membership top-1 | 25.64% (1,177) | Unavailable | — |
| Apertus 8B Instruct | Strict | 22.79% (1,046) | 22.57% (1,036) | +0.22 |
| Apertus 8B Instruct | Relaxed | 22.79% (1,046) | 22.57% (1,036) | +0.22 |
| Apertus 8B Instruct | Membership top-1 | 22.18% (1,018) | Unavailable | — |

Strict scoring requires the whole normalized generated answer to match the gold label. Relaxed scoring also accepts a matching first word. Membership top-1 selects the highest summed token log probability across the 28 canonical label-plus-stop continuations. The archived Parquets lack membership scores, so there is no archived membership accuracy to compare.

OLMo 2 led all three fresh metrics. Gemma 2 and Apertus gained 12 and 10 strictly correct samples, respectively. Within the fresh run, membership top-1 scored 6.17 percentage points above relaxed accuracy for Gemma 2 and slightly below it for OLMo 2 and Apertus.

## Strict correctness by sample

| Model | Correct in both | Incorrect in both | Correct only in archive | Correct only in fresh | Changed | Agreement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemma 2 9B | 372 | 4,182 | 12 | 24 | 36 | 99.22% |
| OLMo 2 7B Instruct | 1,222 | 3,366 | 1 | 1 | 2 | 99.96% |
| Apertus 8B Instruct | 1,019 | 3,527 | 17 | 27 | 44 | 99.04% |

The sets of correct and incorrect samples differed for all three models. OLMo 2 kept its archived accuracy because one gain offset one loss. Agreement includes samples that both runs scored as incorrect, including invalid outputs. The first eight test prompts ran without their archived validation batch companions. Only one strict change, for Gemma 2, occurred among those eight prompts.

## Sources

The archived Parquet checksums matched the pinned Hugging Face files. Recomputing the metrics and strict outcome counts from the paired Parquets reproduced the fresh run’s summary and comparison CSVs.

| Model | Fresh test files | Pinned Hugging Face test file |
| --- | --- | --- |
| Gemma 2 9B | [Summary](../../outputs/exp2_classification_membership/gemma2/membership-top1-test-v1/analyses/summary.csv) · [Accuracy comparison](../../outputs/exp2_classification_membership/gemma2/membership-top1-test-v1/comparison/accuracy_comparison.csv) · [Paired samples](../../outputs/exp2_classification_membership/gemma2/membership-top1-test-v1/comparison/sample_comparison.csv) | [Gemma 2 archive](https://huggingface.co/datasets/kokolamba/exp2-goemotions-single-label-gemma2/blob/cbe0b8e3dd8df548fac272246f70a291a2c74e1a/data/test-00000-of-00001.parquet) |
| OLMo 2 7B Instruct | [Summary](../../outputs/exp2_classification_membership/olmo2/membership-top1-test-v1/analyses/summary.csv) · [Accuracy comparison](../../outputs/exp2_classification_membership/olmo2/membership-top1-test-v1/comparison/accuracy_comparison.csv) · [Paired samples](../../outputs/exp2_classification_membership/olmo2/membership-top1-test-v1/comparison/sample_comparison.csv) | [OLMo 2 archive](https://huggingface.co/datasets/kokolamba/exp2-goemotions-single-label-olmo2/blob/04c26868cb2b16ab127d9182e8d06264e13dd698/data/test-00000-of-00001.parquet) |
| Apertus 8B Instruct | [Summary](../../outputs/exp2_classification_membership/apertus/membership-top1-test-v1/analyses/summary.csv) · [Accuracy comparison](../../outputs/exp2_classification_membership/apertus/membership-top1-test-v1/comparison/accuracy_comparison.csv) · [Paired samples](../../outputs/exp2_classification_membership/apertus/membership-top1-test-v1/comparison/sample_comparison.csv) | [Apertus archive](https://huggingface.co/datasets/kokolamba/exp2-goemotions-single-label-apertus/blob/d61972e561c168e9be9fb55b29208999acf2c00f/data/test-00000-of-00001.parquet) |
