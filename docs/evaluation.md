# Evaluation and numerical checks

## Cohorts

The paper comparisons use a fixed cohort per language. Training, validation
and test are grouped by source video. This is not a claim of speaker separation.
These cohorts were selected post hoc using model performance. Results should not
be treated as scores on an untouched official MultiVSR test set.

| Language | Code | Clips | Source videos | Error metric |
| :--- | :--- | ---: | ---: | :--- |
| Spanish | es | 574 | 195 | WER |
| Portuguese | pt | 581 | 199 | WER |
| French | fr | 495 | 77 | WER |
| Italian | it | 628 | 40 | WER |
| English | en | 650 | 230 | WER |
| Chinese | zh | 350 | 43 | CER |

[Manifest digests](../evidence/cohorts.csv) identify the 3,278-clip evaluation
cohorts without exposing source paths, transcripts or identities. These are not
the historical training-time test lists. Equal nominal hours do not establish
identical clip membership across monolingual and joint training.

## Score definitions

- The ASR systems are Canary-1B-v2 for ES, PT, FR, IT and EN, and Qwen3-ASR-0.6B
  for ZH. Error rate is the sum of substitutions, deletions and insertions
  divided by the total number of reference words or characters.
- `scores.csv` stores error rates as fractions. `reported.csv` and the derived
  tables use percentages. Changes are joint minus reference in percentage points.
- PESQ, STOI, DNSMOS and UTMOS are utterance means. PESQ includes a coverage
  count; a valid-only mean is not a full-cohort mean.
- `avg` always averages the four Romance languages equally. In Table IV it
  excludes the added language, which has its own monolingual reference.
- `pairs.csv` maps each row to its reference and joint aggregate using the
  composite key (language, model). Table II uses 100 hours per language.
  Table IV adds 100 hours of EN or ZH to the 400-hour Romance configuration.

## What the checks establish

The 407 printed numerical cells are stored separately from the recomputation
inputs. The reproduction script uses 45 saved model-language aggregates. It
does not run ASR or infer checkpoint quality. Some quality measurements use
resynthesized speech; a match does not prove waveform identity.

All individual language WER/CER entries agree at the reported precision.
For the complete comparison see `outputs/differences.csv`:

| Cells | Check |
| ---: | :--- |
| 385 | Direct match at displayed precision |
| 16 | 13 error-rate changes and 3 means agree when arithmetic uses already rounded percentages |
| 4 | Chinese PESQ cells use 348/350 valid clips; the monolingual score appears twice |
| 2 | STOI: PT in PT+ZH recomputes to 0.383487 (printed 0.384); FR at 600 h to 0.430460 (printed 0.431) |

The last two groups are retained as such, not overwritten. The paired PESQ values
can be inspected in the `pesq_valid` and `pesq_count` columns of the scores.

## Token overlap

Each CSV row in `evidence/histograms/` represents a zero-based token ID in
ascending order. For each language, sort by descending training frequency
and break ties by ascending ID. Select the shortest prefix covering at least
80% of that language's observations. Intersections are cardinalities; the
diagonal contains set sizes. The six training histograms allow computation
without fitting new centroids or running speech models. All 36 K = 5000
entries are checked against [Table V](../evidence/table_v.csv).
