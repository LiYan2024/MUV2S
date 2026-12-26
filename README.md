# MUV2S

**Video-to-Speech Synthesis: Language-Specific or Language-Agnostic?** · FG 2027

MUV2S studies when one video-to-speech model can serve multiple languages.
The experiments compare Portuguese with five partners, train four Romance
languages together at three data scales, and test the effect of adding English
or Chinese. The models use no explicit language ID at inference.

This repository contains the research components, saved evaluation aggregates and
six-language unit-overlap analysis. It supports **offline numerical reproduction**
without training or external services. [French monolingual checkpoints](docs/french.md)
are available separately. The repository is not a ready-to-run synthesis system.

## Reproduce the tables

From the repository root, use Python 3.10+:

```bash
python -m muv2s.reproduce
python -m unittest discover -s tests -p test_evidence.py
```

No packages or GPU are required for these two commands. The first command writes:

- `outputs/recomputed.csv`: comparisons for all 37 rows of Tables II through IV.
- `outputs/differences.csv`: differences from the printed tables, including partial metric coverage.
- `outputs/overlap_k*.csv`: six overlap matrices for K = 1000 through 6000. The K = 5000 matrix is checked against Table V.

See [evaluation protocol and numerical checks](docs/evaluation.md) before comparing scores.
The cohorts were selected post hoc, not drawn from an untouched official test split.

## Selected results

Mean corpus WER (%) across Spanish, Portuguese, French and Italian, as printed
in Table III. Hours include training and validation data.

| Hours | ES / PT / FR / IT hours | Language-specific | MUV2S | Change (pp) |
| ---: | :--- | ---: | ---: | ---: |
| 400 | 100 / 100 / 100 / 100 | 53.12 | 52.03 | -1.09 |
| 600 | 160 / 160 / 160 / 120 | 52.70 | 51.21 | -1.49 |
| 800 | 250 / 230 / 200 / 120 | 52.02 | 50.96 | -1.06 |

At K = 5000, the average pairwise intersection of frequent-token sets is
1,118.17 within the four Romance languages, 693.50 between those languages and
English, and 454.75 between those languages and Chinese. These are counts, not
percentages or evidence of causality.

[Reported scores](evidence/reported.csv) · [Saved aggregates](evidence/scores.csv) · [Table V](evidence/table_v.csv)

## Research components

| Component | Implementation |
| :--- | :--- |
| Audio supervision | [mHuBERT-147 layer 9, online k-means and raw unit IDs](muv2s/units.py) |
| Multilingual batches | [Balanced encoder and decoder sampling with replacement](muv2s/sampling.py) |
| Visual prediction | [Shared mAV-HuBERT features, independent content and speaker Conformers](muv2s/encoder.py) |
| Decoder training | [Rectified flow with an L1 objective](muv2s/flow.py) |
| Analysis | [Frequent unit sets and intersections](muv2s/overlap.py) |

To check the three included analysis codebooks and run all CPU tests:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[research]'
python -m muv2s.verify
python -m unittest discover -s tests -v
```

The [analysis codebooks](codebooks/manifest.json) are float32 centroid matrices
for K = 4000, 5000 and 6000. **Do not use them in place of a model's own
K = 5000 codebook.** The two types of codebooks serve different purposes.

See [data format, dependencies and training interfaces](docs/training.md).
Raw MultiVSR clips, transcripts, private file lists, training state and external
model implementations are not distributed here.

## Experiment weights

The [K5000 release](https://github.com/LiYan2024/MUV2S/releases/tag/k5000-v1)
contains the **23 configuration-specific codebooks** for Tables II–IV.
Select the correct file using the [experiment index](docs/weights.md).
These are not the six-language centroids above or neural checkpoints.
Numerical checks on the saved scores do not run the synthesis models.

The [French monolingual release](https://github.com/LiYan2024/MUV2S/releases/tag/fr-monolingual-v1)
contains the archived 100 h and 200 h pairs and a **retrained 160 h replacement**.
See [replay results versus the printed tables](docs/french.md) before using them.
No joint encoder/decoder pairs are included.
