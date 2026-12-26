# Experiment codebooks and network weights

[Download K5000 assets](https://github.com/LiYan2024/MUV2S/releases/tag/k5000-v1) · [SHA-256 list](../codebooks/K5000_SHA256SUMS) · [Score-to-configuration map](../evidence/model_map.csv)

Each system in Tables II–IV has **its own** K5000 vocabulary. For any row
in [pairs.csv](../evidence/pairs.csv), look up the language and the model
label together in the map, for both the reference and joint columns. For
example, Table II PT + ES uses `pair_pt_es` for both languages but two
different monolingual references. Mean rows have no separate models.

| Table | Systems in the comparison | Distinct configurations |
| --- | --- | ---: |
| I | Design summary, no additional model | 0 |
| II | Six monolingual systems and PT paired with ES, IT, FR, EN or ZH | 11 |
| III | Eleven monolingual systems and three four-language systems; IT 120 h is reused | 14 |
| IV | Joint 400 h, EN and ZH baselines, joint 400 h plus EN or ZH | 5 |
| II–IV combined | 13 monolingual, 5 bilingual, 3 four-language and 2 five-language systems | 23 |
| V | Six-language analysis K5000, not a synthesis vocabulary | 0 additional synthesis models |

The assets below contain float32 centroids of shape [5000, 768].
Use zero-based row IDs, not the four extra Fairseq dictionary positions.
The archive checks cover file integrity, matrix shape and self-assignment.
They do **not** establish the WER, CER or audio quality of a trained model.

## Availability

All 23 **codebooks** are available. Separately, [French monolingual weights
and replay scores](french.md) cover the archived 100 h and 200 h systems
and a 160 h replacement using the original codebook. The original 160 h
pair, other languages and joint networks are not in the release.
The [evaluation notes](evaluation.md) describe how the saved comparisons
were calculated.

| Configuration | Codebook | Used in |
| --- | --- | --- |
| `duration_es160` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/duration_es160.k5000.npy) | III |
| `duration_es250` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/duration_es250.k5000.npy) | III |
| `duration_fr160` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/duration_fr160.k5000.npy) | III |
| `duration_fr200` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/duration_fr200.k5000.npy) | III |
| `duration_it120` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/duration_it120.k5000.npy) | III |
| `joint_romance400_newen100` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/joint_romance400_newen100.k5000.npy) | IV |
| `joint_romance400_newzh100` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/joint_romance400_newzh100.k5000.npy) | IV |
| `joint_romance_400h` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/joint_romance_400h.k5000.npy) | III, IV |
| `joint_romance_600prime` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/joint_romance_600prime.k5000.npy) | III |
| `joint_romance_800h` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/joint_romance_800h.k5000.npy) | III |
| `mono_es_100h` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/mono_es_100h.k5000.npy) | II, III |
| `mono_fr_100h` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/mono_fr_100h.k5000.npy) | II, III |
| `mono_it_100h` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/mono_it_100h.k5000.npy) | II, III |
| `mono_newen_100h` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/mono_newen_100h.k5000.npy) | II, IV |
| `mono_newzh_100h` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/mono_newzh_100h.k5000.npy) | II, IV |
| `mono_pt_100h` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/mono_pt_100h.k5000.npy) | II, III |
| `mono_pt_160h` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/mono_pt_160h.k5000.npy) | III |
| `mono_pt_230h` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/mono_pt_230h.k5000.npy) | III |
| `pair_pt_es` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/pair_pt_es.k5000.npy) | II |
| `pair_pt_fr` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/pair_pt_fr.k5000.npy) | II |
| `pair_pt_it` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/pair_pt_it.k5000.npy) | II |
| `pair_pt_newen` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/pair_pt_newen.k5000.npy) | II |
| `pair_pt_newzh` | [K5000](https://github.com/LiYan2024/MUV2S/releases/download/k5000-v1/pair_pt_newzh.k5000.npy) | II |

To check all 23 local downloads from the repository root:

```sh
gh release download k5000-v1 --repo LiYan2024/MUV2S --dir outputs/units --pattern '*.npy'
(cd outputs/units && shasum -a 256 -c ../../codebooks/K5000_SHA256SUMS)
```

## External vocoder

HiFi-GAN is **not** redistributed. Use the [V2SFlow authors' checkpoints page](https://github.com/kaistmm/V2SFlow#model-checkpoints)
or their [HiFi-GAN download](https://drive.google.com/file/d/1l01BZXjQpAvL99NhxSEtaFhM3kfZTR7F/view?usp=sharing).
The following hashes identify the files used in our archive. Check your
download against them before using it; the upstream location may change.

```text
af3f49e21c70b5fe4a120fee27ddca56d076a52bc8ebbc9bc02db7903b61bd07  hifigan_vocoder.pt
5206263c8754e7f84d0217736f0e85e53db3a487a670e1ccc7016123c4983810  hifigan_vocoder_config.json
```

## Analysis only

The [three six-language matrices](../codebooks/manifest.json) for K4000,
K5000 and K6000 serve the overlap analysis. All six sizes from K1000
to K6000 have [saved histograms](../evidence/histograms/); the matrices
for K1000, K2000 and K3000 are not included. No speech decoder is
required for set intersections.
