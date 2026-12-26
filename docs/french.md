# French monolingual checkpoints

[Download the checkpoint pairs](https://github.com/LiYan2024/MUV2S/releases/tag/fr-monolingual-v1) · [SHA-256](../evidence/FRENCH_SHA256SUMS) · [Codebooks and external vocoder](weights.md)

The 100 h and 200 h systems are archived monolingual checkpoints. **The 160 h
pair is a retrained encoder with a new matching decoder**, using the original
160 h codebook. It is not the missing original pair, and is not substituted
into the paper's 600 h reference average. No joint model is included.

## Matched evaluation

Each row uses the same 495 French clips. WER is corpus WER over 17,875
reference words. Each of the four quality metrics covered all 495 clips
in each replay. These runs used the files identified by the checksums,
not the persisted scores used by `muv2s.reproduce`.

| Hours | System | WER (%) | Word errors | PESQ | STOI | DNSMOS | UTMOS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Paper, Tables II and III | 60.07 | | 1.082 | 0.433 | 2.96 | 2.15 |
| 100 | Archived pair, replay | 62.08 | 11,096 | 1.090 | 0.434 | 2.94 | 2.15 |
| 160 | Paper, Table III | 58.74 | | 1.092 | 0.435 | 2.93 | 2.26 |
| 160 | **Replacement**, replay | 60.31 | 10,781 | 1.092 | 0.433 | 2.87 | 2.21 |
| 200 | Paper, Table III | 58.10 | | 1.105 | 0.445 | 2.94 | 2.32 |
| 200 | Archived pair, replay | 57.62 | 10,299 | 1.113 | 0.446 | 2.93 | 2.32 |

The replays **do not exactly reproduce** the printed results. An earlier
run of the replacement scored 10,690 / 17,875 (59.80%); that is not
the replay reported above. The original per-clip noise draws were not
recorded. Differences cannot be attributed solely to randomness.
See [cohort selection and metric definitions](evaluation.md).

## Using the files

| Filename prefix | K5000 asset from [k5000-v1](https://github.com/LiYan2024/MUV2S/releases/tag/k5000-v1) |
| --- | --- |
| `mono_fr_100h` | `mono_fr_100h.k5000.npy` |
| `duration_fr160_retrained` | `duration_fr160.k5000.npy` |
| `duration_fr200` | `duration_fr200.k5000.npy` |

Download each pair with the same prefix. From the repository root, to
download and validate all six files:

```sh
gh release download fr-monolingual-v1 --repo LiYan2024/MUV2S --dir outputs/fr --pattern '*.safetensors*'
python -m muv2s.restore_french outputs/fr
(cd outputs/fr && shasum -a 256 -c ../../evidence/FRENCH_SHA256SUMS)
```

To download just one system, use the prefix from the table in the pattern,
for example `'mono_fr_100h.*'`, and run
`python -m muv2s.restore_french outputs/fr --prefix mono_fr_100h`.
The Python command validates both files against the repository checksums,
reassembling split encoders in numerical order when needed. A file ending
in `.001` is a binary fragment, not a standalone model.

The files contain inference tensors only, not a Fairseq training checkpoint.
Use `safetensors.torch.load_file` with the corresponding external implementations:

- `<prefix>.encoder.safetensors`: strip `encoder.w2v_model.` for video-only
  mAV-HuBERT (24 layers, width 1024), and `branches.content.branch.` and
  `branches.speaker.branch.` for the two independent 12-layer Conformers.
  The content branch repeats the features twice before its Conformer;
  use the argmax over logits starting at index 4, yielding IDs 0 to 4999.
  The speaker branch returns a normalized 256-dimensional embedding.
- `<prefix>.decoder.safetensors`: the matching rectified-flow EMA weights.
  Use predicted content and speaker, no pitch, 30 logit-normal steps,
  guidance scale 2, and a 160-dimensional noise vector per 50 Hz frame.
  Reshape each predicted frame to two 80-bin mel frames and map from
  [-1, 1] to [-11.512925148010254, 1.8184177875518799] before HiFi-GAN.

The replay used grayscale 25 fps lip video, an 88 x 88 center crop,
normalization `(pixel / 255 - 0.421) / 0.165`, one clip at a time, and
CUDA seed 42 plus the zero-based clip index for the initial noise.
Audio was saved as 16 kHz mono PCM16 and transcribed with Canary-1B-v2.
The private test media, ordered clip list, full external model implementations
and third-party vocoder are not bundled. These are not plug-in weights for
the portable research interfaces alone.
