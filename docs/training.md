# Research interfaces

The modules are portable extractions of the experiment logic, not a cluster
launcher. The table reproduction and analysis checks run independently of the
training stack. Below, data paths refer to locally supplied, authorized data.

## Audio units

Install `python -m pip install -e '.[research,teacher]'` and provide a local
mHuBERT-147 model and feature extractor. Use a JSON Lines manifest with unique
file-safe IDs and globally consistent source video IDs. The filenames below
illustrate the format; no audio is bundled.

```json
{"id":"es_01","source_video_id":"video_a","language":"es","split":"train","frames":100,"audio":"wav/es_01.wav"}
{"id":"pt_02","source_video_id":"video_b","language":"pt","split":"val","frames":95,"audio":"wav/pt_02.wav"}
```

Each 25 fps clip needs aligned 16 kHz mono audio, 640 samples per video frame.
Use a complete manifest, with at least 5,000 training feature vectors available
in the first block for K = 5000. Paths are relative to the manifest.

```bash
python -m muv2s.units data/clips.jsonl runs/joint400 --teacher models/mhubert-147 --device cuda
```

Layer 9 gives `[2*T-1, 768]` features stored as float16. Fit one codebook per
training configuration, using only its training rows. Initialization uses
k-means++ on the first shuffled training block with seed 152 and two local trials.
The next ten shuffled passes accumulate counts across blocks of up to 8,192
vectors. The output contains `centroids.npy`, raw zero-based `units/<id>.npy`
for every split, and `recipe.json`. For cached extraction, place these features
in `<work>/features/<id>.npy` and omit `--teacher`. Never mix caches from different
manifests or teachers. GPU reductions need not be bitwise reproducible.

## Model interfaces

1. Supply a trainable video-only mAV-HuBERT wrapper returning time-major
   `encoder_out` and a boolean `encoder_padding_mask`. The latter marks padding
   as true. The two independent Conformers require the V2SFlow-compatible
   ESPnet implementation with `forward_after_frontend`. A plain ESPnet
   installation is not a substitute. A compatible constructor can also be
   passed as `conformer_factory`.
2. `Encoder.from_features` consumes [batch, time, 1024] at 25 Hz. Content
   features are repeated twice **before** the content Conformer; speaker
   features remain at 25 Hz. Each Conformer has 12 layers, width 512, eight
   heads, FFN width 2048 and convolution kernel 31. The content MLP outputs
   5004 logits; the speaker head projects to 256 dimensions, pools valid frames
   and returns a normalized embedding.
3. `encoder_loss` expects raw IDs 0 through 4999, with -1 for padding. It adds
   the Fairseq offset of four once and combines label-smoothed CE (0.1) with
   50 times the summed cosine distance to the GE2E targets, per sentence.
4. Train the decoder separately with ground-truth content and speaker
   conditions. `flow.make_decoder()` requires the external V2SFlow implementation
   with the S/2 constructor. Each pair of 80-bin mel frames forms one
   160-channel input. `flow.training_loss` uses logit-normal times, a clean
   mel estimate, an L1 loss and true-for-valid masks. There is no pitch input.

```python
from muv2s.encoder import Encoder, encoder_loss
from muv2s.flow import training_loss

def encoder_step(encoder, batch):
    out = encoder(**batch["net_input"])
    return encoder_loss(out, batch["raw_units"], batch["speaker"])

def decoder_step(decoder, batch):
    return training_loss(
        decoder, batch["mel_pairs"], batch["mel_valid"],
        batch["units"], batch["units_valid"], batch["speaker"]
    )
```

## Sampling and optimization

The paper recipe specifies Adam, learning rate 0.0001, weight decay 0.01,
a maximum of 100,000 updates, and 1,000 encoder / 10,000 decoder warmup steps.
Its target effective batch is 80 utterances. The four-language encoder sampler
defaults preserve the archived job's 8 ranks x 2 clips x 4 accumulations = 64.
For 80 clips choose 8 ranks x 2 clips x 5 accumulations. Specify the active
languages explicitly when not using the four-language order ES, IT, PT, FR.

```python
from itertools import islice
from muv2s.sampling import encoder_batches, decoder_batches

def rank_streams(training_languages, rank, epoch, steps):
    batches = encoder_batches(training_languages, 152, epoch, accumulate=5)
    encoder = islice(batches, rank, None, 8)
    decoder = decoder_batches(training_languages, steps, 42 + epoch, rank, 8, 10)
    return encoder, decoder
```

Language sampling is with replacement. The global encoder stream consists
of single-language microbatches; do not shuffle after sharding. The decoder
shuffles a balanced global batch before assigning rank slices.

## Scope of testing

CPU tests cover reductions, sampler balance, small train-only k-means fits,
masking, gradient propagation through the heads, and the decoder loss.
The encoder test substitutes a test-only identity block. Full mAV-HuBERT,
ESPnet and V2SFlow loading, distributed training, synthesis, external ASR
and MOS scoring require separate infrastructure and have not been rerun
from this package. Obtain external code, datasets and weights from their
respective maintainers under their terms.
