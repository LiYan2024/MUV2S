import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from muv2s.encoder import Encoder, encoder_loss
from muv2s.flow import training_loss
from muv2s.sampling import FOUR, decoder_batches, encoder_batches
from muv2s.units import DIM, assign, fit, read_manifest
from muv2s.verify import check


class ResearchTests(unittest.TestCase):
    def test_assets(self):
        check(Path(__file__).resolve().parents[1])

    def test_sampler(self):
        labels = list(FOUR) * 16
        b = list(encoder_batches(labels, 152, 1))
        self.assertEqual(len(b), 32)
        self.assertEqual(b[:2], [[33, 29], [6, 54]])
        self.assertEqual(Counter(labels[i] for batch in b for i in batch), dict.fromkeys(FOUR, 16))
        self.assertTrue(all(len({labels[i] for i in batch}) == 1 for batch in b))
        shards = [next(decoder_batches(labels, 1, 42, rank, 2, 4)) for rank in range(2)]
        self.assertEqual(
            Counter(labels[i] for batch in shards for i in batch), dict.fromkeys(FOUR, 2)
        )
        with self.assertRaises(ValueError):
            list(encoder_batches(labels, 152, 1, languages=(*FOUR, "zh")))

    def test_units(self):
        rows = [
            {"id": key, "source_video_id": key, "split": split, "frames": 2}
            for key, split in (("a", "train"), ("b", "train"), ("c", "test"))
        ]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key, value in zip("abc", [0, 1, 100]):
                np.save(root / f"{key}.npy", np.full((3, DIM), value, dtype=np.float16))
            centers = fit(rows, root, "cpu", k=2, passes=2)
            self.assertEqual(sorted(centers[:, 0].tolist()), [0, 1])
            assign(rows, root, centers, root / "labels")
            self.assertTrue((np.load(root / "labels/c.npy") == centers[:, 0].argmax().item()).all())
            rows[-1]["source_video_id"] = "a"
            manifest = root / "manifest.jsonl"
            manifest.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaisesRegex(ValueError, "spans splits"):
                read_manifest(manifest)

    def test_encoder(self):
        class TestBlock(nn.Module):
            def forward_after_frontend(self, x, masks):
                return x, masks

        torch.manual_seed(17)
        model = Encoder(None, final_dropout=0, conformer_factory=TestBlock, vocab_size=10)
        feats = torch.randn(2, 3, 1024, requires_grad=True)
        mask = torch.tensor([[False, False, True], [False, False, False]])
        out = model.from_features(feats, mask)
        self.assertEqual(out[0].shape, (2, 6, 14))
        self.assertEqual(out[1].sum(1).tolist(), [4, 6])
        self.assertEqual(out[2].shape, (2, 256))
        ids = torch.tensor([[3, 2, 0, -1, -1], [2, 1, 9, 0, 4]])
        loss = encoder_loss(out, ids, torch.randn(2, 256))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(feats.grad[0, 2].abs().sum().item(), 0)
        for layer in (model.content_in, model.speaker_in):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_flow(self):
        valid = torch.tensor([[True, False]])
        clean = torch.tensor([[[2.0], [100.0]]])
        noise = torch.zeros_like(clean)
        pred = torch.zeros_like(clean, requires_grad=True)

        def predictor(x, t, **condition):
            torch.testing.assert_close(x, clean * 0.75)
            self.assertEqual(condition["content"].dtype, torch.int32)
            return {"prediction": pred}

        loss = training_loss(
            predictor,
            clean,
            valid,
            torch.zeros(1, 2),
            valid,
            torch.ones(1, 256),
            noise=noise,
            t=torch.tensor([250.0]),
        )
        self.assertEqual(loss.item(), 2)
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.tensor([[[-1.0], [0.0]]]))
