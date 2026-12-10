import unittest

import torch
from torch import nn
from torch.nn import functional as F

from evaluation.retrieval import score
from losses.bush import objective, relational_margins
from models.student import encode, mask_patches


class Components(unittest.TestCase):
    def test_mask_shape_count_and_time(self):
        clips = torch.ones(2, 4, 3, 256, 128)
        result = mask_patches(clips, torch.Generator().manual_seed(468))
        self.assertEqual(tuple(result.shape), tuple(clips.shape))
        self.assertEqual(int((result[0, 0, 0] == 0).sum()), 32 * 16 * 16)
        self.assertTrue(torch.equal(result[:, 0], result[:, 3]))
        self.assertTrue(
            torch.equal(result, mask_patches(clips, torch.Generator().manual_seed(468)))
        )

    def test_pooling(self):
        class Backbone(nn.Module):
            def forward_features(self, frames):
                return {"x_norm_clstoken": frames.mean((-2, -1))}

        clips = torch.arange(120).float().reshape(2, 5, 3, 2, 2)
        actual = encode(Backbone(), clips, chunk=3)
        torch.testing.assert_close(actual, clips.mean((1, 3, 4)))

    def test_objective_backpropagates_through_both_branches(self):
        torch.manual_seed(468)
        labels = torch.tensor([0, 0, 1, 1])
        features = [torch.randn(4, 8, requires_grad=True) for _ in range(2)]
        teacher = F.normalize(torch.randn(4, 11), dim=1).requires_grad_()
        loss = objective(*features, teacher, labels, nn.Linear(8, 2))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for x in features:
            self.assertGreater(x.grad.abs().sum().item(), 0)
        self.assertIsNone(teacher.grad)
        self.assertEqual(relational_margins(torch.eye(4), labels).numel(), 8)

    def test_junk_and_same_camera_are_excluded(self):
        result = score(
            [[1, 0], [1, 0], [1, 0], [0, 1]],
            [5, -1, 5, 5],
            [1, 3, 1, 2],
            [0],
            [1, 2, 3],
        )
        self.assertEqual(result["mAP"], 100)
        self.assertEqual(result["valid_queries"], 1)
