import unittest
from unittest.mock import Mock

import numpy as np
import torch
from PIL import Image
from torch import nn

from imageclf.explain import GradCAM, explain_image


class InferenceTest(unittest.TestCase):
    def test_heatmap_and_all_scores_share_one_forward_pass(self):
        features = nn.Conv2d(3, 2, kernel_size=1, bias=False)
        with torch.no_grad():
            features.weight.copy_(torch.eye(2, 3).view(2, 3, 1, 1))
        model = nn.Sequential(features, nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten()).eval()
        cam = GradCAM(model, model[1])
        calls = Mock(return_value=None)
        model.register_forward_hook(calls)

        tensor = torch.zeros(3, 4, 6)
        tensor[1, :, 3:] = 2
        transform = Mock(return_value=tensor)
        base, heat, predicted, probs = explain_image(cam, Image.new("L", (6, 4)), transform, "cpu")

        transform.assert_called_once()
        calls.assert_called_once()
        self.assertEqual(predicted, 1)
        np.testing.assert_allclose(probs, torch.tensor([0.0, 1.0]).softmax(0).numpy())
        self.assertEqual(base.shape, (4, 6, 3))
        # Normalization adds epsilon before the heatmap is quantized to 8 bits.
        np.testing.assert_allclose(heat, tensor[1].numpy() / 2, atol=1 / 255, rtol=0)
