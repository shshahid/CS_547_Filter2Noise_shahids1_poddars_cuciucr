import unittest
import torch

from filter2noise import SigmaPredictor


class TestEdgeAwareSigma(unittest.TestCase):

    def test_edge_gate_detects_strong_edge(self):
        # Create a simple image:
        # left side = black, right side = white
        image = torch.zeros(1, 1, 32, 32)
        image[:, :, :, 16:] = 1.0

        predictor = SigmaPredictor(
            sigma_smoothing=1.0,
            edge_aware_sigma=True,
            edge_sensitivity=12.0
        )

        gate = predictor._edge_gate(image)

        # Flat region should allow more smoothing
        flat_value = gate[:, :, :, 4:12].mean()

        # Strong edge should allow less smoothing
        edge_value = gate[:, :, :, 15:17].mean()

        self.assertLess(edge_value, flat_value)

    def test_edge_gate_output_is_valid(self):
        image = torch.rand(1, 1, 32, 32)

        predictor = SigmaPredictor(
            sigma_smoothing=1.0,
            edge_aware_sigma=True,
            edge_sensitivity=12.0
        )

        gate = predictor._edge_gate(image)

        self.assertEqual(gate.shape, image.shape)
        self.assertTrue(torch.isfinite(gate).all())
        self.assertTrue((gate >= 0).all())
        self.assertTrue((gate <= 1).all())


if __name__ == "__main__":
    unittest.main()
    
    