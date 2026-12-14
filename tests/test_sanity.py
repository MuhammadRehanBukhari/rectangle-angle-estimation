"""
Automated Sanity & Invariance Tests (NNMHA - Semester Project 12)
=================================================================

Verifies core mathematical invariants, sign conventions, model output shapes,
and defensive input validation using Python's built-in `unittest` module.

Run from the project root:
    .venv/bin/python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from src.classical_baseline import predict_angle_min_area_rect, predict_angle_moments
from src.dataset import (
    angle_to_bin,
    apply_test_corruption,
    bin_to_angle_center,
    make_gaussian_bin_targets,
    parse_angle_from_filename,
)
from src.generate_data import generate_rectangle_image
from src.models import RectangleAngleNet, count_parameters
from src.train import logits_to_expected_angle


class TestGeometryAndSignConventions(unittest.TestCase):
    """Verify synthetic generation, OpenCV baselines, and augmentation symmetries."""

    def test_moments_and_min_area_rect_sign_convention(self) -> None:
        for true_angle in (-9.0, -4.5, 0.0, 3.25, 8.75):
            img = generate_rectangle_image(
                x=64.0,
                y=64.0,
                width=60.0,
                height=20.0,
                angle_deg=true_angle,
                img_size=128,
            )
            self.assertEqual(img.shape, (128, 128))
            self.assertEqual(img.dtype, np.uint8)

            pred_moments = predict_angle_moments(img)
            pred_rect = predict_angle_min_area_rect(img)
            self.assertAlmostEqual(pred_moments, true_angle, delta=0.05)
            self.assertAlmostEqual(pred_rect, true_angle, delta=1.0)

    def test_geometric_augmentation_symmetries(self) -> None:
        true_angle = 6.25
        img = generate_rectangle_image(
            x=64.0, y=64.0, width=58.0, height=18.0, angle_deg=true_angle, img_size=128
        )
        tensor = torch.from_numpy(img).unsqueeze(0)

        # 180-degree rotation preserves rectangle orientation
        rot180 = torch.rot90(tensor, k=2, dims=(-2, -1))[0].numpy()
        self.assertAlmostEqual(predict_angle_moments(rot180), true_angle, delta=0.05)

        # Horizontal flip negates orientation (theta -> -theta)
        flipped = torch.flip(tensor, dims=(-1,))[0].numpy()
        self.assertAlmostEqual(predict_angle_moments(flipped), -true_angle, delta=0.05)

    def test_parse_angle_from_filename(self) -> None:
        self.assertAlmostEqual(
            parse_angle_from_filename(Path("rect_00001_angle_+5.479100.png")), 5.4791
        )
        self.assertAlmostEqual(
            parse_angle_from_filename(Path("rect_00002_angle_-9.125000.png")), -9.125
        )
        self.assertAlmostEqual(
            parse_angle_from_filename(Path("rect_00003_angle_+0.000000.png")), 0.0
        )


class TestSoftTargetsAndBinning(unittest.TestCase):
    """Verify angle binning, Gaussian soft targets, and expected-value decoding."""

    def test_binning_bounds(self) -> None:
        self.assertEqual(angle_to_bin(-10.0, num_classes=20), 0)
        self.assertEqual(angle_to_bin(10.0, num_classes=20), 19)
        self.assertAlmostEqual(bin_to_angle_center(0, num_classes=20), -9.5)
        self.assertAlmostEqual(bin_to_angle_center(19, num_classes=20), 9.5)

    def test_gaussian_soft_targets_distribution(self) -> None:
        angles = torch.tensor([-7.2, 0.0, 4.6], dtype=torch.float32)
        probs = make_gaussian_bin_targets(angles, num_classes=20, sigma=0.4)
        self.assertEqual(probs.shape, (3, 20))
        self.assertTrue(torch.all(probs > 0))
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5))

        # Expected value of log(probs) should closely match interior angles
        expected = logits_to_expected_angle(torch.log(probs), num_classes=20)
        self.assertTrue(torch.allclose(expected, angles, atol=0.05))


class TestCorruptionsAndModels(unittest.TestCase):
    """Verify sensor corruptions and RectangleAngleNet forward passes."""

    def test_apply_test_corruption_conditions(self) -> None:
        img = generate_rectangle_image(
            x=64.0, y=64.0, width=56.0, height=20.0, angle_deg=2.5, img_size=128
        )
        rng = np.random.default_rng(123)
        for cond in ("clean", "noise", "blur", "noise_blur", "low_contrast"):
            out = apply_test_corruption(img, cond, rng)
            self.assertEqual(out.shape, img.shape)
            self.assertEqual(out.dtype, np.uint8)

        with self.assertRaises(ValueError):
            apply_test_corruption(img, "unknown_mode", rng)  # type: ignore[arg-type]

    def test_model_forward_shapes_and_validation(self) -> None:
        x = torch.randn(4, 1, 128, 128)

        cls_model = RectangleAngleNet(mode="classification", num_classes=20)
        cls_out = cls_model(x)
        self.assertEqual(cls_out.shape, (4, 20))
        self.assertGreater(count_parameters(cls_model), 190_000)

        reg_model = RectangleAngleNet(mode="regression")
        reg_out = reg_model(x)
        self.assertEqual(reg_out.shape, (4,))
        self.assertGreater(count_parameters(reg_model), 190_000)

        with self.assertRaises(ValueError):
            RectangleAngleNet(mode="invalid")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
