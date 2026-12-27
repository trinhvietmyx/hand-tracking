import unittest

import torch

from scripts.stream7_ablations import motion52, transform


class MotionFeaturesTest(unittest.TestCase):
    def test_constant_hand_has_no_motion(self):
        x = torch.ones(2, 20, 44)
        z = motion52(x)
        self.assertEqual(z.shape, (2, 20, 52))
        torch.testing.assert_close(z[:, :, :44], x)
        self.assertEqual(torch.count_nonzero(z[:, :, 44:]).item(), 0)

    def test_wrist_derivatives_use_seconds_without_startup_spike(self):
        x = torch.zeros(1, 4, 44)
        x[0, :, 42] = torch.tensor([0., .05, .15, .25])
        z = motion52(x)
        torch.testing.assert_close(z[0, :, 44], torch.tensor([0., 1., 2., 2.]))
        torch.testing.assert_close(z[0, :, 46], torch.tensor([0., 0., 20., 0.]), atol=1e-5, rtol=1e-5)

    def test_open_and_close(self):
        x = torch.zeros(1, 3, 44)
        x[0, 1, 16:18] = torch.tensor([3., 4.])
        x[0, 1, 25] = -2.
        z = motion52(x)
        torch.testing.assert_close(z[0, 1, 48:], torch.tensor([5., 2., 100., 40.]))
        torch.testing.assert_close(z[0, 2, 50:], torch.tensor([-100., -40.]))

    def test_no_future_or_batch_leakage(self):
        x = torch.randn(2, 20, 44)
        stats = {"mean": torch.ones(8), "std": torch.full((8,), 2.)}
        z = transform(x, stats)
        torch.testing.assert_close(z[:1, :12], transform(x[:1, :12], stats))
        torch.testing.assert_close(z[:, :, 44:], (motion52(x)[:, :, 44:] - 1) / 2)
        self.assertIs(transform(x, None), x)
