import unittest
import torch
from torch import nn
from examples.experimental.bn_calibration import calibrate


class CalibrationTest(unittest.TestCase):
    def test_pooled_unbiased_variance_across_unequal_calls(self):
        m = nn.Sequential(nn.Dropout(.9), nn.BatchNorm1d(2)).train()
        x = torch.tensor([[1., 4.], [2., 6.], [4., 0.], [6., 2.], [20., 0.], [19., 1.]])
        params = [v.detach().clone() for v in m.parameters()]
        result = calibrate(m, [x[:4], x[4:]], lambda net, batch: net(batch))
        torch.testing.assert_close(m[1].running_mean, x.mean(0))
        torch.testing.assert_close(m[1].running_var, x.var(0))
        self.assertEqual(m[1].num_batches_tracked.item(), 2)
        self.assertEqual(result["1"], dict(elements_per_channel=6, calls=2))
        self.assertTrue(m[0].training and m[1].training and m[1].track_running_stats)
        for p, expected in zip(m.parameters(), params, strict=True):
            torch.testing.assert_close(p, expected)

    def test_failed_subset_preserves_buffers_and_modes(self):
        m = nn.BatchNorm1d(2).eval()
        state = {k: v.clone() for k, v in m.state_dict().items()}
        with self.assertRaisesRegex(ValueError, "two elements"):
            calibrate(m, [torch.ones(2, 2), torch.randn(1, 2)], lambda net, batch: net(batch))
        self.assertFalse(m.training)
        self.assertTrue(m.track_running_stats)
        for k, v in m.state_dict().items():
            torch.testing.assert_close(v, state[k])
