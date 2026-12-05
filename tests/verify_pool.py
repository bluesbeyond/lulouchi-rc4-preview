"""Device-backed tests for replica state, gradient merging and failed jobs."""
import json
import os
from pathlib import Path
import signal
import tempfile
import unittest

import torch

from lulouchi import open_pool
from tests.branch_model import build_model
from tests.verify_studios import CONFIG


class PoolTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = Path(directory.name) / 'pool.toml'
        model = Path(__file__).with_name('branch_model.py').resolve()
        self.header = f'[model]\nfile={json.dumps(str(model))}\nfactory="build_model"\n[cluster]\n'
        self.config.write_text(self.header + CONFIG.read_text().split('[cluster]', 1)[1])

    def test_mixed_branches_and_hooks(self):
        with open_pool(self.config) as pool:
            single = build_model().to(pool.device)
            single.load_state_dict(pool.module.state_dict())
            x = torch.tensor([[-1., 2., 3.], [-2., 2., 3.], [4., 1., 1.]], device='mps')
            calls = []
            def pooled_hook(grad):
                calls.append(grad.detach().clone())
                return grad * 2
            pool.module.extra.register_hook(pooled_hook)
            single.extra.register_hook(lambda g: g * 2)
            for m in (pool.module, single):
                m.offset.fill_(0.75)
            a = x.detach().requires_grad_()
            b = x.detach().requires_grad_()
            expected, actual = single(a), pool(b)
            torch.testing.assert_close(expected, actual)
            actual.sum().backward()
            expected.sum().backward()
            torch.testing.assert_close(a.grad, b.grad)
            for p, q in zip(single.parameters(), pool.parameters(), strict=True):
                if p.grad is None:
                    self.assertIsNone(q.grad)
                else:
                    torch.testing.assert_close(p.grad, q.grad)
            self.assertEqual(len(calls), 1)
            pool.eval()
            single.eval()
            with torch.inference_mode():
                torch.testing.assert_close(pool(x), single(x))

    def test_timeout_and_reconnect(self):
        x = torch.ones(4, 3)
        with open_pool(self.config) as pool:
            output = pool(x)
            # Suspend this test's own local SSH child after forward succeeds.
            peer = pool._peers[0]
            peer.timeout = 0.5
            os.kill(peer.process.pid, signal.SIGSTOP)
            with self.assertRaisesRegex(TimeoutError, 'timeout'):
                output.sum().backward()
            with self.assertRaisesRegex(RuntimeError, 'closed'):
                pool(x)
        with open_pool(self.config) as fresh, torch.no_grad():
            torch.testing.assert_close(fresh(x), fresh.module(x.to('mps')))

    def test_one_node_and_empty_batch(self):
        self.config.write_text(self.header + 'workers=[]\n')
        with open_pool(self.config) as single:
            self.assertEqual(len(single.nodes), 1)
            with self.assertRaisesRegex(ValueError, 'nonempty'):
                single(torch.empty(0, 3))
            single(torch.ones(1, 3)).sum().backward()
            self.assertIsNotNone(single.module.scale.grad)


if __name__ == '__main__':
    unittest.main(verbosity=2)
