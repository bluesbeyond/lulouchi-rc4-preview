import socket
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import torch

from lulouchi.core.resident import GradientChannel


class ResidentGradientTest(unittest.TestCase):
    def test_duplex_exchange_with_small_socket_buffers(self):
        left, right = socket.socketpair()
        with ExitStack() as stack:
            channels = []
            for sock in (left, right):
                stack.enter_context(sock)
                sock.settimeout(10)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8192)
                channel = GradientChannel(sock.makefile('rb'), sock.makefile('wb'))
                stack.callback(channel.close)
                channels.append(channel)
            a,b = channels
            with ThreadPoolExecutor(2) as pool:
                x = torch.arange(180000, dtype=torch.float32)
                result = pool.submit(a.gradients,x.clone())
                torch.testing.assert_close(b.gradients(torch.ones_like(x)), x+1, rtol=0, atol=0)
                torch.testing.assert_close(result.result(), x+1, rtol=0, atol=0)
            self.assertEqual((a.sent,a.received,b.sent,b.received),(x.numel()*4,)*4)
            a.put({"op":"done"})
            self.assertEqual(b.get(),{"op":"done"})
            self.assertEqual(a.sent,b.received)

    def test_reject_incompatible_buffers_before_io(self):
        channel = GradientChannel(None,None)
        try:
            for buf in (torch.ones(2,dtype=torch.float64),torch.ones(2,2),torch.ones(4)[::2]):
                with self.assertRaises(ValueError): channel.gradients(buf)
        finally:
            channel.pool.shutdown()
