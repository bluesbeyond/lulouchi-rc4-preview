import unittest


class TrainingLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            import torchvision
        except ModuleNotFoundError as exc:
            raise unittest.SkipTest(str(exc)) from exc

    def test_weighted_splits_keep_order_and_handle_short_tail(self):
        import torch
        from lulouchi.parallel import split_batch
        for n in (1, 2, 3, 13, 75, 152):
            x = torch.arange(n)
            pieces = split_batch(x, min(n, 3), [64, 64, 24])
            self.assertTrue(torch.equal(torch.cat(pieces), x))
            self.assertTrue(all(len(piece) > 0 for piece in pieces))
            if n == 152:
                self.assertEqual([len(piece) for piece in pieces], [64,64,24])

    def test_epoch_boundaries_stop_at_deciles_and_resume_in_order(self):
        from examples.resnet50_epoch import batches
        chunks = list(batches(100,0,7,197))
        self.assertEqual([len(c) for c in chunks], [7,3] * 10)
        ids = [i for chunk in chunks for i in chunk]
        self.assertEqual(set(ids), set(range(100)))
        self.assertEqual(list(batches(100,30,7,197)), chunks[6:])
