import unittest

from lulouchi.misc.mps_linear_rows import physical_micro


class PhysicalMicroTests(unittest.TestCase):
    def test_patch_grid_and_token_count_bound_the_real_forward(self):
        tokens=(752//16)*(912//16)+101
        self.assertEqual(physical_micro(14,tokens,24576),8)
        self.assertEqual(physical_micro(14,tokens,None),14)
        self.assertEqual(physical_micro(3,tokens,24576),3)

    def test_single_sample_exceeding_the_bound_fails_closed(self):
        with self.assertRaises(ValueError):
            physical_micro(4,24577,24576)
