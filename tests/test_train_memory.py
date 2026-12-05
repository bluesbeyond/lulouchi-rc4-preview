import os
import unittest
from unittest.mock import patch

try:
    from lulouchi import train_memory
except ModuleNotFoundError as exc:
    raise unittest.SkipTest(str(exc)) from exc


class MemoryBudgetTests(unittest.TestCase):
    def test_physical_target_budgets_each_devices_actual_free_pages(self):
        with (
            patch.dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO="1"),
            patch.object(train_memory, "counters") as counters,
            patch.object(train_memory.torch, "mps") as mps,
        ):
            counters.return_value.read.return_value = dict(
                physical_bytes=5120, physical_free_bytes=4600, system_used_bytes=380
            )
            mps.recommended_max_memory.return_value = 5000
            mps.driver_allocated_memory.return_value = 0
            bound = train_memory.sample(.60, use_physical_free=True)
            self.assertEqual(bound["allocator_budget_bytes"], 2552)
            mps.set_per_process_memory_fraction.assert_called_once_with(2552 / 5000)

    def test_allocator_can_only_tighten_a_positive_environment_limit(self):
        for external, expected in [("0.125", 0.125), ("0.9", 0.5), ("0", 0.5)]:
            with self.subTest(external=external), \
                 patch.dict(os.environ, PYTORCH_MPS_HIGH_WATERMARK_RATIO=external), \
                 patch.object(train_memory, "counters") as counters, \
                 patch.object(train_memory.torch, "mps") as mps:
                counters.return_value.read.return_value = dict(physical_bytes=100, system_used_bytes=20)
                mps.recommended_max_memory.return_value = 100
                mps.driver_allocated_memory.return_value = 0
                result = train_memory.sample(.7)
                mps.set_per_process_memory_fraction.assert_called_once_with(expected)
                self.assertEqual(result["allocator_budget_bytes"], int(expected * 100))
                limited = train_memory.sample(.7, limit_bytes=10)
                self.assertEqual(limited["allocator_budget_bytes"], 10)
