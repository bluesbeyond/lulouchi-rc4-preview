import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lulouchi.wire import cpu_thread_info

class CpuThreadInfoTest(unittest.TestCase):
    def test_configuration_and_observed_pools_are_separate(self):
        probe=SimpleNamespace(threadpool_info=lambda:[dict(internal_api="openblas",num_threads=2)])
        with patch.dict(os.environ,{"OPENBLAS_NUM_THREADS":"1"},clear=True),patch.dict(sys.modules,{"threadpoolctl":probe}):
            receipt=cpu_thread_info()
        self.assertEqual(receipt["configured"],{"OPENBLAS_NUM_THREADS":"1"})
        self.assertEqual(receipt["loaded_pools"],[{"api":"openblas","threads":2}])
        self.assertGreater(receipt["torch"],0)

    def test_optional_inspection_dependency(self):
        with patch.dict(sys.modules,{"threadpoolctl":None}):
            self.assertIsNone(cpu_thread_info()["loaded_pools"])
