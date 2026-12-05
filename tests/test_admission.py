import unittest

from lulouchi.monitoring.admission import AdmissionWindow


class AdmissionTest(unittest.TestCase):
    def test_cooling_and_recovery_with_two_hosts(self):
        policy = AdmissionWindow(["controller", "worker"], min_free=.4)
        def record(at, state="nominal", swap=0):
            return [dict(host=h, at=at, thermal=state if h=="controller" else "nominal",
                         pressure=1, free_fraction=.5, swapins=0, swapouts=swap) for h in policy.hosts]
        self.assertFalse(policy.observe(record(0,"fair"), 0)["admitted"])
        self.assertEqual(policy.observe(record(1),1)["clean"], 1)
        self.assertEqual(policy.observe(record(1),1)["clean"], 0)
        self.assertFalse(policy.observe(record(2),2)["admitted"])
        self.assertFalse(policy.observe(record(3),3)["admitted"])
        self.assertTrue(policy.observe(record(4),4)["admitted"])
        self.assertFalse(policy.observe(record(5,swap=1),5)["admitted"])
        self.assertFalse(policy.observe(record(5)[:1],5)["admitted"])
        self.assertFalse(policy.observe(record(5),19)["admitted"])
