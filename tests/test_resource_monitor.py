import datetime
import os
import plistlib
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from lulouchi.monitor import ResourceProfiler, aggregate, inventory, with_rates
from lulouchi.resource_probe import asitop_power, qualify_temperatures


class MonitorTest(unittest.TestCase):
    def test_missing_measurements_and_zero_are_distinct(self):
        rows = [dict(online=True, cpu_cores=24, logical_cores=24, gpu_cores=60, memory_total=100,
                     memory_available=40, cpu_pct=50, gpu_pct=0)]
        rows.append(dict(rows[0], gpu_pct=None, memory_available=None))
        rows.append(dict(rows[0], online=False, gpu_pct=100))
        totals = aggregate(rows)
        self.assertEqual((totals['memory_total'], totals['memory_available']), (200, 40))
        self.assertEqual((totals['gpu_pct'], totals['gpu_reporting']), (0, 1))
        self.assertEqual(totals['memory_reporting'], 1)

    def test_suspicious_temperature_remains_inspectable(self):
        values = qualify_temperatures({'cpu_temp_c':6.7, 'gpu_temp_c':42.0},
                                     'Apple M2 Max', [4.63,6.7]*4)
        self.assertEqual(values['cpu_temp_low_raw_c'], 6.7)
        self.assertNotIn('cpu_temp_c', values)
        self.assertEqual(values['gpu_temp_c'],42.0)

    def test_power_coverage_and_peak_temperature(self):
        totals = aggregate([
            dict(online=True, name='Studio1', cpu_temp_c=43, gpu_temp_c=47, thermal_pressure='nominal'),
            dict(online=True, name='Controller', ane_watts=0., cpu_watts=.8, cpu_temp_c=53),
            dict(online=False, cpu_watts=10, cpu_temp_c=70)])
        self.assertEqual((totals['ane_watts'], totals['ane_watts_reporting']), (0, 1))
        self.assertIsNone(totals['gpu_watts'])
        self.assertEqual(totals['cpu_watts'], .8)
        self.assertEqual((totals['temp_reporting'], totals['cpu_temp_c_node']), (2, 'Controller'))
        self.assertEqual(totals['gpu_temp_c'], 47)

    def test_inventory_with_optional_torch_interpreter(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            inv = base / 'nodes.toml'
            inv.write_text('[cluster]\nworkers=[{host="mac.local"}]')
            ref = base / 'job.toml'
            ref.write_text('[cluster]\ninventory="nodes.toml"')
            for path in (ref,inv):
                self.assertEqual(inventory(path)['ssh:mac.local']['python'], '/usr/bin/python3')

    def test_hot_reload_dedup_and_staleness(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'pool.toml'
            path.write_text('[cluster]\nworkers=[]')
            s = ResourceProfiler(path)
            s.reload()
            raw = dict(id='one', name='Studio', memory_total=192, mono=100)
            row = dict(raw=raw, seen=100, seen_mono=100)
            s.rows['local'] = row.copy()
            with patch('time.monotonic', return_value=101):
                s.publish(False)
                self.assertEqual(s.latest['summary']['memory_total'], 192)
                path.write_text('[cluster]\nworkers=[{host="other", python="/bin/python"}]')
                s.reload()
                s.rows['local'] = row.copy()
                s.rows['ssh:other'] = dict(row, raw=dict(raw, id='two'))
                s.publish(False)
                self.assertEqual(s.latest['summary']['memory_total'], 384)
                s.rows['ssh:other']['raw'] = raw
                s.publish(False)
                self.assertEqual(len(s.latest['nodes'][0]['addresses']), 2)
                self.assertEqual(s.latest['summary']['memory_total'], 192)
                path.write_text('[bad')
                s.reload()
                self.assertTrue(s.error)
                self.assertEqual(len(s.config), 2)
            with patch('time.monotonic', return_value=116):
                s.publish(True)
                self.assertEqual(s.latest['summary']['online'], 0)
                self.assertIsNone(s.latest['history'][-1]['nodes']['one']['gpu_pct'])

    def test_interface_switch_and_cpu_warmup(self):
        raw = dict(id='a', ticks=[1, 2, 5, 0], mono=10, iface='bridge0', tx_bytes=100)
        self.assertIsNone(with_rates(raw,{})['cpu_pct'])
        new = dict(raw, ticks=[2, 3, 7, 0], mono=14, tx_bytes=200)
        self.assertEqual(with_rates(new,raw)['tx_bps'], 200)
        self.assertEqual(with_rates(new,raw)['cpu_pct'], 50)
        self.assertIsNone(with_rates(dict(new,iface='en0'),raw)['tx_bps'])

    def test_asitop_complete_fresh_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'asitop_powermetrics123'
            sample = dict(timestamp=datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None),
                          elapsed_ns=500_000_000, processor=dict(cpu_energy=1000, ane_power=0))
            path.write_bytes(plistlib.dumps(sample) + b'\0<?xml')
            watts = asitop_power(Path(tmp))
            self.assertEqual((watts['ane_watts'],watts['cpu_watts']), (0.0,2.0))
            self.assertNotIn('gpu_watts', watts)
            self.assertEqual(watts['power_window_s'], .5)
            self.assertGreater(watts['power_sample_at'], time.time()-5)
            stamp = time.time()-30
            os.utime(path,(stamp,stamp))
            self.assertEqual(asitop_power(Path(tmp)), {})


if __name__ == '__main__':
    unittest.main()
