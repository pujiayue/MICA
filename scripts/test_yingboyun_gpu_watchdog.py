#!/usr/bin/env python3
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


def module(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(name + '.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


monitor = module('monitor_yingboyun_gpu_idle')
queue = module('run_gptoss_sensitivity_queue_20260928')


class WatchdogTest(unittest.TestCase):
    def row(self, utilization=0, uuid='GPU-test'):
        return {'index': 0, 'uuid': uuid, 'utilization': utilization,
                'memory_used_mib': 70000, 'memory_total_mib': 81920}

    def update(self, state, now, util=0, boot='boot-1', uuid='GPU-test'):
        return monitor.update_timers(state, [self.row(util, uuid)], now, boot, 15, 180)

    def test_full_three_minutes_required(self):
        state = {}
        for now in range(0, 180, 15):
            self.assertEqual(self.update(state, now), [])
        self.assertEqual(len(self.update(state, 180)), 1)

    def test_nonzero_resets_zero_period(self):
        state = {}
        for now in range(0, 180, 15): self.update(state, now)
        self.update(state, 180, util=1)
        self.assertEqual(self.update(state, 195), [])
        self.assertEqual(state['gpus']['GPU-test']['zero_seconds'], 0)

    def test_sampling_gap_cannot_be_continuous_zero(self):
        state = {}
        self.update(state, 0)
        self.assertEqual(self.update(state, 200), [])

    def test_boot_or_gpu_change_resets(self):
        state = {}
        for now in range(0, 180, 15): self.update(state, now)
        self.assertEqual(self.update(state, 180, boot='boot-2'), [])
        self.assertEqual(self.update(state, 195, boot='boot-2', uuid='GPU-other'), [])

    def test_unknown_gpu_is_not_zero(self):
        state = {}
        self.update(state, 0)
        self.assertEqual(monitor.update_timers(state, [], 15, 'boot-1', 15, 180), [])
        self.assertEqual(state['gpus'], {})

    def test_credentials_redacted(self):
        result = monitor.redact('--api-key testsecret Bearer othersecret access_token=thirdsecret')
        for secret in ('testsecret', 'othersecret', 'thirdsecret'): self.assertNotIn(secret, result)

    def test_cpu_validation_does_not_block_generation(self):
        class Child:
            def __init__(self, pid): self.pid = pid
        active = {('a', 1, 'c1'): (0, Child(1)), ('a', 1, 'c2'): (0, Child(2))}
        with patch.object(queue, 'waiting_for_validation', return_value=True):
            self.assertTrue(queue.gpu_has_generation_slot(active, 0))
        with patch.object(queue, 'waiting_for_validation', return_value=False):
            self.assertFalse(queue.gpu_has_generation_slot(active, 0))
        active.update({('a', 1, f'c{i}'): (0, Child(i))
                       for i in range(3, queue.GENERATION_SLOTS + queue.VALIDATION_BACKLOG_PER_GPU + 1)})
        with patch.object(queue, 'waiting_for_validation', return_value=True):
            self.assertFalse(queue.gpu_has_generation_slot(active, 0))

    def test_tool_wait_can_borrow_slot_only_with_real_idle_metrics(self):
        class Child:
            def __init__(self, pid): self.pid = pid
        active = {('a', 1, 'c1'): (0, Child(1)), ('a', 1, 'c2'): (0, Child(2))}
        with patch.object(queue, 'waiting_for_validation', return_value=False):
            self.assertFalse(queue.gpu_has_generation_slot(active, 0, None, 90))
            self.assertFalse(queue.gpu_has_generation_slot(active, 0, {'running': 0, 'waiting': 0}, 20))
            self.assertFalse(queue.gpu_has_generation_slot(active, 0, {'running': 1, 'waiting': 0}, 90))
            self.assertTrue(queue.gpu_has_generation_slot(active, 0, {'running': 0, 'waiting': 0}, 30))

    def test_validation_lanes_preserve_existing_lock(self):
        self.assertEqual(queue.validation_lock(0), queue.ORIGINAL_VALIDATION_LOCK)
        self.assertTrue(queue.validation_lock(1).endswith('/validation_lane_1.lock'))
        self.assertEqual(queue.validation_lock(2), queue.ORIGINAL_VALIDATION_LOCK)


if __name__ == '__main__':
    unittest.main()
