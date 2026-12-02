import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('guard', Path(__file__).with_name('yingboyun_docker_validation_guard.py'))
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class ValidationGuardTests(unittest.TestCase):
    def test_retry_allowance_is_bounded_and_explicit(self):
        queue_spec = importlib.util.spec_from_file_location('queue', Path(__file__).with_name('run_gptoss_sensitivity_queue_20260928.py'))
        queue = importlib.util.module_from_spec(queue_spec)
        queue_spec.loader.exec_module(queue)
        with tempfile.TemporaryDirectory() as temporary:
            queue.ROOT = Path(temporary)
            job = ('llmjudge', 5, 'case')
            self.assertEqual(queue.attempt_limit(job), 3)
            directory = queue.job_directory(*job)
            directory.mkdir(parents=True)
            import json
            marker = directory / 'infrastructure_retry_allowance.json'
            marker.write_text(json.dumps({'additional_starts': 1, 'reason': 'verified transport repair'}))
            self.assertEqual(queue.attempt_limit(job), 4)
            marker.write_text(json.dumps({'additional_starts': 100, 'reason': 'invalid'}))
            with self.assertRaises(AssertionError):
                queue.attempt_limit(job)

    def test_other_docker_commands_unchanged(self):
        for args in ([], ['load', '-i', 'archive.tar'], ['image', 'inspect', 'image'], ['build', '.']):
            self.assertIsNone(guard.validation_image(args))

    def test_supported_build_arg_formats(self):
        for args in (['build', '--build-arg', 'INSTANCE_IMAGE=image'],
                     ['build', '--build-arg=INSTANCE_IMAGE=image']):
            self.assertEqual(guard.validation_image(args), 'image')

    def test_conflicting_image_rejected(self):
        with self.assertRaises(ValueError):
            guard.validation_image(['build', '--build-arg', 'INSTANCE_IMAGE=a', '--build-arg=INSTANCE_IMAGE=b'])

    def test_present_image_never_restored(self):
        calls = []
        def run(args, **kwargs):
            calls.append(args)
            return subprocess.CompletedProcess(args, 0)
        guard.ensure_validation_image('image', run=run)
        self.assertEqual(calls, [[guard.REAL_DOCKER, 'image', 'inspect', 'image']])

    def exercise_missing(self, recovered):
        image = 'ghcr.io/openhands/eval-agent-server:unknown-a91330f-sweb.eval.x86_64.sympy_1776_sympy-14817-source-minimal'
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = root / 'records'
            records.mkdir()
            (records / 'sympy__sympy-14817.digest').write_text('sha256:frozen ' + image + '\n')
            calls, events = [], []
            def run(args, **kwargs):
                calls.append((args, kwargs))
                if args[0] == guard.REAL_DOCKER:
                    return subprocess.CompletedProcess(args, 0 if len(calls) > 1 and recovered else 1)
                self.assertEqual(kwargs['env']['RESTORE_MANAGE_LOCKS'], '0')
                self.assertEqual(kwargs['env']['IMAGE_TAG_PREFIX'], 'unknown-a91330f')
                self.assertEqual(Path(args[3]).read_text(), 'sympy__sympy-14817\n')
                return subprocess.CompletedProcess(args, 0, '', '')
            if recovered:
                guard.ensure_validation_image(image, run=run, records=records, root=root, record_audit=events.append)
            else:
                with self.assertRaises(RuntimeError):
                    guard.ensure_validation_image(image, run=run, records=records, root=root, record_audit=events.append)
            self.assertEqual(events[0]['restored'], recovered)
            self.assertEqual(events[0]['archived_digest'], 'sha256:frozen')
            self.assertEqual(list((root / 'runtime_cache/validation_restore_select').iterdir()), [])

    def test_missing_image_restored_from_exact_record(self):
        self.exercise_missing(True)

    def test_failed_restore_stays_infrastructure(self):
        self.exercise_missing(False)

    def test_unknown_image_fails_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            def run(args, **kwargs):
                return subprocess.CompletedProcess(args, 1)
            with self.assertRaises(RuntimeError):
                guard.ensure_validation_image('unarchived', run=run, records=Path(temporary))


if __name__ == '__main__':
    unittest.main()
