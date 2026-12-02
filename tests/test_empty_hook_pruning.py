import importlib.util
import os
from pathlib import Path
import tempfile
import time
import unittest

spec = importlib.util.spec_from_file_location('pruning', Path(__file__).parents[1] / 'scripts/prune_empty_hook_runs.py')
pruning = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pruning)


class TestPruning(unittest.TestCase):
    def test_only_stale_empty_unprotected_directories(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = [root / ('00000000-0000-0000-0000-%012d' % i) for i in range(5)]
            for p in paths:
                p.mkdir()
            child = paths[0] / 'rank0'
            child.mkdir()
            os.utime(child, (time.time()-1200,) * 2)
            (paths[1] / 'qk.pt').write_bytes(b'preserve-evidence')
            (root / 'RUN_ID.txt').write_text(paths[2].name + '\n')
            for p in paths[:3]:
                os.utime(p, (time.time()-1200,) * 2)
            paths[4].rmdir()
            paths[4].symlink_to(paths[0], target_is_directory=True)
            pruning.prune(root, apply=False)
            self.assertTrue(paths[0].exists())
            result = pruning.prune(root, apply=True)
            self.assertEqual(result['removed_empty_directories'], 2)
            self.assertFalse(paths[0].exists())
            self.assertEqual((paths[1] / 'qk.pt').read_bytes(), b'preserve-evidence')
            self.assertTrue(paths[2].exists())
            self.assertTrue(paths[3].exists())
            self.assertTrue(paths[4].is_symlink())


if __name__ == '__main__':
    unittest.main()
