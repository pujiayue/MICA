import hashlib
import inspect
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path


WORKSPACE = Path(__file__).resolve().parent
ROOT = Path('/var/tmp/mica_auto_l3_optimizer_20260927')
INPUTS = ROOT / 'inputs'
RUNTIME = ROOT / 'rounds/r0015/runtime_snapshot'
PRIOR_EVIDENCE = (
    ROOT / 'rounds/r0015/r0015_campaign/knowledge/verified/source_evidence.jsonl'
)
sys.path.insert(0, str(RUNTIME))
sys.path.insert(0, str(WORKSPACE))

import build_l3v3_library as builder
from l3_v3_injector import L3V3Injector, MAX_PREFIX_CHARS


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class ContractDivergenceReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_root = Path(tempfile.mkdtemp(prefix='l3v20-tests-'))
        cls.verified = cls.temp_root / 'verified'
        cls.manifest = builder.build(
            INPUTS / 'train_l1_combined_results.jsonl',
            INPUTS / 'source_manifest.json',
            INPUTS / 'swe_verified_train350.txt',
            INPUTS / 'swe_verified_test50.txt',
            cls.verified,
        )
        cls.injector = L3V3Injector(
            cls.verified / 'library.json', cls.verified / 'manifest.json'
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_root)

    def test_cards_public_api_and_regexes(self):
        self.assertEqual(
            list(builder.CARDS),
            [
                'acceptance_contract',
                'behavioral_owner',
                'state_context',
                'bounded_progress',
                'interface_reality',
                'edit_integrity',
                'runtime_proof',
            ],
        )
        for instruction, patterns in builder.CARDS.values():
            self.assertIsInstance(instruction, str)
            self.assertTrue(instruction.strip())
            self.assertIsInstance(patterns, list)
            self.assertTrue(patterns)
            for pattern in patterns:
                re.compile(pattern)
        self.assertEqual(
            list(inspect.signature(builder.build).parameters),
            ['combined', 'source_manifest', 'train_path', 'test_path', 'out'],
        )
        self.assertEqual(
            list(inspect.signature(L3V3Injector.build_for_case).parameters),
            ['self', 'case_id', 'case_context'],
        )

    def test_full_source_identity_and_successful_redo_binding(self):
        current = {row['task_id']: row for row in read_jsonl(
            self.verified / 'source_evidence.jsonl'
        )}
        prior = {row['task_id']: row for row in read_jsonl(PRIOR_EVIDENCE)}
        self.assertEqual(set(current), set(prior))
        self.assertEqual(set(current), set(self.manifest['source_task_ids']))
        for task_id, row in current.items():
            old = prior[task_id]
            self.assertEqual(row['diagnosis'], old['diagnosis'])
            self.assertEqual(row['full_supplied_feedback'], old['full_supplied_feedback'])
            self.assertEqual(row['feedback_sha256'], old['feedback_sha256'])
            redo_hashes = {
                claim['successful_redo']['final_patch_sha256']
                for claim in row['semantic_claims'].values()
            }
            old_redo_hashes = {
                claim['successful_redo']['final_patch_sha256']
                for claim in old['semantic_claims'].values()
            }
            self.assertEqual(redo_hashes, old_redo_hashes)
            self.assertEqual(len(redo_hashes), 1)

    def test_once_precase_prefix_is_short_general_and_complete(self):
        first = self.injector.build_for_case('synthetic_holdout_a', 'generic issue A')
        second = self.injector.build_for_case('synthetic_holdout_b', 'generic issue B')
        self.assertEqual(first.instructions, second.instructions)
        self.assertTrue(first.instructions.strip())
        self.assertLess(len(first.instructions), 3000)
        self.assertLessEqual(len(first.instructions), MAX_PREFIX_CHARS)
        self.assertEqual(
            set(first.source_task_ids), set(self.manifest['source_task_ids'])
        )
        self.assertEqual(
            first.experience_names,
            tuple(skill['name'] for skill in self.injector.skills),
        )
        prefix = first.instructions.lower()
        for phrase in (
            'first contract divergence',
            'proximity and fewest lines are not ownership',
            'actual sentinel',
            'nearest existing test',
            'custom/host pass',
            'same ledger replays',
        ):
            self.assertIn(phrase, prefix)
        self.assertNotIn('narrowest owner', prefix)

    def test_overlap_is_removed_before_abstraction_and_refused_at_injection(self):
        original = set(self.manifest['source_task_ids'])
        excluded = set(sorted(original)[:3])
        test_ids = self.temp_root / 'overlap_ids.txt'
        test_ids.write_text('\n'.join(sorted(excluded)) + '\n')
        out = self.temp_root / 'overlap'
        manifest = builder.build(
            INPUTS / 'train_l1_combined_results.jsonl',
            INPUTS / 'source_manifest.json',
            INPUTS / 'swe_verified_train350.txt',
            test_ids,
            out,
        )
        self.assertEqual(set(manifest['excluded_before_abstraction']), excluded)
        self.assertEqual(set(manifest['source_task_ids']), original - excluded)
        overlap_injector = L3V3Injector(out / 'library.json', out / 'manifest.json')
        for source_id in sorted(original - excluded):
            with self.assertRaisesRegex(ValueError, 'training/test overlap'):
                overlap_injector.build_for_case(source_id, 'generic issue')
        bundle = overlap_injector.build_for_case('synthetic_holdout', 'generic issue')
        self.assertEqual(set(bundle.source_task_ids), original - excluded)
        self.assertEqual(len(bundle.experience_names), 7)

    def test_frozen_checksums_and_semantic_tampering_are_rejected(self):
        checksum_copy = self.temp_root / 'bad_checksum'
        shutil.copytree(self.verified, checksum_copy)
        with (checksum_copy / 'library.json').open('a') as stream:
            stream.write(' ')
        with self.assertRaisesRegex(ValueError, 'frozen library checksum mismatch'):
            L3V3Injector(checksum_copy / 'library.json', checksum_copy / 'manifest.json')

        semantic_copy = self.temp_root / 'bad_semantics'
        shutil.copytree(self.verified, semantic_copy)
        rows = read_jsonl(semantic_copy / 'source_evidence.jsonl')
        claim = next(iter(rows[0]['semantic_claims'].values()))
        claim['action'] = 'invented action without training support'
        evidence_path = semantic_copy / 'source_evidence.jsonl'
        evidence_path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        manifest = json.loads((semantic_copy / 'manifest.json').read_text())
        manifest['source_evidence_sha256'] = hashlib.sha256(
            evidence_path.read_bytes()
        ).hexdigest()
        (semantic_copy / 'manifest.json').write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'full-source abstraction evidence mismatch'):
            L3V3Injector(
                semantic_copy / 'library.json', semantic_copy / 'manifest.json'
            )

    def test_algorithm_code_contains_no_heldout_instance_ids(self):
        heldout = set((INPUTS / 'swe_verified_test50.txt').read_text().split())
        code = '\n'.join(
            (WORKSPACE / name).read_text()
            for name in ('build_l3v3_library.py', 'l3_v3_injector.py')
        )
        self.assertFalse([task_id for task_id in heldout if task_id in code])


if __name__ == '__main__':
    unittest.main()
