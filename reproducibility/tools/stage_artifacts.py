"""Copy frozen skill and experience artifacts by recorded identity, without rewriting them."""
from pathlib import Path
import hashlib
import json
import shutil

from analyze import HERE, LOGS, OUT, ROOT, csv_rows, load, source


REPRO = OUT.parent


def stage():
    rows = []

    def copy(path, target, kind):
        target = REPRO / target
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
        rows.append(dict(kind=kind, release_path=str(target.relative_to(REPRO)), archive_path=source(path),
                         sha256=hashlib.sha256(target.read_bytes()).hexdigest()))

    bank = []
    for manifest in ROOT.rglob('frozen_manifest.json'):
        skills = sorted((manifest.parent/'skills').glob('*/skill.json'))
        if not skills:
            continue
        d = load(manifest)
        dataset = d.get('dataset')
        model = d.get('model_key') or d.get('source_model') or 'qwen36'
        cohort = Path(*manifest.parent.parts[-3:]).as_posix()
        folder = Path('skills') / cohort
        copy(manifest,folder/'frozen_manifest.json','skill_manifest')
        for item in skills:
            copy(item,folder/'skills'/item.parent.name/item.name,'skill')
            if item.with_name('description.md').is_file():
                copy(item.with_name('description.md'),folder/'skills'/item.parent.name/'description.md','skill_description')
        bank.append(dict(model=model,dataset=dataset,protocol=d.get('protocol_id'),processed=d.get('processed_train_cases'),
                         train_count=d.get('train_count'),recovered=d.get('recovered_cases'),
                         skill_files=len(skills),manifest=source(manifest)))
    csv_rows('training_banks',bank)

    for cohort, path in [('self',ROOT/'mica_l3_own_dataset_r0016_20261004/knowledge'),
                         ('generalized_lite',ROOT/'mica_l3_r0016_lite_four_20261002/knowledge'),
                         ('generalized_verified',LOGS/'local_snapshot'/'l3_shared_verified')]:
        for item in sorted(path.rglob('*')):
            if item.is_file() and item.name in {'library.json','manifest.json'}:
                copy(item,Path('experience')/cohort/item.relative_to(path),'experience')
    # Exact archived implementations live alongside the project source snapshot.
    versions = {
        'l1_ablation_v2':['gptoss_l1_ablation_v2_20261010/code/scripts/run_ca_rewind_loop.py',
                          'gptoss_l1_ablation_v2_20261010/code/mica/evaluation/method_contracts.py',
                          'gptoss_l1_ablation_v2_20261010/policy.py'],
        'l1_feedback_20261125':['gptoss_l1_feedback_20261125/policy.py'],
        'l2_r20':['mica_l2_autoevolve_20261015/rounds/r0020/code/l2_policy.py',
                  'mica_l2_autoevolve_20261015/rounds/r0020/code/method_notes.md'],
        'l3_r0016':['mica_auto_l3_optimizer_20260927/rounds/r0016/code/l3_v3_injector.py',
                    'mica_auto_l3_optimizer_20260927/rounds/r0016/code/method_notes.md'],
    }
    for version, files in versions.items():
        for relative in files:
            p = ROOT/relative
            copy(p,Path('method_snapshots')/version/p.name,'method_source')
    csv_rows('artifact_bindings',rows)


if __name__=='__main__':
    stage()
