#!/usr/bin/env bash
set -euo pipefail

# Frozen-baseline-unresolved AdaMAST-inspired recovery, one model per lane.
# The taxonomy is induced only from that model's SWE-Verified train350 failures.
model="${1:?gptoss20b|qwen36_35b_a3b|qwen35_4b|qwen35_9b}"
root=/new_disk4/jiayue_pu/MICA
project="$root/mica_project"
code="$root/code_ready"
data=/new_disk1/jiayue_pu_data
run="$data/adamast_verified_mini50_20260923"
py="$root/official_benchmarks/sources/openhands-benchmarks/.venv/bin/python"
test_ids="$project/data/splits/skills_train_mini50_protocol_20260824/swe_verified_test50.txt"
zero="$project/data/skills_frozen/empty_zero_20260808"

case "$model" in
  gptoss20b)
    frozen="$data/mica_frozen_act_gptoss20b_20260910/gptoss20b/swe_verified"
    train="$data/mica_skills_training_mini50_20260915/gptoss20b_train350/swe_verified"
    config="$run/configs/gptoss20b.yaml"
    ports=(18010 18011)
    expected=33
    model_id=openai/gpt-oss-20b
    ;;
  qwen36_35b_a3b)
    frozen="$data/mica_frozen_act_recovery_20260826/qwen36_35b_a3b/swe_verified"
    train="$data/mica_skills_training_mini50_20260824/qwen36_35b_a3b_train350/swe_verified"
    config="$run/configs/qwen36.yaml"
    ports=(18120 18120)
    expected=23
    model_id=openai/Qwen3.6-35B-A3B
    ;;
  qwen35_4b)
    frozen="$data/mica_frozen_act_qwen35_4b_20260920/qwen35_4b/swe_verified"
    train="$data/mica_skills_training_mini50_20260824/qwen35_4b_train350/swe_verified"
    config="$run/configs/qwen35_4b.yaml"
    ports=(18121 18121)
    expected=28
    model_id=openai/Qwen3.5-4B
    ;;
  qwen35_9b)
    frozen="$data/mica_frozen_act_qwen35_20260909/qwen35_9b/swe_verified"
    train="$data/mica_skills_training_mini50_20260824/qwen35_9b_train350/swe_verified"
    config="$run/configs/qwen35_9b.yaml"
    ports=(18122 18122)
    expected=34
    model_id=openai/Qwen3.5-9B
    ;;
  *) echo "Unknown model: $model" >&2; exit 2;;
esac

out="$run/$model"
mkdir -p "$out" "$train/taxonomy"
exec 9>"$out/launcher.lock"
flock -n 9 || { echo "Lane already running: $model"; exit 0; }
exec > >(tee -a "$out/launcher.log") 2>&1
echo "[$(date -Is)] preflight $model"

test -s "$config"
test -s "$frozen/frozen_manifest.json"
test -d "$frozen/trajectories"
test -s "$frozen/unresolved.json"
test "$(jq length "$frozen/unresolved.json")" = "$expected"
test "$(jq -r .selected_count "$frozen/frozen_manifest.json")" = 50
test "$(jq -r .trajectory_model "$frozen/frozen_manifest.json")" = "$model_id" || {
  # The older Qwen3.6 manifest names its trajectory model in a different field.
  test "$model" = qwen36_35b_a3b
}
"$py" - "$frozen/unresolved.json" "$test_ids" "$train/work/unresolved_tasks.json" <<'PY'
import json, pathlib, sys
recovery, test, train = map(pathlib.Path, sys.argv[1:])
selected = json.loads(recovery.read_text())
formal = set(test.read_text().split())
training = set(json.loads(train.read_text()))
assert len(selected) == len(set(selected))
assert set(selected) <= formal, 'recovery IDs must belong to frozen mini50'
assert not (training & formal), 'train/test overlap'
print(f'frozen recovery={len(selected)}, train failures={len(training)}, leakage=0')
PY

export MICA_DOCKER_PROFILE=newdisk1
source "$project/scripts/mica_runtime_env_20260814.sh"
export NO_PROXY=localhost,127.0.0.1 LITELLM_LOCAL_MODEL_COST_MAP=True
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
for port in "${ports[@]}"; do
  echo "[$(date -Is)] waiting for $model endpoint :$port"
  until curl --noproxy '*' -fsS --max-time 5 \
    -H 'Authorization: Bearer token-mica' \
    "http://127.0.0.1:$port/v1/models" | grep -Fq "${model_id#openai/}"; do
    sleep 30
  done
done
taxonomy="$train/taxonomy/adaptive_taxonomy.json"
if [[ "$model" = gptoss20b && ! -s "$taxonomy" ]] && kill -0 3094382 2>/dev/null; then
  echo "[$(date -Is)] waiting for already-running GPTOSS taxonomy induction pid=3094382"
  while kill -0 3094382 2>/dev/null && [[ ! -s "$taxonomy" ]]; do sleep 30; done
fi
if [[ "$model" = qwen35_9b && ! -s "$taxonomy" ]] && kill -0 3120134 2>/dev/null; then
  echo "[$(date -Is)] waiting for already-running 9B taxonomy induction pid=3120134"
  while kill -0 3120134 2>/dev/null && [[ ! -s "$taxonomy" ]]; do sleep 30; done
fi
if [[ ! -s "$taxonomy" ]]; then
  echo "[$(date -Is)] inducing same-model train-only taxonomy"
  count="$(jq length "$train/work/unresolved_tasks.json")"
  "$py" -u "$project/experiments/final_3layer/scripts/build_adaptive_failure_taxonomy.py" \
    --config "$config" --traj-dir "$train/work/trajectories" \
    --train-ids "$train/work/unresolved_tasks.json" \
    --forbidden-test-ids "$test_ids" --output "$taxonomy" \
    --expected-traces "$count" --batch-size 5 --max-codes 12
fi
"$py" - "$taxonomy" "$test_ids" "$model_id" <<'PY'
import json, pathlib, sys
taxonomy, test, model = sys.argv[1:]
obj = json.loads(pathlib.Path(taxonomy).read_text())
assert obj.get('status') == 'frozen'
assert obj.get('model') == model, (obj.get('model'), model)
assert obj.get('codes')
assert not (set(obj.get('source_task_ids', [])) & set(pathlib.Path(test).read_text().split()))
print(f'frozen taxonomy: {len(obj["codes"])} codes, model={model}')
PY

new_images="$out/newdisk1_images.txt"
emergency_images="$out/emergency_images.txt"
docker -H unix:///tmp/xdg-run-1016-datasets/docker.sock images \
  --format '{{.Repository}}:{{.Tag}}' > "$new_images"
docker -H unix:///tmp/xdg-run-1016-mica-sda/docker.sock images \
  --format '{{.Repository}}:{{.Tag}}' > "$emergency_images"
"$py" - "$frozen/unresolved.json" "$new_images" "$emergency_images" "$out" <<'PY'
import json, pathlib, sys
source, new_file, emergency_file, output = map(pathlib.Path, sys.argv[1:])
ids = sorted(json.loads(source.read_text()))
images = {
    'newdisk1': set(new_file.read_text().splitlines()),
    'emergency_sda': set(emergency_file.read_text().splitlines()),
}
groups = {name: [] for name in images}
missing = []
for instance_id in ids:
    verified = instance_id.lower().replace('__', '_1776_')
    gym = instance_id.lower().replace('__', '_s_')
    candidates = [
        f'xingyaoww/sweb.eval.x86_64.{gym}:latest',
        f'xingyaoww/sweb.eval.x86_64.{verified}:latest',
        f'swebench/sweb.eval.x86_64.{verified}:latest',
        f'ghcr.io/openhands/eval-agent-server:43376f1-7645fe5-sweb.eval.x86_64.{verified}-source-minimal',
        f'ghcr.io/openhands/eval-agent-server:43376f1-sweb.eval.x86_64.{verified}-source-minimal',
    ]
    profile = next((name for name in images if any(tag in images[name] for tag in candidates)), None)
    if profile is None:
        missing.append(instance_id)
    else:
        groups[profile].append(instance_id)
if missing:
    raise SystemExit(f'missing official images on both Docker daemons: {missing}')
assert sum(map(len, groups.values())) == len(ids)
for profile, selected in groups.items():
    path = output / f'select_{profile}.json'
    if path.exists():
        assert json.loads(path.read_text()) == selected, f'route drift: {profile}'
    else:
        path.write_text(json.dumps(selected, indent=2) + '\n')
    print(f'{profile}: {len(selected)}/{len(ids)} official images')
PY

# The two shards use disjoint case sets and distinct Docker daemons. GPTOSS
# additionally has one model replica per shard; the smaller models share their
# own server with max-num-seqs=4, and Qwen3.6 is tensor-parallel across GPU2-3.
profiles=(newdisk1 emergency_sda)
for shard in 0 1; do
  profile="${profiles[$shard]}"
  shard_dir="$out/$profile"
  mkdir -p "$shard_dir/generation" "$shard_dir/rewind" "$shard_dir/official_eval" "$shard_dir/memory"
  select="$out/select_$profile.json"
  test "$(jq length "$select")" -gt 0
  shard_config="$config"
  if [[ "$model" = gptoss20b && "$shard" = 1 ]]; then
    shard_config="$run/configs/gptoss20b_gpu1.yaml"
    test -s "$shard_config"
  fi
  "$py" -u "$code/scripts/follow_swebench_official_predictions.py" \
    --rewind-results "$shard_dir/generation/results.jsonl" \
    --select "$select" --dataset princeton-nlp/SWE-bench_Verified \
    --eval-root "$shard_dir/official_eval" \
    --run-id-prefix "adamast_${model}_verified_mini50_${profile}" \
    --poll-seconds 30 --docker-profile-order newdisk1,emergency \
    --exit-when-complete >"$shard_dir/official_eval.log" 2>&1 &
  (
  export MICA_DOCKER_PROFILE="$profile"
  source "$project/scripts/mica_runtime_env_20260814.sh"
  export MICA_BUILDKIT_ONLY=1 MICA_BUILDKIT_VALIDATION=1 MICA_OFFICIAL_TESTSPEC_VALIDATION=1
  "$py" -u "$code/scripts/run_ca_rewind_loop.py" \
    --config "$shard_config" --traj-dir "$frozen/trajectories" \
    --task-file "$select" --skills-dir "$zero" \
    --task-metadata "$project/data/swebench_verified_tasks.json" \
    --memory-dir "$shard_dir/memory" --library "$zero/library.json" \
    --locator tracerv2 --max-rounds 3 --act-max-iterations 500 --swebench-only \
    --feedback-baseline adamast --adaptive-taxonomy "$taxonomy" --no-rediagnose \
    --output-dir "$shard_dir/generation" --rewind-output-dir "$shard_dir/rewind" \
    --resume-results "$shard_dir/generation/results.jsonl" \
    --exp-tag "adamast_${model}_verified_mini50_${profile}" \
    >"$shard_dir/generation.log" 2>&1
  ) &
  echo "[$(date -Is)] started profile=$profile runner_pid=$! port=${ports[$shard]}"
done
wait
echo "[$(date -Is)] lane children exited; inspect generation and official eval"
