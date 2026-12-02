#!/usr/bin/env bash
set -uo pipefail

source_socket="unix:///tmp/xdg-run-1016/docker.sock"
target_socket="unix:///tmp/xdg-run-1016-datasets/docker.sock"

images=(
  "swebench/sweb.eval.x86_64.sphinx-doc_1776_sphinx-8621:latest"
  "swebench/sweb.eval.x86_64.sphinx-doc_1776_sphinx-8721:latest"
  "swebench/sweb.eval.x86_64.sphinx-doc_1776_sphinx-9230:latest"
  "swebench/sweb.eval.x86_64.sphinx-doc_1776_sphinx-9281:latest"
  "swebench/sweb.eval.x86_64.sympy_1776_sympy-12096:latest"
  "swebench/sweb.eval.x86_64.sympy_1776_sympy-14531:latest"
  "swebench/sweb.eval.x86_64.sympy_1776_sympy-15599:latest"
  "swebench/sweb.eval.x86_64.sympy_1776_sympy-15976:latest"
  "swebench/sweb.eval.x86_64.sympy_1776_sympy-16886:latest"
  "swebench/sweb.eval.x86_64.sympy_1776_sympy-19495:latest"
  "swebench/sweb.eval.x86_64.sympy_1776_sympy-20801:latest"
  "swebench/sweb.eval.x86_64.sympy_1776_sympy-21596:latest"
  "swebench/sweb.eval.x86_64.sympy_1776_sympy-22456:latest"
  "swebench/sweb.eval.x86_64.sympy_1776_sympy-22914:latest"
  "swebench/sweb.eval.x86_64.sympy_1776_sympy-23950:latest"
  "swebench/sweb.eval.x86_64.sympy_1776_sympy-24661:latest"
)

failed=0
for image in "${images[@]}"; do
  if DOCKER_HOST="$target_socket" docker image inspect "$image" >/dev/null 2>&1; then
    printf '%s SKIP target already has %s\n' "$(date --iso-8601=seconds)" "$image"
    continue
  fi

  if ! DOCKER_HOST="$source_socket" docker image inspect "$image" >/dev/null 2>&1; then
    printf '%s MISSING source image %s\n' "$(date --iso-8601=seconds)" "$image"
    failed=1
    continue
  fi

  printf '%s START %s\n' "$(date --iso-8601=seconds)" "$image"
  if DOCKER_HOST="$source_socket" ionice -c3 nice -n 19 docker save "$image" |
      DOCKER_HOST="$target_socket" ionice -c3 nice -n 19 docker load; then
    if DOCKER_HOST="$target_socket" docker image inspect "$image" >/dev/null 2>&1; then
      printf '%s OK %s\n' "$(date --iso-8601=seconds)" "$image"
    else
      printf '%s VERIFY_FAILED %s\n' "$(date --iso-8601=seconds)" "$image"
      failed=1
    fi
  else
    printf '%s COPY_FAILED %s\n' "$(date --iso-8601=seconds)" "$image"
    failed=1
  fi
done

printf '%s COMPLETE failed=%d\n' "$(date --iso-8601=seconds)" "$failed"
exit "$failed"
