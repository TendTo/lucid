#!/usr/bin/env bash
# Run the checks to perform before a commit.
# Any argument is passed to bazel, e.g., --enable_gurobi_build=False if Gurobi is not installed.
# All the steps are always run. If any of them fails, the script lists them and exits with a non-zero status.
set -o pipefail
readonly python_version="${PYTHON_VERSION:-3.13}"
failed_steps=()

# Run a command, keeping track of it if it fails
run() {
  "$@" || failed_steps+=("$*")
}

# Stop immediately if the user interrupts the script, instead of moving on to the next step
trap 'exit 130' INT

run bazel build --config=dbg "$@" //lucid:lucid_bin
run bazel test --config=dbg --build_tests_only "$@" //lucid/...
run bazel test --config=dbg "$@" //tests/unit/...
run bazel build --config=dbg --config=dwyu "$@" //lucid
run bazel test --config=py --python_version="$python_version" "$@" //tests/bindings/pylucid/...
run bazel run --config=bench "$@" //benchmarks/unit:bench_eigen_operations
run bazel test --config=msan "$@" //tests/unit/...
run bazel test --config=tsan "$@" //tests/unit/...

if ((${#failed_steps[@]} > 0)); then
  echo "${#failed_steps[@]} step(s) failed:" >&2
  printf '  %s\n' "${failed_steps[@]}" >&2
  exit 1
fi
echo "All steps passed"
