#!/bin/bash
# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -x
set +e

PADDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../" && pwd)"

if [ ! -f "/root/.cache/lcov-1.16.tar.gz" ]; then
    wget -P /home https://paddle-ci.cdn.bcebos.com/coverage/lcov-1.16.tar.gz --no-proxy --no-check-certificate || exit 101
    cp /home/lcov-1.16.tar.gz /root/.cache/lcov-1.16.tar.gz
else
    cp /root/.cache/lcov-1.16.tar.gz /home/lcov-1.16.tar.gz
fi
tar -xf /home/lcov-1.16.tar.gz -C /
cd /lcov-1.16
make install || exit 101
# build/ may not exist here: the collect job no longer unpacks Paddle.tar.gz,
# it only fetches the ci/tools scripts, so create the directory.
mkdir -p "${PADDLE_ROOT}/build" || exit 101
cd "${PADDLE_ROOT}/build" || exit 101
mkdir -p coverage_files

shard_root=${CFS_DIR}/coverage/${PR_ID}/${COMMIT_ID}
skip_file="${PADDLE_ROOT}/build/coverage.skip"
# Judge reads these flags from a separate docker exec; pass them through the
# mounted build dir instead of the environment.
cpp_gate_file="${PADDLE_ROOT}/build/coverage-cpp-gate"
python_gate_file="${PADDLE_ROOT}/build/coverage-python-gate"
num_shards=${NUM_SHARDS:-1}

# Shards record their coverage_test.sh exit code in ut-status.txt. Exit 8
# means persistent unit test failures; they must not block the coverage
# report, so they are surfaced only after the report has been produced.
ut_failed_shards=""
for ((i = 0; i < num_shards; i++)); do
    if [ -f "${shard_root}/shard-${i}/ut-status.txt" ] &&
       [ "$(cat "${shard_root}/shard-${i}/ut-status.txt")" == "8" ]; then
        ut_failed_shards="${ut_failed_shards} shard-${i}"
    fi
done
if [ -n "${ut_failed_shards}" ]; then
    echo "Persistent unit test failures detected in:${ut_failed_shards}"
fi

# Aggregate the failed coverage test job names (display names, matching the
# workflow matrix) so the "Check unit test failures" step can point readers
# to the exact jobs; the failed test names themselves are in each job's
# 'Test' step log.
ut_failed_list="${PADDLE_ROOT}/build/ut-failed-shards.txt"
: >"${ut_failed_list}" || exit 101
for tok in ${ut_failed_shards}; do
    # ut_failed_shards entries look like "shard-0"; the job display name is
    # "Coverage shard 0" (same N from the workflow matrix).
    echo "Coverage ${tok/-/ }" >>"${ut_failed_list}"
done

# C++ coverage: a shard without coverage.info simply ran no test that touched a
# PR changed C++ file (its gcda were cleaned before capture).
cpp_reports=()
for report in "${shard_root}"/shard-*/coverage.info; do
    [ -f "${report}" ] && cpp_reports+=("${report}")
done

# Python coverage: shards upload python-coverage-full.info independently of the
# C++ data, so a Python-only PR still has python reports even when no shard has
# coverage.info.
python_lcov_args=()
for report in "${shard_root}"/shard-*/python-coverage-full.info; do
    [ -f "${report}" ] && python_lcov_args+=("-a" "${report}")
done

if [ ${#cpp_reports[@]} -eq 0 ] && [ ${#python_lcov_args[@]} -eq 0 ]; then
    # Shards that ran tests always produce python coverage reports, and a
    # CI-only PR still uploads them. Seeing no report of any kind means
    # reports were lost between the shard machines and here; skipping
    # silently would hide that. Dump what is actually visible, then fail.
    echo "No coverage data was produced by any shard; dumping shard dir for diagnosis:"
    ls -la "${shard_root}" 2>&1 || true
    ls -la "${shard_root}"/shard-*/ 2>&1 || true
    find "${shard_root}" \( -name '*.info' -o -name '*.tar' -o -name '*.txt' \) 2>&1 | head -50 || true
    echo "ERROR: no shard coverage reports visible on the collect machine"
    exit 101
fi

# Directories covered by the C++ diff coverage gate. Keep in sync with the
# extract patterns in gen_full_report below.
GATE_CPP_DIRS=(
    "paddle/fluid/framework"
    "paddle/fluid/imperative"
    "paddle/fluid/inference"
    "paddle/fluid/memory"
    "paddle/fluid/operators"
    "paddle/fluid/eager"
    "paddle/fluid/pir"
    "paddle/fluid/ir_adaptor"
    "paddle/phi"
    "paddle/pir"
    "paddle/ap"
    "paddle/common"
    "paddle/utils"
    "paddle/cinn"
)

# Whether the PR changes an existing C++ source file under a gate directory.
# Shards only keep gcda for PR-changed C++ files, so an empty extract means:
# - PR touches no gate-scope C++ source (e.g. only headers, deleted files or
#   code outside the gate directories) -> skip the gate, or
# - PR touches gate-scope C++ sources but none of them produced coverage data
#   while other changed files did -> real missing data, fail the collect job.
# When no shard produced any C++ coverage data at all (cpp_reports empty), the
# gate is still skipped below, preserving the existing behavior for PRs whose
# changed C++ files are not exercised by any test.
PR_TOUCHES_GATE_CPP=0
function detect_pr_gate_cpp_changes() {
    local changed_files changed_file gate_dir
    changed_files="$(python "${PADDLE_ROOT}/ci/coverage_pull_request.py" files "${PR_ID}")" || return 1
    while IFS= read -r changed_file; do
        [ -n "${changed_file}" ] || continue
        # Only existing C++ sources can produce gcda/SF records: headers and
        # other files never do, and files deleted by the PR are absent from
        # the checkout.
        case "${changed_file}" in
            *.c|*.cc|*.cpp|*.cxx|*.cu) ;;
            *) continue ;;
        esac
        [ -f "${changed_file}" ] || continue
        for gate_dir in "${GATE_CPP_DIRS[@]}"; do
            case "${changed_file}" in
                "${PADDLE_ROOT}/${gate_dir}/"*)
                    PR_TOUCHES_GATE_CPP=1
                    ;;
            esac
        done
    done <<< "${changed_files}"
    return 0
}

function gen_full_report() {
    local extract_patterns=()
    local gate_dir
    for gate_dir in "${GATE_CPP_DIRS[@]}"; do
        extract_patterns+=("${PADDLE_ROOT}/${gate_dir}/*")
    done
    lcov --extract coverage.info \
        "${extract_patterns[@]}" \
        -o coverage-full.tmp --rc lcov_branch_coverage=0 || return 1
    if ! grep -q '^SF:' coverage-full.tmp; then
        rm -f coverage-full.tmp coverage-full.info
        if [ "${PR_TOUCHES_GATE_CPP}" = "1" ]; then
            echo "ERROR: PR changed C++ files under the coverage gate directories, but none of them has coverage data"
            return 1
        fi
        echo "WARNING: PR changed no C++ files under the coverage gate directories; skip C++ gate"
        return 2
    fi
    mv -f coverage-full.tmp coverage-full.info || return 1
    lcov --remove coverage-full.info \
        "${PADDLE_ROOT}/paddle/fluid/framework/*_test*" \
        "${PADDLE_ROOT}/paddle/fluid/*/*test*" \
        "${PADDLE_ROOT}/paddle/fluid/*/*/*test*" \
        "${PADDLE_ROOT}/paddle/fluid/inference/tests/*" \
        "${PADDLE_ROOT}/paddle/fluid/inference/api/demo_ci/*" \
        "${PADDLE_ROOT}/paddle/fluid/eager/tests/*" \
        "${PADDLE_ROOT}/paddle/phi/tests/*" \
        -o coverage-full.tmp --rc lcov_branch_coverage=0 || return 1
    mv -f coverage-full.tmp coverage-full.info
}

# Merge the C++ shard reports and produce the full report used by the gate.
NO_CPP_COVERAGE_DATA=0
if [ ${#cpp_reports[@]} -gt 0 ]; then
    lcov_args=()
    for report in "${cpp_reports[@]}"; do
        lcov_args+=("-a" "${report}")
    done
    lcov "${lcov_args[@]}" -o coverage.info --rc lcov_branch_coverage=0 || exit 101
    detect_pr_gate_cpp_changes || exit 101
    gen_full_report
    gen_rc=$?
    if [ "${gen_rc}" -eq 0 ]; then
        echo "true" >"${cpp_gate_file}" || exit 101
    elif [ "${gen_rc}" -eq 2 ]; then
        echo "false" >"${cpp_gate_file}" || exit 101
        NO_CPP_COVERAGE_DATA=1
    else
        exit 101
    fi
else
    echo "WARNING: no shard produced C++ coverage data; skip C++ merge and gate"
    echo "false" >"${cpp_gate_file}" || exit 101
    NO_CPP_COVERAGE_DATA=1
fi

function gen_python_full_report() {
    lcov --extract python-coverage.info \
        "${PADDLE_ROOT}/python/*" \
        -o python-coverage-full.tmp --rc lcov_branch_coverage=0 || return 1
    mv -f python-coverage-full.tmp python-coverage-full.info || return 1
    lcov --remove python-coverage-full.info \
        '/*/tests/*' \
        -o python-coverage-full.tmp --rc lcov_branch_coverage=0 || return 1
    mv -f python-coverage-full.tmp python-coverage-full.info
}

NO_PYTHON_COVERAGE_DATA=0
if [ ${#python_lcov_args[@]} -gt 0 ]; then
    lcov "${python_lcov_args[@]}" -o python-coverage.info --rc lcov_branch_coverage=0 || exit 101
    gen_python_full_report || exit 101
    echo "true" >"${python_gate_file}" || exit 101
else
    echo "WARNING: no shard produced python coverage data; skip python merge and gate"
    echo "false" >"${python_gate_file}" || exit 101
    NO_PYTHON_COVERAGE_DATA=1
fi

if [ "${NO_CPP_COVERAGE_DATA}" != "1" ]; then
    if [ "${PR_ID}" != "" ]; then
        COVERAGE_DIFF_PATTERN="$(python "${PADDLE_ROOT}/ci/coverage_pull_request.py" files "${PR_ID}")"
        python "${PADDLE_ROOT}/ci/coverage_pull_request.py" diff "${PR_ID}" >git-diff.out
    fi
    lcov --extract coverage-full.info \
        ${COVERAGE_DIFF_PATTERN} \
        -o coverage-diff.info --rc lcov_branch_coverage=0 || exit 101
    python "${PADDLE_ROOT}/ci/coverage_diff.py" coverage-diff.info git-diff.out >coverage-diff.tmp || exit 101
    mv -f coverage-diff.tmp coverage-diff.info
    cp coverage-diff.info coverage_files
fi

if [ "${NO_PYTHON_COVERAGE_DATA}" != "1" ]; then
    if [ "${GIT_PR_ID}" != "" ]; then
        COVERAGE_DIFF_PATTERN="$(python "${PADDLE_ROOT}/ci/coverage_pull_request.py" files "${GIT_PR_ID}")"
        python "${PADDLE_ROOT}/ci/coverage_pull_request.py" diff "${GIT_PR_ID}" >python-git-diff.out
    fi
    lcov --extract python-coverage-full.info \
        ${COVERAGE_DIFF_PATTERN} \
        -o python-coverage-diff.info --rc lcov_branch_coverage=0 || exit 101
    python "${PADDLE_ROOT}/ci/coverage_diff.py" python-coverage-diff.info python-git-diff.out >python-coverage-diff.tmp || exit 101
    mv -f python-coverage-diff.tmp python-coverage-diff.info
    cp python-coverage-diff.info coverage_files
fi

mkdir -p "/home/data/cfs/coverage/${PR_ID}/${COMMIT_ID}"
cp coverage_files/* "/home/data/cfs/coverage/${PR_ID}/${COMMIT_ID}/"

# The coverage report is fully produced and uploaded by now; surface the
# persistent unit test failures so they do not go unnoticed.
if [ -n "${ut_failed_shards}" ]; then
    echo "Coverage report has been produced and uploaded; failing the pipeline because unit tests failed persistently."
    echo "Failed coverage test jobs (please open each job and check its 'Test' step for the failed test names and logs):"
    for tok in ${ut_failed_shards}; do
        echo "  - job 'Coverage ${tok/-/ }'"
    done
    exit 8
fi
