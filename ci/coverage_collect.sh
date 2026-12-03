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
cd "${PADDLE_ROOT}/build" || exit 101
mkdir -p coverage_files

shard_root=${CFS_DIR}/coverage_shard/${PR_ID}/${COMMIT_ID}
skip_file="${PADDLE_ROOT}/build/coverage.skip"
num_shards=${NUM_SHARDS:-1}
missing_shards=""
for ((i = 0; i < num_shards; i++)); do
    if [ ! -f "${shard_root}/shard-${i}/coverage.info" ]; then
        missing_shards="${missing_shards} shard-${i}"
    fi
done
if [ -n "${missing_shards}" ]; then
    existing_reports=("${shard_root}"/shard-*/coverage.info)
    if [ ! -e "${existing_reports[0]}" ]; then
        # No shard produced C++ coverage data (e.g. a CI-only PR): nothing to
        # check, skip codecov upload and the 90% gate.
        echo "No coverage data was produced by any shard; skip coverage check."
        echo "true" >"${skip_file}" || exit 101
        exit 0
    fi
    # A shard without coverage.info simply ran no test that touched a PR
    # changed C++ file (its gcda were cleaned before capture). Merge the
    # shards that do have data instead of failing the whole job.
    echo "WARNING: shards without C++ coverage data, merging without them:${missing_shards}"
fi

lcov_args=()
for report in "${shard_root}"/shard-*/coverage.info; do
    [ -f "${report}" ] && lcov_args+=("-a" "${report}")
done
lcov "${lcov_args[@]}" -o coverage.info --rc lcov_branch_coverage=0 || exit 101

function gen_full_report() {
    lcov --extract coverage.info \
        "${PADDLE_ROOT}/paddle/fluid/framework/*" \
        "${PADDLE_ROOT}/paddle/fluid/imperative/*" \
        "${PADDLE_ROOT}/paddle/fluid/inference/*" \
        "${PADDLE_ROOT}/paddle/fluid/memory/*" \
        "${PADDLE_ROOT}/paddle/fluid/operators/*" \
        "${PADDLE_ROOT}/paddle/fluid/eager/*" \
        "${PADDLE_ROOT}/paddle/fluid/pir/*" \
        "${PADDLE_ROOT}/paddle/fluid/ir_adaptor/*" \
        "${PADDLE_ROOT}/paddle/phi/*" \
        "${PADDLE_ROOT}/paddle/pir/*" \
        "${PADDLE_ROOT}/paddle/ap/*" \
        "${PADDLE_ROOT}/paddle/common/*" \
        "${PADDLE_ROOT}/paddle/utils/*" \
        "${PADDLE_ROOT}/paddle/cinn/*" \
        -o coverage-full.tmp --rc lcov_branch_coverage=0 || return 1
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

gen_full_report || exit 101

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

python_lcov_args=()
for report in "${shard_root}"/shard-*/python-coverage-full.info; do
    [ -f "${report}" ] && python_lcov_args+=("-a" "${report}")
done
if [ ${#python_lcov_args[@]} -gt 0 ]; then
    lcov "${python_lcov_args[@]}" -o python-coverage.info --rc lcov_branch_coverage=0 || exit 101
    gen_python_full_report || exit 101
else
    NO_PYTHON_COVERAGE_DATA=1
fi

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

if [ "${GIT_PR_ID}" != "" ]; then
    COVERAGE_DIFF_PATTERN="$(python "${PADDLE_ROOT}/ci/coverage_pull_request.py" files "${GIT_PR_ID}")"
    python "${PADDLE_ROOT}/ci/coverage_pull_request.py" diff "${GIT_PR_ID}" >python-git-diff.out
fi
if [ "${NO_PYTHON_COVERAGE_DATA}" != "1" ]; then
    lcov --extract python-coverage-full.info \
        ${COVERAGE_DIFF_PATTERN} \
        -o python-coverage-diff.info --rc lcov_branch_coverage=0 || exit 101
    python "${PADDLE_ROOT}/ci/coverage_diff.py" python-coverage-diff.info python-git-diff.out >python-coverage-diff.tmp || exit 101
    mv -f python-coverage-diff.tmp python-coverage-diff.info
    cp python-coverage-diff.info coverage_files
fi

mkdir -p "/home/data/cfs/coverage/${PR_ID}/${COMMIT_ID}"
cp coverage_files/* "/home/data/cfs/coverage/${PR_ID}/${COMMIT_ID}/"