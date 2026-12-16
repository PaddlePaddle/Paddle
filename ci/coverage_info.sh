# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

PADDLE_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}")/../" && pwd )"

# install lcov
if [ ! -f "/root/.cache/lcov-1.16.tar.gz" ];then
wget -P /home https://paddle-ci.cdn.bcebos.com/coverage/lcov-1.16.tar.gz --no-proxy --no-check-certificate || exit 101
cp /home/lcov-1.16.tar.gz /root/.cache/lcov-1.16.tar.gz
else
    cp /root/.cache/lcov-1.16.tar.gz /home/lcov-1.16.tar.gz
fi
tar -xf /home/lcov-1.16.tar.gz -C /
cd /lcov-1.16
echo "::group::Install lcov"
make install
echo "::endgroup::"

cd ${PADDLE_ROOT}/build

function init_gcov_tool() {
    local cxx_compiler=""
    local compiler_version=""
    local compiler_major=""
    local gcov_version=""
    local gcov_major=""
    local candidate=""
    local cxx_compiler_for_version=""
    local gcov_candidates=()

    GCOV_TOOL=""

    if [ -f CMakeCache.txt ]; then
        cxx_compiler=$(awk -F= '/^CMAKE_CXX_COMPILER:FILEPATH=/ {print $2; exit}' CMakeCache.txt)
    fi

    if [ -n "${cxx_compiler}" ] && [ -x "${cxx_compiler}" ]; then
        cxx_compiler_for_version="${cxx_compiler}"
    elif command -v c++ >/dev/null 2>&1; then
        cxx_compiler_for_version=$(command -v c++)
    fi

    if [ -n "${cxx_compiler_for_version}" ]; then
        compiler_version=$("${cxx_compiler_for_version}" -dumpfullversion -dumpversion 2>/dev/null | head -n 1)
        compiler_major=${compiler_version%%.*}
        gcov_candidates+=("gcov-${compiler_version}" "gcov-${compiler_major}")
    fi
    gcov_candidates+=(gcov)

    for candidate in "${gcov_candidates[@]}"; do
        if [ -n "${candidate}" ] && command -v "${candidate}" >/dev/null 2>&1; then
            GCOV_TOOL=$(command -v "${candidate}")
            break
        fi
    done

    if [ -z "${GCOV_TOOL}" ]; then
        echo "ERROR: no gcov executable found for coverage collection"
        exit 101
    fi

    gcov_version=$("${GCOV_TOOL}" --version 2>/dev/null | head -n 1 | grep -oE '[0-9]+([.][0-9]+)+' | tail -n 1)
    gcov_major=${gcov_version%%.*}

    echo "CXX compiler for coverage: ${cxx_compiler_for_version:-unknown}"
    if [ -n "${cxx_compiler}" ] && [ "${cxx_compiler}" != "${cxx_compiler_for_version}" ]; then
        echo "CMake CXX compiler from cache: ${cxx_compiler}"
    fi
    echo "CXX compiler version for coverage: ${compiler_version:-unknown}"
    echo "GCOV tool for coverage: ${GCOV_TOOL}"
    "${GCOV_TOOL}" --version

    if [ -n "${compiler_major}" ] && [ -n "${gcov_major}" ] && [ "${compiler_major}" != "${gcov_major}" ]; then
        echo "ERROR: gcov major version ${gcov_major} does not match CXX compiler major version ${compiler_major}"
        exit 101
    fi
}

# Clean gcda files unrelated to the PR before capture. Without this step
# "lcov --capture" walks the whole build tree and takes ~1h per shard; with it
# the capture only covers the PR-related gcda and finishes in minutes. A shard
# whose tests did not touch any PR changed C++ file is left without gcda; it
# then uploads no coverage.info and coverage_collect.sh merges the shards that
# do have data (or skips the check when none of them does).
python ${PADDLE_ROOT}/ci/coverage_gcda_clean.py ${PR_ID} || exit 101
echo "::group::Run lcov"
init_gcov_tool
lcov --gcov-tool "${GCOV_TOOL}" --ignore-errors gcov --capture -d ./ -o coverage.info --rc lcov_branch_coverage=0
echo "::endgroup::"

mkdir coverage_files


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
        -o coverage-full.tmp \
        --rc lcov_branch_coverage=0

    mv -f coverage-full.tmp coverage-full.info

    lcov --remove coverage-full.info \
        "${PADDLE_ROOT}/paddle/fluid/framework/*_test*" \
        "${PADDLE_ROOT}/paddle/fluid/*/*test*" \
        "${PADDLE_ROOT}/paddle/fluid/*/*/*test*" \
        "${PADDLE_ROOT}/paddle/fluid/inference/tests/*" \
        "${PADDLE_ROOT}/paddle/fluid/inference/api/demo_ci/*" \
        "${PADDLE_ROOT}/paddle/fluid/eager/tests/*" \
        "${PADDLE_ROOT}/paddle/phi/tests/*" \
        -o coverage-full.tmp \
        --rc lcov_branch_coverage=0

    mv -f coverage-full.tmp coverage-full.info
}

function gen_full_report_xpu() {
    lcov --extract coverage.info \
        "${PADDLE_ROOT}/paddle/fluid/operators/*xpu*" \
        "${PADDLE_ROOT}/paddle/phi/kernels/xpu/*" \
        -o coverage-full.tmp \
        --rc lcov_branch_coverage=0

    mv -f coverage-full.tmp coverage-full.info

    lcov --remove coverage-full.info \
        "${PADDLE_ROOT}/paddle/fluid/framework/*_test*" \
        "${PADDLE_ROOT}/paddle/fluid/*/*test*" \
        "${PADDLE_ROOT}/paddle/fluid/*/*/*test*" \
        "${PADDLE_ROOT}/paddle/fluid/inference/tests/*" \
        "${PADDLE_ROOT}/paddle/fluid/inference/api/demo_ci/*" \
        -o coverage-full.tmp \
        --rc lcov_branch_coverage=0

    mv -f coverage-full.tmp coverage-full.info
}

function gen_full_report_npu() {
    lcov --extract coverage.info \
        "${PADDLE_ROOT}/paddle/fluid/operators/*npu*" \
        -o coverage-full.tmp \
        --rc lcov_branch_coverage=0

    mv -f coverage-full.tmp coverage-full.info

    lcov --remove coverage-full.info \
        "${PADDLE_ROOT}/paddle/fluid/framework/*_test*" \
        "${PADDLE_ROOT}/paddle/fluid/*/*test*" \
        "${PADDLE_ROOT}/paddle/fluid/*/*/*test*" \
        "${PADDLE_ROOT}/paddle/fluid/inference/tests/*" \
        "${PADDLE_ROOT}/paddle/fluid/inference/api/demo_ci/*" \
        -o coverage-full.tmp \
        --rc lcov_branch_coverage=0

    mv -f coverage-full.tmp coverage-full.info
}

if [ "${COVERAGE_SHARD_ONLY:-OFF}" != "ON" ]; then
    if [ ${WITH_XPU:-OFF} == "ON" ]; then
        gen_full_report_xpu || true
    else
        echo "::group::Gen full report"
        gen_full_report || true  # coverage-full.info
        echo "::endgroup::"
    fi
fi

function gen_python_coverage() {
    # Aggregate python-coverage.data.* into python-coverage.info. Tolerates
    # missing data by setting NO_PYTHON_COVERAGE_DATA=1 and returns non-zero
    # in that case so callers can skip the python report.
    coverage combine $(ls python-coverage.data.*) || NO_PYTHON_COVERAGE_DATA=1
    coverage xml -i -o python-coverage.xml || NO_PYTHON_COVERAGE_DATA=1
    `$(python ${PADDLE_ROOT}/ci/coverage_python_coverage.py > python-coverage.info)` || NO_PYTHON_COVERAGE_DATA=1
    [ "${NO_PYTHON_COVERAGE_DATA:-0}" != "1" ]
}

function gen_python_full_report() {
    lcov --extract python-coverage.info \
        "${PADDLE_ROOT}/python/*" \
        -o python-coverage-full.tmp \
        --rc lcov_branch_coverage=0

    mv -f python-coverage-full.tmp python-coverage-full.info

    lcov --remove python-coverage-full.info \
        '/*/tests/*' \
        -o python-coverage-full.tmp \
        --rc lcov_branch_coverage=0

    mv -f python-coverage-full.tmp python-coverage-full.info
}

function gen_coverage_diff() {
    if [ "${PR_ID}" != "" ]; then
        COVERAGE_DIFF_PATTERN="`python ${PADDLE_ROOT}/ci/coverage_pull_request.py files ${PR_ID}`"
        python ${PADDLE_ROOT}/ci/coverage_pull_request.py diff ${PR_ID} > git-diff.out
    fi

    lcov --extract coverage-full.info \
        ${COVERAGE_DIFF_PATTERN} \
        -o coverage-diff.info \
        --rc lcov_branch_coverage=0
    python ${PADDLE_ROOT}/ci/coverage_diff.py coverage-diff.info git-diff.out > coverage-diff.tmp
    mv -f coverage-diff.tmp coverage-diff.info
    cp coverage-diff.info coverage_files

    if [ "${GIT_PR_ID}" != "" ]; then
        COVERAGE_DIFF_PATTERN="`python ${PADDLE_ROOT}/ci/coverage_pull_request.py files ${GIT_PR_ID}`"
        python ${PADDLE_ROOT}/ci/coverage_pull_request.py diff ${GIT_PR_ID} > python-git-diff.out
    fi

    if [ "${NO_PYTHON_COVERAGE_DATA}" != "1" ]; then
        lcov --extract python-coverage-full.info \
            ${COVERAGE_DIFF_PATTERN} \
            -o python-coverage-diff.info \
            --rc lcov_branch_coverage=0
        python ${PADDLE_ROOT}/ci/coverage_diff.py python-coverage-diff.info python-git-diff.out > python-coverage-diff.tmp
        mv -f python-coverage-diff.tmp python-coverage-diff.info
        cp python-coverage-diff.info coverage_files
    fi
}

if [ "${COVERAGE_SHARD_ONLY:-OFF}" == "ON" ]; then
    echo "::group::Generate shard ${SHARD_INDEX} coverage"
    shard_dir=${CFS_DIR}/coverage_shard/${PR_ID}/${COMMIT_ID}/shard-${SHARD_INDEX}
    if [ ! -s coverage.info ]; then
        # The shard ran no test covering the PR changed C++ files, so there is
        # nothing to report for C++. Exit successfully without uploading
        # coverage.info; coverage_collect.sh decides between partial merge and
        # full skip based on which shards uploaded their reports.
        echo "Shard ${SHARD_INDEX} has no C++ coverage data; skip uploading coverage.info"
        rm -f ${shard_dir}/coverage.info
        rm -f ${shard_dir}/python-coverage-full.info
    else
        mkdir -p ${shard_dir} || exit 101
        cp coverage.info ${shard_dir}/ || exit 101
        if [ ! -s "${shard_dir}/coverage.info" ]; then
            echo "ERROR: failed to upload C++ coverage for shard ${SHARD_INDEX}"
            exit 101
        fi
    fi
    gen_python_coverage
    if [ "${NO_PYTHON_COVERAGE_DATA:-0}" == "1" ]; then
        # Unit tests ran under "coverage run -p", so python data must exist.
        # A missing report here is a real failure; failing loudly beats
        # silently skipping the python coverage upload and gate.
        echo "ERROR: shard ${SHARD_INDEX} found no python coverage data although unit tests ran"
        exit 101
    fi
    mkdir -p ${shard_dir} || exit 101
    gen_python_full_report
    if [ ! -s python-coverage-full.info ]; then
        echo "ERROR: shard ${SHARD_INDEX} did not produce python-coverage-full.info"
        exit 101
    fi
    cp python-coverage-full.info ${shard_dir}/ || exit 101
    echo "Uploaded shard coverage to ${shard_dir}"
    exit 0
fi

# mkdir coverage

# python coverage

gen_python_coverage || true

gen_python_full_report || true  # python-coverage-full.info

gen_coverage_diff
