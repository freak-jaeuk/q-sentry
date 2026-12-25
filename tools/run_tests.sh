#!/usr/bin/env bash
# Run all tests pinned to 8 logical CPUs, without GPU. Usage: tools/run_tests.sh [unittest args]
# QSENTRY_TEST_CPUS names the CPUs to use, for example 0-7; the default list suits one machine only.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" NUMPY_MADVISE_HUGEPAGE=0
CPUS="${QSENTRY_TEST_CPUS:-2,4,6,8,10,14,22,28}"
if [ "$#" -eq 0 ]; then set -- discover -s tests -t . -v; fi
exec taskset -c "$CPUS" python3 -m unittest "$@"
