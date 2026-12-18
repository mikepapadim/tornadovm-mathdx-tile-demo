#!/usr/bin/env bash
# Build the demos and run one act (or all):  ./run.sh [Act1LeastSquares|Act2BlockedCholesky|Act3DeepChain|Act4LiveFitting|Act5GaussianProcesses] [args]
set -euo pipefail
source "$(dirname "$0")/env.sh"
compile_demos
if [ $# -eq 0 ]; then
    for act in Act1LeastSquares Act2BlockedCholesky Act3DeepChain Act4LiveFitting Act5GaussianProcesses; do run_act "$act"; done
else
    run_act "$@"
fi
