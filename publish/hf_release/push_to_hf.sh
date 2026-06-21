#!/usr/bin/env bash

# push_to_hf.sh - upload weights + constants + eval artifacts + docs to HuggingFace.

#

# Prerequisites:

#   1. pip install huggingface_hub

#   2. hf auth login

#   3. export HF_HANDLE=myname/rrt-355m

#   4. python publish/hf_release/prepare_safetensors.py

#   5. python publish/hf_release/build_readme.py --hf-handle "$HF_HANDLE"

#   6. python publish/hf_release/stage_hf_assets.py

#

# Uploads model.safetensors, config.json, rrt_substrate_constants.json,

# README.md, LICENSE.md, eval/, figures/. Engine source remains on GitHub.



set -euo pipefail



FOUNDATION="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

BUILT_DIR="${FOUNDATION}/publish/hf_release/_built"



HF_HANDLE="${HF_HANDLE:-}"

if [ -z "${HF_HANDLE}" ]; then

    echo "FATAL: set HF_HANDLE to your repo path, e.g."

    echo "  export HF_HANDLE='myname/rrt-355m'"

    exit 2

fi



echo "[push] generating task asymmetry figure (optional) ..."
python "${FOUNDATION}/publish/hf_release/make_asymmetry_figure.py" || true

echo "[push] staging eval artifacts and figures ..."

python "${FOUNDATION}/publish/hf_release/stage_hf_assets.py"



for f in \

    "${BUILT_DIR}/model.safetensors" \

    "${BUILT_DIR}/config.json" \

    "${BUILT_DIR}/rrt_substrate_constants.json" \

    "${BUILT_DIR}/README.md" \

    "${BUILT_DIR}/eval/eval_summary.json" ; do

    if [ ! -f "$f" ]; then

        echo "FATAL: missing $f"

        echo "  Run prepare_safetensors.py, build_readme.py, and stage_hf_assets.py first."

        exit 1

    fi

done



echo "[push] upload directory contents:"

ls -laR "${BUILT_DIR}"



cp "${FOUNDATION}/publish/hf_release/LICENSE.md" "${BUILT_DIR}/LICENSE.md"



echo "[push] uploading to huggingface.co/${HF_HANDLE} ..."

hf upload "${HF_HANDLE}" "${BUILT_DIR}" . \

    --repo-type=model \

    --commit-message="Open release: RRT-355M weights, CORE eval artifacts, README"



echo "[push] DONE"

echo "[push] verify at https://huggingface.co/${HF_HANDLE}"

