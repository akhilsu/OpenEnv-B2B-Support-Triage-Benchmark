#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Error: required command not found: $1"
    exit 1
  fi
}

require_cmd python3

cd "${ROOT_DIR}"

if [[ ! -f "inference.py" ]]; then
  echo "Error: inference.py not found in ${ROOT_DIR}"
  exit 1
fi

if [[ -z "${HF_TOKEN:-}" || "${HF_TOKEN}" == "<NEW_TOKEN>" ]]; then
  read -r -s -p "Enter HF_TOKEN: " HF_TOKEN
  echo
fi

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "Error: HF_TOKEN is required"
  exit 1
fi

export HF_TOKEN
export API_BASE_URL="${API_BASE_URL:-https://router.huggingface.co/v1}"
export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-72B-Instruct}"
export LOCAL_IMAGE_NAME="${LOCAL_IMAGE_NAME:-b2b_support_triage_env-env:latest}"

echo "Using:"
echo "  API_BASE_URL=${API_BASE_URL}"
echo "  MODEL_NAME=${MODEL_NAME}"
echo "  LOCAL_IMAGE_NAME=${LOCAL_IMAGE_NAME}"
echo "Running inference.py ..."

python3 inference.py

