#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_NAME="${LOCAL_IMAGE_NAME:-b2b_support_triage_env-env:latest}"
CONTAINER_NAME="openenv_check_$(date +%s)"
BASE_URL="http://127.0.0.1:8000"
RUN_INFERENCE="${RUN_INFERENCE:-auto}" # auto|yes|no

log() {
  printf "\n[%s] %s\n" "$(date +%H:%M:%S)" "$*"
}

cleanup() {
  if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Error: required command not found: $1"
    exit 1
  fi
}

wait_for_health() {
  local attempts=45
  local i
  for i in $(seq 1 "$attempts"); do
    if curl -fsS "${BASE_URL}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  return 1
}

run_endpoint_checks() {
  log "Running endpoint smoke checks"

  local reset_resp
  reset_resp="$(curl -fsS -X POST "${BASE_URL}/reset" -H "Content-Type: application/json" -d '{"task_id":"easy","seed":1}')"
  echo "reset response: ${reset_resp}" | head -c 800; echo

  local step_resp
  step_resp="$(curl -fsS -X POST "${BASE_URL}/step" -H "Content-Type: application/json" -d '{"action":{"action_type":"classify","ticket_id":"T-EASY-1001","payload":{"category":"billing"}}}')"
  echo "step response: ${step_resp}" | head -c 800; echo

  local state_resp
  state_resp="$(curl -fsS "${BASE_URL}/state")"
  echo "state response: ${state_resp}" | head -c 800; echo
}

main() {
  cd "${ROOT_DIR}"

  require_cmd python3
  require_cmd docker
  require_cmd curl
  require_cmd openenv

  log "1/5 Running unit tests"
  pytest -q

  log "2/5 Running OpenEnv validation"
  openenv validate -v

  log "3/5 Building Docker image: ${IMAGE_NAME}"
  docker build -t "${IMAGE_NAME}" -f server/Dockerfile .

  log "4/5 Starting Docker container: ${CONTAINER_NAME}"
  docker run -d --name "${CONTAINER_NAME}" -p 8000:8000 "${IMAGE_NAME}" >/dev/null

  if ! wait_for_health; then
    echo "Error: container health endpoint did not become ready"
    docker logs "${CONTAINER_NAME}" || true
    exit 1
  fi

  run_endpoint_checks

  local do_inference="false"
  case "${RUN_INFERENCE}" in
    yes) do_inference="true" ;;
    no) do_inference="false" ;;
    auto)
      if [[ -n "${HF_TOKEN:-}" ]]; then
        do_inference="true"
      fi
      ;;
    *)
      echo "Error: RUN_INFERENCE must be one of: auto, yes, no"
      exit 1
      ;;
  esac

  if [[ "${do_inference}" == "true" ]]; then
    log "5/5 Running inference.py"
    export LOCAL_IMAGE_NAME="${IMAGE_NAME}"
    python3 inference.py
  else
    log "5/5 Skipping inference.py (set HF_TOKEN and RUN_INFERENCE=auto, or RUN_INFERENCE=yes)"
  fi

  log "All checks completed successfully"
}

main "$@"
