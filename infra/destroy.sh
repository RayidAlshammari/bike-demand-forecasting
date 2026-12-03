#!/usr/bin/env bash
# Remove everything deploy.sh created. The artifact bucket is kept unless it is
# empty, so model backups survive by default; pass FORCE=1 to delete it too.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-us-central1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FORCE_VAR=()
if [[ "${FORCE:-0}" == "1" ]]; then FORCE_VAR=(-var "force_destroy_bucket=true"); fi

terraform -chdir="$ROOT/infra/terraform" destroy -input=false -auto-approve \
  -var "project_id=$PROJECT_ID" -var "region=$REGION" "${FORCE_VAR[@]}"
