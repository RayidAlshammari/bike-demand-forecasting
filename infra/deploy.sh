#!/usr/bin/env bash
# One-command deploy to Google Cloud: infrastructure, image, model backup, service.
#
#   PROJECT_ID=my-project ./infra/deploy.sh            # region defaults to us-central1
#   PROJECT_ID=my-project REGION=me-central2 ./infra/deploy.sh
#
# Needs: gcloud (logged in: gcloud auth login && gcloud auth application-default login)
# and terraform >= 1.6. No local Docker: the image is built by Cloud Build.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-us-central1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${TAG:-$(git -C "$ROOT" rev-parse --short HEAD)}"
TF="terraform -chdir=$ROOT/infra/terraform"
VARS=(-var "project_id=$PROJECT_ID" -var "region=$REGION")

echo "==> 1/4 Base infrastructure (APIs, Artifact Registry, artifact bucket)"
$TF init -input=false
$TF apply -input=false -auto-approve "${VARS[@]}" \
  -target=google_project_service.apis \
  -target=google_artifact_registry_repository.images \
  -target=google_storage_bucket.artifacts

REPO="$($TF output -raw repository_url)"
BUCKET="$($TF output -raw artifact_bucket)"
IMAGE="$REPO/bike-demand-api:$TAG"

echo "==> 2/4 Build and push $IMAGE with Cloud Build"
gcloud builds submit "$ROOT" --project "$PROJECT_ID" --region "$REGION" --tag "$IMAGE"

echo "==> 3/4 Back up the model artifacts to gs://$BUCKET/models/$TAG/"
gcloud storage cp "$ROOT/models/model.onnx" "$ROOT/models/model_card.json" \
  "$ROOT/reports/metrics.json" "gs://$BUCKET/models/$TAG/" --project "$PROJECT_ID"

echo "==> 4/4 Deploy the Cloud Run service"
$TF apply -input=false -auto-approve "${VARS[@]}" -var "image_tag=$TAG"

URL="$($TF output -raw service_url)"
echo "==> Smoke test"
curl -fsS "$URL/health" && echo
echo "Deployed: $URL/docs"
