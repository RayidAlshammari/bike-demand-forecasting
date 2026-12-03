# Operations: monitoring, backup and disaster recovery

The API is stateless: it holds no user data, and everything it needs (code and
model) is rebuilt from git. Recovery is therefore about getting a known-good
model and image running again, quickly.

## What is backed up, and where

| Asset | Primary copy | Backup | Retention |
|---|---|---|---|
| Code, training data, model, model card | Git (GitHub) | Every clone | Full history |
| Model artifacts per release (`model.onnx`, `model_card.json`, `metrics.json`) | `gs://<project>-bike-demand-artifacts/models/<git-sha>/` | Bucket object versioning | Last 10 versions, older ones deleted after 90 days |
| Container images | Artifact Registry `bike-demand` | The 10 most recent images are always kept | Untagged images deleted after 30 days |
| Infrastructure definition | `infra/terraform/` in git | Git | Full history |
| Terraform state | Local by default | Recommended: a GCS backend with versioning | n/a |

## Recovery targets

These are design targets, not yet measured in a drill.

| Scenario | RTO (back in service) | RPO (data lost) |
|---|---|---|
| Bad release (new model or code misbehaves) | 5 minutes | None |
| Cloud Run service or region unavailable | 30 minutes | None |
| Artifact bucket or registry deleted | 30 minutes | None (rebuilt from git) |

RPO is zero in every case because the service stores nothing between requests,
and every model that was ever served is in git and in the bucket.

## Runbooks

### Service down
Alert: `BikeApiDown`.

1. `gcloud run services describe bike-demand-api --region <region>`. Check the latest revision's conditions.
2. Read the startup logs. The API refuses to start if the model file is missing or
   its feature list does not match the code, and logs the reason.
3. If the last revision is the cause, follow *Bad release*.

### Bad release
Alert: `BikeApiHighErrorRate`, or forecasts that look wrong.

1. Send all traffic back to the previous revision:
   ```bash
   gcloud run revisions list --service bike-demand-api --region <region>
   gcloud run services update-traffic bike-demand-api --region <region> --to-revisions <previous-revision>=100
   ```
2. Confirm with `curl <url>/health` that `model_version` is the previous one.
3. Fix forward in git; `infra/deploy.sh` releases a new revision.

### Suspicious forecasts
Alert: `BikeApiForecastShift`. The median forecast is far above anything in training.

1. Check the inputs callers send: units (°C, %, visibility in 10 m), and dates.
2. Compare `/model` (training data range) with the requests. The model has seen
   one year of Seoul data only.
3. If the model is at fault, follow *Bad release*.

### Region outage
1. `PROJECT_ID=<project> REGION=<other-region> ./infra/deploy.sh`.
   This creates the registry and bucket in the new region, rebuilds the image from git
   and deploys it.
2. Point clients at the new URL.

### Restore a model from the bucket
```bash
gcloud storage ls -a gs://<bucket>/models/<git-sha>/        # list versions
gcloud storage cp gs://<bucket>/models/<git-sha>/model.onnx#<generation> models/model.onnx
gcloud storage cp gs://<bucket>/models/<git-sha>/model_card.json#<generation> models/model_card.json
make test && PROJECT_ID=<project> ./infra/deploy.sh
```
`make test` refuses a model whose card does not match the feature code.

## Drill checklist (each quarter)

- [ ] Roll back to the previous revision and back again; time it against the 5-minute RTO.
- [ ] Restore a model from a non-current bucket version and pass `make test`.
- [ ] Deploy to a second region from a clean clone; time it against the 30-minute RTO.
- [ ] Fire each alert once (stop the API, send malformed traffic) and confirm it reaches someone.
