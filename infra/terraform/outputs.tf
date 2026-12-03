output "service_url" {
  description = "Public URL of the API."
  value       = google_cloud_run_v2_service.api.uri
}

output "image" {
  description = "Image currently deployed."
  value       = local.image
}

output "repository_url" {
  description = "Artifact Registry path to push images to."
  value       = local.repository_url
}

output "artifact_bucket" {
  description = "Versioned bucket holding model artifacts."
  value       = google_storage_bucket.artifacts.name
}
