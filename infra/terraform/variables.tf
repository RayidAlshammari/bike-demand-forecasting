variable "project_id" {
  description = "Google Cloud project to deploy into."
  type        = string
}

variable "region" {
  description = "Region for Cloud Run, Artifact Registry and the artifact bucket. Use me-central2 (Dammam) to keep everything in the Kingdom."
  type        = string
  default     = "us-central1"
}

variable "service_name" {
  description = "Cloud Run service name, also used as the image name."
  type        = string
  default     = "bike-demand-api"
}

variable "image_tag" {
  description = "Tag of the image in Artifact Registry to deploy (deploy.sh uses the git commit)."
  type        = string
  default     = "latest"
}

variable "min_instances" {
  description = "Minimum Cloud Run instances. 0 scales to zero when idle, so an idle service costs nothing."
  type        = number
  default     = 0
}

variable "max_instances" {
  description = "Maximum Cloud Run instances, a cap on cost."
  type        = number
  default     = 2
}

variable "allow_public" {
  description = "Allow unauthenticated calls to the API (public demo)."
  type        = bool
  default     = true
}

variable "noncurrent_versions_to_keep" {
  description = "Older versions of each model artifact kept in the bucket for rollback."
  type        = number
  default     = 10
}

variable "noncurrent_retention_days" {
  description = "Days an older artifact version is kept before deletion."
  type        = number
  default     = 90
}

variable "force_destroy_bucket" {
  description = "Let terraform destroy delete the artifact bucket even when it holds objects."
  type        = bool
  default     = false
}
