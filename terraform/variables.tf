variable "project_id" {
  description = "Synthetic Google Cloud project ID hosting the ADK Meal Planner concierge."
  type        = string
  default     = "synthetic-meal-planner-dev"
}

variable "region" {
  description = "Primary Google Cloud region for Cloud Run and Secret Manager replication."
  type        = string
  default     = "us-central1"
}

variable "environment" {
  description = "Deployment environment label (dev, staging, prod)."
  type        = string
  default     = "dev"
}

variable "container_image" {
  description = "Artifact Registry container URI for the ADK Meal Planner service."
  type        = string
  default     = "us-central1-docker.pkg.dev/synthetic-meal-planner-dev/agents/meal-planner-concierge:1.0.0"
}
