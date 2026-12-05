terraform {
  required_version = ">= 1.6.0"

  backend "gcs" {
    bucket = "tf-state-synthetic-meal-planner-dev"
    prefix = "terraform/state/dev"
  }

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 7.20.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}
