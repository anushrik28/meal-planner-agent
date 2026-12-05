locals {
  common_labels = {
    application = "meal-planner-concierge"
    framework   = "google-adk"
    environment = var.environment
    managed_by  = "terraform"
  }

  required_apis = toset([
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "cloudtrace.googleapis.com",
    "logging.googleapis.com",
    "monitoring.googleapis.com",
    "aiplatform.googleapis.com",
  ])
}

resource "google_project_service" "enabled_apis" {
  for_each           = local.required_apis
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# Dedicated least-privilege runtime Service Account for the ADK agent
resource "google_service_account" "meal_planner_agent_sa" {
  account_id   = "meal-planner-adk-${var.environment}"
  display_name = "Meal Planner ADK Concierge Runtime SA (${var.environment})"
  project      = var.project_id
}

# Secret Manager secret containers (secret values are populated out-of-band, never in HCL/state)
resource "google_secret_manager_secret" "gemini_api_key" {
  secret_id = "meal-planner-gemini-api-key"
  project   = var.project_id
  labels    = local.common_labels

  replication {
    user_managed {
      replicas {
        location = var.region
      }
    }
  }

  depends_on = [google_project_service.enabled_apis]
}

resource "google_secret_manager_secret" "session_db_dsn" {
  secret_id = "meal-planner-session-db-dsn"
  project   = var.project_id
  labels    = local.common_labels

  replication {
    user_managed {
      replicas {
        location = var.region
      }
    }
  }

  depends_on = [google_project_service.enabled_apis]
}

# Least-privilege Secret Manager access scoped strictly to the ADK runtime service account
resource "google_secret_manager_secret_iam_member" "agent_gemini_secret_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.gemini_api_key.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.meal_planner_agent_sa.email}"
}

resource "google_secret_manager_secret_iam_member" "agent_db_secret_accessor" {
  project   = var.project_id
  secret_id = google_secret_manager_secret.session_db_dsn.secret_id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.meal_planner_agent_sa.email}"
}

# Least-privilege IAM roles for Vertex AI model routing, Cloud Trace spans, and JSON Cloud Logging
resource "google_project_iam_member" "agent_observability_and_ai_roles" {
  for_each = toset([
    "roles/aiplatform.user",
    "roles/cloudtrace.agent",
    "roles/logging.logWriter",
    "roles/monitoring.metricWriter",
  ])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.meal_planner_agent_sa.email}"
}

# Cloud Run v2 runtime hosting the multi-agent ADK Meal Planner concierge
resource "google_cloud_run_v2_service" "meal_planner_concierge" {
  name                = "meal-planner-concierge-${var.environment}"
  location            = var.region
  project             = var.project_id
  ingress             = "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER"
  deletion_protection = false
  labels              = local.common_labels

  template {
    service_account = google_service_account.meal_planner_agent_sa.email

    scaling {
      min_instance_count = 1
      max_instance_count = 10
    }

    containers {
      image = var.container_image

      resources {
        limits = {
          cpu    = "2"
          memory = "2Gi"
        }
      }

      env {
        name  = "GCP_PROJECT_ID"
        value = var.project_id
      }

      env {
        name  = "FLASH_MODEL_NAME"
        value = "gemini-2.5-flash"
      }

      env {
        name  = "PRO_MODEL_NAME"
        value = "gemini-2.5-pro"
      }

      env {
        name = "GEMINI_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.gemini_api_key.secret_id
            version = "latest"
          }
        }
      }

      env {
        name = "SESSION_DB_DSN"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.session_db_dsn.secret_id
            version = "latest"
          }
        }
      }
    }
  }

  depends_on = [
    google_secret_manager_secret_iam_member.agent_gemini_secret_accessor,
    google_secret_manager_secret_iam_member.agent_db_secret_accessor,
  ]
}
