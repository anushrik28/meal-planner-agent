output "cloud_run_service_uri" {
  description = "Internal HTTPS endpoint of the deployed ADK Meal Planner Cloud Run v2 service."
  value       = google_cloud_run_v2_service.meal_planner_concierge.uri
}

output "agent_service_account_email" {
  description = "Least-privilege service account identity used by the ADK concierge runtime."
  value       = google_service_account.meal_planner_agent_sa.email
}

output "gemini_secret_resource_id" {
  description = "Secret Manager resource ID storing the runtime Gemini API credential."
  value       = google_secret_manager_secret.gemini_api_key.id
}
