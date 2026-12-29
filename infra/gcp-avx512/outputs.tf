output "instance_name" {
  description = "Compute Engine instance name."
  value       = google_compute_instance.bench.name
}

output "zone" {
  description = "GCP zone of the instance."
  value       = google_compute_instance.bench.zone
}

output "profile" {
  description = "Selected hardware profile."
  value       = var.profile
}

output "machine_type" {
  description = "Selected Compute Engine machine type."
  value       = google_compute_instance.bench.machine_type
}

output "external_ip" {
  description = "Ephemeral public IPv4 address of the instance."
  value       = google_compute_instance.bench.network_interface[0].access_config[0].nat_ip
}

output "ssh_command" {
  description = "SSH command for connecting to the instance."
  value       = "ssh -o StrictHostKeyChecking=accept-new ${var.ssh_user}@${google_compute_instance.bench.network_interface[0].access_config[0].nat_ip}"
}
