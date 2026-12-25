variable "project_id" {
  description = "GCP project ID dedicated to ephemeral AVX-512 benchmark VMs."
  type        = string
  default     = "hotkernels-bench"
}

variable "region" {
  description = "GCP region where the benchmark VM and subnet live."
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "GCP zone supporting the selected machine profile."
  type        = string
  default     = "us-central1-a"
}

variable "profile" {
  description = "Hardware profile to launch: zen5 (c4d-standard-8), intel (c4-standard-8), or intel_legacy (n2-standard-4 Cascade Lake)."
  type        = string
  default     = "zen5"

  validation {
    condition     = contains(["zen5", "intel", "intel_legacy"], var.profile)
    error_message = "profile must be one of: zen5, intel, intel_legacy."
  }
}

variable "use_spot" {
  description = "Use Spot provisioning for lower cost (~55% cheaper). Set false for uninterrupted benchmark runs."
  type        = bool
  default     = true
}

variable "max_run_duration_seconds" {
  description = "Hard lifetime cap in seconds before Compute Engine terminates the VM automatically."
  type        = number
  default     = 14400

  validation {
    condition     = var.max_run_duration_seconds >= 600 && var.max_run_duration_seconds <= 43200
    error_message = "max_run_duration_seconds must be between 600 (10 minutes) and 43200 (12 hours)."
  }
}

variable "termination_action" {
  description = "Action taken when max_run_duration expires or Spot preempts the VM: DELETE or STOP."
  type        = string
  default     = "DELETE"

  validation {
    condition     = contains(["DELETE", "STOP"], var.termination_action)
    error_message = "termination_action must be DELETE or STOP."
  }
}

variable "disk_size_gb" {
  description = "Boot disk size in GiB."
  type        = number
  default     = 50
}

variable "image" {
  description = "Boot disk image family or self-link."
  type        = string
  default     = "ubuntu-os-cloud/ubuntu-2404-lts-amd64"
}

variable "ssh_user" {
  description = "Linux username created for SSH login via instance metadata."
  type        = string
  default     = "bench"
}

variable "ssh_public_key_path" {
  description = "Path to the local SSH public key injected into the VM."
  type        = string
  default     = "~/.ssh/id_rsa.pub"
}

variable "allowed_cidr" {
  description = "CIDR allowed to reach TCP/22 on the VM (pass your current public IP as <ip>/32)."
  type        = string

  validation {
    condition     = can(cidrhost(var.allowed_cidr, 0))
    error_message = "allowed_cidr must be a valid IPv4 CIDR block, such as 203.0.113.10/32."
  }
}
