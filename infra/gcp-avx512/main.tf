terraform {
  required_version = ">= 1.5.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
  zone    = var.zone
}

locals {
  profiles = {
    zen5 = {
      machine_type     = "c4d-standard-8"
      disk_type        = "hyperdisk-balanced"
      min_cpu_platform = null
    }
    intel = {
      machine_type     = "c4-standard-8"
      disk_type        = "hyperdisk-balanced"
      min_cpu_platform = null
    }
    intel_legacy = {
      machine_type     = "n2-standard-4"
      disk_type        = "pd-balanced"
      min_cpu_platform = "Intel Cascade Lake"
    }
  }

  selected    = local.profiles[var.profile]
  name_suffix = replace(var.profile, "_", "-")
}

resource "google_compute_firewall" "ssh" {
  name    = "hotkernels-avx512-ssh-${local.name_suffix}"
  network = "default"

  allow {
    protocol = "tcp"
    ports    = ["22"]
  }

  source_ranges = [var.allowed_cidr]
  target_tags   = ["hotkernels-avx512"]
}

resource "google_compute_instance" "bench" {
  name         = "hotkernels-avx512-${local.name_suffix}"
  machine_type = local.selected.machine_type
  zone         = var.zone

  min_cpu_platform          = local.selected.min_cpu_platform
  tags                      = ["hotkernels-avx512"]
  allow_stopping_for_update = true
  deletion_protection       = false

  # Disable SMT so the judge pins to a dedicated physical core.
  advanced_machine_features {
    threads_per_core = 1
  }

  boot_disk {
    auto_delete = true

    initialize_params {
      image = var.image
      type  = local.selected.disk_type
      size  = var.disk_size_gb
    }
  }

  network_interface {
    network  = "default"
    nic_type = "GVNIC"

    access_config {}
  }

  scheduling {
    provisioning_model          = var.use_spot ? "SPOT" : "STANDARD"
    preemptible                 = var.use_spot
    automatic_restart           = false
    on_host_maintenance         = "TERMINATE"
    instance_termination_action = var.termination_action

    max_run_duration {
      seconds = var.max_run_duration_seconds
    }
  }

  # Intentionally omit service_account so the VM has zero GCP API access.

  metadata = {
    enable-oslogin = "FALSE"
    ssh-keys       = "${var.ssh_user}:${trimspace(file(pathexpand(var.ssh_public_key_path)))}"
    startup-script = file("${path.module}/startup.sh")
  }

  depends_on = [google_compute_firewall.ssh]
}
