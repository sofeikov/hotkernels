# Ephemeral GCP AVX-512 benchmark VM

This directory provisions a single short-lived Compute Engine VM for native AVX-512 testing and benchmarking in `hotkernels`.

## Prerequisites

- Terraform `>= 1.5.0`.
- A dedicated GCP project (`hotkernels-bench` by default) with `compute.googleapis.com` enabled.
- A locked-down service account key at `~/.config/hotkernels/bench-sa.json` (`chmod 600`) with only:
  - `roles/compute.instanceAdmin.v1`
  - `roles/compute.networkUser`
  - `roles/compute.securityAdmin`
- An SSH public key at `~/.ssh/id_rsa.pub` (or override `-var="ssh_public_key_path=..."`).

The VM itself has no attached service account and zero GCP API permissions. Local Terraform state stays ignored by `.gitignore`.

## Machine profiles

| Profile | Machine type | CPU | Boot disk | Physical cores (`threads_per_core = 1`) |
|---|---|---|---|---|
| `zen5` (default) | `c4d-standard-8` | AMD EPYC Turin (Zen 5) | `hyperdisk-balanced` | 4 |
| `intel` | `c4-standard-8` | Intel Xeon Emerald / Granite Rapids | `hyperdisk-balanced` | 4 |
| `intel_legacy` | `n2-standard-4` (`Intel Cascade Lake`) | Intel Cascade Lake | `pd-balanced` | 2 |

## Usage

### 1. Create the VM

```bash
export GOOGLE_APPLICATION_CREDENTIALS="$HOME/.config/hotkernels/bench-sa.json"
MY_IP=$(curl -fsS https://api.ipify.org)

terraform init
terraform apply -auto-approve -var="allowed_cidr=${MY_IP}/32"
```

To pick another profile or disable Spot for uninterrupted final benchmarks:

```bash
terraform apply -auto-approve \
  -var="profile=intel" \
  -var="use_spot=false" \
  -var="allowed_cidr=${MY_IP}/32"
```

Every VM defaults to `max_run_duration_seconds = 14400` (4 hours) and `termination_action = "DELETE"`, so a forgotten instance removes itself automatically.

### 2. Wait for bootstrap and connect

`startup.sh` installs `clang`, `binutils`, `gcc`, `git`, `curl`, `ca-certificates`, `qemu-user`, `rsync`, `python3`, and `uv`, then writes `/tmp/hotkernels-ready`.

```bash
IP=$(terraform output -raw external_ip)
ssh "bench@${IP}" 'while [ ! -f /tmp/hotkernels-ready ]; do sleep 5; done; echo ready'
```

### 3. Sync and run benchmarks (thin-client flow)

Keep git commits, pushes, and credentials on your local machine. Clone over public HTTPS on the VM or sync edits with `rsync`:

```bash
rsync -az --exclude .git --exclude .venv --exclude .judge --exclude build \
  ../../ "bench@${IP}:~/hotkernels/"
ssh "bench@${IP}" 'cd ~/hotkernels && uv run judge selftest'
```

### 4. Destroy the VM

Run this right after your session ends so idle cost returns to `$0`:

```bash
terraform destroy -auto-approve -var="allowed_cidr=${MY_IP}/32"
terraform state list
```

`terraform state list` must print nothing.
