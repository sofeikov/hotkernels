#!/usr/bin/env bash
set -euo pipefail

exec > >(tee -a /var/log/hotkernels-bootstrap.log) 2>&1

echo "[hotkernels] starting bootstrap at $(date -u +%FT%TZ)"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq \
  clang \
  binutils \
  gcc \
  git \
  curl \
  ca-certificates \
  qemu-user \
  rsync \
  python3 \
  python3-dev \
  pkg-config

curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

touch /tmp/hotkernels-ready
echo "[hotkernels] bootstrap complete at $(date -u +%FT%TZ)"
