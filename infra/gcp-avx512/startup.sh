#!/usr/bin/env bash
set -euo pipefail

exec > >(tee -a /var/log/hotkernels-bootstrap.log) 2>&1

echo "[hotkernels] starting bootstrap at $(date -u +%FT%TZ)"

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq \
  binutils \
  gcc \
  git \
  gnupg \
  curl \
  ca-certificates \
  qemu-user \
  rsync \
  python3 \
  python3-dev \
  pkg-config

# Install clang 21 from apt.llvm.org on Ubuntu 24.04 (noble) so frame_u8's
# -fstack-clash-protection listing matches CI (ubuntu-26.04 / clang 21).
install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
  | gpg --dearmor -o /etc/apt/keyrings/llvm.gpg
echo "deb [signed-by=/etc/apt/keyrings/llvm.gpg] https://apt.llvm.org/noble/ llvm-toolchain-noble-21 main" \
  > /etc/apt/sources.list.d/llvm-21.list
apt-get update -qq
apt-get install -y -qq clang-21
update-alternatives --install /usr/bin/clang clang /usr/bin/clang-21 210
update-alternatives --set clang /usr/bin/clang-21
clang --version

curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

touch /tmp/hotkernels-ready
echo "[hotkernels] bootstrap complete at $(date -u +%FT%TZ)"
