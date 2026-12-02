#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

SERVICE="${SERVICE:-odysseus}"
NO_CACHE=""

for arg in "$@"; do
  case "$arg" in
    --no-cache) NO_CACHE="--no-cache" ;;
    --all) SERVICE="" ;;
    *)
      echo "Usage: $0 [--no-cache] [--all]" >&2
      exit 1
      ;;
  esac
done

docker compose build \
  ${NO_CACHE:+$NO_CACHE} \
  --build-arg INSTALL_OPTIONAL=true \
  --build-arg INSTALL_CUDA=true \
  ${SERVICE:+$SERVICE}

docker compose up -d ${SERVICE:+$SERVICE}
