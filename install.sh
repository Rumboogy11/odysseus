#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

MODE="auto"
APP_PORT_ARG=""
NO_OPTIONAL="false"

for arg in "$@"; do
  case "$arg" in
    --nvidia) MODE="nvidia" ;;
    --cpu) MODE="cpu" ;;
    --no-optional) NO_OPTIONAL="true" ;;
    --port=*) APP_PORT_ARG="${arg#*=}" ;;
    --help|-h)
      cat <<'EOF'
Usage: ./install.sh [--nvidia | --cpu] [--port=7000] [--no-optional]

Options:
  --nvidia        Use docker-compose.gpu-nvidia.yml (CUDA 13.1 + GPU passthrough)
  --cpu           Use docker-compose.yml (CPU-only)
  --port=PORT     Set APP_PORT in .env (default: 7000)
  --no-optional   Skip optional Python extras (INSTALL_OPTIONAL=false)
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (run ./install.sh --help)" >&2
      exit 1
      ;;
  esac
done

command -v docker >/dev/null 2>&1 || { echo "Error: docker is not installed." >&2; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "Error: docker compose plugin is not available." >&2; exit 1; }

if [ "$MODE" = "auto" ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    MODE="nvidia"
  else
    MODE="cpu"
  fi
fi

if [ "$MODE" = "nvidia" ]; then
  COMPOSE_FILE="docker-compose.gpu-nvidia.yml"
  echo "[install] Using NVIDIA GPU configuration ($COMPOSE_FILE with CUDA 13.1)"
else
  COMPOSE_FILE="docker-compose.yml"
  echo "[install] Using CPU configuration ($COMPOSE_FILE)"
fi

if [ ! -f .env ]; then
  if [ -f .env.example ]; then
    cp .env.example .env
    echo "[install] Created .env from .env.example"
  else
    touch .env
  fi
fi

TARGET_PORT="${APP_PORT_ARG:-7000}"
if grep -qE '^#?\s*APP_PORT=' .env; then
  sed -i -E "s|^#?\s*APP_PORT=.*|APP_PORT=${TARGET_PORT}|" .env
else
  printf '\nAPP_PORT=%s\n' "$TARGET_PORT" >> .env
fi

LLAMA_HOME_DIR="${LLAMA_HOME:-/mnt/P3/Programs/Linux/llama}"
mkdir -p "${LLAMA_HOME_DIR}/models/hub" "${LLAMA_HOME_DIR}/bin" data/local data/ssh data/hwfit logs

INSTALL_OPT_VAL="true"
if [ "$NO_OPTIONAL" = "true" ]; then
  INSTALL_OPT_VAL="false"
fi

docker compose -f "$COMPOSE_FILE" build \
  --build-arg "INSTALL_OPTIONAL=${INSTALL_OPT_VAL}" \
  odysseus

COMPOSE_FILE="$COMPOSE_FILE" docker compose -f "$COMPOSE_FILE" up -d

echo "[install] Odysseus is running at http://127.0.0.1:${TARGET_PORT}"
