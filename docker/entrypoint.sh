#!/usr/bin/env bash
set -eu

PUID="${PUID:-1000}"
PGID="${PGID:-1000}"

# Restore the service account the upstream entrypoint used to create. Without
# a passwd entry, `gosu "$PUID"` runs with HOME=/ and Cookbook's
# `pip install --user` writes to /.local, which the app user cannot create.
if ! getent group "$PGID" >/dev/null 2>&1; then
    groupadd -g "$PGID" odysseus 2>/dev/null || true
fi
if ! getent passwd "$PUID" >/dev/null 2>&1; then
    useradd -u "$PUID" -g "$PGID" -M -s /bin/sh -d /app odysseus 2>/dev/null || true
fi
ODY_USER="$(getent passwd "$PUID" | cut -d: -f1)"
[ -n "$ODY_USER" ] || ODY_USER="$PUID"

# Fix Python source file permissions so the app user can read them.
# The COPY command preserves file ownership/permissions from the host,
# which may result in root-owned files that the app user cannot read.
chmod -R a+rX /app/src /app/core /app/services 2>/dev/null || true

# Cookbook installs into the persisted user site. Repair only the mount roots;
# recursive chowns of large model caches are intentionally avoided.
mkdir -p /app/.local /app/.npm /app/data /app/logs
chown "$PUID:$PGID" /app/.local /app/.npm /app/data /app/logs 2>/dev/null || true

# Create .env from .env.example as root if missing so setup.py (running as PUID)
# does not hit PermissionError on /app/.env.
if [ ! -f /app/.env ] && [ -f /app/.env.example ]; then
    cp /app/.env.example /app/.env
fi
if [ -f /app/.env ]; then
    chown "$PUID:$PGID" /app/.env 2>/dev/null || true
fi

# Set PYTHONPATH so pip-installed packages and the app itself are visible.
export PYTHONPATH="/app:/usr/local/lib/python3.14/site-packages:/app/.local/lib/python3.14/site-packages:${PYTHONPATH:-}"

# Run first-time setup as the app user so data/ files get the right ownership.
# setup.py is idempotent; || true so a setup failure never blocks startup.
export PYTHONPATH="/app:/usr/local/lib/python3.14/site-packages:/app/.local/lib/python3.14/site-packages:${PYTHONPATH:-}"
gosu "$ODY_USER" env HOME=/app PYTHONUSERBASE=/app/.local PYTHONPATH="$PYTHONPATH" python /app/setup.py || true

# Drop root and run the app. gosu by name preserves HOME=/app from the passwd
# entry; PYTHONUSERBASE pins pip's --user target at the persisted mount.
exec gosu "$ODY_USER" env HOME=/app PYTHONUSERBASE=/app/.local \
    PATH="/app/.local/bin:$PATH" \
    PYTHONPATH="$PYTHONPATH" \
    uvicorn app:app --host 0.0.0.0 --port 7000