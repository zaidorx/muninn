#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Local deploy target lives in deploy.env (gitignored). Copy deploy.env.example
# to deploy.env and set MUNINN_HOST, or pass it inline: MUNINN_HOST=... ./deploy.sh
[ -f ./deploy.env ] && . ./deploy.env

HOST="${MUNINN_HOST:-user@your-server}"
REMOTE_DIR="${MUNINN_REMOTE_DIR:-coabai-muninn}"

echo "Building release..."
cargo build --release

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
echo "Shipping binary to $HOST:$REMOTE_DIR/ (backup tag: $STAMP)..."
ssh "$HOST" "cp -p $REMOTE_DIR/coabai-muninn $REMOTE_DIR/coabai-muninn.bak-$STAMP"
scp target/release/coabai-muninn "$HOST:$REMOTE_DIR/coabai-muninn.new"
ssh "$HOST" "mv $REMOTE_DIR/coabai-muninn.new $REMOTE_DIR/coabai-muninn"

# Docs are static HTML served per-request by the embedded docs server (:7790),
# read from $REMOTE_DIR/docs at request time. They're canonical in the repo, so
# mirror them on every deploy — no restart needed for them to take effect.
echo "Syncing docs/ to $HOST:$REMOTE_DIR/docs/ ..."
ssh "$HOST" "mkdir -p $REMOTE_DIR/docs"
scp -q docs/*.html "$HOST:$REMOTE_DIR/docs/"

echo "Restarting service + reaping any non-systemd instances..."
ssh "$HOST" '
  set -e
  systemctl --user restart coabai-muninn
  sleep 2
  svc_pid=$(systemctl --user show -p MainPID --value coabai-muninn)
  for pid in $(pgrep -u "$USER" -f "/coabai-muninn/coabai-muninn$" || true); do
    [ "$pid" = "$svc_pid" ] && continue
    echo "Reaping orphan coabai-muninn PID $pid (not the systemd MainPID $svc_pid)"
    kill "$pid" || true
  done
  systemctl --user status coabai-muninn --no-pager | head -20
'

# Config drift advisory (NON-destructive). deploy ships code + docs, never the
# config — and the local daemon config and the remote prod config legitimately
# differ (remote carries [[users]]/[[devices]]/[voice]/… that local doesn't), so
# we must not overwrite it. Instead, flag any [section]/[[section]] header that
# exists locally but is MISSING on the remote — exactly the "added [tools.email]
# locally but forgot .29" trap. Advisory only; sync the named sections by hand.
if [ -f muninn.toml.local ]; then
  # Sort BOTH lists locally under a fixed C locale — the remote host's `sort`
  # may use a different collation, which makes `comm` cry "not in sorted order"
  # and emit false positives.
  local_secs="$(grep -oE '^\[\[?[A-Za-z0-9_.]+\]?\]' muninn.toml.local 2>/dev/null | LC_ALL=C sort -u)"
  remote_raw="$(ssh "$HOST" "grep -oE '^\[\[?[A-Za-z0-9_.]+\]?\]' $REMOTE_DIR/muninn.toml.local 2>/dev/null" || true)"
  remote_secs="$(printf '%s\n' "$remote_raw" | LC_ALL=C sort -u)"
  missing="$(LC_ALL=C comm -23 <(printf '%s\n' "$local_secs") <(printf '%s\n' "$remote_secs") || true)"
  if [ -n "${missing//[[:space:]]/}" ]; then
    echo
    echo "⚠️  Config sections in local muninn.toml.local but NOT on $HOST:"
    printf '%s\n' "$missing" | sed 's/^/      /'
    echo "    deploy does not sync config — add these to $REMOTE_DIR/muninn.toml.local and restart."
  fi
fi
