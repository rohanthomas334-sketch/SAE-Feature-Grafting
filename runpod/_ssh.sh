#!/usr/bin/env bash
# Helper: source this to get POD_IP / POD_PORT and the podssh/podscp functions.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POD_IP="$(cat "$HERE/.pod_ip" 2>/dev/null || true)"
POD_PORT="$(cat "$HERE/.pod_port" 2>/dev/null || true)"
SSH_OPTS="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"

podssh() { ssh $SSH_OPTS -p "$POD_PORT" "root@$POD_IP" "$@"; }
podrsync() { rsync -az -e "ssh $SSH_OPTS -p $POD_PORT" "$@"; }
