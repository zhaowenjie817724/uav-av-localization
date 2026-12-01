#!/usr/bin/env bash
# r.sh '<remote command>'  [stdin is forwarded]. Retries dropped connections. Password comes from $SSHPW.
AP=$(mktemp); printf '#!/bin/sh\necho "$SSHPW"\n' > "$AP"; chmod +x "$AP"
export SSH_ASKPASS="$AP" SSH_ASKPASS_REQUIRE=force DISPLAY=:0
IN=$(mktemp); if [ -t 0 ]; then : > "$IN"; else cat > "$IN"; fi
for i in 1 2 3 4 5 6 7 8; do
  out=$(ssh -p "${EXPERIMENT_SSH_PORT:-22}" -o ConnectTimeout=20 -o ServerAliveInterval=30 -o PubkeyAuthentication=no -o PreferredAuthentications=password -o StrictHostKeyChecking=yes root@${EXPERIMENT_SSH_HOST:?Set_EXPERIMENT_SSH_HOST} "$1" < "$IN" 2>&1); rc=$?
  if [ $rc -ne 255 ]; then echo "$out"; rm -f "$AP" "$IN"; exit $rc; fi
  ping -n 8 127.0.0.1 >/dev/null
done; echo "SSH FAILED: $out"; rm -f "$AP" "$IN"; exit 255
