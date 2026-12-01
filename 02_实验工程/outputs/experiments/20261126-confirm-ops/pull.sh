#!/usr/bin/env bash
# pull.sh <remote file> <local file>: copy with retries and resume (sftp reget is unavailable, so use ssh + tail -c).
AP=$(mktemp); printf '#!/bin/sh\necho "$SSHPW"\n' > "$AP"; chmod +x "$AP"
export SSH_ASKPASS="$AP" SSH_ASKPASS_REQUIRE=force DISPLAY=:0
O="-p 28245 -o ConnectTimeout=20 -o ServerAliveInterval=20 -o PubkeyAuthentication=no -o PreferredAuthentications=password -o StrictHostKeyChecking=yes"
H=root@${EXPERIMENT_SSH_HOST:?Set_EXPERIMENT_SSH_HOST}
: >> "$2"
for i in $(seq 1 40); do have=$(stat -c %s "$2")
  ssh $O $H "tail -c +$((have+1)) '$1'" < /dev/null >> "$2" 2>/dev/null
  size=$(ssh $O $H "stat -c %s '$1'" < /dev/null 2>/dev/null)
  [ -n "$size" ] && [ "$(stat -c %s "$2")" = "$size" ] && { echo "pulled $2 $size bytes"; rm -f "$AP"; exit 0; }
  sleep 4; done
echo "PULL FAILED $2"; rm -f "$AP"; exit 1
