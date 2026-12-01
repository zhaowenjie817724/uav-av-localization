#!/usr/bin/env bash
# Build the three archives that go back to the workstation. Run after the export step.
set -e; R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; P=/workspace/pull; rm -rf $P; mkdir -p $P
( cd $D && sha256sum -c --quiet <(sed 's#  #  returned/#' returned/SHA256SUMS) && tar -cf $P/returned.tar returned )
( cd $R && tar -cf $P/explore-snr.tar --exclude='explore-snr/media' --exclude='*.pth' explore-snr )
( cd $R && find aborted -type f \( -name '*.log' -o -name '*.json' -o -name '*.csv' -o -name '*.txt' \) > /tmp/aborted.list
  find aborted -type d > /tmp/aborted.dirs
  tar -cf $P/ops.tar run-notes.md server-config.json *.sh *.py *.log jobs jobs2 jobs4 jobs5 jobs6 jobs7 jobs8 jobs9 -T /tmp/aborted.list 2>/dev/null || true
  ls -R aborted > $P/aborted-inventory.txt; du -sh aborted/* >> $P/aborted-inventory.txt )
cd $P; sha256sum returned.tar explore-snr.tar ops.tar aborted-inventory.txt > SHA256SUMS; ls -la; cat SHA256SUMS
