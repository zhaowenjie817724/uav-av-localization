#!/usr/bin/env bash
# After the 17:32 UTC out-of-memory restart: keep the interrupted folders, restart C x3 and N_s0, guard memory.
set -e; R=/workspace/starss23-confirm; D=$R/outputs/experiments/20261126-confirm; W=$D/server-work
[ -e $R/aborted/C_s0-oom ] && exit 9
for t in C_s0 C_s1 C_s2 N_s0; do mv $D/returned/models/$t $R/aborted/$t-oom; mv $W/logs/train-$t.log $R/aborted/train-$t-oom.log; rm -f $W/logs/train-$t.result.json $W/logs/train-$t.profile.json; done
P=/usr/local/miniconda3/envs/py312/bin
for t in "C 0" "C 1" "C 2" "N 0"; do n=T_${t/ /_s}; tmux new-session -d -s $n "export PATH=$P:\$PATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -B $R/train_one.py $t > $R/$n.log 2>&1"; sleep 5; done
cat > $R/guard.sh <<'G'
#!/usr/bin/env bash
# Protect the three primary-baseline jobs: stop N_s0 if available memory drops below 5 GiB.
while sleep 5; do a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$a" -lt 5 ]; then pkill -f "models/[N]_s0"; tmux kill-session -t T_N_s0; echo "$(date -u +%T) stopped N_s0, available ${a} GiB" >> /workspace/starss23-confirm/guard.log; exit; fi; done
G
tmux new-session -d -s guard "bash $R/guard.sh"
printf "%s\n" "- 17:32 UTC: the instance ran out of memory and restarted while six jobs were loading data (about 10 GB per C job, about 20 GB per N job, 64 GB total). All processes were lost; no training iteration had been completed in the concurrent jobs. Interrupted folders and logs are in aborted/*-oom. 17:37 UTC: C_s0, C_s1, C_s2 and N_s0 restarted with the same command; a guard stops N_s0 if available memory falls below 5 GiB. Line B resumes from its completed, hash-checked outputs." >> $R/run-notes.md
date -u +%T; tmux ls
