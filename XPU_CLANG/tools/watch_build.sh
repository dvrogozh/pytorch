#!/bin/bash
# Watches a running PyTorch build and prints a line for each problem: no
# progress, too long compilation, errors, low memory. Exits with the build.
#
#   python -m pip install ... > build.log 2>&1 &
#   watch_build.sh build.log $! [stall seconds] [compilation seconds]
log=$1; root=$2; stall=${3:-120}; slow=${4:-240}
errors='FAILED:|[0-9]: (fatal )?error: |CMake Error|^ *ninja: (error|build stopped)'
start=$(date +%s); progressed=$start; reported=$start
last_size=; last_cpu=0; error_count=0
declare -A seen

# Lines "pid ppid elapsed cpu command arguments" for the build and its children
processes() {
  ps -eo pid=,ppid=,etimes=,cputimes=,comm=,args= | awk -v root="$root" '
    { line[$1] = $0; parent[$1] = $2 }
    END { for (i in line) { j = i; while (j in parent && j != root) j = parent[j]; if (j == root) print line[i] } }'
}
step() { grep -aoE '^ *\[[0-9]+/[0-9]+\]' "$log" | tail -1 | tr -d ' '; }
check_errors() {
  local count; count=$(grep -acE "$errors" "$log")
  if ((count > error_count)); then
    error_count=$count; echo "ERROR: $(grep -aE "$errors" "$log" | tail -1 | cut -c1-250)"
  fi
}

while kill -0 "$root" 2>/dev/null; do
  now=$(date +%s); list=$(processes)
  # Some steps print nothing for minutes, packaging for example, but use CPU
  size=$(stat -c %s "$log"); cpu=$(awk '{ s += $4 } END { print s + 0 }' <<<"$list")
  if [ "$size" != "$last_size" ] || ((cpu > last_cpu + 3 || cpu < last_cpu)); then progressed=$now; fi
  last_size=$size; last_cpu=$cpu
  if ((now - progressed >= stall)); then
    echo "STALL: idle for $((now - progressed))s at $(step)"; progressed=$now
  fi
  # ps reports a huge elapsed time for processes which are just starting
  while read -r pid elapsed file; do
    if [ -n "$pid" ] && [ -z "${seen[$pid]}" ]; then
      seen[$pid]=1; echo "SLOW: $file compiles for ${elapsed}s (pid $pid)"
    fi
  done < <(awk -v slow="$slow" '$3 > slow && $3 < 1000000 && $5 ~ /^(clang|cc1plus)/ {
    file = "?"; for (i = 6; i <= NF; i++) if ($i ~ /\.(cpp|cc|c)$/) file = $i; print $1, $3, file }' <<<"$list")
  available=$(awk '/MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo)
  if ((available < 20)); then echo "MEMORY: only $available GB available"; fi
  check_errors
  if ((now - reported >= 300)); then reported=$now; echo "progress: $(step) after $((now - start))s"; fi
  sleep 10
done
check_errors
echo "finished at $(step) after $(($(date +%s) - start))s: $(tail -1 "$log" | cut -c1-200)"
