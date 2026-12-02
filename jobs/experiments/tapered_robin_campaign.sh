#!/usr/bin/env bash
# Continue the detached plane-only control through screening and 800k confirmation.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
out=$(realpath "${1:?output directory}")
inbox=$(realpath "${2:?library inbox}")
python="$repo/.venv/bin/python"
commit=$(git -C "$repo" rev-parse --short HEAD)
control_pid=$(<"$out/logs/plane_400k.pid")
campaign_start=$(stat -c %Y "$out/logs/plane_400k.pid")
deadline=$((campaign_start + 7 * 3600))
core_budget=$(lscpu -p=SOCKET,CORE | awk -F, '!/^#/ {seen[$1 "," $2]=1} END {print length(seen) - 2}')
clock_ticks=$(getconf CLK_TCK)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg

printf 'run\tstatus\tlast_time_s\twall_time_s\n' > "$out/status.tsv"
while state=$(ps -p "$control_pid" -o stat=) && [[ "$state" != Z* ]]; do
    sleep 15
done

record() {
    printf '%s\t%s\t%s\t%s\n' "$@" >> "$out/status.tsv"
}

score() {
    local size=$1 name=$2 log="$out/logs/$2.txt"
    local legacy="$repo/meshes/5M/aneurysm_$size/aneurysm_$size.h5"
    local qoi="$out/$name/qoi/$name.txt"
    local last="-" elapsed="-"
    if [[ -s "$qoi" ]]; then
        last=$(awk 'END {print $1}' "$qoi")
    fi
    elapsed=$(awk '/^Elapsed time: / {last=$3} END {print last ? last : "-"}' "$log")
    local status="incomplete solve"
    if [[ "$elapsed" != "-" ]] && awk -v t="$last" 'BEGIN {exit !(t + 0 >= 0.999999)}'; then
        status="post-processing failed"
        if "$python" "$repo/vasp_export.py" "$out/$name" "$legacy" "$out/$name/export" \
                --t-min 0.899999 --t-max 1.000001 --save-deg 1 --no-pad --p none \
                > "$out/logs/$name.post.txt" 2>&1 &&
            "$python" "$repo/tapered_robin_check.py" score "$legacy" \
                "$repo/new_meshes/aneurysm_${size}_ends_tagged.xdmf" "$out/$name/export" "$qoi" "$log" \
                "$out/$name.json" --predeformed-mesh "$out/$name/X1.h5" >> "$out/logs/$name.post.txt" 2>&1; then
            status="scored"
        fi
    fi
    record "$name" "$status" "$last" "$elapsed"
    printf '%s %s %s\n' "$(date -Is)" "$name" "$status"
}

busy_ticks() {
    awk '/^cpu / {printf "%.0f\n", $2 + $3 + $4 + $7 + $8 + $9; exit}' /proc/stat
}

wait_for_cores() {
    local ranks=$1 before after
    while ((deadline - $(date +%s) >= 900)); do
        before=$(busy_ticks)
        sleep 5
        after=$(busy_ticks)
        if awk -v diff="$((after - before))" -v ticks="$clock_ticks" -v spare="$((core_budget - ranks))" \
                'BEGIN {exit !(diff / (5 * ticks) <= spare)}'; then
            return 0
        fi
        printf '%s waiting for %s available cores\n' "$(date -Is)" "$ranks"
        sleep 60
    done
    return 1
}

run() {
    local size=$1 name=$2 stiffness=$3 length=$4 cap=$5
    local ranks=12
    if [[ "$size" == 800k ]]; then ranks=16; fi
    if ! wait_for_cores "$ranks"; then
        record "$name" "skipped at overnight cutoff" "-" "-"
        return
    fi
    local remaining=$((deadline - $(date +%s)))
    if ((remaining < cap * 60)); then
        cap=$((remaining / 60))
    fi
    printf '%s starting %s (limit %s minutes)\n' "$(date -Is)" "$name" "$cap"
    local status=0
    timeout -k 90s "${cap}m" bash "$repo/jobs/experiments/tapered_robin.sh" "$out" "$size" "$name" \
        "$stiffness" "$length" > "$out/logs/$name.txt" 2>&1 || status=$?
    if ((status != 0)); then
        printf '%s %s exited with status %s\n' "$(date -Is)" "$name" "$status"
    fi
    score "$size" "$name"
}

if [[ -f "$out/logs/smoke_robin_400k.txt" ]]; then
    record smoke_robin_400k "stopped to free cores during step 1" 0.00 "-"
fi
score 400k plane_400k
run 400k robin_1d_3e7_400k 3e7 1 65
run 400k robin_1d_1e8_400k 1e8 1 65
run 400k robin_2d_3e7_400k 3e7 2 65
run 400k robin_2d_1e8_400k 1e8 2 65
winner=$("$python" "$repo/tapered_robin_report.py" "$out" screen --inbox "$inbox" --commit "$commit")

case "$winner" in
    robin_1d_3e7) run 800k "${winner}_800k" 3e7 1 100 ;;
    robin_1d_1e8) run 800k "${winner}_800k" 1e8 1 100 ;;
    robin_2d_3e7) run 800k "${winner}_800k" 3e7 2 100 ;;
    robin_2d_1e8) run 800k "${winner}_800k" 1e8 2 100 ;;
esac
run 800k plane_800k 0 1 100
"$python" "$repo/tapered_robin_report.py" "$out" final --inbox "$inbox" --commit "$commit"
printf '%s campaign complete\n' "$(date -Is)"
