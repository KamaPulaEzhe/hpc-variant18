#!/bin/bash
set -uo pipefail

MODE=${1:-}
THREADS=${2:-1}

GRIDS=${GRIDS:-"80x80 400x600 800x1200"}
REPEATS=${REPEATS:-3}
DELTA=${DELTA:-1e-6}
SAVE=${SAVE:-1}
SEQ_BIN=${SEQ_BIN:-./main}
OMP_BIN=${OMP_BIN:-./main_omp}
RESULTS_DIR=${RESULTS_DIR:-results}

die() { echo "Ошибка: $*" >&2; exit 1; }

spread_cpus() {
    awk -v list="$1" -v smt="$2" 'BEGIN {
        n = split(list, parts, ",")
        for (i = 1; i <= n; i++) {
            m = split(parts[i], ab, "-")
            for (c = ab[1]; c <= (m > 1 ? ab[2] : ab[1]); c++) {
                if (c % smt) continue
                f = "/sys/devices/system/cpu/cpu" c "/topology/physical_package_id"
                sk = 0
                if ((getline sk < f) <= 0) sk = 0
                close(f)
                if (!(sk in size)) { size[sk] = 0; socks[ns++] = sk }
                core[sk, size[sk]++] = c
            }
        }
        for (i = 0; ; i++) {
            added = 0
            for (j = 0; j < ns; j++)
                if (i < size[socks[j]]) { order[no++] = core[socks[j], i]; added = 1 }
            if (!added) break
        }
        for (s = 0; s < smt; s++)
            for (k = 0; k < no; k++) out = out (out == "" ? "" : " ") (order[k] + s)
        print out
    }'
}

case $MODE in
    seq) BIN=$SEQ_BIN; THREADS=1 ;;
    omp) BIN=$OMP_BIN ;;
    *)   die "режим должен быть seq или omp (получено '$MODE')" ;;
esac
[[ $THREADS =~ ^[1-9][0-9]*$ ]] || die "число потоков должно быть целым > 0"
[[ $REPEATS =~ ^[1-9][0-9]*$ ]] || die "REPEATS должно быть целым > 0"
[[ -x $BIN ]] || die "нет исполняемого файла $BIN (сначала ./build.sh)"
mkdir -p "$RESULTS_DIR" || die "не удалось создать $RESULTS_DIR"

export OMP_NUM_THREADS=$THREADS

ALLOWED=$(grep -s Cpus_allowed_list /proc/self/status | cut -f2)
SMT=$(lscpu 2>/dev/null | awk -F: '/^Thread\(s\) per core/ { gsub(/ /, "", $2); print $2 }')
if [[ $MODE == omp && -z ${GOMP_CPU_AFFINITY:-} && -n $ALLOWED && $SMT =~ ^[1-9][0-9]*$ ]]; then
    export GOMP_CPU_AFFINITY=$(spread_cpus "$ALLOWED" "$SMT")
fi

echo "=== job: mode=$MODE threads=$THREADS"
echo "host:      $(hostname)"
echo "date:      $(date '+%F %T')"
echo "jobid:     ${LSB_JOBID:-нет (запуск вне LSF)}"
echo "lsf hosts: ${LSB_MCPU_HOSTS:-—}"
echo "lsf cpus:  ${LSB_BIND_CPU_LIST:-—}"
echo "cpus allowed: ${ALLOWED:-—} (smt=${SMT:-?})"
echo "OMP:       OMP_NUM_THREADS=$OMP_NUM_THREADS OMP_PROC_BIND=${OMP_PROC_BIND:-—}"
echo "GOMP_CPU_AFFINITY: ${GOMP_CPU_AFFINITY:-—}"
echo "grids=$GRIDS repeats=$REPEATS delta=$DELTA"
echo

status=0
for grid in $GRIDS; do
    [[ $grid =~ ^([0-9]+)x([0-9]+)$ ]] || { echo "пропуск: неверная сетка '$grid'" >&2; status=1; continue; }
    M=${BASH_REMATCH[1]}; N=${BASH_REMATCH[2]}
    best=""

    for ((rep = 1; rep <= REPEATS; rep++)); do
        out=""
        if [[ $SAVE == 1 && $rep == 1 ]]; then
            out="$RESULTS_DIR/sol_${MODE}_T${THREADS}_${M}x${N}.txt"
        fi

        if [[ $MODE == seq ]]; then
            line=$("$BIN" "$M" "$N" "$DELTA" $out)
        else
            line=$("$BIN" "$M" "$N" "$THREADS" "$DELTA" $out)
        fi
        rc=$?
        [[ $rc -eq 0 && $line == RESULT* ]] || { echo "сбой прогона $M x $N (код $rc)" >&2; status=1; break; }

        echo "$line rep=$rep"
        t=$(sed -n 's/.*time=\([^ ]*\).*/\1/p' <<<"$line")
        if [[ -z $best ]] || awk -v a="$t" -v b="$besttime" 'BEGIN { exit !(a < b) }'; then
            best=$line; besttime=$t
        fi
    done

    [[ -n $best ]] && echo "BEST ${best#RESULT }"
done

echo "=== done $(date '+%F %T')"
exit $status
