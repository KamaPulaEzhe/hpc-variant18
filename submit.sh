#!/bin/bash
set -uo pipefail

NODE=${NODE:-polus-c2-ib}
QUEUE=${QUEUE:-short}
WTIME=${WTIME:-00:15}
CORES_PER_NODE=${CORES_PER_NODE:-20}
THREADS_LIST=${THREADS_LIST:-"1 2 4 8 16 32"}
JOB_SCRIPT=${JOB_SCRIPT:-job.sh}
JOBS_DIR=${JOBS_DIR:-jobs}
LOG_DIR=${LOG_DIR:-logs}

die() { echo "Ошибка: $*" >&2; exit 1; }

DRY=0
if [[ ${1:-} == -n || ${1:-} == --dry-run ]]; then DRY=1; shift; fi

cd "$(dirname "$0")"
WORKDIR=$(pwd)
[[ -x $JOB_SCRIPT ]] || die "нет исполняемого $JOB_SCRIPT"

tasks=()
[[ $# -eq 0 ]] && set -- seq omp
for arg in "$@"; do
    case $arg in
        seq)   tasks+=("seq:1") ;;
        omp)   for t in $THREADS_LIST; do tasks+=("omp:$t"); done ;;
        omp:*) IFS=, read -ra ts <<<"${arg#omp:}"
               for t in "${ts[@]}"; do
                   [[ $t =~ ^[1-9][0-9]*$ ]] || die "неверное число потоков '$t' в '$arg'"
                   tasks+=("omp:$t")
               done ;;
        *)     die "неизвестный аргумент '$arg' (seq | omp | omp:T1,T2,...)" ;;
    esac
done

[[ $DRY == 1 ]] || command -v bsub >/dev/null || die "bsub не найден (это не узел с LSF?)"
mkdir -p "$JOBS_DIR" "$LOG_DIR" || die "не удалось создать $JOBS_DIR/$LOG_DIR"

prev=""
for task in "${tasks[@]}"; do
    mode=${task%%:*}; th=${task#*:}
    name="${mode}_T${th}"
    cores=$(( th < CORES_PER_NODE ? th : CORES_PER_NODE ))
    file="$JOBS_DIR/$name.lsf"

    {
        echo "#!/bin/bash"
        echo "#BSUB -J $name"
        echo "#BSUB -q $QUEUE"
        echo "#BSUB -W $WTIME"
        echo "#BSUB -m $NODE"
        echo "#BSUB -oo $LOG_DIR/$name.%J.log"
        echo "#BSUB -eo $LOG_DIR/$name.%J.err"
        echo "#BSUB -R \"affinity[core($cores)]\""
        [[ -n $prev ]] && echo "#BSUB -w \"ended($prev)\""
        echo "cd $WORKDIR"
        echo "./$JOB_SCRIPT $mode $th"
    } > "$file"

    if [[ $DRY == 1 ]]; then
        echo "----- $file"; cat "$file"
        prev="<id:$name>"
        continue
    fi

    reply=$(bsub < "$file" 2>&1) || die "bsub отказал для $name: $reply"
    id=$(sed -n 's/^Job <\([0-9]*\)>.*/\1/p' <<<"$reply")
    [[ -n $id ]] || die "не удалось получить JOBID для $name: $reply"
    echo "$name -> job $id${prev:+ (после $prev)}"
    prev=$id
done

if [[ $DRY == 1 ]]; then echo "(dry-run: ничего не отправлено)"; fi
