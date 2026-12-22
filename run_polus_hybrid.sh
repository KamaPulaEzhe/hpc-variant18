#!/bin/bash
set -eo pipefail
export LC_ALL=C

fail() { printf '%s\n' "$*" >&2; exit 1; }

mpi_environment() {
    local setup=${MPI_SETUP:-/polusfs/setenv/setup.SMPI}
    [[ -r $setup ]] || fail "Spectrum MPI setup not found: $setup"
    source "$setup"
}

run_rank() {
    local threads=$1 trace=$2
    shift 2
    local rank=${OMPI_COMM_WORLD_RANK:-0} host record assigned allowed
    local range first last cpu siblings cpus= count=0
    local -a ranges
    local -A seen=()
    host=$(hostname -s)
    [[ -r $LSB_AFFINITY_HOSTFILE ]] || fail 'LSF affinity host file is unavailable.'
    record=$(sed -n "$((rank+1))p" "$LSB_AFFINITY_HOSTFILE")
    read -r assigned allowed _ <<< "$record"
    [[ ${assigned%%.*} == "$host" && -n $allowed ]] ||
        fail "Rank $rank on $host does not match the LSF affinity record: $record"
    IFS=, read -r -a ranges <<< "$allowed"
    for range in "${ranges[@]}"; do
        first=${range%-*}
        last=${range#*-}
        for ((cpu=first; cpu<=last; ++cpu)); do
            read -r siblings < "/sys/devices/system/cpu/cpu$cpu/topology/thread_siblings_list"
            [[ ${seen[$siblings]:-} ]] && continue
            seen[$siblings]=1
            cpus+="${cpus:+ }$cpu"
            count=$((count+1))
            if ((count == threads)); then break 2; fi
        done
    done
    [[ $count == "$threads" ]] || fail "Rank $rank: LSF record $allowed supplies $count physical cores, expected $threads"
    unset OMP_PLACES OMP_PROC_BIND
    export OMP_NUM_THREADS=$threads GOMP_CPU_AFFINITY=$cpus OMP_DYNAMIC=FALSE
    if [[ $trace == 1 ]]; then
        printf 'BIND host=%s rank=%s cpus=%s\n' "$host" "$rank" "${cpus// /,}"
    fi
    exec taskset -c "${cpus// /,}" "$@"
}

run_case() {
    local mode=$1 ranks=$2 threads=$3 hosts=$4 m=$5 n=$6 rep=$7
    shift 7
    local trace=0 exe=./hybrid
    [[ $rep != 1 ]] || trace=1
    [[ $mode != seq ]] || exe=./seq
    mpiexec -aff off -n "$ranks" -x LSB_AFFINITY_HOSTFILE \
        bash ./run_polus_hybrid.sh --rank "$threads" "$trace" "$exe" "$m" "$n" 1e-6 "$@" |
        awk -v mode="$mode" -v p="$ranks" -v t="$threads" -v rep="$rep" '
            /^BIND / {print}
            /^RESULT / {
                for(i=2;i<=NF;i++) {split($i,a,"="); f[a[1]]=a[2]}
                if(f["mode"]!=mode || f["threads"]!=t || (mode=="hybrid" && f["processes"]!=p)) exit 1
                print $0, "rep=" rep
                count++
            }
            END {if(count!=1) exit 1}'
}

check() {
    local ranks
    printf 'PHASE check\n'
    run_case seq 1 1 1 80 80 1 check_seq.dat
    for ranks in 1 2; do
        run_case hybrid "$ranks" 4 1 80 80 1 "check_p${ranks}_t4.dat"
        paste check_seq.dat "check_p${ranks}_t4.dat" | awk -v p="$ranks" '
            !NF {next}
            NF!=6 || $1!=$4 || $2!=$5 {bad=1; next}
            {d=$3-$6; if(d<0)d=-d; if(d>max)max=d; n++}
            END {printf "CHECK processes=%d threads=4 nodes=%d max_abs=%.3g\n",p,n,max;
                 exit (bad || n!=6561 || max>1e-8)}'
    done
}

repeat_case() {
    local mode=$1 ranks=$2 threads=$3 hosts=$4 m=$5 n=$6 repeats=$7 rep
    shift 7
    printf 'CASE mode=%s processes=%s threads=%s hosts=%s M=%s N=%s repeats=%s\n' \
        "$mode" "$ranks" "$threads" "$hosts" "$m" "$n" "$repeats"
    for ((rep=1; rep<repeats; ++rep)); do
        run_case "$mode" "$ranks" "$threads" "$hosts" "$m" "$n" "$rep"
    done
    run_case "$mode" "$ranks" "$threads" "$hosts" "$m" "$n" "$rep" "$@"
}

work_job() {
    local kind=$1 mode=$2 repeats=$3 threads=$4
    printf 'JOB id=%s host=%s allocation=%s\n' "$LSB_JOBID" "$(hostname -s)" "$LSB_MCPU_HOSTS"
    mpi_environment
    case $kind in
        baseline)
            if [[ $mode != bench ]]; then check; fi
            if [[ $mode == check ]]; then return; fi
            printf 'PHASE bench\n'
            repeat_case seq 1 1 1 400 600 "$repeats"
            repeat_case seq 1 1 1 800 1200 "$repeats"
            ;;
        both)
            repeat_case hybrid 2 "$threads" 1 400 600 "$repeats"
            repeat_case hybrid 4 "$threads" 1 800 1200 "$repeats"
            ;;
        small) repeat_case hybrid 2 "$threads" 1 400 600 "$repeats" ;;
        small_pair)
            repeat_case hybrid 2 4 1 400 600 "$repeats"
            repeat_case hybrid 2 8 1 400 600 "$repeats"
            ;;
        large_local) repeat_case hybrid 4 "$threads" 1 800 1200 "$repeats" ;;
        large) repeat_case hybrid 4 "$threads" 2 800 1200 "$repeats" solution_800x1200.dat ;;
        *) fail "Unknown job type: $kind" ;;
    esac
}

case ${1:-} in
    --rank) shift; run_rank "$@"; exit ;;
    --worker) shift; work_job "$@"; exit ;;
esac

usage() {
    cat <<'EOF'
Usage: bash run_polus_hybrid.sh [all|check|bench] [--wait|--dry-run]
  all    Build, check 80x80 and run all rows of table 3 (default).
  check  Check 80x80 against the sequential solution.
  bench  Run table 3 with a sequential baseline on each grid.
  --wait     Wait for jobs and print the results.
  --dry-run  Show the generated LSF files without building or submitting.
Environment: REPEATS=10 QUEUE=short WTIME=00:12 NODE=polus-c4-ib
             NODES32="polus-c4-ib polus-c2-ib polus-c3-ib"
             CXX=g++ MPICXX=mpicxx
EOF
}

mode=all
case ${1:-} in all|check|bench) mode=$1; shift ;; esac
option=${1:-}
case $option in -h|--help) usage; exit 0 ;; ''|--wait|--dry-run) ;; *) usage >&2; exit 1 ;; esac
[[ $# -le 1 ]] || fail 'Too many arguments. Use --help.'
repeats=${REPEATS:-10}
queue=${QUEUE:-short}
wtime=${WTIME:-00:12}
node=${NODE:-polus-c4-ib}
nodes32=${NODES32:-polus-c4-ib polus-c2-ib polus-c3-ib}
[[ $repeats =~ ^[1-9][0-9]*$ ]] || fail 'REPEATS must be a positive integer.'
[[ $queue =~ ^[[:alnum:]_-]+$ && $wtime =~ ^[0-9]+:[0-5][0-9]$ ]] || fail 'Invalid QUEUE or WTIME.'
[[ $node =~ ^[[:alnum:]._-]+$ && $nodes32 =~ ^[[:alnum:]._-]+(\ [[:alnum:]._-]+)+$ ]] || fail 'Invalid NODE or NODES32.'
project=$(cd "$(dirname "$0")" && pwd)
for source in main_hybrid.cpp main.cpp problem.h; do
    [[ -f $project/$source ]] || fail "Missing source: $project/$source"
done

if [[ $option == --dry-run ]]; then
    run_dir=$(mktemp -d "${TMPDIR:-/tmp}/hybrid-dry.XXXXXXXX")
else
    command -v bsub >/dev/null || fail 'Run this script on the Polus frontend (bsub is unavailable).'
    if [[ $option == --wait ]]; then command -v bjobs >/dev/null || fail 'bjobs is unavailable.'; fi
    mpi_environment
    run_dir=$(mktemp -d "$project/hybrid-run.XXXXXXXX")
    cp "$project/run_polus_hybrid.sh" "$run_dir/"
    "${CXX:-g++}" -O3 -std=c++11 -Wall -Wextra "$project/main.cpp" -o "$run_dir/seq"
    OMPI_CXX="${CXX:-g++}" "${MPICXX:-mpicxx}" -O3 -std=c++11 -Wall -Wextra -fopenmp \
        -mcpu=power8 -fno-signed-zeros -fno-trapping-math -fassociative-math \
        "$project/main_hybrid.cpp" -o "$run_dir/hybrid"
fi
printf 'RUN_DIR %s\n' "$run_dir"
cd "$run_dir"

submit() {
    local name=$1 ranks=$2 threads=$3 hosts=$4 placement=$5 kind=$6 dependency=$7
    local reply cores="core($threads,same=socket)"
    if [[ $kind == small_pair || ( $kind == large_local && $threads == 2 ) ]]; then
        cores+=":distribute=balance"
    fi
    {
        printf '#!/bin/bash\n#BSUB -J %s\n#BSUB -q %s\n#BSUB -W %s\n' "$name" "$queue" "$wtime"
        printf '#BSUB -n %s\n#BSUB -m "%s"\n#BSUB -R "%s affinity[%s]"\n' "$ranks" "$hosts" "$placement" "$cores"
        printf '#BSUB -oo %s.%%J.out\n#BSUB -eo %s.%%J.err\n' "$name" "$name"
        if [[ -n $dependency ]]; then printf '#BSUB -w "ended(%s)"\n' "$dependency"; fi
        printf '\nset -e\ncd %q\nexec bash ./run_polus_hybrid.sh --worker %q %q %q %q\n' "$run_dir" "$kind" "$mode" "$repeats" "$threads"
    } > "$name.lsf"
    if [[ $option == --dry-run ]]; then
        cat "$name.lsf"
        job=DRY_RUN
        return
    fi
    reply=$(bsub < "$name.lsf") || fail "Submission failed for $name.lsf."
    printf '%s\n' "$reply"
    job=$(awk '/Job <[0-9]+> is submitted/ {sub(/.*Job </, ""); sub(/>.*/, ""); print; exit}' <<< "$reply")
    [[ $job =~ ^[0-9]+$ ]] || fail "No job ID found for $name.lsf."
    printf '%s\t%s\n' "$job" "$name" >> jobs.tsv
}

submit v18_hybrid_base 2 4 "$node" 'span[hosts=1]' baseline ''
if [[ $mode != check ]]; then
    submit v18_hybrid_t1 4 1 "$node" 'span[hosts=1]' both "$job"
    submit v18_hybrid_t2_small 2 2 "$node" 'span[hosts=1]' small "$job"
    submit v18_hybrid_t2_large 4 2 "$node" 'span[hosts=1]' large_local "$job"
    submit v18_hybrid_t4_large 4 4 "$node" 'span[hosts=1]' large_local "$job"
    submit v18_hybrid_t4_t8_small 2 8 "$node" 'span[hosts=1]' small_pair "$job"
    submit v18_hybrid_t8_large 4 8 "$nodes32" 'span[ptile=2]' large "$job"
fi

if [[ $option == --wait ]]; then
    while read -r id name; do
        last=
        while :; do
            status=$(bjobs -a -noheader -o stat "$id" | awk 'NF {print $1; exit}')
            if [[ $status != "$last" ]]; then printf 'STATUS %s %s\n' "$id" "$status"; last=$status; fi
            case $status in
                DONE|EXIT|ZOMBI) break ;;
                PEND|RUN|WAIT|PSUSP|USUSP|SSUSP|UNKWN) sleep 12 ;;
                *) fail "Unknown status of job $id: $status" ;;
            esac
        done
        out=$name.$id.out err=$name.$id.err
        for ((attempt=0; attempt<10; ++attempt)); do
            [[ -s $out ]] && break
            sleep 2
        done
        if [[ -s $out ]]; then awk '/^(JOB|PHASE|CASE|RESULT|CHECK|BIND) /' "$out"; fi
        if [[ $status != DONE ]]; then
            if [[ -s $err ]]; then tail -30 "$err" >&2; fi
            fail "Job $id failed. See $run_dir."
        fi
    done < jobs.tsv
fi
