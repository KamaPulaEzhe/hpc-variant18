#!/bin/bash
set -eo pipefail
export LC_ALL=C

fail() { printf '%s\n' "$*" >&2; exit 1; }

mpi_environment() {
    source /polusfs/setenv/setup.SMPI
}

# Expand the logical CPU numbers of one LSF affinity entry.
expand_cpus() {
    local -a ranges
    local range first last cpu
    IFS=, read -r -a ranges <<< "$1"
    for range in "${ranges[@]}"; do
        first="${range%-*}"
        last="${range#*-}"
        for ((cpu=first; cpu<=last; ++cpu)); do printf '%s\n' "$cpu"; done
    done
}

rank_run() {
    local threads=$1
    shift
    local rank="${OMPI_COMM_WORLD_RANK:-0}" host allowed cpus
    read -r host allowed _ < <(sed -n "$((rank+1))p" "$LSB_AFFINITY_HOSTFILE")
    [[ "${host%%.*}" == "$(hostname -s)" ]] || fail "Rank $rank is on an unexpected host: $host"
    cpus=$(expand_cpus "$allowed" | awk -v t="$threads" 'NR<=t {printf "%s%s",NR==1?"":",",$1} END {if(NR<t) exit 1}')
    unset OMP_PLACES OMP_PROC_BIND
    export OMP_DYNAMIC=FALSE OMP_NUM_THREADS="$threads" GOMP_CPU_AFFINITY="${cpus//,/ }"
    exec taskset -c "$cpus" "$@"
}

check_solution() {
    local m=$1 n=$2 p
    unset HPC_STEPS
    ./gpu_seq "$m" "$n" 1e-6 check_seq.dat
    for p in 1 2; do
        mpiexec -aff off -n "$p" -x CUDA_VISIBLE_DEVICES -x LSB_AFFINITY_HOSTFILE \
            bash ./run_polus_gpu.sh --rank 1 ./main_gpu "$m" "$n" 1e-6 "check_gpu$p.dat"
        paste check_seq.dat "check_gpu$p.dat" | awk -v p="$p" -v m="$m" -v n="$n" '
            !NF {next}
            NF!=6 || $1!=$4 || $2!=$5 {bad=1; next}
            {d=$3-$6; if(d<0)d=-d; if(d>max)max=d; count++}
            END {printf "CHECK M=%d N=%d ranks=%d nodes=%d max_abs=%.9g\n",m,n,p,count,max;
                 exit(bad || count!=(m+1)*(n+1) || max>1e-8)}'
    done
}

benchmark() {
    local test_grids=$1 repeats=$2 steps=$3 scope=$4
    local m n devices grid grid_steps rep mode ranks t
    local -a modes command
    local TIMEFORMAT='JOBTIME wall=%3R'
    [[ -r $LSB_AFFINITY_HOSTFILE ]] || fail 'Missing LSF CPU affinity file.'
    local primary_cpus smt
    if [[ $scope != bench-gpu ]]; then
        primary_cpus=$(awk 'NF>=2{split($2,a,/[,-]/);printf "%s%s",NR==1?"":",",a[1]}' "$LSB_AFFINITY_HOSTFILE")
        [[ $(awk 'END {print NR}' "$LSB_AFFINITY_HOSTFILE") == 20 ]] || fail 'The CPU benchmark needs 20 physical cores.'
        smt=$(awk 'NF>=2 {print $2}' "$LSB_AFFINITY_HOSTFILE" |
            while read -r ids; do expand_cpus "$ids" | wc -l; done | sort -n | head -1)
        smt=$((smt < 8 ? smt : 8))
        ((smt > 0)) || fail 'Could not detect available hardware threads.'
        printf 'BIND omp=%s hybrid_threads_per_rank=%s\n' "$primary_cpus" "$smt"
    fi
    export MPI_PROFILE=1
    export OMP_DYNAMIC=FALSE
    unset OMP_PLACES OMP_PROC_BIND
    for grid in $test_grids; do
        IFS=x read -r m n devices grid_steps <<< "$grid"
        export HPC_STEPS="${grid_steps:-$steps}"
        modes=()
        if [[ $scope != bench-cpu ]]; then
            if [[ "$devices" == 1 ]]; then modes+=(gpu1); fi
            modes+=(gpu2)
        fi
        if [[ $scope != bench-gpu ]]; then modes+=(seq mpi omp hybrid); fi
        for rep in $(seq 1 "$repeats"); do
            for mode in "${modes[@]}"; do
                ranks=1
                t=1
                case "$mode" in
                    seq) command=(taskset -c "${primary_cpus%%,*}" ./gpu_seq "$m" "$n");;
                    omp) t=20
                         command=(env GOMP_CPU_AFFINITY="${primary_cpus//,/ }" taskset -c "$primary_cpus" ./gpu_omp "$m" "$n" "$t");;
                    mpi) ranks=20
                         command=(mpiexec -aff off -n 20 -x LSB_AFFINITY_HOSTFILE -x HPC_STEPS -x MPI_PROFILE
                             bash ./run_polus_gpu.sh --rank 1 ./gpu_mpi "$m" "$n");;
                    hybrid) ranks=20
                            t=$smt
                            command=(mpiexec -aff off -n 20 -x LSB_AFFINITY_HOSTFILE -x HPC_STEPS
                                bash ./run_polus_gpu.sh --rank "$smt" ./gpu_hybrid "$m" "$n");;
                    gpu1|gpu2) ranks="${mode#gpu}"
                               command=(mpiexec -aff off -n "$ranks" -x LSB_AFFINITY_HOSTFILE -x HPC_STEPS -x CUDA_VISIBLE_DEVICES
                                   bash ./run_polus_gpu.sh --rank 1 ./main_gpu "$m" "$n");;
                esac
                printf 'RUN mode=%s ranks=%s threads=%s M=%s N=%s steps=%s rep=%s\n' \
                    "$mode" "$ranks" "$t" "$m" "$n" "$HPC_STEPS" "$rep"
                { time "${command[@]}" 2>&3; } 3>&2 2>runtime.txt
                cat runtime.txt
            done
        done
    done
}

case "${1:-}" in
    --rank) shift; rank_run "$@"; exit;;
    --worker)
        shift
        mpi_environment
        printf 'JOB id=%s host=%s GPUs=%s\n' "$LSB_JOBID" "$(hostname -s)" "${CUDA_VISIBLE_DEVICES:-unset}"
        if [[ $1 != bench-cpu ]]; then
            nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits
        fi
        if [[ $1 == check ]]; then
            check_solution 80 80
            check_solution 800 1200
        else
            benchmark "$2" "$3" "$4" "$1"
        fi
        exit;;
esac

usage() {
    cat <<'EOF'
Usage: bash run_polus_gpu.sh [check|bench|bench-cpu|bench-gpu] [--wait|--dry-run]
NODE="polus-c3-ib polus-c4-ib" REPEATS=3 STEPS=18 WTIME=00:27 ARCH=sm_60 HOST_COMP=mpicc
Use NODE=polus-c2-ib for a separate bench-cpu on the CPU node.
GRIDS="18000x18560x1 25440x26240x2x10"
Grid format: MxNxMIN_GPU[xSTEPS]. MIN_GPU=1 runs on both 1 and 2 GPUs.
The optional fourth field overrides STEPS for that grid.
EOF
}

mode="${1:-check}"
option="${2:-}"
case "$mode" in check|bench|bench-cpu|bench-gpu) ;; -h|--help) usage; exit;; *) usage >&2; exit 1;; esac
case "$option" in ''|--wait|--dry-run) ;; *) usage >&2; exit 1;; esac
[[ $# -le 2 ]] || fail 'Too many arguments.'
node="${NODE:-polus-c3-ib polus-c4-ib}"
repeats="${REPEATS:-3}"
steps="${STEPS:-18}"
wtime="${WTIME:-00:27}"
grids="${GRIDS:-18000x18560x1 25440x26240x2x10}"
for grid in $grids; do [[ $grid =~ ^[0-9]+x[0-9]+x[12](x[1-9][0-9]*)?$ ]] || fail "Invalid grid: $grid"; done
[[ -n "$grids" && $repeats =~ ^[1-9][0-9]*$ && $steps =~ ^[1-9][0-9]*$ && $wtime =~ ^[0-9]+:[0-5][0-9]$ ]] ||
    fail 'Invalid GRIDS, REPEATS, STEPS or WTIME.'
[[ $node =~ ^[[:alnum:]._-]+(\ [[:alnum:]._-]+)*$ ]] || fail 'Invalid NODE.'
ranks=20
exclusive='#BSUB -x'
targets=(all cpu)
binaries=(main_gpu gpu_seq gpu_omp gpu_mpi gpu_hybrid)
if [[ $mode == check || $mode == bench-gpu ]]; then ranks=2; exclusive=; fi
case "$mode" in
    bench-cpu) targets=(cpu); binaries=(gpu_seq gpu_omp gpu_mpi gpu_hybrid);;
    bench-gpu) targets=(all); binaries=(main_gpu);;
esac
project=$(cd "$(dirname "$0")" && pwd)
cd "$project"
if [[ $option == --dry-run ]]; then
    run_dir=$(mktemp -d "${TMPDIR:-/tmp}/polus-gpu-dry.XXXXXXXX")
else
    command -v bsub >/dev/null || fail 'Submit from the Polus frontend.'
    mpi_environment
    make ARCH="${ARCH:-sm_60}" HOST_COMP="${HOST_COMP:-mpicc}" "${targets[@]}"
    run_dir=$(mktemp -d "$project/gpu-run.XXXXXXXX")
    for file in "${binaries[@]}" run_polus_gpu.sh; do cp "$file" "$run_dir/"; done
fi
script="$run_dir/gpu.lsf"
{
    printf '#!/bin/bash\n#BSUB -q short\n#BSUB -J v18_gpu_%s\n#BSUB -m "%s"\n#BSUB -n %s\n#BSUB -W %s\n' \
        "$mode" "$node" "$ranks" "$wtime"
    if [[ -n "$exclusive" ]]; then printf '%s\n' "$exclusive"; fi
    printf '#BSUB -R "span[hosts=1] affinity[core(1)]"\n'
    if [[ $mode != bench-cpu ]]; then printf '#BSUB -gpu "num=2:mode=exclusive_process"\n'; fi
    printf '#BSUB -oo gpu.%%J.out\n#BSUB -eo gpu.%%J.err\n'
    printf '\nset -e\ncd %q\nexec bash run_polus_gpu.sh --worker %q %q %q %q\n' \
        "$run_dir" "$mode" "$grids" "$repeats" "$steps"
} > "$script"
printf 'RUN_DIR %s\n' "$run_dir"
if [[ $option == --dry-run ]]; then cat "$script"; exit; fi
cd "$run_dir"
reply=$(bsub < "$script")
printf '%s\n' "$reply"
job=$(awk '/Job <[0-9]+> is submitted/ {sub(/.*Job </,""); sub(/>.*/,"");print;exit}' <<< "$reply")
[[ $job =~ ^[0-9]+$ ]] || fail 'Could not find the LSF job number.'
printf '%s\n' "$job" > job.id
if [[ $option != --wait ]]; then exit; fi

last=
while :; do
    stat=$(bjobs -a -noheader -o stat "$job" | awk 'NF{print $1;exit}')
    if [[ $stat != "$last" ]]; then printf 'STATUS %s %s\n' "$job" "$stat"; last=$stat; fi
    case $stat in DONE|EXIT|ZOMBI) break;; PEND|RUN|WAIT|PSUSP|USUSP|SSUSP|UNKWN) sleep 12;; *) fail "Unknown status: $stat";; esac
done
for ((attempt=0;attempt<10;++attempt)); do [[ ! -s gpu.$job.out ]] || break; sleep 2; done
grep -E '^(JOB|BIND|RUN|DEVICE|RESULT|PROFILE|TOTAL|CHECK|JOBTIME) ' "gpu.$job.out" || true
if [[ -s gpu.$job.err ]]; then tail -30 "gpu.$job.err" >&2; fi
[[ $stat == DONE ]]
