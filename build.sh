#!/bin/bash
set -euo pipefail

CXX=${CXX:-g++}
CXXFLAGS=${CXXFLAGS:-"-O3 -std=c++11 -Wall -Wextra"}
OMPFLAGS=${OMPFLAGS:-"-fopenmp"}

SEQ_SRC=${SEQ_SRC:-main.cpp}
OMP_SRC=${OMP_SRC:-main_omp.cpp}
HEADER=${HEADER:-problem.h}
SEQ_BIN=${SEQ_BIN:-main}
OMP_BIN=${OMP_BIN:-main_omp}

cd "$(dirname "$0")"

for f in "$SEQ_SRC" "$OMP_SRC" "$HEADER"; do
    [[ -f $f ]] || { echo "Ошибка: нет файла $f в $(pwd)" >&2; exit 1; }
done
command -v "$CXX" >/dev/null || { echo "Ошибка: компилятор $CXX не найден" >&2; exit 1; }

echo "Компилятор: $CXX ($("$CXX" --version 2>/dev/null | head -n1))"

echo "[seq] $CXX $CXXFLAGS -o $SEQ_BIN $SEQ_SRC"
$CXX $CXXFLAGS -o "$SEQ_BIN" "$SEQ_SRC"

echo "[omp] $CXX $CXXFLAGS $OMPFLAGS -o $OMP_BIN $OMP_SRC"
$CXX $CXXFLAGS $OMPFLAGS -o "$OMP_BIN" "$OMP_SRC"

echo "Собрано:"
ls -l "$SEQ_BIN" "$OMP_BIN"
