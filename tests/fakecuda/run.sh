#!/bin/bash
# Runs the GPU tests without a GPU: fake.cpp stands in for NVIDIA's driver,
# and runs the kernels' PTX on the CPU. From the repository root:
#   pixi run test-gpu [FILES]     (default: the files that use the GPU)
# Needs Linux, and g++ 13 or newer. Each file runs twice, at the same time:
# - pages: with memory in pages, as on a GPU;
# - exact: every tensor has an allocation of its own, and the driver checks
#   every access against its bounds.
# What a run printed is in build/fakecuda/NAME.MODE.
cd "$(dirname "$0")/../.." || exit 1
files=("$@")
if [ ${#files[@]} -eq 0 ]; then
    files=(tests/test_autocast.mojo tests/test_device.mojo
        tests/test_gpu_kernels.mojo)
fi
out=$PWD/build/fakecuda
mkdir -p "$out"
g++ -std=c++20 -O2 -march=native -fopenmp -shared -fPIC \
    -o "$out/libcuda.so.1" tests/fakecuda/fake.cpp || exit 1

# Half the processors for each program, as the long ones outlive the others;
# idle threads sleep, or they would take the processors from the rest
threads=$(($(nproc) / 2))
export OMP_NUM_THREADS=$((threads > 0 ? threads : 1)) OMP_WAIT_POLICY=passive

# run NAME MODE: fails if a test fails, and also if none reached the driver,
# as tests skip themselves when they find no GPU
run() {
    local log=$out/$1.$2 status=0
    [ "$2" = exact ] && export FAKE_CUDA_EXACT=1
    # Should the stand-in not load, a real GPU must stay out of it
    LD_LIBRARY_PATH=$out CUDA_VISIBLE_DEVICES=-1 FAKE_CUDA_STATS=1 \
        timeout 1500 "$out/$1" > "$log" 2>&1 || status=1
    if grep -q "^skipped:" "$log" ||
        ! grep -q "^fakecuda: [1-9][0-9]* launches" "$log"; then
        echo "no GPU kernel ran, or tests were skipped" >> "$log"
        status=1
    fi
    echo "== $1, $2: $([ $status = 0 ] && echo passed || echo FAILED)"
    if [ $status = 0 ]; then
        grep -E "^Summary|^fakecuda:" "$log"
    else
        cat "$log"
    fi
    return $status
}

names=()
builds=()
for f in "${files[@]}"; do
    name=$(basename "$f" .mojo)
    names+=("$name")
    mojo build -I . -I tests -o "$out/$name" "$f" & builds+=($!)
done
for b in "${builds[@]}"; do wait "$b" || exit 1; done

runs=()
for name in "${names[@]}"; do
    for mode in pages exact; do
        run "$name" "$mode" & runs+=($!)
    done
done
status=0
for r in "${runs[@]}"; do wait "$r" || status=1; done
exit $status
