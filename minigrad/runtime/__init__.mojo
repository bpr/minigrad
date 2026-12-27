"""How kernels run (`minigrad.runtime`).

`kernel` lowers what the scheduler fused to plans and runs them on the CPU,
with the loops of `blockops`, the matrix products of `gemm`, and the threads
of `pool`. `gpu` runs the same plans on an NVIDIA GPU: `ptx`, `contraction`,
and `dense` write kernels for it, `cuda` talks to its driver, and `arena`
decides where its memory goes. Programs use `minigrad.tensor` instead.
"""
