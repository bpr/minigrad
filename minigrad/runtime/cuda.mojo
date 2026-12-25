"""An NVIDIA GPU, through the driver's own interface
(`minigrad.runtime.cuda`).

`cuda()` opens `libcuda.so.1`, which comes with the driver, the first
time a tensor is put on the GPU; a program that never does so needs
neither. No CUDA toolkit and no MAX.

The driver ties its state to a thread: use it from the thread that called
`cuda()` first, the one that builds the tensors.
"""

from std.ffi import _Global, OwnedDLHandle
from std.os import abort, getenv

from minigrad.graph import BytePtr

comptime MIB = 1 << 20

comptime CUDA_POOL_BYTES = 2048 * MIB
"""Freed GPU memory kept for reuse before it goes back to the driver."""

comptime CUDA_RESERVE_BYTES = 512 * MIB
"""GPU memory always left to other programs: the card may be driving the
display."""

comptime CUDA_SHARE_PERCENT = 75
"""How much of the GPU memory that is free when it is opened a program may
hold, unless `MINIGRAD_CUDA_MEMORY` says otherwise."""

comptime _OUT_OF_MEMORY = Int32(2)


struct Cuda(Movable):
    """The first GPU: its memory, and kernels compiled from PTX."""

    var lib: OwnedDLHandle
    var pool: Dict[Int, List[UInt64]]
    """Freed allocations by size, reused by `alloc`."""
    var pool_bytes: Int
    var allocated: Int
    """Bytes held from the driver, those in `pool` included."""
    var allocated_peak: Int
    """The most `allocated` has been."""
    var limit: Int
    """The most bytes to hold: the environment variable
    `MINIGRAD_CUDA_MEMORY`, in MiB, or `CUDA_SHARE_PERCENT` of what was free
    at first."""
    var processors: Int
    """The number of processors, each of which runs a few blocks."""
    var bad_index: UInt64
    """The address of 16 bytes where kernels note an index out of range: 1
    plus the size of its dimension, then the index. Zero if there is none
    yet; the address is 0 until a kernel needs it."""
    var indexed: Bool
    """Whether a kernel that computes indices was started since they were
    last checked."""

    def __init__(out self) raises:
        """Opens the driver and makes a context on the first GPU.

        Raises:
            If there is no driver or no GPU.
        """
        try:
            self.lib = OwnedDLHandle("libcuda.so.1")
        except:
            raise Error("no NVIDIA driver: cannot open libcuda.so.1")
        self.pool = Dict[Int, List[UInt64]]()
        self.pool_bytes = 0
        self.allocated = 0
        self.allocated_peak = 0
        self.limit = 0
        self.processors = 1
        self.bad_index = 0
        self.indexed = False
        self._check(self.lib.call["cuInit", Int32](UInt32(0)), "cuInit")
        var device = List[Int32](length=1, fill=0)
        self._check(
            self.lib.call["cuDeviceGet", Int32](device.unsafe_ptr(), Int32(0)),
            "cuDeviceGet",
        )
        var context = List[UInt64](length=1, fill=0)
        self._check(
            self.lib.call["cuDevicePrimaryCtxRetain", Int32](
                context.unsafe_ptr(), device[0]
            ),
            "cuDevicePrimaryCtxRetain",
        )
        self._check(
            self.lib.call["cuCtxSetCurrent", Int32](context[0]),
            "cuCtxSetCurrent",
        )
        var count = List[Int32](length=1, fill=0)
        self._check(
            self.lib.call["cuDeviceGetAttribute", Int32](
                count.unsafe_ptr(), Int32(16), device[0]
            ),
            "cuDeviceGetAttribute",
        )
        self.processors = Int(count[0])
        var mib = getenv("MINIGRAD_CUDA_MEMORY")
        if mib:
            self.limit = atol(mib) * MIB
        else:
            self.limit = self.free_memory() // 100 * CUDA_SHARE_PERCENT

    def _check(self, code: Int32, what: String) raises:
        if code == 0:
            return
        if code == 100:
            raise Error("no NVIDIA GPU: the driver found no device")
        raise Error(t"{what} failed with CUDA error {code}")

    # ---- memory

    def free_memory(self) raises -> Int:
        """The bytes of GPU memory no program holds."""
        var sizes = List[Int](length=2, fill=0)
        var p = Int(sizes.unsafe_ptr())
        self._check(
            self.lib.call["cuMemGetInfo_v2", Int32](p, p + 8), "cuMemGetInfo"
        )
        var free = sizes[0]
        _ = sizes^  # reached only through its address
        return free

    def alloc(mut self, size: Int) raises -> UInt64:
        """Allocates `size` bytes of uninitialized GPU memory.

        Returns:
            Its address, which only the GPU can read.

        Raises:
            If there is not enough memory, even after giving back what
            the pool holds.
        """
        if size in self.pool and len(self.pool[size]) > 0:
            self.pool_bytes -= size
            return self.pool[size].pop()
        for attempt in range(2):
            var room = self.allocated + size <= self.limit and (
                self.free_memory() - size >= CUDA_RESERVE_BYTES
            )
            if room:
                var address = List[UInt64](length=1, fill=0)
                var code = self.lib.call["cuMemAlloc_v2", Int32](
                    address.unsafe_ptr(), UInt64(size)
                )
                if code == 0:
                    self.allocated += size
                    self.allocated_peak = max(
                        self.allocated_peak, self.allocated
                    )
                    return address[0]
                if code != _OUT_OF_MEMORY:
                    self._check(code, "cuMemAlloc")
            if attempt == 0:
                self.empty_pool()
        raise Error(
            t"out of GPU memory: {size // MIB} MiB asked for,"
            t" {self.allocated // MIB} MiB in use by this program, which may"
            t" hold {self.limit // MIB} (set by MINIGRAD_CUDA_MEMORY),"
            t" {self.free_memory() // MIB} MiB free, of which"
            t" {CUDA_RESERVE_BYTES // MIB} are kept for other programs"
        )

    def free(mut self, address: UInt64, size: Int) raises:
        """Takes back memory from `alloc(size)`, for reuse or for the
        driver."""
        if self.pool_bytes + size > CUDA_POOL_BYTES:
            self._release(address, size)
            return
        if size not in self.pool:
            self.pool[size] = List[UInt64]()
        self.pool[size].append(address)
        self.pool_bytes += size

    def empty_pool(mut self) raises:
        """Gives the pool's memory back to the driver."""
        var pool = self.pool^
        self.pool = Dict[Int, List[UInt64]]()
        self.pool_bytes = 0
        for entry in pool.items():
            for address in entry.value:
                self._release(address, entry.key)

    def _release(mut self, address: UInt64, size: Int) raises:
        self._check(self.lib.call["cuMemFree_v2", Int32](address), "cuMemFree")
        self.allocated -= size

    def upload(self, dst: UInt64, src: BytePtr, count: Int) raises:
        """Copies `count` bytes from the CPU's memory to the GPU's."""
        if count == 0:
            return
        self._check(
            self.lib.call["cuMemcpyHtoD_v2", Int32](
                dst, Int(src), UInt64(count)
            ),
            "cuMemcpyHtoD",
        )

    def download(mut self, dst: BytePtr, src: UInt64, count: Int) raises:
        """Copies `count` bytes from the GPU's memory to the CPU's, after
        the work already started there.

        Args:
            dst: The memory to fill, on the CPU.
            src: The address to read, on the GPU.
            count: The number of bytes.

        Raises:
            If the driver refuses, or a kernel started since the last
            download met an index out of range.
        """
        if count == 0:
            return
        self._download(Int(dst), src, count)
        self._check_indices()

    def _download(self, dst: Int, src: UInt64, count: Int) raises:
        self._check(
            self.lib.call["cuMemcpyDtoH_v2", Int32](dst, src, UInt64(count)),
            "cuMemcpyDtoH",
        )

    def copy(self, dst: UInt64, src: UInt64, count: Int) raises:
        """Copies `count` bytes within the GPU's memory."""
        if count == 0:
            return
        self._check(
            self.lib.call["cuMemcpyDtoD_v2", Int32](dst, src, UInt64(count)),
            "cuMemcpyDtoD",
        )

    def clear(self, dst: UInt64, count: Int) raises:
        """Fills GPU memory with zeros, after the work already started
        there.

        Args:
            dst: The address of the memory.
            count: The number of bytes.

        Raises:
            If the driver refuses.
        """
        if count == 0:
            return
        self._check(
            self.lib.call["cuMemsetD8_v2", Int32](dst, UInt8(0), UInt64(count)),
            "cuMemsetD8",
        )

    # ---- indices out of range

    def index_note(mut self) raises -> UInt64:
        """Prepares to start a kernel that computes indices. A kernel cannot
        raise: it notes the first index out of range, and the next
        `download` raises.

        Returns:
            The address for the note, an argument of such a kernel.

        Raises:
            If there is no memory for it.
        """
        if self.bad_index == 0:
            var address = self.alloc(16)
            self.clear(address, 16)
            self.bad_index = address
        self.indexed = True
        return self.bad_index

    def _check_indices(mut self) raises:
        """Raises an error if a kernel noted an index out of range, and
        forgets it, so that the GPU can still be used."""
        if not self.indexed:
            return
        self.indexed = False
        var note = List[Int](length=2, fill=0)
        self._download(Int(note.unsafe_ptr()), self.bad_index, 16)
        var limit = note[0] - 1
        var index = note[1]
        _ = note^  # filled only through its address
        if limit < 0:
            return
        self.clear(self.bad_index, 16)
        raise Error(
            t"index {index} out of range for a dimension of size {limit}, in"
            t" a kernel the GPU ran since a result was last read"
        )

    # ---- kernels

    def compile(
        self, var ptx: String, names: List[String]
    ) raises -> List[UInt64]:
        """Has the driver compile a program, which stays loaded.

        Args:
            ptx: The program, in PTX.
            names: The entry points to return.

        Returns:
            A handle for `launch` for each.
        """
        var module = List[UInt64](length=1, fill=0)
        self._check(
            self.lib.call["cuModuleLoadData", Int32](
                module.unsafe_ptr(), ptx.as_c_string_span().ptr()
            ),
            "cuModuleLoadData",
        )
        var functions = List[UInt64]()
        for i in range(len(names)):
            var name = names[i]
            var function = List[UInt64](length=1, fill=0)
            self._check(
                self.lib.call["cuModuleGetFunction", Int32](
                    function.unsafe_ptr(),
                    module[0],
                    name.as_c_string_span().ptr(),
                ),
                "cuModuleGetFunction",
            )
            functions.append(function[0])
        return functions^

    def launch(
        self, function: UInt64, blocks: Int, threads: Int, args: List[UInt64]
    ) raises:
        """Starts a kernel and returns at once. Kernels run in the order
        they were started.

        Args:
            function: A kernel from `compile`.
            blocks: The number of thread blocks.
            threads: The threads in each.
            args: The arguments, each declared in the kernel as 64 bits.
        """
        var addresses = List[Int](capacity=len(args))
        for i in range(len(args)):
            addresses.append(Int(args.unsafe_ptr()) + 8 * i)
        self._check(
            self.lib.call["cuLaunchKernel", Int32](
                function,
                UInt32(blocks),
                UInt32(1),
                UInt32(1),
                UInt32(threads),
                UInt32(1),
                UInt32(1),
                UInt32(0),
                Int(0),
                addresses.unsafe_ptr(),
                Int(0),
            ),
            "cuLaunchKernel",
        )
        _ = addresses^

    def wait(self) raises:
        """Waits for every kernel started. Errors inside kernels, such as
        a bad address, are raised here."""
        self._check(self.lib.call["cuCtxSynchronize", Int32](), "a kernel")


struct _CudaState(Movable):
    """The GPU, or why there is none."""

    var gpu: Optional[Cuda]
    var error: String

    def __init__(out self):
        self.gpu = None
        self.error = String("")
        try:
            self.gpu = Cuda()
        except e:
            self.error = String(e)


def _init_cuda() -> _CudaState:
    return _CudaState()


comptime _CUDA = _Global["minigrad_cuda", _init_cuda]


def cuda() raises -> Pointer[Cuda, MutUntrackedOrigin]:
    """The process-wide GPU, opened on the first call.

    Raises:
        If this machine has no usable NVIDIA GPU.
    """
    var state = _CUDA.get_or_create_ptr()
    if not state[].gpu:
        raise Error(state[].error)
    return Pointer[Cuda, MutUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=state[].gpu.value()))
    )
