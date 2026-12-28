"""An NVIDIA GPU, through the driver's own interface
(`minigrad.runtime.cuda`).

`cuda()` opens `libcuda.so.1`, which comes with the driver, the first
time a tensor is put on the GPU; a program that never does so needs
neither. No CUDA toolkit and no MAX.

The driver ties its state to a thread: use it from the thread that called
`cuda()` first, the one that builds the tensors.
"""

from std.ffi import OwnedDLHandle, _Global
from std.os import abort, getenv

from minigrad.errors import TensorError
from minigrad.graph import BytePtr
from minigrad.runtime.arena import Arena


comptime MIB = 1 << 20
"""The bytes in a mebibyte."""

comptime CUDA_PAGE_BYTES = 2 * MIB
"""The memory requested from the driver at a time. It allows no less."""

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
    """`libcuda.so.1`, whose functions are the driver's interface."""
    var arena: Arena
    """Where each allocation is, counted from `base`."""
    var base: UInt64
    """The first of the addresses reserved for allocations. Zero if the
    driver cannot move pages: then each allocation is the driver's own."""
    var pages_moved: Int
    """How many pages were taken from where they were idle to where one was
    missing. The program waits for the GPU each time it moves some."""
    var allocated: Int
    """Bytes held from the driver, including what no tensor uses now."""
    var allocated_peak: Int
    """The most `allocated` has been."""
    var limit: Int
    """The most bytes to hold: the environment variable
    `MINIGRAD_CUDA_MEMORY`, in MiB, or `CUDA_SHARE_PERCENT` of what was free
    at first."""
    var processors: Int
    """The number of processors, each of which runs a few blocks."""
    var architecture: Int
    """What its processors can do, as in PTX's targets: 80 for `sm_80`."""
    var bad_index: UInt64
    """The address of 16 bytes where kernels note an index out of range: 1
    plus the size of its dimension, then the index. Zero if there is none
    yet; the address is 0 until a kernel needs it."""
    var indexed: Bool
    """Whether a kernel that computes indices was started since they were
    last checked."""

    def __init__(out self) raises TensorError:
        """Opens the driver and makes a context on the first GPU.

        Raises:
            TensorError: If there is no driver or no GPU, if the driver refuses,
                or if `MINIGRAD_CUDA_MEMORY` is set and is not an integer.
        """
        try:
            self.lib = OwnedDLHandle("libcuda.so.1")
        except:
            raise TensorError(
                .device, "no NVIDIA driver: cannot open libcuda.so.1"
            )
        self.arena = Arena(0, CUDA_PAGE_BYTES)
        self.base = 0
        self.pages_moved = 0
        self.allocated = 0
        self.allocated_peak = 0
        self.limit = 0
        self.processors = 1
        self.architecture = 0
        self.bad_index = 0
        self.indexed = False
        self._check(self.lib.call["cuInit", Int32](UInt32(0)), "cuInit")
        # SAFETY: `device` and `context` have the one element that each call
        # writes, and are read after it.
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
        self.processors = self._attribute(16, device[0])
        self.architecture = 10 * self._attribute(
            75, device[0]
        ) + self._attribute(76, device[0])
        if self._attribute(102, device[0]) != 0:
            self._reserve()
        var mib = getenv("MINIGRAD_CUDA_MEMORY")
        if mib:
            try:
                self.limit = atol(mib) * MIB
            except e:
                raise TensorError(.value, t"MINIGRAD_CUDA_MEMORY: {e}")
        else:
            self.limit = self.free_memory() // 100 * CUDA_SHARE_PERCENT

    def _check(self, code: Int32, what: String) raises TensorError:
        if code == 0:
            return
        if code == 100:
            raise TensorError(
                .device, "no NVIDIA GPU: the driver found no device"
            )
        raise TensorError(.driver, t"{what} failed with CUDA error {code}")

    def _attribute(self, which: Int32, device: Int32) raises TensorError -> Int:
        """A property of a device, by its number in `CUdevice_attribute`."""
        # SAFETY: `value` has the one element that the call writes, and is
        # read after it.
        var value = List[Int32](length=1, fill=0)
        self._check(
            self.lib.call["cuDeviceGetAttribute", Int32](
                value.unsafe_ptr(), which, device
            ),
            "cuDeviceGetAttribute",
        )
        return Int(value[0])

    # ---- memory

    def _reserve(mut self) raises TensorError:
        """Reserves addresses for allocations: several times the memory
        there is, since free space between blocks takes addresses too."""
        var size = 4 * self._memory()[1] // CUDA_PAGE_BYTES * CUDA_PAGE_BYTES
        # SAFETY: `base` has the one element that the call writes, and is read
        # after it.
        var base = List[UInt64](length=1, fill=0)
        self._check(
            self.lib.call["cuMemAddressReserve", Int32](
                base.unsafe_ptr(),
                UInt64(size),
                UInt64(CUDA_PAGE_BYTES),
                UInt64(0),
                UInt64(0),
            ),
            "cuMemAddressReserve",
        )
        self.arena = Arena(size, CUDA_PAGE_BYTES)
        self.base = base[0]

    def _memory(self) raises TensorError -> List[Int]:
        """The bytes of GPU memory no program holds, and all there are."""
        # SAFETY: the call writes two numbers of 8 bytes, the elements of
        # `sizes`, which lives until it is returned.
        var sizes = List[Int](length=2, fill=0)
        var p = Int(sizes.unsafe_ptr())
        self._check(
            self.lib.call["cuMemGetInfo_v2", Int32](p, p + 8), "cuMemGetInfo"
        )
        return sizes^

    def free_memory(self) raises TensorError -> Int:
        """The bytes of GPU memory no program holds.

        Returns:
            The number the driver gives, for all programs together.

        Raises:
            TensorError: If the driver refuses.
        """
        return self._memory()[0]

    def _room(self) raises TensorError -> Int:
        """The bytes this program may still ask the driver for."""
        return max(
            0,
            min(
                self.limit - self.allocated,
                self.free_memory() - CUDA_RESERVE_BYTES,
            ),
        )

    def alloc(mut self, size: Int) raises TensorError -> UInt64:
        """Allocates `size` bytes of uninitialized GPU memory.

        Args:
            size: The bytes, more than 0.

        Returns:
            Its address, which only the GPU can read.

        Raises:
            TensorError: If there is not enough memory, counting what is held
                and idle, or the driver refuses.
        """
        if self.base == 0:
            return self._alloc_apart(size)
        guard case .some(start) = self.arena.take(size) else:
            raise self._out_of_memory(size)
        var missing = self.arena.missing(start, size)
        if len(missing) > 0:
            try:
                self._fill(missing, size)
            except e:
                self.arena.give(start, size)
                raise e^
        return self.base + UInt64(start)

    def free(mut self, address: UInt64, size: Int) raises TensorError:
        """Takes back memory from `alloc(size)`. Kernels already started
        may still use it: those that write to it next run after them.

        Args:
            address: What `alloc` returned.
            size: The size it was given.

        Raises:
            TensorError: If the driver refuses.
        """
        if self.base == 0:
            self._check(
                self.lib.call["cuMemFree_v2", Int32](address), "cuMemFree"
            )
            self.allocated -= size
            return
        self.arena.give(Int(address - self.base), size)

    def empty_pool(mut self) raises TensorError:
        """Gives the memory that no tensor uses back to the driver.

        It waits for the kernels already started if there is any such memory.
        For a driver that cannot move pages there never is.

        Raises:
            TensorError: If the driver refuses, or one of those kernels failed.
        """
        var idle = self.arena.idle(len(self.arena.pages))
        if len(idle) == 0:
            return
        self.wait()
        for page in idle:
            self._check(
                self.lib.call["cuMemRelease", Int32](self._unmap(page)),
                "cuMemRelease",
            )
            self.allocated -= CUDA_PAGE_BYTES

    def _alloc_apart(mut self, size: Int) raises TensorError -> UInt64:
        """`alloc` for a driver that cannot move pages. It is slow, as the
        driver waits for the GPU when memory is freed."""
        if size > self._room():
            raise self._out_of_memory(size)
        # SAFETY: `address` has the one element that the call writes, and is
        # read after it.
        var address = List[UInt64](length=1, fill=0)
        var code = self.lib.call["cuMemAlloc_v2", Int32](
            address.unsafe_ptr(), UInt64(size)
        )
        if code == _OUT_OF_MEMORY:
            raise self._out_of_memory(size)
        self._check(code, "cuMemAlloc")
        self._count(size)
        return address[0]

    def _count(mut self, size: Int):
        """Adds to the bytes held."""
        self.allocated += size
        self.allocated_peak = max(self.allocated_peak, self.allocated)

    def _out_of_memory(self, size: Int) raises TensorError -> TensorError:
        return TensorError(
            .memory,
            (
                t"out of GPU memory: {size // MIB} MiB asked for,"
                t" {self.allocated // MIB} MiB held by this program, which may"
                t" hold {self.limit // MIB} (set by MINIGRAD_CUDA_MEMORY),"
                t" {self.free_memory() // MIB} MiB free, of which"
                t" {CUDA_RESERVE_BYTES // MIB} are kept for other programs"
            ),
        )

    # ---- pages

    def _fill(mut self, missing: List[Int], size: Int) raises TensorError:
        """Puts memory behind pages: new memory while there is room, then
        that of idle pages.

        Args:
            missing: The pages, in order.
            size: The size of the allocation they are for.

        Raises:
            TensorError: If there is not enough of both.
        """
        var new = min(len(missing), self._room() // CUDA_PAGE_BYTES)
        if len(self.arena.idle(len(missing) - new)) < len(missing) - new:
            raise self._out_of_memory(size)
        for i in range(new):
            var handle = self._new_page()
            if handle == 0:
                # Another program was faster.
                new = i
                break
            self._map(missing[i], handle)
        if new < len(missing):
            var idle = self.arena.idle(len(missing) - new)
            if len(idle) < len(missing) - new:
                # What was mapped is idle once the block is given back.
                self._allow(missing, new)
                raise self._out_of_memory(size)
            # Kernels already started may use the idle pages.
            self.wait()
            for i in range(len(idle)):
                self._map(missing[new + i], self._unmap(idle[i]))
            self.pages_moved += len(idle)
        self._allow(missing, len(missing))

    def _new_page(mut self) raises TensorError -> UInt64:
        """Gets a page of memory, at no address yet.

        Returns:
            The driver's handle for it, or 0 if there is no memory left.
        """
        # SAFETY: `handle` has the one element that the call writes, and
        # `properties` the 32 bytes of the struct it reads.
        # `CUmemAllocationProp`: pinned memory, not shared, on device 0.
        var properties: List[Int32] = [1, 0, 1, 0, 0, 0, 0, 0]
        var handle = List[UInt64](length=1, fill=0)
        var code = self.lib.call["cuMemCreate", Int32](
            handle.unsafe_ptr(),
            UInt64(CUDA_PAGE_BYTES),
            properties.unsafe_ptr(),
            UInt64(0),
        )
        if code == _OUT_OF_MEMORY:
            return 0
        self._check(code, "cuMemCreate")
        self._count(CUDA_PAGE_BYTES)
        return handle[0]

    def _address(self, page: Int) -> UInt64:
        return self.base + UInt64(page * CUDA_PAGE_BYTES)

    def _map(mut self, page: Int, handle: UInt64) raises TensorError:
        """Puts memory behind a page, which kernels cannot use before
        `_allow`."""
        self._check(
            self.lib.call["cuMemMap", Int32](
                self._address(page),
                UInt64(CUDA_PAGE_BYTES),
                UInt64(0),
                handle,
                UInt64(0),
            ),
            "cuMemMap",
        )
        self.arena.pages[page] = handle

    def _unmap(mut self, page: Int) raises TensorError -> UInt64:
        """Takes the memory from behind a page the GPU has finished with.

        Returns:
            The driver's handle for the memory.
        """
        self._check(
            self.lib.call["cuMemUnmap", Int32](
                self._address(page), UInt64(CUDA_PAGE_BYTES)
            ),
            "cuMemUnmap",
        )
        var handle = self.arena.pages[page]
        self.arena.pages[page] = 0
        return handle

    def _allow(self, pages: List[Int], count: Int) raises TensorError:
        """Lets kernels read and write the first `count` of `pages`, with
        one call for each run of consecutive ones."""
        # SAFETY: `access` has the 12 bytes of the one struct that each call
        # reads.
        # `CUmemAccessDesc`: device 0, to read and write.
        var access: List[Int32] = [1, 0, 3]
        var first = 0
        for i in range(1, count + 1):
            if i < count and pages[i] == pages[i - 1] + 1:
                continue
            self._check(
                self.lib.call["cuMemSetAccess", Int32](
                    self._address(pages[first]),
                    UInt64((i - first) * CUDA_PAGE_BYTES),
                    access.unsafe_ptr(),
                    UInt64(1),
                ),
                "cuMemSetAccess",
            )
            first = i

    # ---- copies

    def upload(self, dst: UInt64, src: BytePtr, count: Int) raises TensorError:
        """Copies `count` bytes from the CPU's memory to the GPU's.

        Args:
            dst: The address to write to, on the GPU.
            src: The memory to read, on the CPU. It may be changed or freed
                as soon as this returns.
            count: The number of bytes.

        Raises:
            TensorError: If the driver refuses.
        """
        if count == 0:
            return
        self._check(
            self.lib.call["cuMemcpyHtoD_v2", Int32](
                dst, Int(src), UInt64(count)
            ),
            "cuMemcpyHtoD",
        )

    def download(
        mut self, dst: BytePtr, src: UInt64, count: Int
    ) raises TensorError:
        """Copies `count` bytes from the GPU's memory to the CPU's, after
        the work already started there.

        Args:
            dst: The memory to fill, on the CPU.
            src: The address to read, on the GPU.
            count: The number of bytes.

        Raises:
            TensorError: If the driver refuses, or a kernel started since the
                last download met an index out of range.
        """
        if count == 0:
            return
        self._download(Int(dst), src, count)
        self._check_indices()

    def _download(self, dst: Int, src: UInt64, count: Int) raises TensorError:
        self._check(
            self.lib.call["cuMemcpyDtoH_v2", Int32](dst, src, UInt64(count)),
            "cuMemcpyDtoH",
        )

    def copy(self, dst: UInt64, src: UInt64, count: Int) raises TensorError:
        """Copies `count` bytes within the GPU's memory, after the work
        already started there.

        Args:
            dst: The address to write to.
            src: The address to read. The two ranges must not overlap.
            count: The number of bytes.

        Raises:
            TensorError: If the driver refuses.
        """
        if count == 0:
            return
        self._check(
            self.lib.call["cuMemcpyDtoD_v2", Int32](dst, src, UInt64(count)),
            "cuMemcpyDtoD",
        )

    def clear(self, dst: UInt64, count: Int) raises TensorError:
        """Fills GPU memory with zeros, after the work already started
        there.

        Args:
            dst: The address of the memory.
            count: The number of bytes.

        Raises:
            TensorError: If the driver refuses.
        """
        if count == 0:
            return
        self._check(
            self.lib.call["cuMemsetD8_v2", Int32](dst, UInt8(0), UInt64(count)),
            "cuMemsetD8",
        )

    # ---- indices out of range

    def index_note(mut self) raises TensorError -> UInt64:
        """Prepares to start a kernel that computes indices. A kernel cannot
        raise: it notes the first index out of range, and the next
        `download` raises.

        Returns:
            The address for the note, an argument of such a kernel.

        Raises:
            TensorError: If there is no memory for it, or the driver refuses.
        """
        if self.bad_index == 0:
            var address = self.alloc(16)
            self.clear(address, 16)
            self.bad_index = address
        self.indexed = True
        return self.bad_index

    def _check_indices(mut self) raises TensorError:
        """Raises an error if a kernel noted an index out of range, and
        forgets it, so that the GPU can still be used."""
        if not self.indexed:
            return
        self.indexed = False
        # SAFETY: `note` has the 16 bytes that are copied, and is kept until
        # they are read.
        var note = List[Int](length=2, fill=0)
        self._download(Int(note.unsafe_ptr()), self.bad_index, 16)
        var limit = note[0] - 1
        var index = note[1]
        _ = note^  # filled only through its address
        if limit < 0:
            return
        self.clear(self.bad_index, 16)
        raise TensorError(
            .index,
            (
                t"index {index} out of range for a dimension of size {limit},"
                t" in a kernel the GPU ran since a result was last read"
            ),
        )

    # ---- kernels

    def compile(
        self, var ptx: String, names: List[String]
    ) raises TensorError -> List[UInt64]:
        """Has the driver compile a program, which stays loaded.

        Args:
            ptx: The program, in PTX.
            names: The entry points to return.

        Returns:
            A handle for `launch` for each.

        Raises:
            TensorError: If the driver rejects the program or finds no entry
                point of one of the names.
        """
        # SAFETY: `module` and `function` have the one element that a call
        # writes, and are read after it.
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
    ) raises TensorError:
        """Starts a kernel and returns at once. Kernels run in the order
        they were started.

        Args:
            function: A kernel from `compile`.
            blocks: The number of thread blocks.
            threads: The threads in each.
            args: The arguments, each declared in the kernel as 64 bits.

        Raises:
            TensorError: If the driver refuses. An error inside the kernel is
                raised later: see `wait`.
        """
        # SAFETY: the driver copies the arguments, of 8 bytes each, before the
        # call returns. `args` outlives it, and `addresses` is kept.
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

    def wait(self) raises TensorError:
        """Waits for every kernel started. Errors inside kernels, such as
        a bad address, are raised here.

        Raises:
            TensorError: If a kernel failed, or the driver refuses.
        """
        self._check(self.lib.call["cuCtxSynchronize", Int32](), "a kernel")


struct _CudaState(Movable):
    """The GPU, or why there is none."""

    var gpu: Optional[Cuda]
    var error: Optional[TensorError]

    def __init__(out self):
        self.gpu = None
        self.error = None
        try:
            self.gpu = Cuda()
        except e:
            self.error = e^


def _init_cuda() -> _CudaState:
    return _CudaState()


comptime _CUDA = _Global["minigrad_cuda", _init_cuda]


def _cuda_state() -> Pointer[_CudaState, MutUnsafeUntrackedOrigin]:
    """The process-wide state, opening the GPU on the first call."""
    try:
        return _CUDA.get_or_create_ptr()
    except:
        abort("minigrad: cannot create the state of the GPU")


def cuda() raises TensorError -> Pointer[Cuda, MutUnsafeUntrackedOrigin]:
    """The process-wide GPU, opened on the first call.

    Returns:
        A pointer that stays valid until the process ends.

    Raises:
        TensorError: If this machine has no usable NVIDIA GPU.
    """
    var state = _cuda_state()
    guard case .some(ref gpu) = state[].gpu else:
        guard case .some(ref error) = state[].error else:
            abort("minigrad: neither a GPU nor why there is none")
        raise error.copy()
    # SAFETY: `gpu` refers to the global's field, not a copy. The global is
    # neither moved nor changed, and lives until the process ends.
    return Pointer[Cuda, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(Pointer(to=gpu))
    )
