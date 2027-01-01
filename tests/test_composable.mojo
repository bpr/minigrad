"""The thread pool next to other callers of the same C functions.

Mojo accepts one signature per C function in a program. So a declaration in
minigrad that differs from `libc`'s or the standard library's makes this file
fail to build.
"""

import libc
from std.subprocess import run
from std.testing import TestSuite, assert_equal

from minigrad.runtime.pool import run_parallel


def _task(ctx: Int, i: Int):
    Pointer[Int, MutUnsafeUntrackedOrigin](
        unsafe_from_address=ctx
    ).unsafe_offset(i)[] = i


def test_pool_next_to_libc() raises:
    var seen = List[Int](length=64, fill=-1)
    run_parallel[_task](Int(seen.unsafe_ptr()), 64)
    for i in range(64):
        assert_equal(seen[i], i)

    # Room for a `pthread_mutex_t`
    var mutex = Array[UInt64, 16](fill=0)
    assert_equal(libc.pthread_mutex_init(mutex.unsafe_ptr()), 0)
    assert_equal(libc.pthread_mutex_lock(mutex.unsafe_ptr()), 0)
    assert_equal(libc.pthread_mutex_unlock(mutex.unsafe_ptr()), 0)
    assert_equal(libc.pthread_mutex_destroy(mutex.unsafe_ptr()), 0)


def test_pool_next_to_subprocess() raises:
    assert_equal(run("echo hello"), "hello")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
