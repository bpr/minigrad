"""Datasets (`minigrad.datasets`).

Loaders read files into host memory and build batches as realized
tensors; nothing here goes through the lazy graph.
"""

from minigrad.dtype import DT
from minigrad.errors import TensorError
from minigrad.tensor import Tensor, _next_u64


@fieldwise_init
struct Batch(Copyable):
    """Inputs and their labels."""

    var x: Tensor
    """`float32` inputs."""
    var y: Tensor
    """`int32` class labels."""


struct Mnist(Movable):
    """The MNIST handwritten digits: 28 by 28 grayscale images, 60,000
    for training and 10,000 for testing.

    `examples/get_mnist.sh` downloads the four files this reads.
    """

    var train_images: List[UInt8]
    """The training images' pixels, one byte each: 784 per image, row by row."""
    var train_labels: List[UInt8]
    """The digit in each training image, from 0 to 9."""
    var test_images: List[UInt8]
    """The test images' pixels, as in `train_images`."""
    var test_labels: List[UInt8]
    """The digit in each test image, from 0 to 9."""

    def __init__(out self, directory: String = "data/mnist") raises TensorError:
        """Reads the dataset.

        Args:
            directory: Where the four unpacked `*-ubyte` files are (defaults to
                "data/mnist").

        Raises:
            TensorError: If a file cannot be read or has the wrong size.
        """
        self.train_images = _read_idx(
            directory + "/train-images-idx3-ubyte", 16, 60000 * 784
        )
        self.train_labels = _read_idx(
            directory + "/train-labels-idx1-ubyte", 8, 60000
        )
        self.test_images = _read_idx(
            directory + "/t10k-images-idx3-ubyte", 16, 10000 * 784
        )
        self.test_labels = _read_idx(
            directory + "/t10k-labels-idx1-ubyte", 8, 10000
        )

    def num_train(self) -> Int:
        """Returns the number of training images.

        Returns:
            60,000.
        """
        return len(self.train_labels)

    def num_test(self) -> Int:
        """Returns the number of test images.

        Returns:
            10,000.
        """
        return len(self.test_labels)

    def _batch(
        self, images: List[UInt8], labels: List[UInt8], indices: List[Int]
    ) raises TensorError -> Batch:
        var n = len(indices)
        for i in indices:
            if i < 0 or i >= len(labels):
                raise TensorError(
                    .index, t"MNIST: no image {i} of {len(labels)}"
                )
        var x = Tensor.empty([n, 1, 28, 28], DT.float32)
        var y = Tensor.empty([n], DT.int32)
        # SAFETY: `x` and `y`, returned below, are new buffers of `n * 784`
        # `float32` and `n` `int32`, and `b < n`, `i < 784`. `images` has 784
        # bytes for each label, and the indices were checked above.
        var px = x.data_ptr().unsafe_bitcast[Float32]()
        var py = y.data_ptr().unsafe_bitcast[Int32]()
        var src = images.unsafe_ptr()
        for b in range(n):
            var row = src.unsafe_offset(indices[b] * 784)
            var dst = px.unsafe_offset(b * 784)
            for i in range(784):
                dst.unsafe_offset(i)[] = Float32(row.unsafe_offset(i)[]) * (
                    1.0 / 255.0
                )
            py.unsafe_offset(b)[] = Int32(labels[indices[b]])
        return Batch(x, y)

    def train_batch(self, indices: List[Int]) raises TensorError -> Batch:
        """Returns some of the training images, with their labels.

        Args:
            indices: Which ones; they may repeat.

        Returns:
            The images, of shape (n, 1, 28, 28) with pixels scaled to [0, 1],
            and their labels, of shape (n).

        Raises:
            TensorError: If an index is negative, or not less than
                `num_train()`.
        """
        return self._batch(self.train_images, self.train_labels, indices)

    def test_batch(self, indices: List[Int]) raises TensorError -> Batch:
        """Returns some of the test images, with their labels.

        Args:
            indices: Which ones; they may repeat.

        Returns:
            The images and labels, in the form `train_batch()` returns them.

        Raises:
            TensorError: If an index is negative, or not less than `num_test()`.
        """
        return self._batch(self.test_images, self.test_labels, indices)

    def random_train_batch(self, n: Int) raises TensorError -> Batch:
        """Draws training images uniformly, with replacement.

        It uses the random numbers `Tensor.manual_seed()` seeds.

        Args:
            n: How many to draw.

        Returns:
            The images and labels, in the form `train_batch()` returns them.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        var indices = List[Int](capacity=n)
        for _ in range(n):
            indices.append(Int(_next_u64() % UInt64(self.num_train())))
        return self.train_batch(indices)


def _read_idx(
    path: String, header: Int, count: Int
) raises TensorError -> List[UInt8]:
    """The `count` bytes after the `header` bytes of an IDX file."""
    var bytes: List[UInt8]
    with open(path, "r") as f:
        bytes = f.read_bytes()
    if len(bytes) != header + count:
        raise TensorError(
            .format,
            t"{path}: expected {header + count} bytes, found {len(bytes)}",
        )
    var out = List[UInt8](capacity=count)
    for i in range(count):
        out.append(bytes[header + i])
    return out^
