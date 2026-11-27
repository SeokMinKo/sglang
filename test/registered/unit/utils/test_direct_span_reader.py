"""Batched O_DIRECT span reader (``sglang.srt.utils.direct_span_reader``).

Every read is compared with the file's bytes. The cases pin down the block math:
spans of 1 B to 5000 B (shorter than, equal to and longer than a block), spans that
straddle block boundaries, duplicate and unsorted offsets, offset 0, a span ending
exactly at EOF in a partial last block (not a short read), a span past EOF (an
error, never stale bytes), an empty batch, and enough spans to use the thread pool.
The pread backend, the fallback when io_uring is blocked, runs in a subprocess since
the reader is process-wide.
"""

import os
import subprocess
import sys
import tempfile
import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_FILE_BYTES = 3 * (1 << 20) + 1234  # partial last block


def _direct_io_dir() -> str | None:
    """A directory whose file system takes O_DIRECT (tmpfs does not)."""
    for d in (tempfile.gettempdir(), os.path.dirname(os.path.abspath(__file__))):
        path = os.path.join(d, f".odirect_probe_{os.getpid()}")
        try:
            with open(path, "wb") as f:
                f.write(b"\0" * 4096)
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            os.close(fd)
            return d
        except OSError:
            continue
        finally:
            if os.path.exists(path):
                os.remove(path)
    return None


_DIR = _direct_io_dir() if sys.platform.startswith("linux") else None


@unittest.skipIf(_DIR is None, "no file system with O_DIRECT available")
class TestDirectSpanReader(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.utils.direct_span_reader import init_span_reader

        cls.tmp = tempfile.TemporaryDirectory(dir=_DIR)
        cls.path = os.path.join(cls.tmp.name, "table.bin")
        g = torch.Generator().manual_seed(0)
        cls.data = torch.randint(0, 256, (_FILE_BYTES,), dtype=torch.uint8, generator=g)
        cls.data.numpy().tofile(cls.path)
        cls.fd = os.open(cls.path, os.O_RDONLY | os.O_DIRECT)
        cls.backend = init_span_reader(threads=4, queue_depth=4)

    @classmethod
    def tearDownClass(cls):
        os.close(cls.fd)
        cls.tmp.cleanup()

    def _check(self, offsets, length):
        from sglang.srt.utils.direct_span_reader import read_spans

        offsets = torch.tensor(offsets, dtype=torch.int64)
        out = torch.empty((offsets.numel(), length), dtype=torch.uint8)
        read_spans(self.fd, offsets, length, out)
        for i, o in enumerate(offsets.tolist()):
            self.assertTrue(torch.equal(out[i], self.data[o : o + length]), (o, length))

    def test_lengths_and_block_straddling(self):
        for length in (1, 160, 511, 512, 513, 4095, 4096, 4097, 5000):
            self._check([0, 511, 4095, 4096 * 7 - 3, 123457, 1 << 20], length)

    def test_duplicates_and_unsorted(self):
        self._check([8000, 160, 8000, 160, 0, 8000], 160)

    def test_span_ending_at_eof(self):
        self._check([_FILE_BYTES - 160, _FILE_BYTES - 1], 1)
        self._check([_FILE_BYTES - 160], 160)

    def test_span_past_eof_fails(self):
        from sglang.srt.utils.direct_span_reader import read_spans

        out = torch.empty((1, 160), dtype=torch.uint8)
        with self.assertRaises(RuntimeError):
            read_spans(self.fd, torch.tensor([_FILE_BYTES - 159]), 160, out)

    def test_empty_batch(self):
        self._check([], 160)

    def test_many_spans_use_the_pool(self):
        g = torch.Generator().manual_seed(1)
        rows = torch.randint(0, _FILE_BYTES // 160, (20000,), generator=g)
        self._check((rows * 160).tolist(), 160)

    def test_bad_arguments(self):
        from sglang.srt.utils.direct_span_reader import read_spans

        out = torch.empty((2, 160), dtype=torch.uint8)
        for offsets, length, buf in (
            (torch.tensor([0, 160]), 0, out),  # empty spans
            (torch.tensor([0, 160]), 160, out[:1]),  # out too small
            (torch.tensor([-1, 160]), 160, out),  # negative offset
            (torch.tensor([0, 160], dtype=torch.int32), 160, out),  # not int64
        ):
            with self.assertRaises(RuntimeError):
                read_spans(self.fd, offsets, length, buf)

    def test_pread_backend(self):
        code = (
            "import os, sys, torch\n"
            "from sglang.srt.utils.direct_span_reader import init_span_reader, read_spans\n"
            "assert init_span_reader(threads=2, queue_depth=2, use_io_uring=False) == 'pread'\n"
            "fd = os.open(sys.argv[1], os.O_RDONLY | os.O_DIRECT)\n"
            "offsets = torch.tensor([0, 4095, 777777, 777777])\n"
            "out = torch.empty((4, 300), dtype=torch.uint8)\n"
            "read_spans(fd, offsets, 300, out)\n"
            "data = torch.from_file(sys.argv[1], size=os.path.getsize(sys.argv[1]), dtype=torch.uint8)\n"
            "assert all(torch.equal(out[i], data[o:o+300]) for i, o in enumerate(offsets.tolist()))\n"
        )
        subprocess.run([sys.executable, "-c", code, self.path], check=True)


if __name__ == "__main__":
    unittest.main()
