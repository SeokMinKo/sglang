"""Scheduler-side staging of Qwen4-Exp PLE rows from the file-backed table.

A prefill chunk's PLE rows are ~10^5 random 160 B rows; read from storage they take
about as long as the chunk's forward. The scheduler knows an extend batch's tokens
before its forward, so a worker thread hashes them on the host, reads each PLE
layer's distinct rows with ``O_DIRECT`` into pinned memory and copies them to the
device on a side stream. This runs while the scheduler launches the previous forward
and schedules this one; the layer waits for its rows only when it gathers them.
"""

from __future__ import annotations

import logging
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.models.qwen4_exp_ple_table import (
    PLE_FILE_PREFETCH_MIN_ROWS,
    PleStagedRows,
)
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.models.qwen4_exp import Qwen4ExpPLELayer

logger = logging.getLogger(__name__)


class PleRowStager:
    def __init__(self, layers: list[Qwen4ExpPLELayer], device: torch.device):
        self._layers = [
            (
                layer.layer_id,
                layer.ple_embedding,
                layer.ple_embedding.host_hash_buffers(),
            )
            for layer in layers
        ]
        embedding = layers[0].ple_embedding
        self._ngram_size = embedding.ngram_size
        self._heads = embedding.ngram_heads
        self._eos_token_id = embedding.eos_token_id
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self._device = device
        # The schedule stream waits on the running forward, so copies there would not
        # overlap it; the gather waits on each layer's copy event instead.
        self._copy_stream = torch.cuda.Stream(device)
        # Reads started for the chunked request's next chunk, by (rid, start, length).
        self._ahead: dict[tuple[str, int, int], Future] = {}
        # One worker keeps the batches' reads in order; the reader parallelizes each.
        self._worker = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="ple-stager",
            initializer=torch.cuda.set_device,
            initargs=(device,),
        )

    @classmethod
    def from_model(
        cls, model: torch.nn.Module, device: torch.device
    ) -> Optional[PleRowStager]:
        """A stager when every PLE table is file-backed and read with ``O_DIRECT``."""
        if (
            envs.SGLANG_QWEN4_PLE_FILE_READER.get() == "mmap"
            or not envs.SGLANG_QWEN4_PLE_FILE_READER_STAGING.get()
        ):
            return None
        from sglang.srt.models.qwen4_exp import (
            Qwen4ExpPinnedHostEmbedding,
            Qwen4ExpPLELayer,
        )

        layers = [m for m in model.modules() if isinstance(m, Qwen4ExpPLELayer)]
        if (
            not layers
            # Prefill CP and the DP token gather change which ids a rank looks up.
            or get_parallel().attn_cp_size > 1
            or any(layer.ple_embedding.gather_dp_tokens for layer in layers)
            or not all(
                isinstance(
                    layer.ple_embedding.ngram_embedding, Qwen4ExpPinnedHostEmbedding
                )
                and layer.ple_embedding.ngram_embedding.reads_with_o_direct
                for layer in layers
            )
        ):
            return None
        logger.info(
            "PLE table: extend batches' rows staged by the scheduler (%d layers)",
            len(layers),
        )
        return cls(layers, device)

    def stage(
        self, batch: ScheduleBatch, *, chunked_req: Optional[Req]
    ) -> Optional[list[Future[dict[int, PleStagedRows]]]]:
        """Start reading the PLE rows of an extend batch, one read per request
        segment in batch order; None to leave the lookup to the forward. The next
        chunk of ``chunked_req`` is read ahead, so its read runs during this forward."""
        if not batch.forward_mode.is_extend_without_speculative():
            return None
        if batch.encoder_swa_reset and any(batch.encoder_swa_reset):
            return None
        segments = list(
            zip(batch.reqs, batch.prefix_lens, batch.extend_lens, strict=True)
        )
        if any(
            start + length > len(req.full_untruncated_fill_ids)
            for req, start, length in segments
        ):
            # A decode row's newest token can still be on the device.
            return None
        if sum(length for _, _, length in segments) * self._heads < (
            PLE_FILE_PREFETCH_MIN_ROWS
        ):
            return None
        ahead, self._ahead = self._ahead, {}
        staged = [
            ahead.get((req.rid, start, length))
            or self._submit(req=req, start=start, length=length)
            for req, start, length in segments
            if length > 0
        ]
        for req, start, length in segments:
            if req is chunked_req:
                # The next chunk usually gets the same token budget.
                start += length
                length = min(length, len(req.full_untruncated_fill_ids) - start)
                if length > 0:
                    self._ahead[(req.rid, start, length)] = self._submit(
                        req=req, start=start, length=length
                    )
        return staged

    def _submit(
        self, *, req: Req, start: int, length: int
    ) -> Future[dict[int, PleStagedRows]]:
        return self._worker.submit(
            self._read, contexts=self._contexts(req, start, length)
        )

    def _read(self, *, contexts: torch.Tensor) -> dict[int, PleStagedRows]:
        return {
            layer_id: self._stage_layer(
                contexts=contexts, embedding=embedding, buffers=buffers
            )
            for layer_id, embedding, buffers in self._layers
        }

    def _stage_layer(
        self, *, contexts: torch.Tensor, embedding, buffers
    ) -> PleStagedRows:
        host_ids = embedding.host_ngram_ids(contexts, buffers).reshape(-1)
        rows, local_ids = embedding.ngram_embedding.read_rows_on_host(host_ids)
        dtype = embedding.ngram_embedding.weight.dtype
        with torch.cuda.stream(self._copy_stream):
            table = rows.to(self._device, non_blocking=True).view(dtype)
            local_ids = local_ids.pin_memory().to(self._device, non_blocking=True)
            host_ids = host_ids.pin_memory().to(self._device, non_blocking=True)
            copied = torch.cuda.Event()
            copied.record()
        return PleStagedRows(
            table=table, local_ids=local_ids, host_ids=host_ids, copied=copied
        )

    def _contexts(self, req: Req, start: int, length: int) -> torch.Tensor:
        """The host twin of the windows ``compute_ngram_ids`` unfolds on the device
        for one request segment: [length, ngram_size] int64, oldest first, padded with
        EOS before the sequence start (the N-gram state of a fresh slot)."""
        lookback = self._ngram_size - 1
        lo = max(0, start - lookback)
        seg = np.asarray(req.full_untruncated_fill_ids[lo : start + length], np.int64)
        pad = np.full(lookback - (start - lo), self._eos_token_id, np.int64)
        seg = np.concatenate([pad, seg])
        return torch.from_numpy(
            np.lib.stride_tricks.sliding_window_view(seg, lookback + 1).copy()
        )
