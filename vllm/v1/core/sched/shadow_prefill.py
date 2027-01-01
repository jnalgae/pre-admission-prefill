# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shadow prefill: use spare KV blocks for a memory-blocked queue head.

When the head of the waiting queue fails full-input admission, it prefills in
the spare blocks without being admitted (the "shadow"), one chunk per step:

- It reserves nothing and preempts nobody. When a running request is short of
  blocks, the shadow gives back just enough of its tail, in the same step, and
  stops growing until an admitted request releases its blocks.
- Once its full sequence fits, it is promoted to an ordinary running request
  and keeps the KV it computed.
- If it had to give back everything, its KV may be left in CPU memory only. It
  then loads that before admission, in pieces that fit, and shadows the rest.
  While it waits with loaded pieces ("parked"), they are given back like those
  of a shadow.
- A chunk is skipped in a step that would miss the TBT target.

The blocked head keeps its place: only the request right behind it may be
admitted past it, once, within the blocks that were free when the head blocked.

Enabled by VLLM_RESEARCH_SHADOW=1; see `ShadowPrefill.__init__` for the rest.
"""

import itertools
import json
import os
import time
from collections.abc import Container, Iterator
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.engine import EngineCoreEventType
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler

# Output tokens per admitted request that a load before admission leaves room
# for: unlike a shadow, it cannot give its blocks back while it is in flight.
LOAD_HEADROOM_TOKENS = 5


def append_log(path: str | None, record: dict[str, Any]) -> None:
    """Append one JSONL record to `path`, if set."""
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"t": time.monotonic(), **record}) + "\n")


class EarlyStart(NamedTuple):
    """Work a head starts without being admitted: a shadow chunk or a load."""

    blocks: KVCacheBlocks
    num_new_tokens: int
    num_external_tokens: int


class ShadowPrefill:
    """The shadow prefill policy of one scheduler."""

    def __init__(self, scheduler: "Scheduler") -> None:
        if scheduler.policy != SchedulingPolicy.FCFS:
            raise ValueError("VLLM_RESEARCH_SHADOW supports FCFS only")
        groups = scheduler.kv_cache_config.kv_cache_groups
        if len(groups) != 1 or not isinstance(
            groups[0].kv_cache_spec, FullAttentionSpec
        ):
            raise ValueError(
                "VLLM_RESEARCH_SHADOW supports a single full-attention KV cache "
                "group only"
            )
        self.scheduler = scheduler
        self.kv_cache_manager = scheduler.kv_cache_manager
        self.block_pool = scheduler.kv_cache_manager.block_pool
        self.block_size = scheduler.block_size

        # A chunk is this many tokens minus the decodes scheduled in the step.
        self.tile = int(os.environ.get("VLLM_RESEARCH_SHADOW_TILE", "128"))
        # TBT target; unset disables the check.
        slo_ms = os.environ.get("VLLM_RESEARCH_SHADOW_TBT_SLO_MS")
        self.tbt_slo_ms = float(slo_ms) if slo_ms else None
        # Step time in ms, as the coefficients of: 1, decodes, their KV tokens,
        # chunk, chunk * computed tokens of the shadow, chunk^2.
        step_model = os.environ.get("VLLM_RESEARCH_SHADOW_STEP_MODEL")
        self.step_model = (
            [float(c) for c in step_model.split(",")] if step_model else None
        )
        if self.step_model is not None and len(self.step_model) != 6:
            raise ValueError("VLLM_RESEARCH_SHADOW_STEP_MODEL needs 6 coefficients")
        self.log_path = os.environ.get("VLLM_RESEARCH_SHADOW_LOG")

        self.shadow: Request | None = None
        self._arrivals = itertools.count(1)
        # Times an admitted request released its blocks (finish or preemption).
        self._releases = 0

        # The blocked head, what is left of the blocks that were free when it
        # blocked, and whether a request was already admitted past it.
        self._blocked_head_id: str | None = None
        self._backfill_budget = 0
        self._backfill_used = False

        # State of one waiting-queue pass, reset by begin_admission().
        # A waiting request that was stepped past but keeps the queue.
        self.holder: Request | None = None
        self._holds_if_skipped: Request | None = None
        # The request tried past the head, and the blocks it needs.
        self._backfill: Request | None = None
        self._backfill_need = 0
        self._backfill_tried = False
        # The waiting head that gave way earlier, if any.
        self._yielded_head: Request | None = None
        # Whether a head is loading before admission.
        self._load_in_flight = False

    # --- Request lifecycle ---

    def on_add(self, request: Request) -> None:
        request.shadow.arrival_index = next(self._arrivals)

    def on_output(self, request: Request) -> None:
        if request.shadow.first_token_time is None:
            request.shadow.first_token_time = time.monotonic()

    def on_preempt(self, request: Request) -> None:
        """Called before the blocks of a running request are freed."""
        if request is self.shadow:
            self.log("preempt", request)
            self.shadow = None
            self._stop_until_release(request, "backoff")
        else:
            self._count_release(request)

    def on_finish(self, request: Request) -> None:
        """Called before the blocks of a finished request are freed."""
        if request is self.shadow:
            self.shadow = None
        elif not request.shadow.loading:
            self._count_release(request)

    def on_admitted(self, request: Request) -> None:
        state = request.shadow
        state.gave_way = False
        state.release_mark = None
        state.loading = False
        self._end_head(request)

    def _count_release(self, request: Request) -> None:
        if self.scheduler._num_request_blocks(request.request_id) > 0:
            self._releases += 1

    def _stop_until_release(self, request: Request, event: str) -> None:
        """`request` gave way: it does not grow until a later release."""
        if event in ("stop_deferred", "trim_stop") and self._awaits_release(request):
            return
        state = request.shadow
        state.gave_way = state.ever_gave_way = True
        state.release_mark = self._releases
        self.log(event, request, waits_for="release", releases=self._releases)

    def _awaits_release(self, request: Request) -> bool:
        """Whether no admitted request released blocks since `request` gave
        way. One always will: it gave way to a running request."""
        return request.shadow.release_mark == self._releases

    def _resume(self, request: Request) -> dict[str, int]:
        """`request` grows again. Returns the log field for it."""
        mark = request.shadow.release_mark
        request.shadow.release_mark = None
        return {} if mark is None else {"releases_since_yield": self._releases - mark}

    # --- Running requests ---

    def begin_step(self) -> None:
        # A load that landed counts until its request is back in the queue.
        self._load_in_flight = self._find_load(landed=True)

    def advance(
        self,
        num_new_tokens: int,
        num_scheduled_tokens: dict[str, int],
        now: float,
    ) -> tuple[KVCacheBlocks | None, int]:
        """Promote the shadow if its full sequence fits, or else prefill its
        next chunk in spare blocks.

        Args:
            num_new_tokens: The tokens an admitted request would get.
            num_scheduled_tokens: The tokens scheduled so far in this step.
            now: The time of this step.

        Returns:
            The new blocks (None if the shadow skips this step) and the number
            of tokens to schedule.
        """
        request = self.shadow
        assert request is not None
        fits = True
        reserve = 0
        if self._load_in_flight:
            reserve = self._load_reserve(num_scheduled_tokens)
            need = self.scheduler._request_remaining_blocks(
                request, LOAD_HEADROOM_TOKENS
            )
            fits = need + reserve <= self._num_free_blocks()
        if fits:
            blocks = self.kv_cache_manager.allocate_slots(
                request,
                num_new_tokens,
                num_lookahead_tokens=self.scheduler.num_lookahead_tokens,
                full_sequence_must_fit=True,
                reserved_blocks=reserve,
            )
            if blocks is not None:
                self._promote(request, now)
                return blocks, num_new_tokens

        self._reclaim_parked(request)
        if self._awaits_release(request):
            return None, 0
        computed = request.num_computed_tokens
        chunk = self._chunk_tokens(
            # The last prompt token is left for after the promotion.
            min(num_new_tokens, request.num_tokens - 1 - computed),
            num_scheduled_tokens,
        )
        if chunk <= 0 or not self._tbt_ok(chunk, computed, num_scheduled_tokens, now):
            return None, 0
        blocks, chunk = self._allocate_chunk(
            request,
            chunk,
            computed,
            num_lookahead_tokens=self.scheduler.num_lookahead_tokens,
            reserved_blocks=self._shadow_reserve(num_scheduled_tokens),
        )
        if blocks is not None and request.shadow.release_mark is not None:
            self.log("regrow", request, **self._resume(request))
        return blocks, chunk

    def give_back_tail(
        self,
        request: Request,
        num_new_tokens: int,
        num_scheduled_tokens: dict[str, int],
    ) -> bool:
        """Running `request` is short of blocks for `num_new_tokens`: take them
        from the shadow or a parked head, which keeps the rest. Returns whether
        blocks were given back, so that the allocation can be retried."""
        shadow = self.shadow
        if shadow is not None:
            return shadow.request_id not in num_scheduled_tokens and self._trim_tail(
                shadow, request, num_new_tokens, "shadow_trim"
            )
        head = self._parked_head()
        if head is None or not self.scheduler._request_blocks_can_be_freed(head):
            return False
        if not self._trim_tail(head, request, num_new_tokens, "park_trim"):
            self._release_parked(head)
        return True

    def stop_shadow(self) -> None:
        """The shadow must give way but its blocks are still in flight: it
        stops growing, so that they can be taken in the next step."""
        assert self.shadow is not None
        self._stop_until_release(self.shadow, "stop_deferred")

    def _promote(self, request: Request, now: float) -> None:
        self.shadow = None
        self.on_admitted(request)
        if self.scheduler.log_stats:
            request.record_event(EngineCoreEventType.SCHEDULED, now)
        self.scheduler._inflight_prefills.add(request)
        self.log("promote", request)

    def _trim_tail(
        self, holder: Request, request: Request, num_new_tokens: int, event: str
    ) -> bool:
        """`holder` gives back as many tail blocks as `request` is short of and
        continues from the end of those it keeps. Blocks shared with other
        requests free nothing and do not count.

        Returns False, with nothing changed, if it has to give way in full or
        its blocks are still in flight."""
        scheduler = self.scheduler
        if not scheduler._request_blocks_can_be_freed(holder):
            return False
        on_tail_blocks_freed = None
        if scheduler.connector is not None:
            on_tail_blocks_freed = getattr(
                scheduler.connector, "on_tail_blocks_freed", None
            )
            if on_tail_blocks_freed is None:
                # The connector cannot follow a partial free.
                return False
        mgr = self.kv_cache_manager
        num_tokens_main_model = request.num_computed_tokens + num_new_tokens
        short = (
            mgr.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=min(
                    num_tokens_main_model + scheduler.num_lookahead_tokens,
                    scheduler.max_model_len,
                ),
                new_computed_blocks=mgr.empty_kv_cache_blocks.blocks,
                num_encoder_tokens=0,
                total_computed_tokens=request.num_computed_tokens,
                num_local_computed_tokens=request.num_computed_tokens,
                num_tokens_main_model=num_tokens_main_model,
            )
            - self._num_free_blocks()
        )
        [blocks] = mgr.get_blocks(holder.request_id).blocks
        held = keep = len(blocks)
        freed = 0
        while freed < short and keep > 1:
            keep -= 1
            freed += blocks[keep].ref_cnt == 1
        if short <= 0 or freed < short:
            return False

        if on_tail_blocks_freed is not None:
            on_tail_blocks_freed(holder)
        mgr.free_tail_blocks(holder, keep)
        computed = holder.num_computed_tokens
        holder.num_computed_tokens = min(computed, keep * self.block_size)
        if holder.status == RequestStatus.RUNNING:
            holder.shadow.resend_blocks = True
            scheduler.prev_step_scheduled_req_ids.discard(holder.request_id)
        self.log(
            event,
            holder,
            blocks_returned=held - keep,
            blocks_freed=freed,
            blocks_kept=keep,
            tokens_lost=computed - holder.num_computed_tokens,
            trigger_request_id=request.request_id,
        )
        self._stop_until_release(holder, "trim_stop")
        return True

    # --- Waiting queue: who may be tried ---

    def begin_admission(self) -> None:
        """Start a pass over the waiting queue."""
        self.holder = None
        self._holds_if_skipped = None
        self._backfill = None
        self._backfill_tried = False
        self._load_in_flight = self._find_load(landed=False)
        self._yielded_head = self._order_queue()

    def may_try(self, request: Request) -> bool:
        """Whether `request`, next in the queue, may be tried for admission."""
        head = self.holder if self.holder is not None else self.shadow
        self._holds_if_skipped = None
        if head is None:
            if self._gave_way(request):
                self._holds_if_skipped = request
            return True
        if request.num_computed_tokens == 0:
            if not self._can_backfill(head):
                return False
            self._backfill_tried = True
            self._backfill = request
            return True
        # An admitted request resumes after its KV load. A later head parked
        # with loaded pieces was not admitted and stays behind.
        return not (
            request.shadow.loading
            and request.shadow.arrival_index > head.shadow.arrival_index
        )

    def on_step_past(self, request: Request) -> None:
        """`request` cannot be tried in this step. A head that gave way keeps
        the queue even so (e.g. while its stores to CPU are in flight)."""
        if request is self._holds_if_skipped:
            self.holder = request

    def hold_queue(self, request: Request) -> bool:
        """`request` stays the blocked head. Returns whether the request right
        behind it may still be tried, with `request` holding the queue."""
        if not self._can_backfill(request):
            return False
        self.holder = request
        return True

    def is_loading(self, request: Request) -> bool:
        """Whether `request` is a head loading KV before admission."""
        return (
            request.shadow.loading
            and request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and request.request_id not in self.scheduler.finished_recving_kv_req_ids
        )

    def _can_backfill(self, head: Request) -> bool:
        return (
            not self._backfill_tried
            and head.request_id == self._blocked_head_id
            and self._backfill_budget > 0
            and not self._backfill_used
        )

    def _gave_way(self, request: Request) -> bool:
        """Whether a waiting request gave way and was not admitted since."""
        return (
            request.shadow.gave_way
            and request.num_preemptions == 0
            and not self._is_admitted_load(request)
        )

    @staticmethod
    def _is_admitted_load(request: Request) -> bool:
        """Whether a waiting request was admitted and only waits for its async
        KV load, or to resume after it."""
        return not request.shadow.loading and (
            request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            or request.num_computed_tokens > 0
        )

    def _waiting_requests(self) -> Iterator[Request]:
        return itertools.chain(self.scheduler.skipped_waiting, self.scheduler.waiting)

    def _order_queue(self) -> Request | None:
        """Order skipped_waiting, which is tried before waiting.

        - Admitted requests waiting for a KV load come first: they hold blocks,
          and a blocked head before them would wait for those forever.
        - The head that gave way goes before later requests that were skipped
          while it was running, and behind preempted ones (at the front of
          waiting) as long as it holds no blocks.

        Returns:
            The waiting head that gave way, if any.
        """
        waiting, skipped = self.scheduler.waiting, self.scheduler.skipped_waiting
        head = min(
            (r for r in self._waiting_requests() if self._gave_way(r)),
            key=lambda r: r.shadow.arrival_index,
            default=None,
        )
        if not skipped or (
            head is None and self.shadow is None and self.scheduler.running
        ):
            return head
        loads = [r for r in skipped if r is not head and self._is_admitted_load(r)]
        rest = [r for r in skipped if r is not head and not self._is_admitted_load(r)]
        if head is not None:
            preempted = []
            if head.num_computed_tokens == 0:
                while waiting and waiting.peek_request().num_preemptions:
                    preempted.append(waiting.pop_request())
            if head in waiting:
                waiting.remove_request(head)
            index = next(
                (
                    i
                    for i, r in enumerate(rest)
                    if not r.num_preemptions
                    and r.shadow.arrival_index > head.shadow.arrival_index
                ),
                len(rest),
            )
            rest[index:index] = [*preempted, head]
        skipped.remove_requests(list(skipped))
        for r in loads + rest:
            skipped.add_request(r)
        return head

    # --- Waiting queue: admission ---

    def check_admission(
        self,
        request: Request,
        reserved_blocks: int,
        num_scheduled_tokens: dict[str, int],
        cache_hits: dict[str, Any],
    ) -> tuple[bool, int]:
        """Extra conditions for admitting `request` now.

        Args:
            request: The waiting request being tried.
            reserved_blocks: The blocks its admission has to leave free.
            num_scheduled_tokens: The tokens scheduled so far in this step.
            cache_hits: The `allocate_slots` arguments for its cache hits.

        Returns:
            Whether it may be admitted, and the blocks to leave free.
        """
        is_backfill = request is self._backfill
        fits = True
        if is_backfill:
            reserved_blocks = max(
                reserved_blocks, self.scheduler._inflight_prefill_reserved_blocks()
            )
        if self._load_in_flight:
            reserved_blocks = max(
                reserved_blocks, self._load_reserve(num_scheduled_tokens)
            )
            need = self._full_need(
                request, extra_tokens=LOAD_HEADROOM_TOKENS, **cache_hits
            )
            fits = need + reserved_blocks + self._watermark() <= self._num_free_blocks()
        if is_backfill:
            self._backfill_need = self._full_need(request, **cache_hits)
            fits = fits and self._backfill_need <= self._backfill_budget
        return fits, reserved_blocks

    def start_early(
        self,
        request: Request,
        num_new_tokens: int,
        num_computed_tokens: int,
        load_kv_async: bool,
        num_scheduled_tokens: dict[str, int],
        now: float,
        cache_hits: dict[str, Any],
    ) -> EarlyStart | None:
        """`request` failed full-input admission. If it is the head, start it
        without admitting it: with a shadow chunk, or with a load from CPU if
        it gave way before.

        Args:
            request: The waiting request.
            num_new_tokens: The tokens it would have got.
            num_computed_tokens: Its cached tokens, including external ones.
            load_kv_async: Whether its next tokens have to be loaded.
            num_scheduled_tokens: The tokens scheduled so far in this step.
            now: The time of this step.
            cache_hits: The `allocate_slots` arguments for its cache hits.
        """
        if request is self._backfill:
            return None
        if (
            self.holder is None
            and self.shadow is None
            and request.request_id != self._blocked_head_id
            # An admitted load that does not fit yet does not replace the head
            # waiting behind it.
            and not (self._yielded_head is not None and self._is_admitted_load(request))
        ):
            self._backfill_tried = not self._begin_head(request)
            if not self._backfill_tried:
                # The request behind it fits and goes first.
                return None
        if not self._can_start(request):
            return None
        if load_kv_async:
            # A head that never gave way waits for admission to load.
            if not request.shadow.ever_gave_way:
                return None
            return self._start_load(
                request, num_computed_tokens, num_scheduled_tokens, **cache_hits
            )
        return self._start_shadow(
            request,
            num_new_tokens,
            num_computed_tokens,
            num_scheduled_tokens,
            now,
            cache_hits,
        )

    def hold_blocked_head(self, request: Request) -> bool:
        """`request` got no blocks. Returns whether the request right behind it
        may still be tried."""
        if request is self._backfill:
            return False
        self._reclaim_parked(request)
        return self.hold_queue(request)

    def on_allocated(self, request: Request) -> None:
        """`request` got its blocks and left the queue."""
        if request is not self._backfill:
            return
        assert self._blocked_head_id is not None
        self._backfill_budget -= self._backfill_need
        self._backfill_used = True
        self.scheduler.requests[self._blocked_head_id].shadow.backfilled = True
        self.log(
            "hf_backfill",
            request,
            head_id=self._blocked_head_id,
            need=self._backfill_need,
            budget_left=self._backfill_budget,
        )

    def on_load_started(self, request: Request, admitted: bool) -> None:
        request.shadow.loading = not admitted
        if admitted:
            self._end_head(request)

    def on_shadow_started(
        self, request: Request, gpu_hit_tokens: int, chunk: int
    ) -> bool:
        """`request` runs as the shadow now. Returns whether the request right
        behind it may still be tried."""
        self.shadow = request
        request.shadow.loading = False
        self.log(
            "start",
            request,
            gpu_hit_tokens=gpu_hit_tokens,
            chunk=chunk,
            **self._resume(request),
        )
        return self._can_backfill(request)

    def _begin_head(self, head: Request) -> bool:
        """`head` blocked: record the free blocks as its backfill budget.
        Returns whether the request right behind it fits in them."""
        free = self._num_free_blocks()
        self._blocked_head_id = head.request_id
        self._backfill_budget = free
        # It may have been the head before, until another took its place.
        self._backfill_used = head.shadow.backfilled
        if self._backfill_used:
            return False
        behind = next(
            (
                r
                for r in self._waiting_requests()
                if r is not head
                and not self.scheduler._is_blocked_waiting_status(r.status)
                and r.num_computed_tokens == 0
            ),
            None,
        )
        if behind is None:
            return False
        blocks, num_local, _ = self.kv_cache_manager.get_computed_blocks(behind)
        need = self._full_need(
            behind, new_computed_blocks=blocks, num_new_computed_tokens=num_local
        )
        reserved = self.scheduler._inflight_prefill_reserved_blocks()
        return need + self._watermark() + reserved <= free

    def _end_head(self, request: Request) -> None:
        """`request` was admitted: the next blocked head gets a new budget."""
        request.shadow.backfilled = False
        if request.request_id == self._blocked_head_id:
            self._blocked_head_id = None
            self._backfill_budget = 0
            self._backfill_used = False

    def _can_start(self, request: Request) -> bool:
        """Whether a blocked head may start without being admitted."""
        if request.status == RequestStatus.PREEMPTED:
            # A shadow that gave way in full, not a really preempted request.
            if (
                not request.shadow.ever_gave_way
                or request.num_preemptions
                or request.num_computed_tokens
            ):
                return False
        elif request.status != RequestStatus.WAITING or (
            request.num_computed_tokens and request.num_preemptions
        ):
            return False
        return (
            self.scheduler.scheduler_reserve_full_isl
            and self.shadow is None
            and not self._awaits_release(request)
        )

    def _start_shadow(
        self,
        request: Request,
        num_new_tokens: int,
        num_computed_tokens: int,
        num_scheduled_tokens: dict[str, int],
        now: float,
        cache_hits: dict[str, Any],
    ) -> EarlyStart | None:
        chunk = min(num_new_tokens, request.num_tokens - 1 - num_computed_tokens)
        if chunk <= 0:
            return None
        # Admitted for a load but not for the rest: a shadow reserves nothing.
        self.scheduler._inflight_prefills.discard(request)
        chunk = self._chunk_tokens(chunk, num_scheduled_tokens)
        if chunk <= 0 or not self._tbt_ok(
            chunk, num_computed_tokens, num_scheduled_tokens, now
        ):
            return None
        blocks, chunk = self._allocate_chunk(
            request,
            chunk,
            num_computed_tokens,
            num_lookahead_tokens=self.scheduler.num_lookahead_tokens,
            reserved_blocks=self._shadow_reserve(num_scheduled_tokens),
            has_scheduled_reqs=bool(self.scheduler.running),
            **cache_hits,
        )
        if blocks is None:
            return None
        return EarlyStart(blocks, chunk, cache_hits["num_external_computed_tokens"])

    # --- Loads before admission ---

    def lookup_next_piece(self, request: Request) -> int | None:
        """The tokens to load after the pieces `request` already holds, or None
        if the connector cannot tell yet."""
        if not (
            request.shadow.loading
            and request.status == RequestStatus.WAITING
            and request.num_computed_tokens % self.block_size == 0
            and request.num_computed_tokens < request.num_tokens - 1
        ):
            return 0
        assert self.scheduler.connector is not None
        tokens, is_async = self.scheduler.connector.get_num_new_matched_tokens(
            request, request.num_computed_tokens
        )
        return tokens if tokens is None or is_async else 0

    def _start_load(
        self,
        request: Request,
        num_computed_tokens: int,
        num_scheduled_tokens: dict[str, int],
        num_external_computed_tokens: int,
        new_computed_blocks: KVCacheBlocks,
        **alloc_kwargs: Any,
    ) -> EarlyStart | None:
        """Load the CPU-cached tokens of `request` into spare blocks, or the
        largest prefix of them that fits."""
        start = num_computed_tokens - num_external_computed_tokens
        reserve = self._load_reserve(num_scheduled_tokens)
        free = self._num_free_blocks()

        def allocate(tokens: int) -> KVCacheBlocks | None:
            return self.kv_cache_manager.allocate_slots(
                request,
                0,
                num_external_computed_tokens=tokens,
                new_computed_blocks=new_computed_blocks,
                delay_cache_blocks=True,
                reserved_blocks=reserve,
                has_scheduled_reqs=bool(self.scheduler.running),
                **alloc_kwargs,
            )

        tokens = num_external_computed_tokens
        blocks = allocate(tokens)
        if blocks is None:
            tokens = self._largest_piece(request, start, new_computed_blocks, reserve)
            if tokens > 0:
                blocks = allocate(tokens)
        if blocks is None:
            return None
        self.log(
            "reload_start",
            request,
            load_from=start,
            load_tokens=tokens,
            piece=tokens < num_external_computed_tokens,
            free_blocks_before=free,
            reserve=reserve,
            **self._resume(request),
        )
        self._load_in_flight = True
        return EarlyStart(blocks, 0, tokens)

    def _largest_piece(
        self,
        request: Request,
        start: int,
        new_computed_blocks: KVCacheBlocks,
        reserve: int,
    ) -> int:
        """Tokens of the largest CPU-cached piece from `start` that fits the
        spare blocks, or 0 if that is under a block."""
        if start % self.block_size:
            return 0
        # Blocks of the GPU prefix hit that leave the free queue.
        reused = self.kv_cache_manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=start,
            new_computed_blocks=new_computed_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=start,
            num_local_computed_tokens=start,
            num_tokens_main_model=start,
        )
        spare = self._num_free_blocks() - reserve - self._watermark() - reused
        cap = spare * self.block_size
        if cap < self.block_size:
            return 0
        assert self.scheduler.connector is not None
        request.shadow.load_cap = cap
        try:
            tokens, _ = self.scheduler.connector.get_num_new_matched_tokens(
                request, start
            )
        finally:
            request.shadow.load_cap = None
        if not tokens or tokens < self.block_size or tokens > cap:
            return 0
        return tokens

    def _find_load(self, landed: bool) -> bool:
        """Whether a head is loading before admission (with `landed`, also one
        whose load is in but that is not back in the queue yet)."""
        return any(
            r.shadow.loading
            and r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            and (
                landed or r.request_id not in self.scheduler.finished_recving_kv_req_ids
            )
            for r in self._waiting_requests()
        )

    def _parked_head(self, other_than: Request | None = None) -> Request | None:
        """The first head waiting with loaded pieces, if any."""
        return next(
            (
                r
                for r in self._waiting_requests()
                if r.shadow.loading
                and r is not other_than
                and r.status == RequestStatus.WAITING
                and self.scheduler._num_request_blocks(r.request_id) > 0
            ),
            None,
        )

    def _release_parked(self, head: Request) -> None:
        """A parked head gives back all of its blocks."""
        self.log("park_yield", head)
        self.scheduler._free_request_blocks(head)
        head.num_computed_tokens = 0
        head.shadow.loading = False
        self._stop_until_release(head, "park_backoff")

    def _reclaim_parked(self, request: Request) -> None:
        """`request` does not fit and no admitted request is left whose finish
        would make room: another parked head gives back its pieces, which
        otherwise only a running request makes it do."""
        scheduler = self.scheduler
        if (
            scheduler._inflight_prefills
            or scheduler.deferred_frees
            or any(r is not self.shadow for r in scheduler.running)
        ):
            return
        for r in self._waiting_requests():
            if (
                r is not request
                and r.shadow.loading
                and r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            ):
                # Not reached by the waiting loop since its load landed.
                scheduler._try_promote_blocked_waiting_request(r)
        head = self._parked_head(other_than=request)
        if head is not None:
            self._release_parked(head)

    # --- Block accounting ---

    def _num_free_blocks(self) -> int:
        return self.block_pool.get_num_free_blocks()

    def _watermark(self) -> int:
        return self.kv_cache_manager.watermark_blocks if self.scheduler.running else 0

    def _decode_growth(
        self,
        num_scheduled_tokens: dict[str, int],
        num_tokens: int,
        skip: Container[Request] = (),
    ) -> int:
        """Blocks the decoding requests (other than those in `skip`) open with
        their next `num_tokens` tokens."""
        growth = 0
        for r in self.scheduler.running:
            tokens = r.num_computed_tokens + num_scheduled_tokens.get(r.request_id, 0)
            if r is self.shadow or tokens < r.num_prompt_tokens or r in skip:
                continue
            end = min(tokens + num_tokens, self.scheduler.max_model_len)
            held = self.scheduler._num_request_blocks(r.request_id)
            growth += max(0, cdiv(end, self.block_size) - held)
        return growth

    def _shadow_reserve(self, num_scheduled_tokens: dict[str, int]) -> int:
        """Blocks a shadow chunk leaves free: the rest of the admitted prompts
        and the next token of the decoding requests."""
        return self.scheduler._inflight_prefill_reserved_blocks() + self._decode_growth(
            num_scheduled_tokens, 1
        )

    def _load_reserve(self, num_scheduled_tokens: dict[str, int]) -> int:
        """Blocks to leave free next to a load before admission: what
        `_shadow_reserve` counts, but with LOAD_HEADROOM_TOKENS output tokens
        for every admitted request."""
        prefills = self.scheduler._inflight_prefills
        return sum(
            self.scheduler._request_remaining_blocks(r, LOAD_HEADROOM_TOKENS)
            for r in prefills
        ) + self._decode_growth(num_scheduled_tokens, LOAD_HEADROOM_TOKENS, prefills)

    def _full_need(
        self,
        request: Request,
        new_computed_blocks: KVCacheBlocks,
        num_new_computed_tokens: int,
        num_external_computed_tokens: int = 0,
        num_encoder_tokens: int = 0,
        extra_tokens: int = 0,
    ) -> int:
        """Free blocks that `request` takes for its full sequence, plus
        `extra_tokens`, as `allocate_slots` counts them."""
        max_model_len = self.scheduler.max_model_len
        num_local = request.num_computed_tokens + num_new_computed_tokens
        num_tokens = min(request.num_tokens + extra_tokens, max_model_len)
        return self.kv_cache_manager.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens,
            new_computed_blocks=new_computed_blocks.blocks,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=min(
                num_local + num_external_computed_tokens, max_model_len
            ),
            num_local_computed_tokens=num_local,
            num_tokens_main_model=num_tokens,
            apply_admission_cap=True,
        )

    # --- Shadow chunks ---

    def _chunk_tokens(self, cap: int, num_scheduled_tokens: dict[str, int]) -> int:
        """The shadow's chunk in this step, at most `cap`. The shadow itself is
        not scheduled yet."""
        decodes = sum(n == 1 for n in num_scheduled_tokens.values())
        return min(cap, max(0, self.tile - decodes))

    def _allocate_chunk(
        self, request: Request, chunk: int, num_computed_tokens: int, **kwargs: Any
    ) -> tuple[KVCacheBlocks | None, int]:
        """Allocate a chunk, cut back block by block to what fits."""
        blocks = self.kv_cache_manager.allocate_slots(request, chunk, **kwargs)
        end = num_computed_tokens + chunk
        while blocks is None:
            end = (end - 1) // self.block_size * self.block_size
            if end <= num_computed_tokens:
                break
            chunk = end - num_computed_tokens
            blocks = self.kv_cache_manager.allocate_slots(request, chunk, **kwargs)
        return blocks, chunk

    def _tbt_ok(
        self,
        chunk: int,
        num_computed_tokens: int,
        num_scheduled_tokens: dict[str, int],
        now: float,
    ) -> bool:
        """Whether the step stays within the TBT target with a shadow chunk of
        `chunk` tokens on top of `num_computed_tokens`.

        It does not if another request prefills (the step model only covers
        decodes and the chunk), if the predicted step time exceeds the target,
        or if a decoding request would fall behind its pace, one token per
        target since its first."""
        if self.tbt_slo_ms is None:
            return True
        num_decodes = kv_blocks = 0
        paces: list[tuple[int, float]] = []
        for r in self.scheduler.running:
            if r is self.shadow:
                continue
            # Requests after the shadow are not scheduled yet: count what they
            # would get.
            num_new = num_scheduled_tokens.get(
                r.request_id,
                r.num_tokens_with_spec
                + r.num_output_placeholders
                - r.num_computed_tokens,
            )
            if num_new > 1:
                return False
            if num_new == 1:
                num_decodes += 1
                kv_blocks += cdiv(r.num_computed_tokens + 1, self.block_size)
            if r.shadow.first_token_time is not None:
                # Outputs are processed a step late with async scheduling, so
                # the tokens in flight count too.
                num_output = r.num_output_tokens + r.num_output_placeholders
                paces.append((num_output, r.shadow.first_token_time))

        step_ms = 0.0
        if self.step_model is not None:
            c = self.step_model
            step_ms = (
                c[0]
                + c[1] * num_decodes
                + c[2] * kv_blocks * self.block_size
                + c[3] * chunk
                + c[4] * chunk * num_computed_tokens
                + c[5] * chunk * chunk
            )
        return step_ms <= self.tbt_slo_ms and all(
            self.tbt_slo_ms * n - (now - first) * 1000 - step_ms >= 0
            for n, first in paces
        )

    def log(self, event: str, request: Request, **extra: Any) -> None:
        """Log an event to VLLM_RESEARCH_SHADOW_LOG."""
        if not self.log_path:
            return
        scheduler = self.scheduler
        append_log(
            self.log_path,
            {
                "event": event,
                "request_id": request.request_id,
                "num_prompt_tokens": request.num_prompt_tokens,
                "num_computed_tokens": request.num_computed_tokens,
                "held_blocks": scheduler._num_request_blocks(request.request_id),
                "num_free_blocks": self._num_free_blocks(),
                "num_running": len(scheduler.running),
                "num_waiting": len(scheduler.waiting) + len(scheduler.skipped_waiting),
                **extra,
            },
        )
