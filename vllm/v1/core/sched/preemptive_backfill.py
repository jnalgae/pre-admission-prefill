# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preemptive backfill: admit requests past memory-blocked ones, and preempt
them again once that lets a blocked one in.

This reimplements the rules of FlashGen-Sched, the scheduler of FlashGen
(ASPLOS '25), as a baseline to compare against. FlashGen-Cache is not included:
a preempted request gets its KV back from the prefix cache or the configured KV
connector, if any.

- A waiting request that does not fit in the free KV blocks is passed over, and
  the ones behind it are tried. There is no limit on how often.
- If the blocks of the running requests that arrived after it would make it
  fit, those are preempted ("revoked") latest arrival first, until it does. It
  is then admitted in the same step, or once their blocks are free. If all of
  them would not be enough, none is revoked.
- Every preempted request goes back to the queue in arrival order, and a running
  request that is short of blocks preempts the latest arrival.

Enabled by VLLM_RESEARCH_PREEMPTIVE_BACKFILL=1.
"""

import itertools
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.sched.scheduler import Scheduler


class UndoneWork(NamedTuple):
    """What revoked requests had been scheduled in this step."""

    num_requests: int
    num_tokens: int
    num_encoder_embeds: int


class PreemptiveBackfill:
    """The preemptive backfill policy of one scheduler."""

    def __init__(self, scheduler: "Scheduler") -> None:
        if scheduler.shadow_prefill is not None:
            raise ValueError(
                "VLLM_RESEARCH_PREEMPTIVE_BACKFILL and VLLM_RESEARCH_SHADOW are "
                "exclusive"
            )
        if scheduler.policy != SchedulingPolicy.FCFS:
            raise ValueError("VLLM_RESEARCH_PREEMPTIVE_BACKFILL supports FCFS only")
        self.scheduler = scheduler
        self.kv_cache_manager = scheduler.kv_cache_manager

        self._arrivals = itertools.count(1)
        # The request whose revoked blocks are still in deferred frees.
        self._hold_id: str | None = None
        # The requests revoked in this step.
        self._revoked: list[Request] = []
        # Exclusive block ids per running request, valid until blocks change.
        self._exclusive: dict[str, set[int]] = {}

    # --- Arrival order ---

    def on_add(self, request: Request) -> None:
        request.arrival_index = next(self._arrivals)

    @staticmethod
    def _arrival(request: Request) -> tuple[float, int]:
        return (request.arrival_time, request.arrival_index)

    def latest_arrival(self) -> Request:
        """The running request to preempt when another is short of blocks."""
        return max(self.scheduler.running, key=self._arrival)

    def requeue(self, request: Request) -> None:
        """Put a preempted request at its arrival-order position in the waiting
        order (skipped_waiting, then waiting) instead of the front."""
        arrival = self._arrival(request)
        for queue in (self.scheduler.skipped_waiting, self.scheduler.waiting):
            assert isinstance(queue, FCFSRequestQueue)
            for i, other in enumerate(queue):
                if self._arrival(other) > arrival:
                    queue.insert(i, request)
                    return
        self.scheduler.waiting.add_request(request)

    # --- Waiting queue ---

    def begin_admission(self) -> None:
        """Start a pass over the waiting queue."""
        self._revoked = []
        self._exclusive.clear()

    def was_revoked(self, request: Request) -> bool:
        """Whether `request` was revoked in this step: it does not resume yet."""
        return request in self._revoked

    def must_wait(self, request: Request) -> bool:
        """Whether blocks revoked for a request that arrived before `request`
        are still on their way back."""
        if self._hold_id is None:
            return False
        scheduler = self.scheduler
        hold = scheduler.requests.get(self._hold_id)
        if hold is None or hold.is_finished() or not scheduler.deferred_frees:
            self._hold_id = None
            return False
        return request is not hold and self._arrival(request) > self._arrival(hold)

    def on_allocated(self, request: Request) -> None:
        """`request` got its blocks and left the queue."""
        self._exclusive.clear()
        if self._hold_id == request.request_id:
            self._hold_id = None

    def revoke_and_allocate(
        self,
        request: Request,
        num_new_tokens: int,
        now: float,
        admitted: Iterable[Request],
        scheduled_running_reqs: list[Request],
        num_scheduled_tokens: dict[str, int],
        req_to_new_blocks: dict[str, KVCacheBlocks],
        scheduled_spec_decode_tokens: dict[str, list[int]],
        scheduled_encoder_inputs: dict[str, list[int]],
        alloc_kwargs: dict[str, Any],
    ) -> tuple[KVCacheBlocks | None, UndoneWork]:
        """`request` failed admission. Revoke running requests that arrived
        after it, if that makes it fit, and undo their schedule in this step.

        Args:
            request: The waiting request.
            num_new_tokens: The tokens it gets if admitted.
            now: The time of this step.
            admitted: The requests admitted in this step, which are kept.
            scheduled_running_reqs: The running requests scheduled in this step.
            num_scheduled_tokens: The tokens scheduled so far in this step.
            req_to_new_blocks: The blocks allocated so far in this step.
            scheduled_spec_decode_tokens: As in the scheduler output.
            scheduled_encoder_inputs: As in the scheduler output.
            alloc_kwargs: Its other `allocate_slots` arguments, except those that
                depend on the running requests.

        Returns:
            Its blocks (None if it is not admitted now) and the undone work.
        """
        scheduler = self.scheduler
        load_kv_async = alloc_kwargs["delay_cache_blocks"]
        blocks = None
        num_requests = num_tokens = num_embeds = 0
        for victim in self._find_victims(
            request, num_new_tokens, admitted, alloc_kwargs
        ):
            scheduler.running.remove(victim)
            if victim in scheduled_running_reqs:
                victim_id = victim.request_id
                scheduled_running_reqs.remove(victim)
                num_requests += 1
                num_tokens += num_scheduled_tokens.pop(victim_id)
                req_to_new_blocks.pop(victim_id)
                scheduled_spec_decode_tokens.pop(victim_id, None)
                num_embeds += sum(
                    victim.get_num_encoder_embeds(i)
                    for i in scheduled_encoder_inputs.pop(victim_id, ())
                )
            scheduler._preempt_request(
                victim, now, drop_stale_output=scheduler.requires_kv_delivery
            )
            self._exclusive.clear()
            self._revoked.append(victim)
            blocks = self.kv_cache_manager.allocate_slots(
                request,
                num_new_tokens,
                reserved_blocks=self._reserved_blocks(load_kv_async),
                has_scheduled_reqs=bool(scheduler.running),
                **alloc_kwargs,
            )
            if blocks is not None:
                break
            self._hold_id = request.request_id
        return blocks, UndoneWork(num_requests, num_tokens, num_embeds)

    def _find_victims(
        self,
        request: Request,
        num_new_tokens: int,
        admitted: Iterable[Request],
        alloc_kwargs: dict[str, Any],
    ) -> list[Request]:
        """The fewest latest arrivals after `request` whose blocks make it fit,
        latest first; none if all of them would not.

        Blocks already on their way back (deferred frees) count as free, and so
        do those of victims with a step in flight: `request` then waits for
        them. A victim's block counts only if no other request holds it and it
        is not a prefix hit of `request`, which would take it out of the free
        blocks again."""
        scheduler = self.scheduler
        arrival = self._arrival(request)
        admitted_ids = {r.request_id for r in admitted}
        later = sorted(
            (
                r
                for r in scheduler.running
                if r.request_id not in admitted_ids and self._arrival(r) > arrival
            ),
            key=self._arrival,
        )
        if not later:
            return []
        short = self._blocks_short(
            request,
            num_new_tokens,
            reserved_blocks=self._reserved_blocks(
                alloc_kwargs["delay_cache_blocks"], without=later
            ),
            has_scheduled_reqs=len(scheduler.running) > len(later),
            **alloc_kwargs,
        )
        short -= sum(len(blocks) for _, blocks in scheduler.deferred_frees)
        held = sum(scheduler._num_request_blocks(r.request_id) for r in later)
        if short <= 0 or short > held:
            return []
        hit_ids = {
            block.block_id
            for group in alloc_kwargs["new_computed_blocks"].blocks
            for block in group
            if block.ref_cnt == 1
        }
        victims: list[Request] = []
        reclaimable = 0
        for r in reversed(later):
            reclaimable += len(self._exclusive_blocks(r) - hit_ids)
            victims.append(r)
            if reclaimable >= short:
                return victims
        return []

    # --- Block accounting ---

    def _exclusive_blocks(self, request: Request) -> set[int]:
        """Ids of the blocks only `request` holds (freed with it)."""
        block_ids = self._exclusive.get(request.request_id)
        if block_ids is None:
            block_ids = {
                block.block_id
                for group in self.kv_cache_manager.get_blocks(request.request_id).blocks
                for block in group
                if block.ref_cnt == 1 and not block.is_null
            }
            self._exclusive[request.request_id] = block_ids
        return block_ids

    def _reserved_blocks(
        self, load_kv_async: bool, without: Iterable[Request] = ()
    ) -> int:
        """The blocks an admission has to leave free, as in `schedule()`, with
        the requests in `without` gone."""
        if not load_kv_async:
            return 0
        gone_ids = {r.request_id for r in without}
        return sum(
            self.scheduler._request_remaining_blocks(r)
            for r in self.scheduler._inflight_prefills
            if r.request_id not in gone_ids
        )

    def _blocks_short(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int,
        new_computed_blocks: KVCacheBlocks,
        num_lookahead_tokens: int,
        num_external_computed_tokens: int,
        delay_cache_blocks: bool,
        num_encoder_tokens: int,
        full_sequence_must_fit: bool,
        reserved_blocks: int,
        has_scheduled_reqs: bool,
    ) -> int:
        """Free blocks `allocate_slots` would be short of with these arguments
        (<= 0: it fits). Mirrors its checks without allocating; it ignores the
        sliding-window blocks `allocate_slots` frees first."""
        mgr = self.kv_cache_manager
        max_model_len = self.scheduler.max_model_len
        computed = new_computed_blocks.blocks
        if mgr.retained_hit_group_ids:
            reused = num_new_computed_tokens + num_external_computed_tokens
            groups = list(computed)
            for group_id in mgr.retained_hit_group_ids:
                group_block_size = mgr.coordinator.single_type_managers[
                    group_id
                ].block_size
                groups[group_id] = groups[group_id][: -(-reused // group_block_size)]
            computed = tuple(groups)
        num_local = request.num_computed_tokens + num_new_computed_tokens
        total_computed = min(num_local + num_external_computed_tokens, max_model_len)
        watermark = 0
        if has_scheduled_reqs and request.status in (
            RequestStatus.WAITING,
            RequestStatus.PREEMPTED,
        ):
            watermark = mgr.watermark_blocks
        free = mgr.block_pool.get_num_free_blocks()
        num_tokens_main_model = total_computed + num_new_tokens
        need = mgr.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=min(num_tokens_main_model + num_lookahead_tokens, max_model_len),
            new_computed_blocks=computed,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=num_local + num_external_computed_tokens,
            num_local_computed_tokens=num_local,
            num_tokens_main_model=num_tokens_main_model,
        )
        short = need + watermark - (free - reserved_blocks)
        if full_sequence_must_fit:
            full_num_tokens = min(request.num_tokens, max_model_len)
            need = mgr.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=full_num_tokens,
                new_computed_blocks=computed,
                num_encoder_tokens=num_encoder_tokens,
                total_computed_tokens=total_computed,
                num_local_computed_tokens=num_local,
                num_tokens_main_model=full_num_tokens,
                apply_admission_cap=True,
            )
            short = max(short, need + watermark - free)
        return short
