# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shadow prefill (VLLM_RESEARCH_SHADOW, off by default): a blocked queue head
prefills in spare blocks without being admitted, gives back the tail a running
request is short of, and keeps its place in the queue."""

import json
import os

import pytest

from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler, mock_kv

BLOCK = 16
CHUNK = 32
# _setup runs three decoders, so the tile-fit chunk is CHUNK.
TILE = 3 + CHUNK


def _make(
    monkeypatch,
    shadow=True,
    tile=TILE,
    num_blocks=100,
    slo_ms=None,
    step_model=None,
    log_dir=None,
    ballast=0,
    **scheduler_kwargs,
):
    """A scheduler. `ballast` blocks are taken from its pool, for
    `_free_ballast`."""
    for key, value in (
        ("VLLM_RESEARCH_SHADOW", "1" if shadow else None),
        ("VLLM_RESEARCH_SHADOW_TILE", tile),
        ("VLLM_RESEARCH_SHADOW_TBT_SLO_MS", slo_ms),
        ("VLLM_RESEARCH_SHADOW_STEP_MODEL", step_model),
        ("VLLM_RESEARCH_SHADOW_LOG", log_dir and log_dir / "shadow.jsonl"),
        ("VLLM_PREEMPTION_LOG", log_dir and log_dir / "preemption.jsonl"),
    ):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, str(value))
    scheduler = create_scheduler(
        enable_prefix_caching=True,
        num_blocks=num_blocks + ballast,
        block_size=BLOCK,
        **scheduler_kwargs,
    )
    assert scheduler.scheduler_reserve_full_isl
    if ballast:
        pool = scheduler.kv_cache_manager.block_pool
        scheduler.ballast = pool.get_new_blocks(ballast)
    return scheduler


def _no_hits():
    """A connector without hits. It cannot follow a partial free, so a shadow
    gives way in full."""
    return mock_kv(matched_tokens=0, is_async=False)


def _is_shadow(scheduler, request):
    return scheduler.shadow_prefill.shadow is request


def _free_ballast(scheduler):
    """Room that is no request's release."""
    scheduler.kv_cache_manager.block_pool.free_blocks(scheduler.ballast)


def _events(path, event=None):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [r for r in map(json.loads, f) if event in (None, r.get("event"))]


def _free(scheduler):
    return scheduler.kv_cache_manager.block_pool.get_num_free_blocks()


def _step(scheduler, finished_recving=None):
    out = scheduler.schedule()
    req_ids = list(out.num_scheduled_tokens)
    sampled = [[] if scheduler.requests[r].is_prefill_chunk else [0] for r in req_ids]
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
            kv_connector_output=(
                KVConnectorOutput(finished_recving=finished_recving)
                if finished_recving
                else None
            ),
        ),
    )
    return out


def _req(idx, name, num_tokens, max_tokens=400):
    """Request `idx` of a batch: its prompt is token id `idx`, so requests
    with different indices share no prefix."""
    return create_requests(
        idx + 1,
        num_tokens=num_tokens,
        max_tokens=max_tokens,
        ignore_eos=True,
        req_ids=[f"_{i}" for i in range(idx)] + [name],
    )[idx]


def _setup(
    scheduler, long_extra_blocks=10, decode_steps=1, before_head=None, short=True
):
    """Three decoding requests, run for `decode_steps` steps (one output token
    each per step), then a long head that cannot fit and (optionally) a short
    request queued behind it."""
    decoders = [_req(i, f"d{i}", 320) for i in range(3)]
    for r in decoders:
        scheduler.add_request(r)
    for _ in range(decode_steps):
        _step(scheduler)
    assert all(r.status == RequestStatus.RUNNING for r in decoders)
    if before_head is not None:
        before_head()
    long_req = _req(3, "long", (_free(scheduler) + long_extra_blocks) * BLOCK, 4)
    scheduler.add_request(long_req)
    short_req = None
    if short:
        short_req = _req(4, "short", 32, max_tokens=4)
        scheduler.add_request(short_req)
    return decoders, long_req, short_req


def test_off_by_default(monkeypatch):
    scheduler = _make(monkeypatch, shadow=False)
    decoders, long_req, short_req = _setup(scheduler)
    for _ in range(5):
        out = _step(scheduler)
        assert "long" not in out.num_scheduled_tokens
    assert long_req.status == RequestStatus.WAITING
    assert short_req.status == RequestStatus.WAITING
    assert scheduler.shadow_prefill is None


@pytest.mark.parametrize(
    "kwargs", [{"scheduling_policy": "priority"}, {"step_model": "1,2,3"}]
)
def test_unsupported_settings_are_refused(monkeypatch, kwargs):
    with pytest.raises(ValueError, match="VLLM_RESEARCH_SHADOW"):
        _make(monkeypatch, **kwargs)


def test_shadow_prefills_then_is_promoted(monkeypatch):
    scheduler = _make(monkeypatch)
    decoders, long_req, _ = _setup(scheduler, short=False)

    out = _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    assert long_req in scheduler.running
    assert out.num_scheduled_tokens["long"] == CHUNK

    for _ in range(6):
        out = _step(scheduler)
        assert not out.preempted_req_ids
        assert all(d in out.num_scheduled_tokens for d in ("d0", "d1", "d2"))
        assert out.num_scheduled_tokens.get("long", CHUNK) == CHUNK
    computed_as_shadow = long_req.num_computed_tokens
    assert computed_as_shadow >= 3 * CHUNK
    assert long_req.is_prefill_chunk
    assert long_req.num_preemptions == 0
    assert long_req not in scheduler._inflight_prefills

    # Room appears: the shadow is promoted in place and keeps its KV.
    scheduler.finish_requests(["d0", "d1"], RequestStatus.FINISHED_ABORTED)
    out = _step(scheduler)
    assert not _is_shadow(scheduler, long_req)
    assert long_req.status == RequestStatus.RUNNING
    assert not out.preempted_req_ids
    assert out.num_scheduled_tokens["long"] > CHUNK
    assert (
        long_req.num_computed_tokens
        == computed_as_shadow + out.num_scheduled_tokens["long"]
    )


def test_shadow_never_computes_last_prompt_token(monkeypatch):
    scheduler = _make(monkeypatch, tile=4096, num_blocks=200)
    decoders, long_req, _ = _setup(scheduler, long_extra_blocks=1, short=False)
    for _ in range(4):
        _step(scheduler)
        if not _is_shadow(scheduler, long_req):
            break
        assert long_req.num_computed_tokens <= long_req.num_tokens - 1
        assert long_req.is_prefill_chunk
        assert not long_req.output_token_ids


def test_tile_chunk_fills_tile_next_to_decodes(monkeypatch):
    scheduler = _make(monkeypatch, tile=3 + 40)
    decoders, long_req, _ = _setup(scheduler, long_extra_blocks=40, short=False)
    out = _step(scheduler)  # start (waiting loop)
    assert out.num_scheduled_tokens["long"] == 40
    out = _step(scheduler)  # grow (running loop)
    assert out.num_scheduled_tokens["long"] == 40
    scheduler.finish_requests(["d0"], RequestStatus.FINISHED_ABORTED)
    out = _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    assert out.num_scheduled_tokens["long"] == 41


def test_tile_no_shadow_when_decodes_fill_the_tile(monkeypatch):
    scheduler = _make(monkeypatch, tile=3)
    decoders, long_req, _ = _setup(scheduler, long_extra_blocks=40, short=False)
    for _ in range(2):
        out = _step(scheduler)
        assert "long" not in out.num_scheduled_tokens
        assert not _is_shadow(scheduler, long_req)


def test_tile_chunk_capped_by_spare_blocks(monkeypatch):
    scheduler = _make(monkeypatch, tile=3 + 1024)
    decoders, long_req, _ = _setup(scheduler, long_extra_blocks=60, short=False)
    # The decoders take their 21st block this step, and each needs no other
    # block for its next token: the shadow gets every other free block.
    spare = _free(scheduler) - 3
    out = _step(scheduler)
    assert out.num_scheduled_tokens["long"] == spare * BLOCK


def test_exact_reserve_counts_only_decoders_opening_a_block(monkeypatch):
    """The shadow leaves free only the blocks the decoders' next token opens:
    one each at a block boundary, none mid-block."""
    scheduler = _make(monkeypatch)
    _setup(scheduler, short=False)  # 320 tokens each: the next opens block 21
    assert scheduler.shadow_prefill._shadow_reserve({}) == 3

    scheduler = _make(monkeypatch)
    _setup(scheduler, decode_steps=2, short=False)  # 15 slots left in block 21
    assert scheduler.shadow_prefill._shadow_reserve({}) == 0


def test_slack_gate_pauses_shadow_without_yielding(monkeypatch):
    """A decoding request behind its SLO pace holds the shadow back for the
    step; the shadow keeps its KV and resumes once that request has slack
    again or is gone."""
    scheduler = _make(monkeypatch, slo_ms=1000)
    decoders, long_req, _ = _setup(
        scheduler, long_extra_blocks=40, decode_steps=2, short=False
    )
    d1 = decoders[1]
    assert d1.shadow.first_token_time is not None

    # d1's first token came 100 s ago: its slack is far below zero, so the
    # head does not start shadowing; it just keeps waiting.
    d1.shadow.first_token_time -= 100
    out = _step(scheduler)
    assert "long" not in out.num_scheduled_tokens
    assert long_req.status == RequestStatus.WAITING
    d1.shadow.first_token_time += 100

    out = _step(scheduler)
    assert out.num_scheduled_tokens["long"] == CHUNK

    def blocked_step():
        computed = long_req.num_computed_tokens
        out = _step(scheduler)
        assert "long" not in out.num_scheduled_tokens
        assert all(d.request_id in out.num_scheduled_tokens for d in decoders)
        # Not a yield: the shadow keeps its KV and the head of the queue.
        assert _is_shadow(scheduler, long_req)
        assert not long_req.shadow.gave_way
        assert long_req.num_computed_tokens == computed

    d1.shadow.first_token_time -= 100
    blocked_step()
    blocked_step()
    d1.shadow.first_token_time += 100
    out = _step(scheduler)
    assert out.num_scheduled_tokens["long"] == CHUNK

    d1.shadow.first_token_time -= 100
    blocked_step()
    scheduler.finish_requests(["d1"], RequestStatus.FINISHED_ABORTED)
    out = _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    assert out.num_scheduled_tokens["long"] == CHUNK + 1


def test_step_time_gate_skips_chunk_over_slo(monkeypatch):
    """The shadow chunk is skipped once the predicted step time
    (1, decodes, their KV tokens, chunk, chunk * context, chunk^2) exceeds the
    SLO; it is not a yield."""
    coef = [10.0, 1.0, 1e-4, 0.0, 0.0625, 0.0]
    scheduler = _make(monkeypatch, slo_ms=190, step_model=",".join(map(str, coef)))
    decoders, long_req, _ = _setup(scheduler, decode_steps=2, short=False)

    def predicted(context):
        kv = sum(-(-(d.num_computed_tokens + 1) // BLOCK) * BLOCK for d in decoders)
        return (
            coef[0] + coef[1] * len(decoders) + coef[2] * kv + coef[4] * CHUNK * context
        )

    # 13 + 2 * context ms: 32-token chunks run up to context 64.
    for context in (0, CHUNK, 2 * CHUNK):
        assert predicted(context) <= 190
        out = _step(scheduler)
        assert out.num_scheduled_tokens["long"] == CHUNK
    assert long_req.num_computed_tokens == 3 * CHUNK

    for _ in range(3):
        assert predicted(3 * CHUNK) > 190
        out = _step(scheduler)
        assert "long" not in out.num_scheduled_tokens
        assert _is_shadow(scheduler, long_req)
        assert not long_req.shadow.gave_way
        assert long_req.num_computed_tokens == 3 * CHUNK


def test_backfill_request_behind_new_head_first(monkeypatch, tmp_path):
    """At onset the request right behind the blocked head fits the free
    blocks: it is admitted first, and the head starts shadowing from the next
    step. The budget is what was free at the onset, less what it took."""
    scheduler = _make(monkeypatch, log_dir=tmp_path)
    decoders, long_req, short_req = _setup(scheduler, long_extra_blocks=40)
    # Each decoder takes its 21st block this step, before the head fails.
    f0 = _free(scheduler) - 3
    out = _step(scheduler)
    assert out.num_scheduled_tokens["short"] == 32
    assert "long" not in out.num_scheduled_tokens
    assert not _is_shadow(scheduler, long_req)
    [bf] = _events(tmp_path / "shadow.jsonl", "hf_backfill")
    assert (bf["request_id"], bf["head_id"], bf["need"]) == ("short", "long", 2)
    assert bf["budget_left"] == f0 - 2

    out = _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    # short decodes too now.
    assert out.num_scheduled_tokens["long"] == CHUNK - 1
    assert scheduler.shadow_prefill._backfill_budget == f0 - 2


def test_backfill_one_backfill_per_head(monkeypatch, tmp_path):
    """Two small requests behind the head: only the first is admitted ahead
    of it while it is blocked."""
    scheduler = _make(monkeypatch, log_dir=tmp_path)
    decoders, long_req, short_req = _setup(scheduler, long_extra_blocks=40)
    other = _req(7, "other", 32, max_tokens=4)
    scheduler.add_request(other)
    for _ in range(3):
        out = _step(scheduler)
        assert "other" not in out.num_scheduled_tokens
    assert _is_shadow(scheduler, long_req)
    assert short_req.status == RequestStatus.RUNNING
    assert other.status == RequestStatus.WAITING
    assert scheduler.shadow_prefill._backfill_budget >= 2
    log = tmp_path / "shadow.jsonl"
    assert [e["request_id"] for e in _events(log, "hf_backfill")] == ["short"]
    # The shadow stays last in running, behind what was admitted ahead of it.
    assert scheduler.running[-1] is long_req


def test_backfill_while_head_is_shadow(monkeypatch, tmp_path):
    scheduler = _make(monkeypatch, log_dir=tmp_path)
    decoders, long_req, _ = _setup(scheduler, long_extra_blocks=40, short=False)
    _step(scheduler)  # onset with nobody behind: the head shadows at once
    assert _is_shadow(scheduler, long_req)
    computed = long_req.num_computed_tokens
    late = _req(7, "late", 48, max_tokens=4)
    scheduler.add_request(late)
    out = _step(scheduler)
    assert out.num_scheduled_tokens["late"] == 48
    assert out.num_scheduled_tokens["long"] == CHUNK
    assert long_req.num_computed_tokens == computed + CHUNK
    assert scheduler.running[-1] is long_req
    [bf] = _events(tmp_path / "shadow.jsonl", "hf_backfill")
    assert (bf["request_id"], bf["head_id"], bf["need"]) == ("late", "long", 3)


def test_backfill_budget_does_not_grow_with_freed_blocks(monkeypatch, tmp_path):
    """Blocks freed after the onset are the head's: a request that fits the
    free blocks but not the remaining onset budget is refused, and so is a
    request behind it (only the first behind the head is a candidate)."""
    scheduler = _make(monkeypatch, log_dir=tmp_path)
    decoders, long_req, _ = _setup(scheduler, long_extra_blocks=40, short=False)
    _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    budget = scheduler.shadow_prefill._backfill_budget
    assert budget > 0

    scheduler.finish_requests(["d0"], RequestStatus.FINISHED_ABORTED)
    _step(scheduler)
    assert _is_shadow(scheduler, long_req)  # still does not fit
    mid = _req(7, "mid", (budget + 1) * BLOCK, max_tokens=4)
    tiny = _req(8, "tiny", 32, max_tokens=4)
    scheduler.add_request(mid)
    scheduler.add_request(tiny)
    # mid fits what is free now (with room for this step's shadow chunk and
    # decodes), just not the head's budget.
    assert budget + 1 + 4 <= _free(scheduler)
    for _ in range(3):
        out = _step(scheduler)
        assert "mid" not in out.num_scheduled_tokens
        assert "tiny" not in out.num_scheduled_tokens
    assert scheduler.shadow_prefill._backfill_budget == budget
    assert not _events(tmp_path / "shadow.jsonl", "hf_backfill")


def test_backfill_budget_and_count_reset_for_a_new_head(monkeypatch, tmp_path):
    scheduler = _make(monkeypatch, log_dir=tmp_path)
    decoders, long_req, short_req = _setup(scheduler, long_extra_blocks=10)
    _step(scheduler)  # short backfilled: the cap for this head is reached
    _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    scheduler.finish_requests(["d0", "d1"], RequestStatus.FINISHED_ABORTED)
    _step(scheduler)
    assert not _is_shadow(scheduler, long_req)
    assert long_req.status == RequestStatus.RUNNING
    assert scheduler.shadow_prefill._blocked_head_id is None

    scheduler.add_request(_req(7, "big", (_free(scheduler) + 30) * BLOCK))
    scheduler.add_request(_req(8, "small", 32, max_tokens=4))
    log = tmp_path / "shadow.jsonl"
    for _ in range(3):
        _step(scheduler)
        if len(_events(log, "hf_backfill")) == 2:
            break
    assert scheduler.shadow_prefill._blocked_head_id == "big"
    bf = _events(log, "hf_backfill")[1]
    assert (bf["request_id"], bf["head_id"]) == ("small", "big")


def test_request_resumed_ahead_of_shadow_is_not_starved(monkeypatch):
    """A request queued ahead of the head steps aside for an async KV load and
    resumes while the head is shadowing. It must run before the shadow, so the
    shadow's prefill does not take its budget once promoted."""
    scheduler = _make(
        monkeypatch,
        use_kv_connector=_no_hits(),
        max_num_batched_tokens=512,
        max_model_len=2048,
    )
    sync_kv = scheduler.connector.config
    loader = _req(5, "loader", 96, max_tokens=8)

    def start_async_load():
        scheduler.connector.config = mock_kv(matched_tokens=64, is_async=True)
        scheduler.add_request(loader)
        _step(scheduler)
        assert loader.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        scheduler.connector.config = sync_kv

    decoders, long_req, _ = _setup(
        scheduler, decode_steps=3, before_head=start_async_load, short=False
    )
    _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    _step(scheduler, finished_recving={"loader"})

    out = _step(scheduler)
    assert out.num_scheduled_tokens["loader"] == 96 - 64
    assert _is_shadow(scheduler, long_req)
    assert scheduler.running[-1] is long_req
    _step(scheduler)
    assert not loader.is_prefill_chunk

    scheduler.finish_requests(["d0", "d1"], RequestStatus.FINISHED_ABORTED)
    out = _step(scheduler)
    assert not _is_shadow(scheduler, long_req)
    assert out.num_scheduled_tokens["long"] > CHUNK
    assert out.num_scheduled_tokens.get("d2") == 1
    assert out.num_scheduled_tokens.get("loader") == 1


def _cpu_prefix_setup(monkeypatch):
    """A head whose next 64 tokens are CPU-cached; returns the requests and
    the external token counts passed to the connector on allocation (a load
    job per nonzero count)."""
    scheduler = _make(
        monkeypatch,
        use_kv_connector=_no_hits(),
    )
    decoders, long_req, short_req = _setup(scheduler)
    # The mock matches 64 tokens for every request, more than short has.
    scheduler.finish_requests(["short"], RequestStatus.FINISHED_ABORTED)
    loads: list[tuple[str, int]] = []
    connector = scheduler.connector
    orig = connector.update_state_after_alloc

    def spy(request, blocks, num_external_tokens):
        if num_external_tokens:
            loads.append((request.request_id, num_external_tokens))
        return orig(request, blocks, num_external_tokens)

    monkeypatch.setattr(connector, "update_state_after_alloc", spy)
    connector.config = mock_kv(matched_tokens=64, is_async=True)
    return scheduler, long_req, loads


def test_blocked_head_neither_loads_nor_shadows_cpu_part(monkeypatch):
    """Before admission a head with a CPU-cached prefix starts no load and is
    not shadow-prefilled over it; it keeps the queue. (It never gave way
    as a shadow.)"""
    scheduler, long_req, loads = _cpu_prefix_setup(monkeypatch)
    for _ in range(4):
        out = _step(scheduler)
        assert "long" not in out.num_scheduled_tokens
    assert loads == []
    assert long_req.status == RequestStatus.WAITING
    assert long_req.num_computed_tokens == 0
    assert not _is_shadow(scheduler, long_req)
    # With nothing in CPU beyond the GPU hit it shadows as usual.
    scheduler.connector.config = _no_hits()
    out = _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    assert out.num_scheduled_tokens["long"] == CHUNK
    assert loads == []


def test_cpu_prefix_loads_at_admission(monkeypatch):
    """Once it fits, the head is admitted the default way: the connector
    loads its CPU prefix as an in-flight prefill."""
    scheduler, long_req, loads = _cpu_prefix_setup(monkeypatch)
    _step(scheduler)
    assert loads == []
    scheduler.finish_requests(["d0", "d1"], RequestStatus.FINISHED_ABORTED)
    _step(scheduler)
    assert loads == [("long", 64)]
    assert long_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert long_req.num_computed_tokens == 64
    assert long_req in scheduler._inflight_prefills
    _step(scheduler, finished_recving={"long"})
    out = _step(scheduler)
    assert long_req.status == RequestStatus.RUNNING
    assert out.num_scheduled_tokens["long"] == long_req.num_prompt_tokens - 64


def test_head_with_loaded_prefix_shadows_the_rest(monkeypatch):
    """A head admitted at load start whose rest no longer fits once its CPU
    prefix is in (the decoders grew meanwhile) prefills the rest as a shadow
    instead of idling; it gives up its prefill reservation while it does."""
    scheduler = _make(monkeypatch, use_kv_connector=_no_hits())
    decoders, long_req, _ = _setup(scheduler, long_extra_blocks=-3, short=False)
    scheduler.connector.config = mock_kv(matched_tokens=64, is_async=True)
    _step(scheduler)
    assert long_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert long_req in scheduler._inflight_prefills
    scheduler.connector.config = _no_hits()
    for _ in range(16):  # the decoders each take one more block
        _step(scheduler)
    _step(scheduler, finished_recving={"long"})
    out = _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    assert long_req not in scheduler._inflight_prefills
    assert out.num_scheduled_tokens["long"] == CHUNK
    assert long_req.num_computed_tokens == 64 + CHUNK


def _yielded_head(
    monkeypatch,
    log_dir,
    cpu_end=None,
    hits=None,
    long_extra_blocks=40,
    **make_kwargs,
):
    """A head that gave way in full as a shadow, with d2 finished since, so
    there is room beyond its own cached blocks. The connector holds its tokens
    up to `cpu_end` (default: what it computed as a shadow, so the tail the
    decoders overwrote on GPU is a CPU hit) and those of other requests up to
    `hits[request_id]`, and caps lookups like the OffloadingConnector. Also
    returns the loads it is asked for."""
    scheduler = _make(
        monkeypatch,
        log_dir=log_dir,
        use_kv_connector=_no_hits(),
        **make_kwargs,
    )
    decoders, long_req, _ = _setup(scheduler, long_extra_blocks, short=False)
    computed = 0
    for _ in range(80):
        if _is_shadow(scheduler, long_req):
            computed = long_req.num_computed_tokens
        _step(scheduler)
        if long_req.shadow.gave_way:
            break
    assert long_req.status == RequestStatus.PREEMPTED
    end = computed // BLOCK * BLOCK if cpu_end is None else cpu_end

    def lookup(request, num_computed_tokens):
        cached = end if request is long_req else (hits or {}).get(request.request_id, 0)
        hit = max(0, min(cached, request.num_tokens - 1) - num_computed_tokens)
        if request.shadow.load_cap is not None:
            hit = min(hit, request.shadow.load_cap)
        hit = hit // BLOCK * BLOCK
        return hit, hit > 0

    loads: list[tuple[str, int]] = []

    def spy(request, blocks, num_external_tokens):
        if num_external_tokens:
            loads.append((request.request_id, num_external_tokens))

    monkeypatch.setattr(scheduler.connector, "get_num_new_matched_tokens", lookup)
    monkeypatch.setattr(scheduler.connector, "update_state_after_alloc", spy)
    scheduler.finish_requests(["d2"], RequestStatus.FINISHED_ABORTED)
    _, gpu_hit, _ = scheduler.kv_cache_manager.get_computed_blocks(long_req)
    assert 0 < gpu_hit < end
    return scheduler, decoders[:2], long_req, loads, gpu_hit


def test_reload_loads_cpu_part_then_shadows_the_rest(monkeypatch, tmp_path):
    """A head that gave way loads its CPU-cached tail before admission,
    without reserving the rest of its prompt and keeping the queue, then
    shadows the rest once it is in."""
    scheduler, _, long_req, loads, gpu_hit = _yielded_head(monkeypatch, tmp_path)
    _step(scheduler)
    [(_, cpu_part)] = loads
    end = gpu_hit + cpu_part
    assert long_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert long_req.shadow.loading
    assert long_req.num_computed_tokens == end
    assert long_req not in scheduler._inflight_prefills
    [ev] = _events(tmp_path / "shadow.jsonl", "reload_start")
    assert (ev["load_from"], ev["load_tokens"], ev["piece"]) == (
        gpu_hit,
        cpu_part,
        False,
    )

    # Still loading, it holds the queue: at most one request behind it is
    # admitted past it.
    for idx, name in ((7, "late"), (8, "later")):
        scheduler.add_request(_req(idx, name, 32, max_tokens=4))
    out = _step(scheduler, finished_recving={"long"})
    assert "late" in out.num_scheduled_tokens
    assert "later" not in out.num_scheduled_tokens
    out = _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    assert not long_req.shadow.loading
    # d0, d1 and late decode.
    assert out.num_scheduled_tokens["long"] == CHUNK
    assert long_req.num_computed_tokens == end + CHUNK
    assert loads == [("long", cpu_part)]
    events = [e["event"] for e in _events(tmp_path / "shadow.jsonl")]
    assert events[-4:] == ["reload_start", "hf_backfill", "reload_done", "start"]


def test_reload_piece_then_parked_piece_gives_way(monkeypatch, tmp_path):
    """When its CPU part does not fit, the head loads the largest prefix piece
    that does, leaving the load reserve free. Holding that piece in the queue, it
    gives it back first when a decoder needs a block."""
    scheduler, decoders, long_req, loads, gpu_hit = _yielded_head(
        monkeypatch, tmp_path, cpu_end=1 << 20
    )
    _step(scheduler)
    [ev] = _events(tmp_path / "shadow.jsonl", "reload_start")
    assert ev["piece"]
    assert loads == [("long", ev["load_tokens"])]
    assert ev["load_tokens"] < long_req.num_tokens - 1 - gpu_hit
    # Its own cached blocks are reused, not spare.
    spare = ev["free_blocks_before"] - ev["reserve"] - gpu_hit // BLOCK
    assert ev["load_tokens"] == spare * BLOCK
    assert _free(scheduler) == ev["reserve"]

    _step(scheduler, finished_recving={"long"})
    for _ in range(40):
        out = _step(scheduler)
        assert not out.preempted_req_ids
        if _events(tmp_path / "shadow.jsonl", "park_yield"):
            break
        # Loaded and parked: no room for another piece or a shadow chunk.
        assert long_req.status == RequestStatus.WAITING
        assert long_req.num_computed_tokens == gpu_hit + ev["load_tokens"]
        assert "long" not in out.num_scheduled_tokens
    assert all(d.num_preemptions == 0 for d in decoders)
    assert all(d.request_id in out.num_scheduled_tokens for d in decoders)
    assert long_req.num_computed_tokens == 0
    assert scheduler._num_request_blocks("long") == 0
    assert not long_req.shadow.loading


def test_reload_reserve_uses_five_token_horizon(monkeypatch):
    """the load reserve = the blocks in-flight prefills need for their full prompt
    and first 5 output tokens + those the decoders' next 5 tokens open; the
    shadow reserve covers prompts only and looks one decode token ahead."""
    scheduler = _make(
        monkeypatch,
        use_kv_connector=_no_hits(),
    )
    # 96 tokens: its first output token opens a block.
    loader = _req(5, "loader", 96, max_tokens=8)

    def start_async_load():
        scheduler.connector.config = mock_kv(matched_tokens=64, is_async=True)
        scheduler.add_request(loader)
        _step(scheduler)
        assert loader.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # 332 computed tokens each: block 21 has room for 4 more.
    _setup(scheduler, decode_steps=13, before_head=start_async_load, short=False)
    inflight = scheduler._inflight_prefill_reserved_blocks()
    assert inflight == 2  # loader holds 4 of its 6 blocks
    assert scheduler.shadow_prefill._shadow_reserve({}) == inflight
    assert scheduler.shadow_prefill._load_reserve({}) == inflight + 1 + 3


@pytest.mark.parametrize("cpu_hit", [0, 2 * BLOCK])
@pytest.mark.parametrize("outputs_fit", [True, False])
def test_admission_during_reload_leaves_load_reserve(
    monkeypatch, tmp_path, cpu_hit, outputs_fit
):
    """While the head loads CPU pieces it cannot give back, the request behind
    it (all on GPU, or async-loading a CPU-cached prefix) is admitted only if
    its full prompt and first 5 output tokens fit in free - the load reserve."""
    scheduler, decoders, long_req, _, _ = _yielded_head(
        monkeypatch, tmp_path, hits={"late": cpu_hit}
    )
    _step(scheduler)
    assert long_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    step_tokens = {d.request_id: 1 for d in decoders}
    for _ in range(16):
        if scheduler.shadow_prefill._load_reserve(step_tokens) > 0:
            break
        _step(scheduler)
    # No decoder opens a block this step; some within the next 5 tokens.
    assert scheduler.shadow_prefill._shadow_reserve(step_tokens) == 0
    reserve = scheduler.shadow_prefill._load_reserve(step_tokens)
    assert reserve > scheduler._inflight_prefill_reserved_blocks()
    room = _free(scheduler) - reserve
    assert room <= scheduler.shadow_prefill._backfill_budget
    # The prompt fills the room; its outputs fit only if it leaves 5 slots.
    late = _req(7, "late", room * BLOCK - (5 if outputs_fit else 0), max_tokens=4)
    scheduler.add_request(late)
    out = _step(scheduler)
    admitted = (
        late.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        if cpu_hit
        else "late" in out.num_scheduled_tokens
    )
    assert admitted == outputs_fit
    assert long_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS


@pytest.mark.parametrize(
    ("long_extra_blocks", "reloading", "promoted"),
    [
        (40, "loading", True),
        (41, "loading", False),
        (42, "loading", False),
        (41, "landed", False),
        (42, None, True),
    ],
)
def test_promotion_during_reload_leaves_load_reserve(
    monkeypatch, long_extra_blocks, reloading, promoted
):
    """While a head loads CPU pieces (or its load is in but it is not back in
    the queue), a shadow is promoted only if its full prompt and first 5
    output tokens fit in free - the load reserve (here d2's next 5 tokens open a
    block)."""
    scheduler = _make(
        monkeypatch,
        use_kv_connector=_no_hits(),
    )
    _, long_req, _ = _setup(scheduler, long_extra_blocks, decode_steps=13, short=False)
    _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    if reloading:
        # Stands for a head loading CPU pieces.
        loader = _req(5, "loader", BLOCK)
        scheduler.add_request(loader)
        loader.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        loader.shadow.loading = True
        if reloading == "landed":
            scheduler.finished_recving_kv_req_ids.add("loader")
    scheduler.finish_requests(["d0", "d1"], RequestStatus.FINISHED_ABORTED)
    # Without the reserve every case fits: 76 free, 74 / 75 / 76 needed.
    assert scheduler._request_remaining_blocks(long_req) <= _free(scheduler)
    out = _step(scheduler)
    assert _is_shadow(scheduler, long_req) != promoted
    assert not out.preempted_req_ids


def _release_setup(monkeypatch, log_dir, ballast=0, make=None, **setup_kwargs):
    """A shadow next to three decoders, which gives way in full."""
    make = {"use_kv_connector": _no_hits()} if make is None else make
    scheduler = _make(monkeypatch, log_dir=log_dir, ballast=ballast, **make)
    _, long_req, _ = _setup(scheduler, short=False, **setup_kwargs)
    _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    return scheduler, long_req


def _step_until(scheduler, done, limit=200):
    for _ in range(limit):
        out = _step(scheduler)
        if done():
            return out
    raise AssertionError("not reached")


def _abort(scheduler, *names):
    scheduler.finish_requests(list(names), RequestStatus.FINISHED_ABORTED)


def test_release_yielded_head_waits_for_a_finish(monkeypatch, tmp_path):
    """After giving way (its own blocks do not count), a head with room for
    its cached blocks and a chunk does not shadow again however long it waits,
    until a request finishes. Giving way is not a preemption of an admitted
    request, and it continues from the KV it computed."""
    scheduler, long_req = _release_setup(
        monkeypatch, tmp_path, ballast=10, long_extra_blocks=40
    )
    log = tmp_path / "shadow.jsonl"
    _step_until(scheduler, lambda: long_req.shadow.gave_way)
    [backoff] = _events(log, "backoff")
    assert (backoff["waits_for"], backoff["releases"]) == ("release", 0)
    [preempt] = _events(tmp_path / "preemption.jsonl")
    assert (preempt["request_id"], preempt["shadow"]) == ("long", True)
    assert long_req.status == RequestStatus.PREEMPTED
    assert long_req.num_preemptions == 0
    assert scheduler.waiting.peek_request() is long_req
    _free_ballast(scheduler)
    for _ in range(12):
        assert "long" not in _step(scheduler).num_scheduled_tokens
    _abort(scheduler, "d2")
    _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    first, again = _events(log, "start")
    assert "releases_since_yield" not in first
    assert again["releases_since_yield"] == 1
    assert again["gpu_hit_tokens"] > 0


def test_release_counts_real_preemption_in_the_same_step(monkeypatch, tmp_path):
    """What the shadow gives back is too little, so d2 is really preempted in
    the same schedule(): that is a release. Aborting d2 in the queue, where it
    holds no blocks, is not another one."""
    scheduler = _make(
        monkeypatch, num_blocks=66, log_dir=tmp_path, use_kv_connector=_no_hits()
    )
    decoders, long_req, _ = _setup(scheduler, long_extra_blocks=40, short=False)
    out = _step_until(scheduler, lambda: long_req.shadow.gave_way)
    assert out.preempted_req_ids == {"long", "d2"}
    assert decoders[2].num_preemptions == 1
    _abort(scheduler, "d2")
    _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    start = _events(tmp_path / "shadow.jsonl", "start")[-1]
    assert start["releases_since_yield"] == 1


def test_release_waiting_head_is_still_admitted(monkeypatch, tmp_path):
    """Full-input admission does not wait for a release."""
    scheduler, long_req = _release_setup(
        monkeypatch, tmp_path, ballast=40, long_extra_blocks=10
    )
    _step_until(scheduler, lambda: long_req.shadow.gave_way)
    _step(scheduler)
    assert long_req.status == RequestStatus.PREEMPTED
    _free_ballast(scheduler)
    _step(scheduler)
    assert long_req.status == RequestStatus.RUNNING
    assert not _is_shadow(scheduler, long_req)
    assert len(_events(tmp_path / "shadow.jsonl", "start")) == 1


def test_release_ignores_unadmitted_holders(monkeypatch, tmp_path):
    """Aborting a shadow releases blocks nobody was admitted to."""
    scheduler, _ = _release_setup(monkeypatch, tmp_path, long_extra_blocks=40)
    _abort(scheduler, "long")
    assert scheduler.shadow_prefill._releases == 0
    _abort(scheduler, "d0")
    assert scheduler.shadow_prefill._releases == 1


def test_release_cache_reset_leaves_no_head_waiting_forever(monkeypatch, tmp_path):
    """A cache reset preempts a shadow that runs alone: no release can follow,
    but everything is free and the head is admitted."""
    scheduler, long_req = _release_setup(monkeypatch, tmp_path)
    _abort(scheduler, "d0", "d1", "d2")
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert long_req.status == RequestStatus.PREEMPTED
    _step(scheduler)
    assert long_req.status == RequestStatus.RUNNING
    assert not _is_shadow(scheduler, long_req)


def test_release_parked_head_waits_after_giving_back_its_piece(monkeypatch, tmp_path):
    """Both resumes of a head with a CPU hit, after its shadow gave way and
    after it gave back a loaded piece, need a release of their own."""
    scheduler, _, long_req, loads, _ = _yielded_head(
        monkeypatch,
        tmp_path,
        cpu_end=1 << 20,
        long_extra_blocks=60,
        ballast=10,
    )
    log = tmp_path / "shadow.jsonl"
    _step(scheduler)
    [first] = _events(log, "reload_start")
    assert first["releases_since_yield"] == 1
    _step(scheduler, finished_recving={"long"})
    _step_until(scheduler, lambda: _events(log, "park_yield"))
    [backoff] = _events(log, "park_backoff")
    assert (backoff["waits_for"], backoff["releases"]) == ("release", 1)
    _free_ballast(scheduler)
    for _ in range(12):
        _step(scheduler)
    assert len(loads) == 1
    _abort(scheduler, "d1")
    _step(scheduler)
    assert len(loads) == 2
    assert long_req.shadow.loading
    assert _events(log, "reload_start")[-1]["releases_since_yield"] == 1


def _stopped_shadow(monkeypatch, log_dir, make=None):
    """A shadow a decoder needs blocks from while a step that may write them
    is in flight ("stop_deferred")."""
    scheduler, long_req = _release_setup(
        monkeypatch, log_dir, ballast=6, make=make, long_extra_blocks=40
    )
    scheduler.defer_block_free = True
    scheduler.processed_step_seq = scheduler.sched_step_seq
    log = log_dir / "shadow.jsonl"
    for _ in range(80):
        long_req.last_sched_seq = scheduler.sched_step_seq + 100
        _step(scheduler)
        if _events(log, "stop_deferred"):
            break
    assert _is_shadow(scheduler, long_req)
    return scheduler, long_req, log


def test_release_stopped_shadow_grows_again_after_a_release(monkeypatch, tmp_path):
    """The decoders got their blocks elsewhere: the shadow keeps its own but
    does not grow until a release, then does."""
    scheduler, long_req, log = _stopped_shadow(monkeypatch, tmp_path)
    computed = long_req.num_computed_tokens
    _step(scheduler)  # still in flight, still needed: logged once
    assert len(_events(log, "stop_deferred")) == 1
    long_req.last_sched_seq = 0
    _free_ballast(scheduler)
    for _ in range(12):
        out = _step(scheduler)
        assert {"d0", "d1", "d2"} <= set(out.num_scheduled_tokens)
        assert _free(scheduler) >= 3
        assert _is_shadow(scheduler, long_req)
        assert long_req.num_computed_tokens == computed
    _abort(scheduler, "d2")
    _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    assert long_req.num_computed_tokens > computed
    [regrow] = _events(log, "regrow")
    assert regrow["releases_since_yield"] == 1
    assert not _events(log, "backoff")


def test_release_stopped_shadow_waits_from_its_give_way(monkeypatch, tmp_path):
    """A finish between the stop and the give-way does not count for the
    latter, even if its blocks only come back later."""
    scheduler, long_req, log = _stopped_shadow(monkeypatch, tmp_path)
    d2 = scheduler.requests["d2"]
    d2.last_sched_seq = scheduler.sched_step_seq + 1
    long_req.last_sched_seq = 0
    _abort(scheduler, "d2")
    assert scheduler.deferred_frees
    _step(scheduler)
    assert long_req.status == RequestStatus.PREEMPTED
    [backoff] = _events(log, "backoff")
    assert backoff["releases"] == 1
    for _ in range(8):
        assert "long" not in _step(scheduler).num_scheduled_tokens
    assert not scheduler.deferred_frees
    _abort(scheduler, "d1")
    _step(scheduler)
    assert long_req.num_computed_tokens > 0


def _block_ids(scheduler, request):
    return list(scheduler.kv_cache_manager.get_block_ids(request.request_id)[0])


class _WorkerBlocks:
    """The block list of each request as the model runner keeps it: replaced
    for a new or resumed request, appended to for a running one."""

    def __init__(self):
        self.blocks: dict[str, list[int]] = {}

    def apply(self, scheduler, out):
        cached = out.scheduled_cached_reqs
        for rid in out.finished_req_ids:
            self.blocks.pop(rid, None)
        for new in out.scheduled_new_reqs:
            self.blocks[new.req_id] = list(new.block_ids[0])
        for rid, new_ids in zip(cached.req_ids, cached.new_block_ids):
            if rid in cached.resumed_req_ids:
                self.blocks[rid] = list(new_ids[0])
            elif new_ids is not None:
                self.blocks[rid].extend(new_ids[0])
        for rid in out.num_scheduled_tokens:
            want = scheduler.kv_cache_manager.get_block_ids(rid)[0]
            assert self.blocks[rid] == list(want), rid


def _step_with_worker(scheduler, worker):
    schedule = scheduler.schedule

    def spy():
        out = schedule()
        worker.apply(scheduler, out)
        return out

    scheduler.schedule = spy
    try:
        return _step(scheduler)
    finally:
        scheduler.schedule = schedule


def _trim_setup(monkeypatch, log_dir, **make):
    return _release_setup(
        monkeypatch,
        log_dir,
        make=make,
        long_extra_blocks=40,
    )


def test_trim_returns_only_the_tail_needed_in_the_same_step(monkeypatch, tmp_path):
    """The decoders take exactly the blocks they are short of from the
    shadow's tail and lose no step; the shadow stays, at the end of the blocks
    it kept."""
    scheduler, long_req = _trim_setup(monkeypatch, tmp_path)
    log = tmp_path / "shadow.jsonl"
    while not _events(log, "shadow_trim"):
        held, free = _block_ids(scheduler, long_req), _free(scheduler)
        computed = long_req.num_computed_tokens
        out = _step(scheduler)
    # All three decoders open a block in the same step.
    trims = _events(log, "shadow_trim")
    assert sum(e["blocks_returned"] for e in trims) == 3 - free
    assert {"d0", "d1", "d2"} <= set(out.num_scheduled_tokens)
    assert not out.preempted_req_ids
    assert _is_shadow(scheduler, long_req)
    assert long_req.num_preemptions == 0
    kept = _block_ids(scheduler, long_req)
    assert kept == held[: len(held) - (3 - free)]
    assert long_req.num_computed_tokens == len(kept) * BLOCK
    assert trims[-1]["blocks_kept"] == len(kept)
    assert sum(e["tokens_lost"] for e in trims) == computed - len(kept) * BLOCK
    assert not _events(log, "preempt")


@pytest.mark.parametrize("use_v2", [False, True])
@pytest.mark.parametrize("promoted", [False, True])
def test_trim_worker_block_list_is_replaced(monkeypatch, tmp_path, use_v2, promoted):
    """After a partial return, the next output of the shadow (a chunk, or its
    promotion) replaces the worker's block list: the worker still has the
    returned blocks."""
    scheduler, long_req = _trim_setup(monkeypatch, tmp_path, use_v2_model_runner=use_v2)
    worker = _WorkerBlocks()
    worker.blocks = {r.request_id: _block_ids(scheduler, r) for r in scheduler.running}
    log = tmp_path / "shadow.jsonl"
    while not _events(log, "shadow_trim"):
        _step_with_worker(scheduler, worker)
    assert len(worker.blocks["long"]) > len(_block_ids(scheduler, long_req))
    _abort(scheduler, *(("d0", "d1", "d2") if promoted else ("d2",)))
    for _ in range(3):
        out = _step_with_worker(scheduler, worker)
        assert "long" in out.num_scheduled_tokens
    assert bool(_events(log, "promote")) == promoted
    assert _is_shadow(scheduler, long_req) != promoted


def test_trim_does_not_grow_until_a_release(monkeypatch, tmp_path):
    """Free blocks that are no request's release do not let it grow. After a
    release it continues from the end of the blocks it kept."""
    scheduler, long_req = _trim_setup(monkeypatch, tmp_path)
    log = tmp_path / "shadow.jsonl"
    _step_until(scheduler, lambda: _events(log, "shadow_trim"))
    kept = long_req.num_computed_tokens
    for _ in range(40):
        assert "long" not in _step(scheduler).num_scheduled_tokens
        assert _is_shadow(scheduler, long_req)
    assert len(_events(log, "trim_stop")) == 1
    assert long_req.num_computed_tokens <= kept
    kept = long_req.num_computed_tokens
    _abort(scheduler, "d2")
    out = _step(scheduler)
    assert long_req.num_computed_tokens == kept + out.num_scheduled_tokens["long"]
    [regrow] = _events(log, "regrow")
    assert regrow["releases_since_yield"] == 1


def test_trim_recomputed_tail_is_cached_again(monkeypatch, tmp_path):
    """Blocks computed in place of returned ones enter the prefix cache."""
    scheduler, long_req = _trim_setup(monkeypatch, tmp_path)
    log = tmp_path / "shadow.jsonl"
    _step_until(scheduler, lambda: _events(log, "shadow_trim"))
    kept = len(_block_ids(scheduler, long_req))
    _abort(scheduler, "d1", "d2")
    _step(scheduler)
    manager = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
    full = long_req.num_computed_tokens // BLOCK
    assert full > kept
    assert all(b.block_hash for b in manager.req_to_blocks["long"][:full])


def test_trim_gives_way_in_full_before_a_real_preemption(monkeypatch, tmp_path):
    """Decoders take the shadow's blocks tail first, then all of them; only
    then is an admitted request preempted."""
    scheduler, long_req = _trim_setup(monkeypatch, tmp_path, num_blocks=70)
    decoders = [scheduler.requests[f"d{i}"] for i in range(3)]
    preempt = scheduler._preempt_request

    def spy(request, *args, **kwargs):
        if request is not long_req:
            assert scheduler._num_request_blocks("long") == 0
        return preempt(request, *args, **kwargs)

    monkeypatch.setattr(scheduler, "_preempt_request", spy)
    _step_until(scheduler, lambda: any(d.num_preemptions for d in decoders))
    events = [e["event"] for e in _events(tmp_path / "shadow.jsonl")]
    assert "shadow_trim" in events
    assert events.count("preempt") == 1


def test_trim_shared_tail_falls_back_to_full_give_way(monkeypatch, tmp_path):
    """Blocks another request also holds free nothing when returned: if the
    private ones do not cover the need, nothing is trimmed."""
    scheduler, long_req = _trim_setup(monkeypatch, tmp_path)
    log = tmp_path / "shadow.jsonl"
    manager = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
    for _ in range(80):
        blocks = list(manager.req_to_blocks["long"])
        scheduler.kv_cache_manager.block_pool.touch(blocks)
        out = _step(scheduler)
        scheduler.kv_cache_manager.block_pool.free_blocks(blocks)
        if long_req.shadow.gave_way:
            break
    assert "long" in out.preempted_req_ids
    assert long_req.status == RequestStatus.PREEMPTED
    assert not _events(log, "shadow_trim")


def test_trim_needs_a_connector_that_follows_it(monkeypatch, tmp_path):
    """A connector that keeps per-request block ids and is not told about the
    returned tail would store wrong blocks: the shadow gives way in full."""
    scheduler, long_req = _trim_setup(
        monkeypatch,
        tmp_path,
        use_kv_connector=_no_hits(),
    )
    out = _step_until(scheduler, lambda: long_req.shadow.gave_way)
    assert out.preempted_req_ids == {"long"}
    assert not _events(tmp_path / "shadow.jsonl", "shadow_trim")


def test_trim_waits_for_blocks_in_flight(monkeypatch, tmp_path):
    """Blocks a step in flight may still write are not returned; once it was
    processed, they are, without a full give-way."""
    scheduler, long_req, log = _stopped_shadow(monkeypatch, tmp_path, make={})
    assert not _events(log, "shadow_trim")
    long_req.last_sched_seq = 0
    _step_until(scheduler, lambda: _events(log, "shadow_trim"))
    assert _is_shadow(scheduler, long_req)
    assert not _events(log, "preempt")


@pytest.mark.parametrize("defer_block_free", [False, True])
def test_trim_with_one_step_unread(monkeypatch, tmp_path, defer_block_free):
    """Async scheduling: each step is scheduled before the previous one's
    output is read. The worker's block lists stay right through partial
    returns, no decoder is preempted, and everything finishes."""
    scheduler = _make(
        monkeypatch,
        log_dir=tmp_path,
        async_scheduling=True,
        use_v2_model_runner=True,
    )
    scheduler.defer_block_free = defer_block_free
    for i in range(3):
        scheduler.add_request(_req(i, f"d{i}", 320, max_tokens=60 + 40 * i))
    worker = _WorkerBlocks()
    unread = []
    long_req = None
    for step in range(400):
        out = scheduler.schedule()
        worker.apply(scheduler, out)
        req_ids = list(out.num_scheduled_tokens)
        sampled = [
            [] if scheduler.requests[r].is_prefill_chunk else [0] for r in req_ids
        ]
        unread.append((out, req_ids, sampled))
        if len(unread) < 2:
            continue
        out, req_ids, sampled = unread.pop(0)
        scheduler.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=req_ids,
                req_id_to_index={r: i for i, r in enumerate(req_ids)},
                sampled_token_ids=sampled,
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        if step == 2:
            long_req = _req(3, "long", (_free(scheduler) + 10) * BLOCK, 4)
            scheduler.add_request(long_req)
        if not scheduler.has_requests():
            break
    assert long_req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert not scheduler.requests
    assert _events(tmp_path / "shadow.jsonl", "shadow_trim")
    assert not _events(tmp_path / "preemption.jsonl")


def test_trim_parked_head_returns_only_the_tail_needed(monkeypatch, tmp_path):
    """A head parked in the queue with a loaded CPU piece gives back its tail
    and keeps waiting with the rest."""
    scheduler, decoders, long_req, loads, _ = _yielded_head(
        monkeypatch,
        tmp_path,
        cpu_end=1 << 20,
        long_extra_blocks=60,
    )
    monkeypatch.setattr(
        scheduler.connector, "on_tail_blocks_freed", lambda r: None, raising=False
    )
    log = tmp_path / "shadow.jsonl"
    _step(scheduler)
    _step(scheduler, finished_recving={"long"})
    while not _events(log, "park_trim"):
        held, free = _block_ids(scheduler, long_req), _free(scheduler)
        out = _step(scheduler)
    trims = _events(log, "park_trim")
    returned = sum(e["blocks_returned"] for e in trims)
    assert returned == len(decoders) - free
    assert {"d0", "d1"} <= set(out.num_scheduled_tokens)
    assert not _events(log, "park_yield")
    assert long_req.status == RequestStatus.WAITING
    assert long_req.shadow.loading
    assert _block_ids(scheduler, long_req) == held[: len(held) - returned]
    assert long_req.num_computed_tokens == (len(held) - returned) * BLOCK
    for _ in range(12):
        _step(scheduler)
    assert len(loads) == 1
    _abort(scheduler, "d1")
    _step(scheduler)
    assert len(loads) == 2


def _pending_head(monkeypatch, log_dir):
    """A head that just gave way and whose CPU stores are in flight: the
    connector answers its lookup with None while it is in the returned set."""
    scheduler = _make(
        monkeypatch,
        log_dir=log_dir,
        use_kv_connector=_no_hits(),
    )
    _, long_req, _ = _setup(scheduler, long_extra_blocks=40, short=False)
    pending: set[str] = set()
    lookup = scheduler.connector.get_num_new_matched_tokens
    monkeypatch.setattr(
        scheduler.connector,
        "get_num_new_matched_tokens",
        lambda r, n: (None, False) if r.request_id in pending else lookup(r, n),
    )
    return scheduler, long_req, pending


def test_hold_one_backfill_passes_a_head_with_pending_stores(monkeypatch, tmp_path):
    """While its lookup cannot be answered, a head that gave way keeps the
    queue: one request is admitted past it, the next ones wait."""
    scheduler, long_req, pending = _pending_head(monkeypatch, tmp_path)
    _step_until(scheduler, lambda: long_req.shadow.gave_way)
    pending.add("long")
    for i in range(3):
        scheduler.add_request(_req(4 + i, f"late{i}", 32))
    _abort(scheduler, "d2")
    out = _step(scheduler)
    passed = {r for r in out.num_scheduled_tokens if r.startswith("late")}
    assert passed == {"late0"}
    for _ in range(3):
        _step(scheduler)
    assert scheduler.requests["late1"].status == RequestStatus.WAITING

    pending.clear()
    _step(scheduler)
    assert _is_shadow(scheduler, long_req)


def test_hold_head_goes_before_later_requests_skipped_meanwhile(monkeypatch, tmp_path):
    """A later request skipped while the head ran as a shadow waits in
    skipped_waiting, which is tried before the queue the head returns to."""
    scheduler, long_req, pending = _pending_head(monkeypatch, tmp_path)
    late = _req(5, "late", 60 * BLOCK)
    scheduler.add_request(late)
    pending.add("late")
    _step_until(scheduler, lambda: long_req.shadow.gave_way)
    assert late in scheduler.skipped_waiting
    pending.clear()
    _abort(scheduler, "d2")
    _step(scheduler)
    assert _is_shadow(scheduler, long_req)
    assert late.num_computed_tokens == 0


def test_hold_really_preempted_requests_resume_before_the_head(monkeypatch, tmp_path):
    """The held head waits in skipped_waiting; admitted requests that were
    preempted go first all the same, and not as its one backfill."""
    scheduler, long_req, pending = _pending_head(monkeypatch, tmp_path)
    _step_until(scheduler, lambda: long_req.shadow.gave_way)
    pending.add("long")
    _step(scheduler)
    assert long_req in scheduler.skipped_waiting
    for name in ("d1", "d2"):
        request = scheduler.requests[name]
        scheduler.running.remove(request)
        scheduler._preempt_request(request, 0.0)
    out = _step(scheduler)
    assert {"d1", "d2"} <= set(out.num_scheduled_tokens)


def test_hold_later_head_with_loaded_pieces_waits(monkeypatch, tmp_path):
    """A later head parked with loaded CPU pieces was not admitted: it takes no
    more blocks past an earlier head that gave way."""
    scheduler, long_req, pending = _pending_head(monkeypatch, tmp_path)
    _step_until(scheduler, lambda: long_req.shadow.gave_way)
    pending.add("long")
    parked = _req(5, "parked", 60 * BLOCK)
    scheduler.add_request(parked)
    blocks = scheduler.kv_cache_manager.allocate_slots(parked, BLOCK)
    assert blocks is not None
    parked.num_computed_tokens = BLOCK
    parked.shadow.loading = True
    _abort(scheduler, "d2")
    for _ in range(3):
        _step(scheduler)
    assert parked.num_computed_tokens == BLOCK
    pending.clear()
    _step(scheduler)
    assert _is_shadow(scheduler, long_req)


def test_hold_parked_pieces_do_not_block_the_last_head(monkeypatch, tmp_path):
    """The earlier head needs the blocks a later, never admitted head is parked
    with. No admitted request is left to make room, so the later one gives them
    back."""
    scheduler, long_req, pending = _pending_head(monkeypatch, tmp_path)
    _step_until(scheduler, lambda: long_req.shadow.gave_way)
    pending.add("long")
    parked = _req(5, "parked", 60 * BLOCK)
    scheduler.add_request(parked)
    _abort(scheduler, "d0", "d1", "d2")
    assert scheduler.kv_cache_manager.allocate_slots(parked, 40 * BLOCK) is not None
    parked.num_computed_tokens = 40 * BLOCK
    parked.shadow.loading = True
    _step(scheduler)
    pending.clear()
    for _ in range(20):
        _step(scheduler)
    assert long_req.is_finished()


def test_hold_does_not_stall_an_idle_scheduler(monkeypatch, tmp_path):
    """With nothing else running, steps that schedule nothing still ask the
    connector again, and the head goes on once it can answer."""
    scheduler, long_req, pending = _pending_head(monkeypatch, tmp_path)
    _step_until(scheduler, lambda: long_req.shadow.gave_way)
    pending.add("long")
    _abort(scheduler, "d0", "d1", "d2")
    for _ in range(3):
        assert not _step(scheduler).num_scheduled_tokens
        assert scheduler.has_requests()
    pending.clear()
    _step(scheduler)
    assert long_req.status == RequestStatus.RUNNING
    assert not _is_shadow(scheduler, long_req)


def test_landed_backfill_is_reached_when_nothing_runs(monkeypatch):
    """The backfilled request loads from CPU and waits behind the head, which
    does not fit because of the blocks it holds. Once nothing runs, it must
    still be resumed: nobody else will make room. The head has a CPU hit, so it
    cannot start as a shadow either."""
    scheduler = _make(
        monkeypatch,
        use_kv_connector=_no_hits(),
    )
    _setup(scheduler, short=False, long_extra_blocks=10)
    _abort(scheduler, "long")
    scheduler.connector.config = mock_kv(matched_tokens=3 * BLOCK, is_async=True)
    # It fits alone (99 blocks), but not next to late's three.
    scheduler.add_request(_req(5, "head", 98 * BLOCK, 4))
    late = _req(6, "late", 4 * BLOCK, 4)
    scheduler.add_request(late)
    _step(scheduler)
    assert late.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    _abort(scheduler, "d0", "d1", "d2")
    _step(scheduler, finished_recving={"late"})
    assert "late" in _step(scheduler).num_scheduled_tokens
