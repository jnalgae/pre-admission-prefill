# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preemptive backfill (VLLM_RESEARCH_PREEMPTIVE_BACKFILL, off by default):
requests are admitted past memory-blocked ones, and preempted latest arrival
first once that lets an earlier one in."""

import itertools

import pytest

from vllm.v1.request import RequestStatus

from . import test_shadow_prefill as shadow_tests
from .test_shadow_prefill import _events, _free, _req, _step


def _make(monkeypatch, shadow=False, **kwargs):
    monkeypatch.setenv("VLLM_RESEARCH_PREEMPTIVE_BACKFILL", "1")
    return shadow_tests._make(monkeypatch, shadow=shadow, **kwargs)


def _queue_order(scheduler):
    return [
        r.request_id
        for r in itertools.chain(scheduler.skipped_waiting, scheduler.waiting)
    ]


def _setup(scheduler):
    """Decoders d0 (38 blocks) and d1 (19) leave 42 of 99 blocks free. Then
    h (48 blocks) and x (70) do not fit, p1 (10) and p2 (19) do and are
    admitted past them, and n (14) no longer fits."""
    d0, d1 = _req(0, "d0", 600), _req(1, "d1", 300)
    for r in (d0, d1):
        scheduler.add_request(r)
    _step(scheduler)
    assert _free(scheduler) == 42
    reqs = {"d0": d0, "d1": d1}
    for idx, name, num_tokens in (
        (2, "h", 762),
        (3, "x", 1110),
        (4, "p1", 150),
        (5, "p2", 300),
        (6, "n", 220),
    ):
        reqs[name] = _req(idx, name, num_tokens)
        scheduler.add_request(reqs[name])
    out = _step(scheduler)
    assert _free(scheduler) == 13
    assert set(out.num_scheduled_tokens) == {"d0", "d1", "p1", "p2"}
    return reqs


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_RESEARCH_PREEMPTIVE_BACKFILL", raising=False)
    scheduler = shadow_tests._make(monkeypatch, shadow=False)
    assert scheduler.preemptive_backfill is None


@pytest.mark.parametrize(
    "kwargs", [{"shadow": True}, {"scheduling_policy": "priority"}]
)
def test_unsupported_settings_are_refused(monkeypatch, kwargs):
    with pytest.raises(ValueError, match="VLLM_RESEARCH_PREEMPTIVE_BACKFILL"):
        _make(monkeypatch, **kwargs)


def test_admits_past_memory_blocked_request(monkeypatch):
    scheduler = _make(monkeypatch)
    reqs = _setup(scheduler)
    for name in ("p1", "p2"):
        assert reqs[name].status == RequestStatus.RUNNING
    for name in ("h", "x", "n"):
        assert reqs[name].status == RequestStatus.WAITING
    assert _queue_order(scheduler) == ["h", "x", "n"]


def test_no_revoke_when_later_requests_cannot_make_room(monkeypatch):
    scheduler = _make(monkeypatch)
    reqs = _setup(scheduler)
    # h needs 48: 13 free + 29 held by p1 and p2 is not enough.
    out = _step(scheduler)
    assert not out.preempted_req_ids
    assert {"p1", "p2"} <= set(out.num_scheduled_tokens)
    assert reqs["h"].status == RequestStatus.WAITING


def test_revokes_latest_first_and_admits_in_same_step(monkeypatch, tmp_path):
    scheduler = _make(monkeypatch, log_dir=tmp_path)
    reqs = _setup(scheduler)
    scheduler.finish_requests(["d1"], RequestStatus.FINISHED_ABORTED)
    # 32 free + p2's 19 covers h's 48, so p2 alone is revoked.
    out = _step(scheduler)
    assert out.preempted_req_ids == {"p2"}
    assert out.num_scheduled_tokens["h"] == 762
    assert reqs["h"].status == RequestStatus.RUNNING
    assert reqs["p1"].status == RequestStatus.RUNNING
    assert "p1" in out.num_scheduled_tokens
    assert "p2" not in out.num_scheduled_tokens
    assert reqs["p2"].status == RequestStatus.PREEMPTED
    assert reqs["p2"].num_preemptions == 1
    # A revoke is logged without a running-loop trigger.
    [preempt] = _events(tmp_path / "preemption.jsonl")
    assert (preempt["request_id"], preempt["shadow"]) == ("p2", False)
    assert "trigger_request_id" not in preempt


def test_revokes_in_flight_requests_and_holds_later_admissions(monkeypatch):
    """With overlapped steps (deferred block frees), every running request is
    still in flight when the scheduler runs. It must still revoke for the
    blocked head, count blocks already on their way back, admit nothing later
    meanwhile, and admit the head once the blocks land."""
    scheduler = _make(monkeypatch)
    reqs = _setup(scheduler)
    scheduler.defer_block_free = True
    scheduler.processed_step_seq = scheduler.sched_step_seq
    for r in scheduler.running:
        r.last_sched_seq = scheduler.sched_step_seq + 1
    # d1's 19 blocks are deferred; with 13 free, h (48) is short by 16, so
    # p2 (19) alone is revoked, not p1.
    scheduler.finish_requests(["d1"], RequestStatus.FINISHED_ABORTED)
    out = _step(scheduler)
    assert out.preempted_req_ids == {"p2"}
    assert reqs["p1"].status == RequestStatus.RUNNING
    assert reqs["h"].status == RequestStatus.WAITING
    assert reqs["n"].status == RequestStatus.WAITING
    out = _step(scheduler)
    assert reqs["h"].status == RequestStatus.RUNNING
    assert "h" in out.num_scheduled_tokens


def test_revoked_request_keeps_arrival_order(monkeypatch):
    scheduler = _make(monkeypatch)
    reqs = _setup(scheduler)
    scheduler.finish_requests(["d1"], RequestStatus.FINISHED_ABORTED)
    _step(scheduler)
    # p2 goes back between x (earlier) and n (later), not to the front.
    assert _queue_order(scheduler) == ["x", "p2", "n"]

    scheduler.finish_requests(["d0"], RequestStatus.FINISHED_ABORTED)
    out = _step(scheduler)
    assert {"p2", "n"} <= set(out.num_scheduled_tokens)
    assert scheduler.running.index(reqs["p2"]) < scheduler.running.index(reqs["n"])
    assert reqs["x"].status == RequestStatus.WAITING


def test_running_request_short_of_blocks_preempts_the_latest_arrival(
    monkeypatch, tmp_path
):
    """The latest arrival is not the last admitted, which vLLM preempts."""
    scheduler = _make(monkeypatch, log_dir=tmp_path)
    reqs = _setup(scheduler)
    scheduler.finish_requests(["d1"], RequestStatus.FINISHED_ABORTED)
    _step(scheduler)
    assert scheduler.running == [reqs["d0"], reqs["p1"], reqs["h"]]
    scheduler.kv_cache_manager.block_pool.get_new_blocks(_free(scheduler))
    while reqs["p1"].status == RequestStatus.RUNNING:
        _step(scheduler)
    assert reqs["h"].status == RequestStatus.RUNNING
    preempt = _events(tmp_path / "preemption.jsonl")[-1]
    assert preempt["request_id"] == "p1"
    assert preempt["trigger_request_id"] in ("d0", "h", "p1")
