# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Expose cumulative speculative-decoding counters on each request output.

vLLM 0.23 exposes speculative-decoding counters only through batch-level
``SchedulerStats``.  Rollout frameworks need the counters per request because
one rollout batch can be reordered or padded after generation.

There is no public per-request metrics hook in the supported vLLM API.  This
compatibility patch therefore wraps the two scheduler implementations that
vLLM Ascend can select and stores a reserved payload in
``EngineCoreOutput.kv_transfer_params``.  ``RequestOutput`` already transports
that dictionary unchanged, so no output-processor implementation detail needs
to be patched.

Counters are accumulated on each scheduler instance.  Consequently the last
``RequestOutput`` contains totals for the whole request even when the frontend
suppresses intermediate outputs (for example, ``FINAL_ONLY`` output mode).
The state is removed as soon as the corresponding request finishes.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import cast

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import ModelRunnerOutput


def _collect_request_spec_stats(
    scheduler: Scheduler,
    scheduler_output: SchedulerOutput,
    model_runner_output: ModelRunnerOutput,
) -> dict[str, tuple[int, int, int]]:
    """Return this scheduler step's counters, keyed by request ID.

    The calculation mirrors ``Scheduler.update_from_output`` and
    ``Scheduler.make_spec_decoding_stats`` in the supported vLLM release.  In
    particular, structured-output draft tokens rejected before verification
    are removed from the draft-token denominator.
    """

    if int(getattr(scheduler, "num_spec_tokens", 0)) <= 0:
        return {}

    scheduled_spec_tokens = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
    if not scheduled_spec_tokens:
        return {}

    sampled_token_ids = getattr(model_runner_output, "sampled_token_ids", None)
    req_id_to_index = getattr(model_runner_output, "req_id_to_index", None) or {}
    invalid_spec_tokens = getattr(scheduler_output, "num_invalid_spec_tokens", None) or {}
    num_scheduled_tokens = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
    num_sampled_tokens = int(getattr(scheduler, "num_sampled_tokens_per_step", 1))
    request_spec_stats: dict[str, tuple[int, int, int]] = {}

    for req_id, draft_token_ids in scheduled_spec_tokens.items():
        # PP batch queues may leave zero-token placeholders in the outer
        # SchedulerOutput.  patch_pp_mtp removes them before the original
        # scheduler method runs; filter them here as well so wrapper order does
        # not change the accounting.
        if not draft_token_ids or int(num_scheduled_tokens.get(req_id, 0)) <= 0:
            continue

        req_index = req_id_to_index.get(req_id)
        if req_index is None or sampled_token_ids is None or req_index >= len(sampled_token_ids):
            continue

        generated_token_ids = sampled_token_ids[req_index]
        # This is the same eligibility rule used by Scheduler: a normal
        # speculative step must generate tokens.  Zero-sample proposer modes
        # are also valid and explicitly advertise that through the scheduler.
        if len(generated_token_ids) == 0 and num_sampled_tokens != 0:
            continue

        num_draft_tokens = max(
            len(draft_token_ids) - int(invalid_spec_tokens.get(req_id, 0)),
            0,
        )
        num_accepted_tokens = max(len(generated_token_ids) - num_sampled_tokens, 0)
        request_spec_stats[req_id] = (
            num_draft_tokens,
            num_accepted_tokens,
            1,
        )

    return request_spec_stats


def _accumulate_and_attach_request_spec_stats(
    scheduler: Scheduler,
    engine_core_outputs: dict[int, EngineCoreOutputs],
    step_stats: dict[str, tuple[int, int, int]],
) -> None:
    """Accumulate request counters and attach cumulative totals to outputs."""

    # Both names are intentionally local rather than module-level business
    # globals.  The counter mapping belongs to a concrete Scheduler instance,
    # and the transport key is only an internal compatibility protocol between
    # the scheduler output and its direct consumer.
    state_attribute = "_vllm_ascend_request_spec_decode_totals"
    transport_key = "__vllm_ascend_request_spec_decode_stats__"

    totals = cast(
        dict[str, tuple[int, int, int]] | None,
        getattr(scheduler, state_attribute, None),
    )
    if totals is None:
        totals = {}
        setattr(scheduler, state_attribute, totals)

    for req_id, counters in step_stats.items():
        previous = totals.get(req_id, (0, 0, 0))
        totals[req_id] = (
            previous[0] + counters[0],
            previous[1] + counters[1],
            previous[2] + counters[2],
        )

    finished_request_ids: set[str] = set()
    for client_outputs in engine_core_outputs.values():
        finished_request_ids.update(getattr(client_outputs, "finished_requests", None) or ())
        for output in getattr(client_outputs, "outputs", ()) or ():
            payload = totals.get(output.request_id, (0, 0, 0))
            kv_transfer_params = output.kv_transfer_params
            if kv_transfer_params is None:
                kv_transfer_params = {}
                output.kv_transfer_params = kv_transfer_params
            kv_transfer_params[transport_key] = payload

            if getattr(output, "finished", False):
                finished_request_ids.add(output.request_id)

    for req_id in finished_request_ids:
        totals.pop(req_id, None)


def _patch_scheduler_class(scheduler_cls: type[Scheduler]) -> None:
    """Patch one concrete scheduler class, once.

    ``__dict__`` is used deliberately: an inherited method is already covered
    by the base ``Scheduler`` wrapper, while a concrete override (notably
    ``RecomputeScheduler``) must receive its own wrapper.
    """

    original_attribute = scheduler_cls.__dict__.get("update_from_output")
    if not callable(original_attribute):
        return
    original = cast(
        Callable[[Scheduler, SchedulerOutput, ModelRunnerOutput], dict[int, EngineCoreOutputs]],
        original_attribute,
    )
    if getattr(original, "_vllm_ascend_request_spec_stats_patched", False):
        return

    @wraps(original)
    def update_from_output_with_request_spec_stats(
        self: Scheduler,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ) -> dict[int, EngineCoreOutputs]:
        step_stats = _collect_request_spec_stats(self, scheduler_output, model_runner_output)
        engine_core_outputs = original(self, scheduler_output, model_runner_output)
        if int(getattr(self, "num_spec_tokens", 0)) > 0:
            _accumulate_and_attach_request_spec_stats(self, engine_core_outputs, step_stats)
        return engine_core_outputs

    update_from_output_with_request_spec_stats._vllm_ascend_request_spec_stats_patched = True
    scheduler_cls.update_from_output = update_from_output_with_request_spec_stats


def _apply_patch() -> None:
    # Import the upstream scheduler first.  RecomputeScheduler is imported
    # explicitly because it has its own update_from_output implementation and
    # therefore does not execute the base-class wrapper.  AsyncRecomputeScheduler
    # inherits that override, while SchedulerDynamicBatch inherits the base
    # Scheduler method, so these two targets cover all Ascend scheduler choices.
    from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

    _patch_scheduler_class(Scheduler)
    _patch_scheduler_class(RecomputeScheduler)


_apply_patch()
