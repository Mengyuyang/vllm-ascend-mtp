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

"""Expose vLLM's speculative-decoding counters on each RequestOutput.

The scheduler already computes draft and accepted token counts per request,
but upstream vLLM only exports their batch aggregate through SchedulerStats.
veRL needs the per-request counters to aggregate rollout acceptance after the
responses pass through its agent loop and TransferQueue.

Until vLLM provides a public per-request field, this compatibility patch uses
a private key in ``EngineCoreOutput.kv_transfer_params`` as an internal
transport channel.  The output-processor wrapper consumes and removes that key
before RequestOutput is created, so real KV-transfer parameters are preserved
and the private payload never becomes user-facing output.
"""

from __future__ import annotations

from functools import wraps
from types import SimpleNamespace

from vllm.logger import init_logger

logger = init_logger(__name__)

_SPEC_DECODE_KV_KEY = "__ascend_request_spec_decode_stats__"


def _collect_request_spec_stats(scheduler, scheduler_output, model_runner_output):
    """Mirror Scheduler's acceptance accounting at per-request granularity."""

    if int(getattr(scheduler, "num_spec_tokens", 0)) <= 0:
        return {}

    # Initialize every request to explicit zero counters.  A short request may
    # finish without ever entering a speculative verify step; it still needs a
    # complete metric record so downstream code can distinguish "no verify"
    # from "the backend failed to provide metrics".
    req_ids = getattr(model_runner_output, "req_ids", ()) or ()
    request_spec_stats = {req_id: (0, 0, 0) for req_id in req_ids}

    scheduled_spec_tokens = getattr(scheduler_output, "scheduled_spec_decode_tokens", None) or {}
    if not scheduled_spec_tokens:
        return request_spec_stats

    sampled_token_ids = getattr(model_runner_output, "sampled_token_ids", None)
    req_id_to_index = getattr(model_runner_output, "req_id_to_index", None) or {}
    invalid_spec_tokens = getattr(scheduler_output, "num_invalid_spec_tokens", None) or {}
    num_scheduled_tokens = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
    num_sampled = int(getattr(scheduler, "num_sampled_tokens_per_step", 1))

    for req_id, draft_token_ids in scheduled_spec_tokens.items():
        # PP batch-queue scheduling can leave zero-token placeholder entries in
        # the outer SchedulerOutput.  patch_pp_mtp filters them inside its own
        # update_from_output wrapper, but this metrics wrapper is intentionally
        # robust to wrapper order and must not count a placeholder as a verify.
        if not draft_token_ids or int(num_scheduled_tokens.get(req_id, 0)) <= 0:
            continue

        req_index = req_id_to_index.get(req_id)
        if req_index is None or sampled_token_ids is None or req_index >= len(sampled_token_ids):
            continue

        generated_token_ids = sampled_token_ids[req_index]
        # Keep the same condition as Scheduler.update_from_output(): a normal
        # speculative step is counted only after tokens were generated, while
        # diffusion-style zero-sampled-token paths are also valid.
        if len(generated_token_ids) == 0 and num_sampled != 0:
            continue

        # Scheduler.make_spec_decoding_stats removes invalid structured-output
        # draft tokens from the denominator.  The original experiment patch
        # omitted this adjustment and could under-report acceptance.
        num_draft_tokens = max(
            len(draft_token_ids) - int(invalid_spec_tokens.get(req_id, 0)),
            0,
        )
        num_accepted_tokens = max(len(generated_token_ids) - num_sampled, 0)
        request_spec_stats[req_id] = (
            num_draft_tokens,
            num_accepted_tokens,
            1,
        )

    return request_spec_stats


def _attach_request_spec_stats(engine_core_outputs, request_spec_stats) -> None:
    """Attach one internal payload without overwriting real KV metadata."""

    if not request_spec_stats:
        return

    for client_outputs in engine_core_outputs.values():
        for output in getattr(client_outputs, "outputs", ()) or ():
            payload = request_spec_stats.get(output.request_id)
            if payload is None:
                continue

            kv_transfer_params = output.kv_transfer_params
            if kv_transfer_params is None:
                kv_transfer_params = {}
                output.kv_transfer_params = kv_transfer_params
            kv_transfer_params[_SPEC_DECODE_KV_KEY] = payload


def _consume_request_spec_stats(req_state, engine_core_output) -> None:
    """Accumulate and remove the internal payload before user output."""

    kv_transfer_params = getattr(engine_core_output, "kv_transfer_params", None)
    if not isinstance(kv_transfer_params, dict):
        return

    if _SPEC_DECODE_KV_KEY not in kv_transfer_params:
        return

    payload = kv_transfer_params.pop(_SPEC_DECODE_KV_KEY)
    if not kv_transfer_params:
        engine_core_output.kv_transfer_params = None
    if payload is None:
        return

    req_stats = getattr(req_state, "stats", None)
    if req_stats is None:
        # Request metrics are intentionally absent when log_stats is disabled.
        return

    try:
        num_draft_tokens, num_accepted_tokens, num_verify_steps = payload
    except (TypeError, ValueError):
        logger.warning("Ignore malformed Ascend spec-decode stats payload: %r", payload)
        return

    spec_stats = getattr(req_stats, "request_spec_decode_stats", None)
    if spec_stats is None:
        spec_stats = SimpleNamespace(
            num_draft_tokens=0,
            num_accepted_tokens=0,
            num_verify_steps=0,
        )
        req_stats.request_spec_decode_stats = spec_stats

    spec_stats.num_draft_tokens += int(num_draft_tokens)
    spec_stats.num_accepted_tokens += int(num_accepted_tokens)
    spec_stats.num_verify_steps += int(num_verify_steps)


def _patch_scheduler_update_from_output() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler.update_from_output
    if getattr(original, "_ascend_request_spec_decode_stats_patched", False):
        return

    @wraps(original)
    def update_from_output_with_request_spec_stats(self, scheduler_output, model_runner_output):
        request_spec_stats = _collect_request_spec_stats(self, scheduler_output, model_runner_output)
        engine_core_outputs = original(self, scheduler_output, model_runner_output)
        _attach_request_spec_stats(engine_core_outputs, request_spec_stats)
        return engine_core_outputs

    update_from_output_with_request_spec_stats._ascend_request_spec_decode_stats_patched = True
    Scheduler.update_from_output = update_from_output_with_request_spec_stats


def _patch_output_processor_update_stats() -> None:
    from vllm.v1.engine.output_processor import OutputProcessor

    original = OutputProcessor._update_stats_from_output
    if getattr(original, "_ascend_request_spec_decode_stats_patched", False):
        return

    @wraps(original)
    def update_stats_from_output_with_request_spec_stats(
        self,
        req_state,
        engine_core_output,
        engine_core_timestamp,
        iteration_stats,
    ):
        original(
            self,
            req_state,
            engine_core_output,
            engine_core_timestamp,
            iteration_stats,
        )
        _consume_request_spec_stats(req_state, engine_core_output)

    update_stats_from_output_with_request_spec_stats._ascend_request_spec_decode_stats_patched = True
    OutputProcessor._update_stats_from_output = update_stats_from_output_with_request_spec_stats


_patch_scheduler_update_from_output()
_patch_output_processor_update_stats()
