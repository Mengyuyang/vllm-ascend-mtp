# SPDX-License-Identifier: Apache-2.0

import importlib.util
import logging
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parents[4]


@contextmanager
def _load_patch_with_fake_vllm():
    """Load the platform patch against the pinned vLLM API surface."""

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.__path__ = []
    fake_logger = types.ModuleType("vllm.logger")
    fake_logger.init_logger = logging.getLogger

    fake_v1 = types.ModuleType("vllm.v1")
    fake_v1.__path__ = []
    fake_core = types.ModuleType("vllm.v1.core")
    fake_core.__path__ = []
    fake_sched = types.ModuleType("vllm.v1.core.sched")
    fake_sched.__path__ = []
    fake_scheduler_module = types.ModuleType("vllm.v1.core.sched.scheduler")

    class _FakeScheduler:
        def __init__(self, engine_core_outputs, num_spec_tokens=3):
            self.engine_core_outputs = engine_core_outputs
            self.num_spec_tokens = num_spec_tokens
            self.num_sampled_tokens_per_step = 1

        def update_from_output(self, scheduler_output, model_runner_output):
            return self.engine_core_outputs

    fake_scheduler_module.Scheduler = _FakeScheduler

    fake_engine = types.ModuleType("vllm.v1.engine")
    fake_engine.__path__ = []
    fake_output_processor_module = types.ModuleType("vllm.v1.engine.output_processor")

    class _FakeOutputProcessor:
        def __init__(self):
            self.original_calls = 0

        def _update_stats_from_output(
            self,
            req_state,
            engine_core_output,
            engine_core_timestamp,
            iteration_stats,
        ):
            self.original_calls += 1

    fake_output_processor_module.OutputProcessor = _FakeOutputProcessor

    fakes = {
        "vllm": fake_vllm,
        "vllm.logger": fake_logger,
        "vllm.v1": fake_v1,
        "vllm.v1.core": fake_core,
        "vllm.v1.core.sched": fake_sched,
        "vllm.v1.core.sched.scheduler": fake_scheduler_module,
        "vllm.v1.engine": fake_engine,
        "vllm.v1.engine.output_processor": fake_output_processor_module,
    }
    saved = {name: sys.modules.get(name) for name in fakes}
    module_path = _REPO_ROOT / "vllm_ascend/patch/platform/patch_request_spec_decode_stats.py"

    try:
        sys.modules.update(fakes)
        spec = importlib.util.spec_from_file_location("test_request_spec_decode_stats_patch", module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module, _FakeScheduler, _FakeOutputProcessor
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def test_request_spec_stats_follow_scheduler_accounting_and_preserve_kv_metadata():
    with _load_patch_with_fake_vllm() as (patch, scheduler_cls, output_processor_cls):
        request_output = SimpleNamespace(request_id="request-with-drafts", kv_transfer_params={"real": "metadata"})
        short_output = SimpleNamespace(request_id="short-request", kv_transfer_params=None)
        engine_core_outputs = {0: SimpleNamespace(outputs=[request_output, short_output])}
        scheduler = scheduler_cls(engine_core_outputs)

        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"request-with-drafts": 4, "short-request": 1},
            scheduled_spec_decode_tokens={"request-with-drafts": [10, 11, 12]},
            num_invalid_spec_tokens={"request-with-drafts": 1},
        )
        model_runner_output = SimpleNamespace(
            req_ids=["request-with-drafts", "short-request"],
            req_id_to_index={"request-with-drafts": 0, "short-request": 1},
            sampled_token_ids=[[10, 11, 99], [42]],
        )

        scheduler.update_from_output(scheduler_output, model_runner_output)

        assert request_output.kv_transfer_params["real"] == "metadata"
        assert request_output.kv_transfer_params[patch._SPEC_DECODE_KV_KEY] == (2, 2, 1)
        assert short_output.kv_transfer_params[patch._SPEC_DECODE_KV_KEY] == (0, 0, 0)

        processor = output_processor_cls()
        request_state = SimpleNamespace(stats=SimpleNamespace())
        processor._update_stats_from_output(request_state, request_output, 0.0, object())

        stats = request_state.stats.request_spec_decode_stats
        assert (stats.num_draft_tokens, stats.num_accepted_tokens, stats.num_verify_steps) == (2, 2, 1)
        assert request_output.kv_transfer_params == {"real": "metadata"}
        assert processor.original_calls == 1

        short_state = SimpleNamespace(stats=SimpleNamespace())
        processor._update_stats_from_output(short_state, short_output, 0.0, object())
        short_stats = short_state.stats.request_spec_decode_stats
        assert (short_stats.num_draft_tokens, short_stats.num_accepted_tokens, short_stats.num_verify_steps) == (
            0,
            0,
            0,
        )
        assert short_output.kv_transfer_params is None


def test_request_spec_stats_patch_is_inactive_without_speculation():
    with _load_patch_with_fake_vllm() as (patch, scheduler_cls, _):
        scheduler = scheduler_cls({}, num_spec_tokens=0)
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"request": 1},
            scheduled_spec_decode_tokens={},
            num_invalid_spec_tokens={},
        )
        model_runner_output = SimpleNamespace(req_ids=["request"], req_id_to_index={}, sampled_token_ids=[])

        assert patch._collect_request_spec_stats(scheduler, scheduler_output, model_runner_output) == {}


def test_request_spec_stats_ignore_pp_placeholder_and_unrelated_empty_kv_metadata():
    with _load_patch_with_fake_vllm() as (patch, scheduler_cls, _):
        scheduler = scheduler_cls({})
        scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"placeholder": 0},
            scheduled_spec_decode_tokens={"placeholder": [10, 11]},
            num_invalid_spec_tokens={},
        )
        model_runner_output = SimpleNamespace(
            req_ids=["placeholder"],
            req_id_to_index={"placeholder": 0},
            sampled_token_ids=[[10, 99]],
        )

        assert patch._collect_request_spec_stats(scheduler, scheduler_output, model_runner_output) == {
            "placeholder": (0, 0, 0)
        }

        output_without_private_payload = SimpleNamespace(kv_transfer_params={})
        patch._consume_request_spec_stats(SimpleNamespace(stats=SimpleNamespace()), output_without_private_payload)
        assert output_without_private_payload.kv_transfer_params == {}


def test_request_spec_stats_consumer_handles_disabled_stats_and_malformed_payload():
    with _load_patch_with_fake_vllm() as (patch, _, _):
        disabled_stats_output = SimpleNamespace(kv_transfer_params={patch._SPEC_DECODE_KV_KEY: (2, 1, 1)})
        patch._consume_request_spec_stats(SimpleNamespace(stats=None), disabled_stats_output)
        assert disabled_stats_output.kv_transfer_params is None

        malformed_output = SimpleNamespace(kv_transfer_params={patch._SPEC_DECODE_KV_KEY: (2, 1)})
        request_state = SimpleNamespace(stats=SimpleNamespace())
        patch._consume_request_spec_stats(request_state, malformed_output)
        assert not hasattr(request_state.stats, "request_spec_decode_stats")
        assert malformed_output.kv_transfer_params is None
