# SPDX-License-Identifier: Apache-2.0

import importlib.util
import logging
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _transport_key():
    return "__vllm_ascend_request_spec_decode_stats__"


def _state_attribute():
    return "_vllm_ascend_request_spec_decode_totals"


@contextmanager
def _load_patch_with_fake_vllm():
    """Load the compatibility patch against its supported API surface."""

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
    fake_scheduler_output_module = types.ModuleType("vllm.v1.core.sched.output")
    fake_scheduler_module = types.ModuleType("vllm.v1.core.sched.scheduler")
    fake_engine_module = types.ModuleType("vllm.v1.engine")
    fake_outputs_module = types.ModuleType("vllm.v1.outputs")

    fake_scheduler_output_module.SchedulerOutput = SimpleNamespace
    fake_engine_module.EngineCoreOutputs = SimpleNamespace
    fake_outputs_module.ModelRunnerOutput = SimpleNamespace

    class _FakeScheduler:
        def __init__(self, engine_core_outputs, num_spec_tokens=3):
            self.engine_core_outputs = engine_core_outputs
            self.num_spec_tokens = num_spec_tokens
            self.num_sampled_tokens_per_step = 1
            self.original_calls = 0

        def update_from_output(self, scheduler_output, model_runner_output):
            self.original_calls += 1
            return self.engine_core_outputs

    fake_scheduler_module.Scheduler = _FakeScheduler

    fake_vllm_ascend = types.ModuleType("vllm_ascend")
    fake_vllm_ascend.__path__ = []
    fake_ascend_core = types.ModuleType("vllm_ascend.core")
    fake_ascend_core.__path__ = []
    fake_recompute_module = types.ModuleType("vllm_ascend.core.recompute_scheduler")

    class _FakeRecomputeScheduler(_FakeScheduler):
        def __init__(self, engine_core_outputs, num_spec_tokens=3):
            super().__init__(engine_core_outputs, num_spec_tokens)
            self.recompute_calls = 0

        def update_from_output(self, scheduler_output, model_runner_output):
            self.recompute_calls += 1
            return self.engine_core_outputs

    fake_recompute_module.RecomputeScheduler = _FakeRecomputeScheduler

    fakes = {
        "vllm": fake_vllm,
        "vllm.logger": fake_logger,
        "vllm.v1": fake_v1,
        "vllm.v1.core": fake_core,
        "vllm.v1.core.sched": fake_sched,
        "vllm.v1.core.sched.output": fake_scheduler_output_module,
        "vllm.v1.core.sched.scheduler": fake_scheduler_module,
        "vllm.v1.engine": fake_engine_module,
        "vllm.v1.outputs": fake_outputs_module,
        "vllm_ascend": fake_vllm_ascend,
        "vllm_ascend.core": fake_ascend_core,
        "vllm_ascend.core.recompute_scheduler": fake_recompute_module,
    }
    saved = {name: sys.modules.get(name) for name in fakes}
    module_path = _REPO_ROOT / "vllm_ascend/patch/platform/patch_request_spec_decode_stats.py"

    try:
        sys.modules.update(fakes)
        spec = importlib.util.spec_from_file_location("test_request_spec_decode_stats_patch", module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module, _FakeScheduler, _FakeRecomputeScheduler
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def _scheduler_output(
    *,
    scheduled_tokens,
    drafts,
    invalid_drafts=None,
):
    return SimpleNamespace(
        num_scheduled_tokens=scheduled_tokens,
        scheduled_spec_decode_tokens=drafts,
        num_invalid_spec_tokens=invalid_drafts or {},
    )


def _model_runner_output(*, req_ids, sampled_token_ids):
    return SimpleNamespace(
        req_ids=req_ids,
        req_id_to_index={req_id: index for index, req_id in enumerate(req_ids)},
        sampled_token_ids=sampled_token_ids,
    )


def _engine_core_outputs(*outputs, finished_requests=None):
    return {
        0: SimpleNamespace(
            outputs=list(outputs),
            finished_requests=finished_requests,
        )
    }


def test_request_spec_stats_are_cumulative_and_preserve_kv_metadata():
    with _load_patch_with_fake_vllm() as (_, scheduler_cls, _):
        request_output = SimpleNamespace(
            request_id="request-with-drafts",
            kv_transfer_params={"real": "metadata"},
            finished=False,
        )
        short_output = SimpleNamespace(
            request_id="short-request",
            kv_transfer_params=None,
            finished=True,
        )
        scheduler = scheduler_cls(_engine_core_outputs(request_output, short_output))

        scheduler.update_from_output(
            _scheduler_output(
                scheduled_tokens={"request-with-drafts": 4, "short-request": 1},
                drafts={"request-with-drafts": [10, 11, 12]},
                invalid_drafts={"request-with-drafts": 1},
            ),
            _model_runner_output(
                req_ids=["request-with-drafts", "short-request"],
                sampled_token_ids=[[10, 11, 99], [42]],
            ),
        )

        assert request_output.kv_transfer_params == {
            "real": "metadata",
            _transport_key(): (2, 2, 1),
        }
        assert short_output.kv_transfer_params == {_transport_key(): (0, 0, 0)}

        # The second payload is cumulative rather than a per-step delta.  This
        # guarantees that FINAL_ONLY consumers can inspect only the final
        # RequestOutput and still obtain whole-request acceptance counters.
        request_output.finished = True
        scheduler.engine_core_outputs = _engine_core_outputs(request_output)
        scheduler.update_from_output(
            _scheduler_output(
                scheduled_tokens={"request-with-drafts": 3},
                drafts={"request-with-drafts": [20, 21]},
            ),
            _model_runner_output(
                req_ids=["request-with-drafts"],
                sampled_token_ids=[[20, 99]],
            ),
        )

        assert request_output.kv_transfer_params == {
            "real": "metadata",
            _transport_key(): (4, 3, 2),
        }
        assert getattr(scheduler, _state_attribute()) == {}
        assert scheduler.original_calls == 2


def test_request_spec_stats_cover_recompute_and_inherited_scheduler_paths():
    with _load_patch_with_fake_vllm() as (_, scheduler_cls, recompute_scheduler_cls):

        class _DynamicScheduler(scheduler_cls):
            pass

        class _AsyncRecomputeScheduler(recompute_scheduler_cls):
            pass

        scheduler_output = _scheduler_output(
            scheduled_tokens={"request": 3},
            drafts={"request": [10, 11]},
        )
        model_runner_output = _model_runner_output(
            req_ids=["request"],
            sampled_token_ids=[[10, 99]],
        )

        for concrete_cls in (
            scheduler_cls,
            _DynamicScheduler,
            recompute_scheduler_cls,
            _AsyncRecomputeScheduler,
        ):
            output = SimpleNamespace(request_id="request", kv_transfer_params=None, finished=True)
            scheduler = concrete_cls(_engine_core_outputs(output))
            scheduler.update_from_output(scheduler_output, model_runner_output)
            assert output.kv_transfer_params == {_transport_key(): (2, 1, 1)}

        recompute = recompute_scheduler_cls(_engine_core_outputs())
        recompute.update_from_output(scheduler_output, model_runner_output)
        assert recompute.recompute_calls == 1
        assert recompute.original_calls == 0


def test_request_spec_stats_patch_is_inactive_without_speculation():
    with _load_patch_with_fake_vllm() as (patch, scheduler_cls, _):
        output = SimpleNamespace(
            request_id="request",
            kv_transfer_params={"real": "metadata"},
            finished=True,
        )
        scheduler = scheduler_cls(_engine_core_outputs(output), num_spec_tokens=0)
        scheduler_output = _scheduler_output(
            scheduled_tokens={"request": 1},
            drafts={},
        )
        model_runner_output = _model_runner_output(req_ids=["request"], sampled_token_ids=[[42]])

        scheduler.update_from_output(scheduler_output, model_runner_output)

        assert patch._collect_request_spec_stats(scheduler, scheduler_output, model_runner_output) == {}
        assert output.kv_transfer_params == {"real": "metadata"}
        assert not hasattr(scheduler, _state_attribute())


def test_request_spec_stats_ignore_pp_placeholders():
    with _load_patch_with_fake_vllm() as (patch, scheduler_cls, _):
        scheduler = scheduler_cls({})
        scheduler_output = _scheduler_output(
            scheduled_tokens={"placeholder": 0},
            drafts={"placeholder": [10, 11]},
        )
        model_runner_output = _model_runner_output(
            req_ids=["placeholder"],
            sampled_token_ids=[[10, 99]],
        )

        assert patch._collect_request_spec_stats(scheduler, scheduler_output, model_runner_output) == {}


def test_request_spec_stats_clean_finished_requests_without_token_output():
    with _load_patch_with_fake_vllm() as (_, scheduler_cls, _):
        scheduler = scheduler_cls(_engine_core_outputs())
        scheduler.update_from_output(
            _scheduler_output(
                scheduled_tokens={"request": 3},
                drafts={"request": [10, 11]},
            ),
            _model_runner_output(req_ids=["request"], sampled_token_ids=[[10, 99]]),
        )
        assert getattr(scheduler, _state_attribute()) == {"request": (2, 1, 1)}

        scheduler.engine_core_outputs = _engine_core_outputs(finished_requests={"request"})
        scheduler.update_from_output(
            _scheduler_output(scheduled_tokens={}, drafts={}),
            _model_runner_output(req_ids=[], sampled_token_ids=[]),
        )
        assert getattr(scheduler, _state_attribute()) == {}


def test_request_spec_stats_patch_is_idempotent():
    with _load_patch_with_fake_vllm() as (patch, scheduler_cls, recompute_scheduler_cls):
        scheduler_method = scheduler_cls.update_from_output
        recompute_method = recompute_scheduler_cls.update_from_output

        patch._apply_patch()

        assert scheduler_cls.update_from_output is scheduler_method
        assert recompute_scheduler_cls.update_from_output is recompute_method
