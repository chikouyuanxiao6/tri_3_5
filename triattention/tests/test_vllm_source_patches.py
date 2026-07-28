"""Smoke tests for ``vllm_source_patches``.

These tests stub the minimal upstream vLLM structures the patchers target
(``KVConnectorOutput``, ``KVOutputAggregator``, ``LoggingStatLogger``) so the
patch logic can be exercised without installing torch/vllm. They verify the
runtime patches reproduce the behavior of the hand-edits in ``vllm-git-diff.txt``:

  * ``KVConnectorOutput`` gains a ``triattention_compression_events`` carrier
    field, ``is_empty`` honors it, and ``merge`` combines it across inputs.
  * ``KVOutputAggregator.aggregate`` combines per-worker TriAttention event bags
    and forwards the combined bag on the aggregated output.
  * ``LoggingStatLogger.log`` remains callable after patching (visibility marker).
  * Patches are idempotent (re-install is a no-op).
"""

import importlib.util
import sys
import types
from dataclasses import dataclass, field
from typing import Any


class _Logger:
    def debug(self, *a, **k):
        pass

    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass

    def error(self, *a, **k):
        pass


def _install_vllm_stubs() -> dict:
    """Inject minimal vLLM module stubs into sys.modules and return them."""
    mods = {}

    # Register all package stubs first so sub-module bodies that do
    # ``from vllm.v1.outputs import KVConnectorOutput`` resolve correctly.
    vllm_pkg = types.ModuleType("vllm")
    vllm_pkg.__path__ = []
    mods["vllm"] = vllm_pkg

    v1_pkg = types.ModuleType("vllm.v1")
    v1_pkg.__path__ = []
    mods["vllm.v1"] = v1_pkg

    dist_pkg = types.ModuleType("vllm.distributed")
    dist_pkg.__path__ = []
    mods["vllm.distributed"] = dist_pkg
    kvt = types.ModuleType("vllm.distributed.kv_transfer")
    kvt.__path__ = []
    mods["vllm.distributed.kv_transfer"] = kvt
    kvc = types.ModuleType("vllm.distributed.kv_transfer.kv_connector")
    kvc.__path__ = []
    mods["vllm.distributed.kv_transfer.kv_connector"] = kvc

    metrics_pkg = types.ModuleType("vllm.v1.metrics")
    metrics_pkg.__path__ = []
    mods["vllm.v1.metrics"] = metrics_pkg

    logger_mod = types.ModuleType("vllm.logger")
    logger_mod.logger = _Logger()
    mods["vllm.logger"] = logger_mod

    # Publish packages into sys.modules before executing sub-module bodies.
    for name, mod in mods.items():
        sys.modules[name] = mod

    # Now create and execute the leaf sub-modules (these may import parents).
    outputs_mod = types.ModuleType("vllm.v1.outputs")
    outputs_src = '''
from dataclasses import dataclass, field
from typing import Any

@dataclass
class KVConnectorOutput:
    finished_sending: set = None
    finished_recving: set = None
    kv_connector_stats: Any = None
    kv_cache_events: Any = None
    kv_connector_worker_meta: Any = None
    invalid_block_ids: set = field(default_factory=set)
    expected_finished_count: int = 0

    def is_empty(self):
        return (
            not self.finished_sending
            and not self.finished_recving
            and not self.kv_connector_stats
            and not self.kv_cache_events
            and not self.invalid_block_ids
            and not self.kv_connector_worker_meta
        )

    @classmethod
    def merge(cls, *outputs):
        assert len(outputs) > 0
        return cls(
            finished_sending=set.union(*[o.finished_sending or set() for o in outputs]) or None,
            invalid_block_ids=set.union(*[o.invalid_block_ids for o in outputs]),
            expected_finished_count=outputs[0].expected_finished_count,
        )


def _combine_non_none(f, items):
    non_none = [i for i in items if i is not None]
    if not non_none:
        return None
    combined = non_none[0]
    for item in non_none[1:]:
        combined = f(combined, item)
    return combined
'''
    exec(outputs_src, outputs_mod.__dict__)
    mods["vllm.v1.outputs"] = outputs_mod
    sys.modules["vllm.v1.outputs"] = outputs_mod

    utils_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.utils")
    exec(
        "from vllm.v1.outputs import KVConnectorOutput\n"
        "class KVOutputAggregator:\n"
        "    def __init__(self, e=0): self._expected_finished_count=e\n"
        "    def aggregate(self, outputs, output_rank=0):\n"
        "        out=outputs[output_rank]\n"
        "        out.kv_connector_output=KVConnectorOutput(expected_finished_count=self._expected_finished_count)\n"
        "        return out\n",
        utils_mod.__dict__,
    )
    mods["vllm.distributed.kv_transfer.kv_connector.utils"] = utils_mod
    sys.modules["vllm.distributed.kv_transfer.kv_connector.utils"] = utils_mod

    loggers_mod = types.ModuleType("vllm.v1.metrics.loggers")
    exec(
        "class _M:\n"
        "    empty=True\n"
        "    hit_rate=0.5\n"
        "class LoggingStatLogger:\n"
        "    def __init__(self): self.engine_is_idle=False; self.connector_prefix_caching_metrics=_M()\n"
        "    def log(self): pass\n",
        loggers_mod.__dict__,
    )
    mods["vllm.v1.metrics.loggers"] = loggers_mod
    sys.modules["vllm.v1.metrics.loggers"] = loggers_mod

    return mods


def _load_patch_module():
    """Load the real vllm_source_patches module from the repo by path."""
    import os

    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "vllm",
        "runtime",
        "vllm_source_patches.py",
    )
    spec = importlib.util.spec_from_file_location(
        "triattention._test_vllm_source_patches", path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeBag:
    """Mimics _TriattentionEventBag: list carrier with a .merge fold."""

    def __init__(self, events):
        self.events = list(events)

    def merge(self, other):
        self.events.extend(other.events)
        return self


def _setup():
    mods = _install_vllm_stubs()
    patch_mod = _load_patch_module()
    patch_mod.install_vllm_source_patches()
    return mods, patch_mod


def test_kv_connector_output_field_and_is_empty():
    mods, _ = _setup()
    KVCO = mods["vllm.v1.outputs"].KVConnectorOutput
    o = KVCO()
    assert getattr(o, "triattention_compression_events", "MISSING") is None
    assert o.is_empty() is True
    o.triattention_compression_events = ["evt"]
    assert o.is_empty() is False


def test_kv_connector_output_merge_combines_events():
    mods, _ = _setup()
    KVCO = mods["vllm.v1.outputs"].KVConnectorOutput
    a = KVCO()
    a.triattention_compression_events = _FakeBag([1, 2])
    b = KVCO()
    b.triattention_compression_events = _FakeBag([3])
    merged = KVCO.merge(a, b)
    assert isinstance(merged.triattention_compression_events, _FakeBag)
    assert merged.triattention_compression_events.events == [1, 2, 3]

    # No tri events -> merged field stays None
    c = KVCO()
    d = KVCO()
    assert KVCO.merge(c, d).triattention_compression_events is None


def test_aggregator_forwards_combined_events():
    mods, _ = _setup()
    KVCO = mods["vllm.v1.outputs"].KVConnectorOutput
    KVOutputAggregator = mods[
        "vllm.distributed.kv_transfer.kv_connector.utils"
    ].KVOutputAggregator
    agg = KVOutputAggregator(1)

    class _MRO:
        def __init__(self):
            self.kv_connector_output = KVCO()

    m1 = _MRO()
    m1.kv_connector_output.triattention_compression_events = _FakeBag(["a"])
    m2 = _MRO()
    m2.kv_connector_output.triattention_compression_events = _FakeBag(["b", "c"])
    result = agg.aggregate([m1, m2], output_rank=0)
    fwd = result.kv_connector_output.triattention_compression_events
    assert isinstance(fwd, _FakeBag)
    assert fwd.events == ["a", "b", "c"]


def test_aggregator_no_events_leaves_field_none():
    mods, _ = _setup()
    KVCO = mods["vllm.v1.outputs"].KVConnectorOutput
    KVOutputAggregator = mods[
        "vllm.distributed.kv_transfer.kv_connector.utils"
    ].KVOutputAggregator
    agg = KVOutputAggregator(1)

    class _MRO:
        def __init__(self):
            self.kv_connector_output = KVCO()

    result = agg.aggregate([_MRO(), _MRO()], output_rank=0)
    assert getattr(result.kv_connector_output, "triattention_compression_events", None) is None


def test_logger_patch_callable_and_idempotent():
    mods, patch_mod = _setup()
    LSL = mods["vllm.v1.metrics.loggers"].LoggingStatLogger
    inst = LSL()
    inst.log()  # should not raise
    assert patch_mod._is_patched(LSL)
    # Re-install is a no-op (idempotent)
    patch_mod.install_vllm_source_patches()
    assert patch_mod._is_patched(LSL)
