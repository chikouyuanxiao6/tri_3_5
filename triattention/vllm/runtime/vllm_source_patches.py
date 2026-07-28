"""Runtime monkey-patches for the installed vLLM package.

These patches reproduce, at runtime, the changes that were previously applied
by hand-editing the installed ``vllm`` source tree (see ``vllm-git-diff.txt``).
Applying them here lets TriAttention ship as a self-contained package: the
installed ``vllm`` stays pristine and the integration is injected when the
TriAttention vLLM plugin is loaded.

The patches are:
  1. ``KVConnectorOutput`` gains a dedicated ``triattention_compression_events``
     carrier field (plus ``is_empty`` / ``merge`` awareness) so TriAttention
     events no longer ride on ``kv_cache_events``.
  2. ``KVOutputAggregator.aggregate`` combines the new field across workers and
     forwards it on the aggregated output.
  3. ``LoggingStatLogger.log`` emits a visibility marker so operators can
     confirm the TriAttention runtime patches are active.

All patches are idempotent: re-installing or re-importing is a no-op.
"""

from __future__ import annotations

from typing import Any, Callable

from vllm.logger import logger

# Sentinel attribute stamped onto patched objects so re-install is a no-op.
_PATCHED_FLAG = "_triattention_vllm_source_patched"


def _is_patched(obj: Any) -> bool:
    return bool(getattr(obj, _PATCHED_FLAG, False))


def _mark_patched(obj: Any) -> None:
    try:
        setattr(obj, _PATCHED_FLAG, True)
    except Exception:
        # Some built-in / frozen objects cannot be tagged; rely on the original
        # detection instead. Function/method objects are taggable.
        pass


# ---------------------------------------------------------------------------
# Patch 1: KVConnectorOutput dedicated triattention_compression_events field
# ---------------------------------------------------------------------------

def _patch_kv_connector_output() -> bool:
    """Add a ``triattention_compression_events`` carrier to ``KVConnectorOutput``.

    The upstream dataclass does not declare this field. We mirror the hand-edit
    by:
      * exposing a class-level default (``None``) so existing constructors and
        already-instantiated objects transparently see ``None``;
      * wrapping ``is_empty`` to also consider the new field;
      * wrapping ``merge`` to combine the new field across inputs.

    The combination reuses the upstream ``_combine_non_none`` helper and a
    ``.merge``-style fold so a ``_TriattentionEventBag`` (or any object exposing
    ``merge``) is aggregated the same way ``kv_cache_events`` is.
    """
    from vllm.v1 import outputs as outputs_mod

    KVConnectorOutput = outputs_mod.KVConnectorOutput
    if _is_patched(KVConnectorOutput):
        return False

    # Declare the field as a class-level default. Because the dataclass
    # __init__ is generated without this field, ``KVConnectorOutput()`` and the
    # existing positional/kw constructors keep working; instances simply read
    # ``None`` until TriAttention populates the attribute.
    if not hasattr(KVConnectorOutput, "triattention_compression_events"):
        KVConnectorOutput.triattention_compression_events = None

    orig_is_empty = KVConnectorOutput.is_empty

    def _triattention_is_empty(self) -> bool:
        if getattr(self, "triattention_compression_events", None):
            return False
        return orig_is_empty(self)

    KVConnectorOutput.is_empty = _triattention_is_empty

    orig_merge = KVConnectorOutput.merge

    @classmethod  # type: ignore[misc]
    def _triattention_merge(cls, *outputs):  # noqa: D401
        merged = orig_merge.__func__(cls, *outputs)

        def _fold(x: Any, y: Any) -> Any:
            # Prefer a ``merge`` method (matches _TriattentionEventBag and the
            # upstream kv_cache_events contract); fall back to list extension.
            merge_fn = getattr(x, "merge", None)
            if callable(merge_fn):
                return merge_fn(y)
            if isinstance(x, list) and isinstance(y, list):
                x.extend(y)
                return x
            return y

        combined = outputs_mod._combine_non_none(
            _fold,
            [getattr(o, "triattention_compression_events", None) for o in outputs],
        )
        if combined is not None:
            merged.triattention_compression_events = combined
        return merged

    KVConnectorOutput.merge = _triattention_merge

    _mark_patched(KVConnectorOutput)
    logger.debug(
        "[TriAttention] Patched vllm.v1.outputs.KVConnectorOutput: "
        "added triattention_compression_events carrier"
    )
    return True


# ---------------------------------------------------------------------------
# Patch 2: KVOutputAggregator.aggregate combines triattention events
# ---------------------------------------------------------------------------

def _patch_kv_output_aggregator() -> bool:
    """Combine ``triattention_compression_events`` across workers in aggregate().

    Mirrors the hand-edit: accumulate per-worker TriAttention event bags into a
    single combined bag by extending their ``events`` list, then forward the
    combined bag (or ``None``) on the aggregated ``KVConnectorOutput``.
    """
    from vllm.distributed.kv_transfer.kv_connector import utils as kv_utils_mod

    KVOutputAggregator = kv_utils_mod.KVOutputAggregator
    if _is_patched(KVOutputAggregator):
        return False

    orig_aggregate = KVOutputAggregator.aggregate

    def _triattention_aggregate(self, outputs, output_rank: int = 0):
        # Walk outputs once to collect triattention bags up front so we can hand
        # them to the original aggregate (which constructs the merged output).
        combined_triattention_events = None
        for model_runner_output in outputs:
            if model_runner_output is None:
                continue
            kv_output = getattr(model_runner_output, "kv_connector_output", None)
            if not kv_output:
                continue
            tri_events = getattr(kv_output, "triattention_compression_events", None)
            if tri_events is None:
                continue
            if combined_triattention_events is None:
                combined_triattention_events = tri_events
            else:
                events = getattr(tri_events, "events", None)
                if isinstance(events, list):
                    target_events = getattr(combined_triattention_events, "events", None)
                    if isinstance(target_events, list):
                        target_events.extend(events)

        result = orig_aggregate(self, outputs, output_rank=output_rank)
        if result is None:
            return None

        kco = getattr(result, "kv_connector_output", None)
        if kco is not None and combined_triattention_events is not None:
            kco.triattention_compression_events = combined_triattention_events
        return result

    KVOutputAggregator.aggregate = _triattention_aggregate

    _mark_patched(KVOutputAggregator)
    logger.debug(
        "[TriAttention] Patched "
        "vllm.distributed.kv_transfer.kv_connector.utils.KVOutputAggregator: "
        "aggregate combines triattention_compression_events"
    )
    return True


# ---------------------------------------------------------------------------
# Patch 3: LoggingStatLogger visibility marker
# ---------------------------------------------------------------------------

def _patch_logging_stat_logger_marker() -> bool:
    """Emit a TriAttention visibility marker alongside the stats log.

    The hand-edit appended a stray ``-`` to the ``External prefix cache hit
    rate`` log string purely so operators could confirm the patched vLLM was
    active. We preserve that intent without mutating the upstream format
    string: after the original ``log()`` runs, we emit one tagged info/debug
    line keyed off the same idle predicate. Grep for ``hit rate-`` to confirm
    TriAttention patches are live.
    """
    try:
        from vllm.v1.metrics import loggers as loggers_mod
    except Exception:
        return False

    LoggingStatLogger = getattr(loggers_mod, "LoggingStatLogger", None)
    if LoggingStatLogger is None:
        return False
    if _is_patched(LoggingStatLogger):
        return False

    orig_log = LoggingStatLogger.log

    def _triattention_log(self):
        orig_log(self)
        log_fn = logger.debug if getattr(self, "engine_is_idle", False) else logger.info
        # Visibility marker: the trailing '-' matches the hand-edited diff so
        # existing tooling/grep keeps working.
        try:
            hit_rate = self.connector_prefix_caching_metrics.hit_rate * 100
            log_fn(
                "[TriAttention] patches active; External prefix cache hit rate-: %.1f%%",
                hit_rate,
            )
        except Exception:
            log_fn("[TriAttention] patches active (metric unavailable)")

    LoggingStatLogger.log = _triattention_log

    _mark_patched(LoggingStatLogger)
    logger.debug(
        "[TriAttention] Patched vllm.v1.metrics.loggers.LoggingStatLogger: "
        "added visibility marker"
    )
    return True


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------

def install_vllm_source_patches() -> None:
    """Apply all vLLM source-tree-equivalent patches (idempotent)."""
    applied: list[str] = []
    if _patch_kv_connector_output():
        applied.append("KVConnectorOutput")
    if _patch_kv_output_aggregator():
        applied.append("KVOutputAggregator")
    if _patch_logging_stat_logger_marker():
        applied.append("LoggingStatLogger")
    if applied:
        logger.info(
            "[TriAttention] Applied vLLM source patches: %s",
            ", ".join(applied),
        )
