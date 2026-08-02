"""Leak attribution (spec section 18).

When residual memory survives a deep flush, this module answers the question
the numbers cannot: *who is holding it, and where in their code.*

Python cannot free an object that is still referenced, and
``gc.get_referrers(obj)`` returns the objects that reference it. Walking that
graph a few hops and resolving each node back to a source file path yields the
holder; mapping the path to an ``extensions/<name>/`` segment yields the name
the user would type to disable it.

Safety. ``gc.get_referrers()`` is the most dangerous call in this design: it
hands out strong references to arbitrary live objects, so careless use turns
the diagnostic into the leak. Every node is converted to strings at the moment
of visit and the reference is dropped (spec L-10); the frontier is a bounded
transient list cleared in a ``finally`` (L-11); the analyzer excludes its own
frames and module (L-12); and after the walk a further ``gc.collect()``
re-checks the targets, downgrading the finding to advisory if the analysis
itself perturbed what it measured (L-13).

Forensics never runs during sampling, never on a timer and never at startup
(spec L-15).
"""

import gc
import logging
import os
import threading
import time
import types
import weakref
from dataclasses import dataclass, field
from typing import Any, Optional

from . import logger
from . import attribution, environment, flush, reporting
from .attribution import Location, Owner
from .settings import FlushSettings, read_flush_settings, read_settings

TRIGGER_POST_FLUSH = "post-flush"
TRIGGER_MANUAL = "manual"
TRIGGER_FORGE_SIGNAL = "forge-leak-signal"

VERDICT_PRIMARY = "PRIMARY SUSPECT"
VERDICT_INCONCLUSIVE = "INCONCLUSIVE"
VERDICT_NO_LEAK = "NO REFERENCE LEAK DETECTED"

#: Hard ceiling on nodes visited, independent of the time budget (spec 18.2).
NODE_BUDGET = 20_000

#: How many LoRA-stack transitions to keep (spec L-20).
LORA_HISTORY = 12

#: Upper bound on carried-forward weak handles, so a long session cannot grow
#: the capture list without limit. Weak handles cost nothing but a slot.
CAPTURE_LIMIT = 64

#: Bound on the module sweep behind L-17: a large UNet has tens of thousands of
#: submodules and this is a diagnostic, not a census.
MODULE_SCAN_LIMIT = 20_000

_analysis_lock = threading.Lock()


# --------------------------------------------------------------------------
# Targets captured at flush stage 0 (spec 18.2 step 1)
# --------------------------------------------------------------------------
@dataclass
class _Target:
    """A weak handle on something that should not survive the flush."""

    ref: Any
    class_name: str
    size_bytes: int
    kind: str


#: Module state, never on the FlushReport: spec F-13 keeps the report free of
#: references, and weak handles still belong with the analyzer.
_captured: list[_Target] = []

_lora_activity: list[dict] = []
_last_lora_value: Optional[str] = None


def _weak(obj: Any) -> Optional[Any]:
    try:
        return weakref.ref(obj)
    except TypeError:
        return None


def _size_of(loaded: Any, patcher: Any) -> int:
    for holder in (loaded, patcher):
        getter = getattr(holder, "model_size", None)
        if callable(getter):
            try:
                return int(getter())
            except Exception:  # noqa: BLE001 - a broken size is not fatal
                continue
    return 0


def capture_targets() -> int:
    """Weakly capture every currently loaded model. Returns how many.

    Called from the flush's stage-0 measurement. Weak references only: this
    must never be the reason a model stays alive.

    Targets from an earlier capture that are *still alive* are carried forward.
    That is not an optimisation - it is the case the whole feature exists for.
    A leaked model has usually already been popped out of
    ``current_loaded_models`` by the flush that first noticed it, so a capture
    that rebuilt itself from Forge's list alone would forget the one object
    worth watching, and pressing "Diagnose VRAM leak now" afterwards would
    report nothing retained.
    """
    global _captured

    carried = [target for target in _captured if target.ref() is not None]
    # ids of live objects only, so a recycled id cannot mask a real target.
    seen = {id(target.ref()) for target in carried}
    fresh: list[_Target] = []

    try:
        from backend import memory_management
    except Exception:  # noqa: BLE001 - no Forge, nothing new to capture
        _captured = carried
        return len(_captured)

    loaded_models = getattr(memory_management, "current_loaded_models", None) or []

    for entry in list(loaded_models):
        patcher = getattr(entry, "model", None)

        raw = None
        real_model = getattr(entry, "real_model", None)
        if callable(real_model):
            try:
                raw = real_model()
            except Exception:  # noqa: BLE001
                raw = None
        if raw is None:
            raw = getattr(patcher, "model", None)

        size = _size_of(entry, patcher)

        for obj, kind in ((raw, "model"), (patcher, "patcher")):
            if obj is None or id(obj) in seen:
                continue
            reference = _weak(obj)
            if reference is None:
                continue
            seen.add(id(obj))
            fresh.append(
                _Target(ref=reference, class_name=type(obj).__name__, size_bytes=size, kind=kind)
            )

        del patcher, raw

    del loaded_models

    _captured = (carried + fresh)[-CAPTURE_LIMIT:]
    return len(_captured)


def forget_targets() -> None:
    """Drop every captured handle. For a clean slate between sessions."""
    global _captured
    _captured = []


def retained_targets() -> list[_Target]:
    """Captured targets whose weakref still dereferences (spec 18.2 step 2)."""
    return [target for target in _captured if target.ref() is not None]


# --------------------------------------------------------------------------
# LoRA activity (spec L-20) - digests, never names
# --------------------------------------------------------------------------
def note_lora_state() -> None:
    """Record a LoRA-stack transition.

    Forge tracks the active stack as ``current_lora_hash``. Only a digest of it
    is kept: correlating a leak with a specific stack is the single most useful
    reproduction detail for this class of bug, and it does not require knowing
    what any of the files were called.
    """
    global _last_lora_value

    try:
        from modules import shared

        model = getattr(shared, "sd_model", None)
        value = getattr(model, "current_lora_hash", None)
        if value is None:
            return

        text = str(value)
        if text == _last_lora_value:
            return

        _last_lora_value = text
        _lora_activity.append(
            {"digest": reporting.digest(text), "at": time.strftime("%H:%M:%S")}
        )
        del _lora_activity[:-LORA_HISTORY]
    except Exception:  # noqa: BLE001 - never break a task for a diagnostic
        return


def lora_activity() -> list[dict]:
    return list(_lora_activity)


# --------------------------------------------------------------------------
# Traversal
# --------------------------------------------------------------------------
@dataclass
class _Node:
    parent_id: Optional[int]
    depth: int
    location: Location
    owner: Owner


@dataclass
class _Stats:
    nodes_visited: int = 0
    self_nodes: int = 0
    non_retaining: int = 0
    truncated: bool = False
    stop_reason: str = ""


def _analyzer_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _is_own_path(path: str, analyzer_dir: str) -> bool:
    """True for any file belonging to this extension's own package (L-12)."""
    if not path:
        return False

    normalised = attribution.normalise_path(os.path.abspath(path)).casefold()
    return normalised.startswith(attribution.normalise_path(analyzer_dir).casefold())


def _traverse(
    target: Any,
    *,
    max_depth: int,
    node_budget: int,
    deadline: float,
    forge_root: str,
    self_root: str,
    analyzer_dir: str,
) -> tuple[dict, _Stats]:
    """Breadth-first over ``gc.get_referrers``, holding nothing (L-10 / L-11)."""
    records: dict[int, _Node] = {}
    seen: set[int] = {id(target)}
    stats = _Stats()

    records[id(target)] = _Node(
        parent_id=None,
        depth=0,
        location=Location(node_type="target", qualname=type(target).__name__),
        owner=attribution.UNKNOWN_OWNER,
    )

    current: list = [target]
    following: list = []
    depth = 0

    try:
        while current and depth < max_depth:
            following = []

            for obj in current:
                if time.monotonic() >= deadline:
                    stats.truncated = True
                    stats.stop_reason = "time budget"
                    break

                referrers = gc.get_referrers(obj)
                try:
                    for referrer in referrers:
                        # Identity checks, not id() bookkeeping: an id can be
                        # reused after a free and would then silently filter a
                        # legitimate node.
                        if referrer is current or referrer is following or referrer is referrers:
                            continue

                        referrer_id = id(referrer)
                        if referrer_id in seen:
                            continue

                        if len(records) >= node_budget:
                            stats.truncated = True
                            stats.stop_reason = "node budget"
                            break

                        seen.add(referrer_id)

                        if type(referrer) is types.FrameType:
                            filename = getattr(getattr(referrer, "f_code", None), "co_filename", "")
                            if _is_own_path(filename, analyzer_dir):
                                stats.self_nodes += 1
                                continue

                        location = attribution.resolve_node(referrer)

                        if _is_own_path(location.path, analyzer_dir):
                            stats.self_nodes += 1
                            continue

                        owner = attribution.attribute(
                            location.path, forge_root=forge_root, self_root=self_root
                        )
                        if owner.kind == attribution.KIND_SELF:
                            # Retained for the audit count, never ranked (L-5).
                            stats.self_nodes += 1
                            continue

                        records[referrer_id] = _Node(id(obj), depth + 1, location, owner)

                        if not location.retaining:
                            # A weakref proves the object is *not* leaked
                            # through that path (spec L-1).
                            stats.non_retaining += 1
                            continue

                        following.append(referrer)
                finally:
                    del referrers

                if stats.truncated:
                    break

            del current
            current = following
            following = []
            depth += 1

        if current and not stats.truncated:
            stats.truncated = True
            stats.stop_reason = "depth limit"
    finally:
        # Nothing obtained from get_referrers() outlives this function (L-10).
        current = []
        following = []

    stats.nodes_visited = len(records)
    return records, stats


def _chain(records: dict, node_id: int) -> list[_Node]:
    """Nodes from a culprit back to the target, culprit first."""
    chain: list[_Node] = []
    cursor: Optional[int] = node_id

    while cursor is not None and len(chain) < 64:
        node = records.get(cursor)
        if node is None:
            break
        chain.append(node)
        cursor = node.parent_id

    return chain


def _render_chain(chain: list[_Node], retained_class: str) -> list[str]:
    """The retaining-chain block of spec 18.11, target first."""
    lines = [retained_class]

    for node in reversed(chain[:-1]) if len(chain) > 1 else []:
        lines.append(f"  <- {node.location.describe()}")
        if node.location.path:
            lines.append(f"     {node.location.path}")
            if node.location.qualname or node.location.lineno:
                position = f", line {node.location.lineno}" if node.location.lineno else ""
                lines.append(f"     {node.location.qualname}{position}")

    return lines


def _chain_signature(chain: list[_Node], owner: Owner) -> str:
    """Owner-and-node-type signature. Carries no path and no user data (L-23)."""
    types_in_order = [node.location.node_type for node in reversed(chain[:-1])] if len(chain) > 1 else []
    return f"{owner.kind}:{owner.name}|" + ">".join(types_in_order)


def _hops(count: int) -> str:
    return f"{count} hop" if count == 1 else f"{count} hops"


@dataclass
class _OwnerStat:
    owner: Owner
    shortest: int
    chains: int
    best_quality: int
    best_node_id: int
    best_node_type: str

    def sort_key(self) -> tuple:
        # Spec L-7: shortest chain first, then node quality, then chain count.
        return (self.shortest, -self.best_quality, -self.chains)


def _rank_owners(records: dict) -> list[_OwnerStat]:
    stats: dict[tuple, _OwnerStat] = {}

    for node_id, node in records.items():
        if node.parent_id is None or not node.location.retaining:
            continue
        if node.owner.kind == attribution.KIND_SELF:
            continue

        quality = attribution.node_quality(node.location.node_type)
        key = (node.owner.kind, node.owner.name)
        existing = stats.get(key)

        if existing is None:
            stats[key] = _OwnerStat(
                owner=node.owner,
                shortest=node.depth,
                chains=1,
                best_quality=quality,
                best_node_id=node_id,
                best_node_type=node.location.node_type,
            )
            continue

        existing.chains += 1
        better = (node.depth, -quality) < (existing.shortest, -existing.best_quality)
        if better:
            existing.shortest = node.depth
            existing.best_quality = quality
            existing.best_node_id = node_id
            existing.best_node_type = node.location.node_type

    return sorted(stats.values(), key=lambda item: item.sort_key())


# --------------------------------------------------------------------------
# Supplementary evidence (spec 18.7)
# --------------------------------------------------------------------------
def _count(value: Any) -> int:
    try:
        return len(value)
    except Exception:  # noqa: BLE001
        return 0


def _patcher_states(memory_management: Any) -> tuple[list[dict], dict]:
    """Counts only, never the objects (spec L-16 / L-17)."""
    states: list[dict] = []
    weight_functions = {"modules": 0, "online": 0, "scanned": 0}

    loaded_models = getattr(memory_management, "current_loaded_models", None)
    if not loaded_models:
        return states, weight_functions

    for entry in list(loaded_models):
        patcher = getattr(entry, "model", None)
        if patcher is None:
            continue

        raw = getattr(patcher, "model", None)
        patches_uuid = getattr(patcher, "patches_uuid", None)
        current_uuid = getattr(patcher, "current_weight_patches_uuid", None)

        states.append(
            {
                "model_class": type(raw if raw is not None else patcher).__name__,
                "patches": _count(getattr(patcher, "patches", None)),
                "backup": _count(getattr(patcher, "backup", None)),
                "backup_buffers": _count(getattr(patcher, "backup_buffers", None)),
                "object_patches": _count(getattr(patcher, "object_patches", None)),
                "pinned": _count(getattr(patcher, "pinned", None)),
                "model_loaded_weight_memory": int(getattr(patcher, "model_loaded_weight_memory", 0) or 0),
                "model_offload_buffer_memory": int(getattr(patcher, "model_offload_buffer_memory", 0) or 0),
                "model_lowvram": bool(getattr(patcher, "model_lowvram", False)),
                "lowvram_patch_counter": int(getattr(patcher, "lowvram_patch_counter", 0) or 0),
                "patches_uuid_matches": bool(patches_uuid == current_uuid),
            }
        )

        _scan_weight_functions(raw, weight_functions)
        del patcher, raw

    del loaded_models
    return states, weight_functions


def _scan_weight_functions(raw_model: Any, counters: dict) -> None:
    """Count modules carrying weight/bias patch functions (spec L-17).

    ``WeightPatch`` captures the entire ``patches`` dict, so a surviving count
    here directly implicates the LoRA on-the-fly path.
    """
    modules = getattr(raw_model, "modules", None)
    if not callable(modules):
        return

    try:
        iterator = modules()
    except Exception:  # noqa: BLE001
        return

    try:
        for module in iterator:
            counters["scanned"] += 1
            if counters["scanned"] > MODULE_SCAN_LIMIT:
                break

            carried = False
            for attribute in ("weight_function", "bias_function"):
                functions = getattr(module, attribute, None)
                if not functions:
                    continue
                carried = True
                try:
                    for function in functions:
                        if getattr(function, "online", False):
                            counters["online"] += 1
                except TypeError:
                    if getattr(functions, "online", False):
                        counters["online"] += 1

            if carried:
                counters["modules"] += 1
    except Exception:  # noqa: BLE001 - a partial count beats no count
        return
    finally:
        del iterator


_MEMORY_STAT_KEYS = (
    "reserved_bytes.all.current",
    "reserved_bytes.all.peak",
    "allocated_bytes.all.current",
    "allocated_bytes.all.peak",
    "active_bytes.all.current",
    "inactive_split_bytes.all.current",
    "num_alloc_retries",
    "num_ooms",
)


def _memory_state(memory_management: Any) -> dict:
    """Pinned host memory (L-18) and allocator statistics (L-19)."""
    state: dict = {}

    # Pinned host memory is system RAM, invisible to empty_cache(), and the
    # mechanism behind "forced into system RAM".
    state["TOTAL_PINNED_MEMORY"] = environment.describe_bytes(
        getattr(memory_management, "TOTAL_PINNED_MEMORY", 0) or 0
    )
    state["PINNED_MEMORY_entries"] = _count(getattr(memory_management, "PINNED_MEMORY", None))
    state["MAX_PINNED_MEMORY"] = environment.describe_bytes(
        getattr(memory_management, "MAX_PINNED_MEMORY", 0) or 0
    )

    try:
        import torch

        stats = torch.cuda.memory_stats()
    except Exception:  # noqa: BLE001 - notably the cudaMallocAsync backend
        for key in _MEMORY_STAT_KEYS:
            state[key] = "unsupported"
        return state

    for key in _MEMORY_STAT_KEYS:
        if key not in stats:
            # Where memory_stats() is partial, record the fields that resolve
            # and mark the rest rather than failing (spec L-19).
            state[key] = "unsupported"
        elif key.endswith("bytes.all.current") or key.endswith("bytes.all.peak"):
            state[key] = environment.describe_bytes(stats[key])
        else:
            state[key] = str(stats[key])

    return state


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------
@dataclass
class LeakReport:
    """Strings and numbers only. Holds no object it analysed."""

    trigger: str
    started_at: float = 0.0
    duration_s: float = 0.0
    verdict: str = VERDICT_NO_LEAK

    primary_suspect_kind: str = ""
    primary_suspect_name: str = ""
    primary_suspect_commit: str = environment.UNKNOWN
    confidence: str = "none"
    shortest_chain: int = 0
    #: Distance of the next-closest owner, or 0 when there is no other owner.
    runner_up_chain: int = 0
    #: How many owners share the shortest distance; > 1 means inconclusive.
    tied_owners: int = 0

    retained_class: str = ""
    retained_bytes: int = 0
    retained_count: int = 0
    retained_kind: str = ""

    primary_chain: list[str] = field(default_factory=list)
    chain_signature: str = ""
    owner_rows: list[list[str]] = field(default_factory=list)

    nodes_visited: int = 0
    self_references: int = 0
    non_retaining_nodes: int = 0
    truncated: bool = False
    analysis_perturbed: bool = False
    notes: list[str] = field(default_factory=list)

    patcher_states: list[dict] = field(default_factory=list)
    weight_function_counts: dict = field(default_factory=dict)
    memory_state: dict = field(default_factory=dict)
    lora_activity: list[dict] = field(default_factory=list)

    fingerprint_id: str = ""

    def _distance_phrase(self) -> str:
        if self.runner_up_chain <= 0:
            return f"shortest chain {_hops(self.shortest_chain)}; no other owner holds a reference"
        return (
            f"shortest chain {_hops(self.shortest_chain)}; "
            f"runner-up {_hops(self.runner_up_chain)}"
        )

    def verdict_lines(self) -> list[str]:
        """The one-screen verdict block (spec L-32)."""
        if self.verdict == VERDICT_NO_LEAK:
            return [
                "No retained model or patcher was found after the flush.",
                "The residual memory is allocator fragmentation or CUDA context overhead, not a "
                "reference leak: nothing is holding a model alive.",
                "See the flush numbers below - the context alone never returns before process exit.",
            ]

        lines = []
        if self.verdict == VERDICT_PRIMARY:
            suspect = Owner(self.primary_suspect_kind, self.primary_suspect_name).label()
            commit = f" ({self.primary_suspect_commit})" if self.primary_suspect_commit else ""
            lines.append(f"Primary suspect: {suspect}{commit}")
            lines.append(f"Confidence: {self.confidence} ({self._distance_phrase()})")
        else:
            lines.append(f"Inconclusive - {self.tied_owners} owners at equal distance:")
            for row in self.owner_rows[: self.tied_owners or len(self.owner_rows)]:
                lines.append(f"  - {row[0]} ({row[1]}), {_hops(int(row[2]))}")

        detail = " - raw model outlived its ModelPatcher" if self.retained_kind == "model" else ""
        lines.append(
            f"Retained: {self.retained_class} ({environment.describe_bytes(self.retained_bytes)}){detail}"
        )
        lines.append(
            "This names the file holding a reference. It is evidence, not a verdict: the owner may be "
            "holding it legitimately, or on behalf of something else."
        )
        return lines

    def to_dict(self) -> dict:
        return {
            "trigger": self.trigger,
            "started_at": self.started_at,
            "duration_s": round(self.duration_s, 4),
            "verdict": self.verdict,
            "primary_suspect_kind": self.primary_suspect_kind,
            "primary_suspect_name": self.primary_suspect_name,
            "primary_suspect_commit": self.primary_suspect_commit,
            "confidence": self.confidence,
            "shortest_chain": self.shortest_chain,
            "runner_up_chain": self.runner_up_chain,
            "tied_owners": self.tied_owners,
            "retained_class": self.retained_class,
            "retained_bytes": self.retained_bytes,
            "retained_count": self.retained_count,
            "retained_kind": self.retained_kind,
            "primary_chain": list(self.primary_chain),
            "chain_signature": self.chain_signature,
            "owner_rows": [list(row) for row in self.owner_rows],
            "nodes_visited": self.nodes_visited,
            "self_references": self.self_references,
            "non_retaining_nodes": self.non_retaining_nodes,
            "truncated": self.truncated,
            "analysis_perturbed": self.analysis_perturbed,
            "notes": list(self.notes),
            "patcher_states": [dict(entry) for entry in self.patcher_states],
            "weight_function_counts": dict(self.weight_function_counts),
            "memory_state": dict(self.memory_state),
            "lora_activity": [dict(entry) for entry in self.lora_activity],
            "fingerprint_id": self.fingerprint_id,
        }

    def attach_environment(self, fingerprint: Any) -> None:
        """Fill in the fields that need the environment sweep (L-22 / L-23)."""
        if fingerprint is None:
            return

        if self.primary_suspect_name:
            for record in getattr(fingerprint, "extensions", []) or []:
                if record.name == self.primary_suspect_name:
                    self.primary_suspect_commit = record.commit
                    break

        self.fingerprint_id = environment.fingerprint_id(
            f"{self.primary_suspect_kind}:{self.primary_suspect_name}",
            self.chain_signature,
            self.retained_class,
            getattr(fingerprint, "forge_commit", environment.UNKNOWN),
        )


# --------------------------------------------------------------------------
# analyze()
# --------------------------------------------------------------------------
def analyze(trigger: str = TRIGGER_MANUAL, settings: Optional[FlushSettings] = None) -> LeakReport:
    """Run one attribution pass. Never raises."""
    report = LeakReport(trigger=trigger, started_at=time.time())
    started = time.monotonic()

    if not _analysis_lock.acquire(blocking=False):
        report.notes.append("another analysis was already running; this one was skipped")
        return report

    try:
        _analyze_locked(report, settings)
    except Exception as exc:  # noqa: BLE001 - a diagnostic never breaks a task
        logger.exception("VRAM Guard: leak analysis failed")
        report.notes.append(f"analysis failed: {type(exc).__name__}")
    finally:
        report.duration_s = time.monotonic() - started
        _analysis_lock.release()

    return report


def _analyze_locked(report: LeakReport, settings: Optional[FlushSettings]) -> None:
    active = settings if settings is not None else read_flush_settings()

    # Step 3: collect first, so unreachable-but-uncollected referrers do not
    # appear as false culprits (spec 18.2).
    gc.collect()

    retained = retained_targets()
    report.retained_count = len(retained)

    try:
        from backend import memory_management
    except Exception:  # noqa: BLE001
        memory_management = None

    if memory_management is not None:
        report.patcher_states, report.weight_function_counts = _patcher_states(memory_management)
        report.memory_state = _memory_state(memory_management)
    report.lora_activity = lora_activity()

    if not retained:
        # Step 2: nothing retained means the residual is fragmentation or
        # context overhead, not a reference leak. Say so and stop (L-33).
        report.verdict = VERDICT_NO_LEAK
        return

    # The biggest retained object is the one worth explaining.
    target_record = max(retained, key=lambda item: (item.size_bytes, item.kind == "model"))
    report.retained_class = target_record.class_name
    report.retained_bytes = target_record.size_bytes
    report.retained_kind = target_record.kind

    target = target_record.ref()
    if target is None:
        report.verdict = VERDICT_NO_LEAK
        report.notes.append("the retained object was collected between confirmation and traversal")
        return

    analyzer_dir = _analyzer_dir()
    self_root = environment.extension_root()
    root = environment.forge_root()
    deadline = time.monotonic() + active.forensics_time_budget_s

    records, stats = _traverse(
        target,
        max_depth=active.forensics_depth,
        node_budget=NODE_BUDGET,
        deadline=deadline,
        forge_root=root,
        self_root=self_root,
        analyzer_dir=analyzer_dir,
    )

    del target

    report.nodes_visited = stats.nodes_visited
    report.self_references = stats.self_nodes
    report.non_retaining_nodes = stats.non_retaining
    report.truncated = stats.truncated
    if stats.truncated:
        report.notes.append(
            f"traversal stopped early ({stats.stop_reason or 'limit reached'}) after "
            f"{stats.nodes_visited} nodes; a shorter chain may exist beyond the limit"
        )

    _decide(report, records)

    # Step L-13: if the object became collectable only after the traversal, the
    # analysis perturbed what it measured and the finding is advisory.
    gc.collect()
    if target_record.ref() is None:
        report.analysis_perturbed = True
        report.notes.append(
            "the retained object became collectable after the traversal; the finding is advisory - "
            "re-run the flush before acting on it"
        )


def _decide(report: LeakReport, records: dict) -> None:
    """Rank owners and name a suspect only when the evidence supports one."""
    ranked = _rank_owners(records)

    report.owner_rows = [
        [stat.owner.name, stat.owner.kind, str(stat.shortest), str(stat.chains), stat.best_node_type]
        for stat in ranked
    ]

    eligible = [stat for stat in ranked if stat.owner.is_suspect_eligible()]
    if not eligible:
        report.verdict = VERDICT_NO_LEAK
        report.notes.append(
            "referrers were found but none resolved to a source file that could be attributed; "
            f"{report.non_retaining_nodes} non-retaining node(s) were seen"
        )
        return

    best = eligible[0]
    ties = [stat for stat in eligible if stat.shortest == best.shortest]

    chain = _chain(records, best.best_node_id)
    report.primary_chain = _render_chain(chain, report.retained_class or "retained object")
    report.chain_signature = _chain_signature(chain, best.owner)
    report.shortest_chain = best.shortest

    if len(ties) > 1:
        # A confident wrong answer is worse than an honest ambiguous one (L-8).
        report.verdict = VERDICT_INCONCLUSIVE
        report.tied_owners = len(ties)
        report.confidence = "none"
        # Tied owners first; the rest keep their existing order below them.
        tied_names = {(stat.owner.kind, stat.owner.name) for stat in ties}
        report.owner_rows = [
            [stat.owner.name, stat.owner.kind, str(stat.shortest), str(stat.chains), stat.best_node_type]
            for stat in ties
        ] + [row for row in report.owner_rows if (row[1], row[0]) not in tied_names]
        report.notes.append(
            f"{len(ties)} owners hold a reference at the same distance; no primary suspect is named"
        )
        return

    report.verdict = VERDICT_PRIMARY
    report.primary_suspect_kind = best.owner.kind
    report.primary_suspect_name = best.owner.name
    report.tied_owners = 1

    if len(eligible) > 1:
        report.runner_up_chain = eligible[1].shortest
        report.confidence = "high" if report.runner_up_chain - best.shortest >= 2 else "medium"
    else:
        # Nothing else holds a reference at all: as unambiguous as it gets.
        report.runner_up_chain = 0
        report.confidence = "high"

    if best.owner.kind in (attribution.KIND_FORGE_CORE, attribution.KIND_FORGE_BACKEND):
        # Spec L-9: if the leak is in Forge Neo itself, say so rather than
        # deflecting onto whichever extension happens to be nearest.
        report.notes.append(
            "the shortest chain runs through Forge Neo's own code, not an extension; "
            "this is reported as-is rather than reassigned to the nearest third party"
        )


# --------------------------------------------------------------------------
# Post-flush entry point (spec L-15) and report writing
# --------------------------------------------------------------------------
def run_after_flush(flush_report: Any, settings: Optional[FlushSettings] = None) -> Optional[LeakReport]:
    """The invitation the flush extends when residual exceeds threshold."""
    active = settings if settings is not None else read_flush_settings()

    if not active.forensics_enabled:
        return None

    return _run(flush_report, TRIGGER_POST_FLUSH, active)


def _run(flush_report: Any, trigger: str, active: FlushSettings) -> LeakReport:
    report = analyze(trigger, settings=active)
    fingerprint = _fingerprint(active)
    report.attach_environment(fingerprint)

    redactor = reporting.Redactor.build(redact_paths=active.forensics_redact_paths)

    markdown = reporting.render_report(flush_report, report, fingerprint, redactor)
    path = reporting.write_report(markdown, max_reports=active.forensics_max_reports)

    payload = {
        "written_at": time.time(),
        "flush": flush_report.to_dict() if flush_report is not None else None,
        "forensics": report.to_dict(),
        "environment": fingerprint.to_dict() if fingerprint is not None else None,
    }
    reporting.append_event(redactor.scrub_data(payload))

    if path is not None and flush_report is not None:
        flush_report.leak_report_path = _display_path(path)

    lines = [redactor.scrub(line) for line in report.verdict_lines()]
    reporting.mirror_console([f"leak report ({trigger}) verdict: {report.verdict}"] + lines)
    if path is not None:
        reporting.mirror_console([f"leak report written to {_display_path(path)}"])
    for line in lines:
        logger.warning(f"VRAM Guard: {line}")
    if path is not None:
        logger.warning(f"VRAM Guard: leak attribution report written to {path}")

    return report


def _display_path(path: str) -> str:
    """``logs/leak-report-....md`` when the file is ours, else the full path."""
    try:
        root = environment.extension_root()
        if os.path.commonpath([os.path.abspath(path), root]) == root:
            return os.path.relpath(path, root).replace(os.sep, "/")
    except Exception:  # noqa: BLE001 - different drives on Windows, mostly
        pass

    return path


def _fingerprint(active: FlushSettings) -> Any:
    try:
        return environment.collect(
            guard_settings_summary=read_settings().summary(),
            flush_settings_summary=active.summary(),
        )
    except Exception:  # noqa: BLE001 - a report without a fingerprint still helps
        logger.exception("VRAM Guard: environment fingerprint failed")
        return None


def _no_invitation(_report: Any) -> None:
    """Suppress the flush's own forensics invitation for one call."""


def diagnose_now() -> tuple[Any, Optional[LeakReport]]:
    """Deep flush followed by an unconditional forensics pass (spec 18.13)."""
    active = read_flush_settings()
    # The invitation is stubbed out because the analysis runs unconditionally
    # below; without this a residual over threshold would produce two reports.
    flush_report = flush.deep_flush(
        flush.REASON_MANUAL, settings=active, invite_forensics=_no_invitation
    )
    report = _run(flush_report, TRIGGER_MANUAL, active)
    return flush_report, report


# --------------------------------------------------------------------------
# Forge's own leak signal (spec 18.12) - optional, default off
# --------------------------------------------------------------------------
_LEAK_MESSAGE_PREFIXES = ("potential memory leak detected", "memory leak with model")

_pending_lock = threading.Lock()
_pending_reason: Optional[str] = None


class _ForgeLeakListener(logging.Handler):
    """Schedules forensics for the next task boundary, never inline.

    Forge's ``cleanup_models_gc()`` logs from inside ``load_models_gpu()``, i.e.
    on the hot path, so this handler only sets a flag (spec L-34).
    """

    MAX_NON_MATCHES = 3

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.non_matches = 0
        self.matches = 0
        self.disabled = False

    def emit(self, record: logging.LogRecord) -> None:
        if self.disabled:
            return

        try:
            message = str(record.getMessage()).strip().lower()
        except Exception:  # noqa: BLE001
            return

        if any(message.startswith(prefix) for prefix in _LEAK_MESSAGE_PREFIXES):
            self.matches += 1
            self.non_matches = 0
            schedule(TRIGGER_FORGE_SIGNAL)
            return

        # Tolerate the message being reworded or removed by a newer Forge, and
        # stop looking rather than retrying indefinitely (spec L-35).
        self.non_matches += 1
        if self.matches == 0 and self.non_matches >= self.MAX_NON_MATCHES:
            self.disabled = True
            logger.info(
                "VRAM Guard: Forge's leak log record was not seen in the expected form; "
                "the automatic leak listener has disabled itself for this session"
            )


_listener: Optional[_ForgeLeakListener] = None


def install_forge_leak_listener() -> bool:
    """Attach the listener to Forge's ``memory_management`` logger. Idempotent."""
    global _listener

    if _listener is not None:
        return True

    try:
        from backend import memory_management

        host_logger = getattr(memory_management, "logger", None)
        if host_logger is None:
            return False

        _listener = _ForgeLeakListener()
        host_logger.addHandler(_listener)
        return True
    except Exception:  # noqa: BLE001
        logger.exception("VRAM Guard: could not attach the Forge leak listener")
        _listener = None
        return False


def remove_forge_leak_listener() -> None:
    global _listener

    if _listener is None:
        return

    try:
        from backend import memory_management

        host_logger = getattr(memory_management, "logger", None)
        if host_logger is not None:
            host_logger.removeHandler(_listener)
    except Exception:  # noqa: BLE001
        pass
    finally:
        _listener = None


def schedule(reason: str) -> None:
    """Ask for a forensics pass at the next task boundary."""
    global _pending_reason

    with _pending_lock:
        if _pending_reason is None:
            _pending_reason = reason


def consume_pending() -> Optional[str]:
    """Take the pending request, if any. Called at a task boundary only."""
    global _pending_reason

    with _pending_lock:
        reason = _pending_reason
        _pending_reason = None

    return reason


def run_pending() -> Optional[LeakReport]:
    """Run a scheduled pass. Safe to call from ``task_integration`` only."""
    reason = consume_pending()
    if reason is None:
        return None

    active = read_flush_settings()
    if not (active.forensics_enabled and active.forensics_auto):
        return None

    flush_report = flush.deep_flush(
        flush.REASON_FORGE_SIGNAL, settings=active, invite_forensics=_no_invitation
    )
    return _run(flush_report, TRIGGER_FORGE_SIGNAL, active)


# The flush measures; forensics only ever accepts an invitation (spec 17.1).
flush.register_forensics_hook(run_after_flush)
flush.register_capture_hook(capture_targets)
