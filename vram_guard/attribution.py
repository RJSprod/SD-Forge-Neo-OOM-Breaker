"""Path -> owner and node -> location mapping (spec sections 18.3 and 18.4).

This module is deliberately the only part of the forensics feature with no
Forge, no Torch and no filesystem dependencies (spec L-36). Everything here
either maps a string to a string or reads already-live attributes off an object
that the caller hands in, so the classification rules are exhaustively testable
on POSIX- and Windows-shaped paths without a host and without a GPU.

Two responsibilities:

* ``attribute()``   - a source file path becomes an :class:`Owner`, the name a
  user would type to disable an extension or the repo area to file a bug
  against.
* ``resolve_node()`` - a live object becomes a :class:`Location`, i.e. strings
  only. Nothing here ever stores the object it was given (spec L-10).
"""

import types
from dataclasses import dataclass
from typing import Any, Callable, Optional

# --------------------------------------------------------------------------
# Owner kinds (spec 18.4)
# --------------------------------------------------------------------------
KIND_EXTENSION = "extension"
KIND_EXTENSION_BUILTIN = "extension-builtin"
KIND_FORGE_CORE = "forge-core"
KIND_FORGE_BACKEND = "forge-backend"
KIND_LIBRARY = "library"
KIND_STDLIB = "stdlib"
KIND_SELF = "self"
KIND_UNKNOWN = "unknown"

SELF_NAME = "vram_guard"
UNKNOWN_NAME = "unknown"

#: Owner kinds that may be named a primary suspect. ``self`` is excluded by
#: spec L-5; ``unknown`` is excluded because it is not actionable - a report
#: that blames "unknown" tells the user nothing they can act on.
SUSPECT_KINDS = frozenset(
    {
        KIND_EXTENSION,
        KIND_EXTENSION_BUILTIN,
        KIND_FORGE_CORE,
        KIND_FORGE_BACKEND,
        KIND_LIBRARY,
        KIND_STDLIB,
    }
)


@dataclass(frozen=True)
class Owner:
    """Who owns the source file a referrer lives in."""

    kind: str
    name: str

    def label(self) -> str:
        if self.kind in (KIND_EXTENSION, KIND_EXTENSION_BUILTIN):
            return f'{self.kind} "{self.name}"'
        return f"{self.kind} ({self.name})"

    def is_suspect_eligible(self) -> bool:
        return self.kind in SUSPECT_KINDS


UNKNOWN_OWNER = Owner(KIND_UNKNOWN, UNKNOWN_NAME)
SELF_OWNER = Owner(KIND_SELF, SELF_NAME)


# --------------------------------------------------------------------------
# Node types and their evidential quality (spec L-3 / 18.5)
# --------------------------------------------------------------------------
NODE_FRAME = "frame"
NODE_FUNCTION = "function"
NODE_METHOD = "method"
NODE_MODULE = "module"
NODE_TYPE = "type"
NODE_INSTANCE = "instance"
NODE_CELL = "cell"
NODE_DICT = "dict"
NODE_LIST = "list"
NODE_TUPLE = "tuple"
NODE_SET = "set"
NODE_DEQUE = "deque"
NODE_WEAKREF = "weakref"

#: A live frame is an exact call site and outranks everything else (spec L-3).
NODE_QUALITY: dict[str, int] = {
    NODE_FRAME: 5,
    NODE_FUNCTION: 4,
    NODE_METHOD: 4,
    NODE_MODULE: 4,
    NODE_TYPE: 3,
    NODE_INSTANCE: 3,
    NODE_CELL: 2,
    NODE_DICT: 1,
    NODE_LIST: 1,
    NODE_TUPLE: 1,
    NODE_SET: 1,
    NODE_DEQUE: 1,
    NODE_WEAKREF: 0,
}


def node_quality(node_type: str) -> int:
    """Evidential quality of a node type; unknown types rank lowest."""
    if node_type.startswith("unknown:"):
        return 0
    return NODE_QUALITY.get(node_type, 0)


@dataclass(frozen=True)
class Location:
    """A referrer reduced to strings. Holds no reference to the object."""

    node_type: str
    path: str = ""
    qualname: str = ""
    lineno: int = 0
    #: False for weakrefs and finalizers: they do not keep the target alive,
    #: so they are never culprits (spec L-1).
    retaining: bool = True
    #: Free-text hint such as ``"instance __dict__"`` for the report.
    detail: str = ""

    def describe(self) -> str:
        parts = [self.node_type]
        if self.detail:
            parts.append(f"({self.detail})")
        if self.qualname:
            parts.append(self.qualname)
        return " ".join(parts)


# --------------------------------------------------------------------------
# Path normalisation - pure string work, no os.path, no filesystem
# --------------------------------------------------------------------------
def normalise_path(path: Optional[str]) -> str:
    """Separator-normalised path. Never touches the filesystem."""
    if not path:
        return ""

    text = str(path).replace("\\", "/")
    while "//" in text:
        text = text.replace("//", "/")
    if len(text) > 1 and text.endswith("/"):
        text = text[:-1]

    return text


def split_segments(path: Optional[str]) -> list[str]:
    """Path split into meaningful segments, drive letters kept as segments."""
    normalised = normalise_path(path)
    if not normalised:
        return []
    return [segment for segment in normalised.split("/") if segment and segment != "."]


def _same_segment(left: str, right: str) -> bool:
    # Case-folded throughout: Windows paths are case-insensitive, and every
    # marker segment this module matches on (``extensions``, ``modules``,
    # ``backend``, ``site-packages``) is lower-case in the Forge tree anyway.
    return left.casefold() == right.casefold()


def relative_segments(path_segments: list[str], root_segments: list[str]) -> Optional[list[str]]:
    """Segments of ``path`` below ``root``, or None when it is not below it."""
    if not root_segments:
        return None
    if len(path_segments) < len(root_segments):
        return None

    for candidate, root in zip(path_segments, root_segments):
        if not _same_segment(candidate, root):
            return None

    return path_segments[len(root_segments) :]


def _stem(segment: str) -> str:
    return segment[:-3] if segment.casefold().endswith(".py") else segment


def _dotted(segments: list[str]) -> str:
    parts = [_stem(segment) for segment in segments if segment]
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts) if parts else UNKNOWN_NAME


_PACKAGE_ROOTS = ("site-packages", "dist-packages")


def _library_owner(segments: list[str]) -> Optional[Owner]:
    """``venv/.../site-packages/<pkg>/...`` -> the distributed package."""
    index = -1
    for position, segment in enumerate(segments):
        if segment.casefold() in _PACKAGE_ROOTS:
            index = position

    if index < 0 or index + 1 >= len(segments):
        return None

    return Owner(KIND_LIBRARY, _stem(segments[index + 1]))


def _looks_like_python_lib(segment: str) -> bool:
    folded = segment.casefold()
    if not folded.startswith("python"):
        return False
    tail = folded[len("python") :].replace(".", "")
    return tail.isdigit() if tail else False


def _stdlib_owner(segments: list[str]) -> Optional[Owner]:
    """``<python>/lib/python3.x/...`` or Windows ``<python>/Lib/...``."""
    for position, segment in enumerate(segments):
        if _looks_like_python_lib(segment) and position + 1 < len(segments):
            return Owner(KIND_STDLIB, _dotted(segments[position + 1 :]))

    for position, segment in enumerate(segments):
        if segment.casefold() == "lib" and position + 1 < len(segments):
            previous = segments[position - 1].casefold() if position else ""
            if previous.startswith("python") or previous in ("usr", "local"):
                return Owner(KIND_STDLIB, _dotted(segments[position + 1 :]))

    return None


def _forge_relative_owner(relative: list[str]) -> Optional[Owner]:
    """Classify a path already known to live inside the Forge root."""
    if not relative:
        return None

    head = relative[0]
    folded = head.casefold()

    if folded == "extensions" and len(relative) >= 2:
        return Owner(KIND_EXTENSION, relative[1])

    if folded in ("extensions-builtin", "extensions_builtin") and len(relative) >= 2:
        return Owner(KIND_EXTENSION_BUILTIN, relative[1])

    if folded in ("modules", "modules_forge"):
        return Owner(KIND_FORGE_CORE, head)

    if folded == "backend":
        if len(relative) >= 3:
            return Owner(KIND_FORGE_BACKEND, f"backend.{_stem(relative[1])}")
        return Owner(KIND_FORGE_BACKEND, "backend")

    if folded == "repositories" and len(relative) >= 2:
        return Owner(KIND_LIBRARY, relative[1])

    if len(relative) == 1:
        # A file sitting directly in the Forge root, e.g. ``webui.py``.
        return Owner(KIND_FORGE_CORE, _stem(head))

    return Owner(KIND_FORGE_CORE, head)


def _loose_extension_owner(segments: list[str]) -> Optional[Owner]:
    """Last resort when the Forge root is unknown.

    Only an exact ``extensions`` / ``extensions-builtin`` segment counts, so a
    Forge checkout living under a directory merely *containing* the word - the
    case spec AT-30 calls out - is never mistaken for an extension.
    """
    for position, segment in enumerate(segments[:-2]):
        folded = segment.casefold()
        if folded == "extensions":
            return Owner(KIND_EXTENSION, segments[position + 1])
        if folded in ("extensions-builtin", "extensions_builtin"):
            return Owner(KIND_EXTENSION_BUILTIN, segments[position + 1])

    return None


def attribute(
    path: Optional[str],
    *,
    forge_root: Optional[str] = None,
    self_root: Optional[str] = None,
) -> Owner:
    """Map a source file path to its owner (spec 18.4).

    Attribution is by path only. It never guesses intent and never asserts a
    bug in the named owner (spec L-6): the finding is "this file holds a
    reference", which is evidence, not a verdict.

    ``self`` is matched *first*, not last as the spec table's row order might
    suggest: this extension lives under ``extensions/`` itself, so any other
    order would file the guard's own frames under ``extension`` and defeat the
    exclusion spec L-5 requires.
    """
    raw = str(path) if path else ""

    if raw.startswith("<"):
        # Pseudo-filenames: ``<frozen importlib._bootstrap>``, ``<string>``.
        inner = raw.strip("<>").strip()
        if inner.startswith("frozen "):
            return Owner(KIND_STDLIB, inner[len("frozen ") :].strip() or UNKNOWN_NAME)
        return UNKNOWN_OWNER

    segments = split_segments(raw)
    if not segments:
        return UNKNOWN_OWNER

    if self_root and relative_segments(segments, split_segments(self_root)) is not None:
        return SELF_OWNER

    library = _library_owner(segments)
    if library is not None:
        return library

    if forge_root:
        relative = relative_segments(segments, split_segments(forge_root))
        if relative:
            owner = _forge_relative_owner(relative)
            if owner is not None:
                return owner

    stdlib = _stdlib_owner(segments)
    if stdlib is not None:
        return stdlib

    loose = _loose_extension_owner(segments)
    if loose is not None:
        return loose

    return UNKNOWN_OWNER


# --------------------------------------------------------------------------
# Node -> location (spec 18.3)
# --------------------------------------------------------------------------
_WEAKREF_MODULES = frozenset({"weakref", "_weakref", "_weakrefset"})
_WEAKREF_TYPE_NAMES = frozenset(
    {
        "ref",
        "ReferenceType",
        "weakref",
        "weakproxy",
        "weakcallableproxy",
        "ProxyType",
        "CallableProxyType",
        "KeyedRef",
        "WeakMethod",
        "WeakValueDictionary",
        "WeakKeyDictionary",
        "WeakSet",
        "finalize",
        "_Info",
    }
)

_CONTAINER_TYPES: dict[type, str] = {
    dict: NODE_DICT,
    list: NODE_LIST,
    tuple: NODE_TUPLE,
    set: NODE_SET,
    frozenset: NODE_SET,
}


def _default_module_file(module_name: str) -> str:
    """Look a module's ``__file__`` up in ``sys.modules``. Stdlib only."""
    if not module_name:
        return ""

    import sys

    module = sys.modules.get(module_name)
    if module is None:
        return ""

    return str(getattr(module, "__file__", "") or "")


def _is_weakref_type(node_type: type) -> bool:
    # Deliberately inspects the *type object*, never the instance: a weakproxy
    # forwards ``__class__`` and attribute access to its referent, so touching
    # the instance would resurrect exactly what we are trying not to hold.
    if getattr(node_type, "__module__", "") in _WEAKREF_MODULES:
        return True
    return getattr(node_type, "__name__", "") in _WEAKREF_TYPE_NAMES


def _code_location(code: Any, qualname: str, node_type: str) -> Location:
    return Location(
        node_type=node_type,
        path=str(getattr(code, "co_filename", "") or ""),
        qualname=qualname or str(getattr(code, "co_name", "") or ""),
        lineno=int(getattr(code, "co_firstlineno", 0) or 0),
    )


def resolve_node(obj: Any, module_file: Optional[Callable[[str], str]] = None) -> Location:
    """Reduce one referrer to strings (spec 18.3).

    Returns immediately with primitives; the caller drops ``obj`` right after.
    Containers (``dict``/``list``/``cell``/...) resolve to a typed node with no
    path - the traversal reaches their owner on the next hop, which is what the
    spec's "one hop up" means in a breadth-first walk.
    """
    lookup = module_file or _default_module_file
    node_type = type(obj)
    type_name = getattr(node_type, "__name__", "object")

    if _is_weakref_type(node_type):
        # A weakref does not retain. Recorded, never a culprit (spec L-1).
        return Location(node_type=NODE_WEAKREF, qualname=type_name, retaining=False)

    if node_type is types.FrameType:
        code = getattr(obj, "f_code", None)
        return Location(
            node_type=NODE_FRAME,
            path=str(getattr(code, "co_filename", "") or ""),
            qualname=str(getattr(code, "co_name", "") or ""),
            lineno=int(getattr(obj, "f_lineno", 0) or 0),
        )

    if node_type is types.ModuleType:
        return Location(
            node_type=NODE_MODULE,
            path=str(getattr(obj, "__file__", "") or ""),
            qualname=str(getattr(obj, "__name__", "") or ""),
        )

    if node_type is types.FunctionType:
        # Covers lambdas too: types.LambdaType is types.FunctionType.
        return _code_location(
            getattr(obj, "__code__", None),
            str(getattr(obj, "__qualname__", "") or ""),
            NODE_FUNCTION,
        )

    if node_type is types.MethodType:
        function = getattr(obj, "__func__", None)
        location = _code_location(
            getattr(function, "__code__", None),
            str(getattr(function, "__qualname__", "") or ""),
            NODE_METHOD,
        )
        owner_type = type(getattr(obj, "__self__", None))
        detail = f"bound to {getattr(owner_type, '__module__', '')}.{getattr(owner_type, '__name__', '')}"
        return Location(
            node_type=location.node_type,
            path=location.path,
            qualname=location.qualname,
            lineno=location.lineno,
            detail=detail,
        )

    if node_type.__name__ == "partial" and getattr(node_type, "__module__", "") == "functools":
        target = getattr(obj, "func", None)
        inner = getattr(target, "__code__", None) or getattr(getattr(target, "__func__", None), "__code__", None)
        return _code_location(inner, str(getattr(target, "__qualname__", "") or ""), NODE_FUNCTION)

    if node_type is types.CellType:
        return Location(node_type=NODE_CELL, detail="closure cell")

    if isinstance(obj, type):
        module_name = str(getattr(obj, "__module__", "") or "")
        return Location(
            node_type=NODE_TYPE,
            path=lookup(module_name),
            qualname=f"{module_name}.{getattr(obj, '__qualname__', type_name)}",
        )

    container = _CONTAINER_TYPES.get(node_type)
    if container is None and type_name == "deque":
        container = NODE_DEQUE
    if container is None:
        for base, name in _CONTAINER_TYPES.items():
            if issubclass(node_type, base):
                container = name
                break
    if container is not None:
        return Location(node_type=container)

    # Anything else with a class we can place: an ordinary instance.
    module_name = str(getattr(node_type, "__module__", "") or "")
    path = lookup(module_name)
    if path:
        return Location(
            node_type=NODE_INSTANCE,
            path=path,
            qualname=f"{module_name}.{getattr(node_type, '__qualname__', type_name)}",
        )

    # Unresolvable nodes are recorded, not dropped, so node counts stay honest
    # (spec L-2).
    return Location(node_type=f"unknown:{type_name}", qualname=module_name)
