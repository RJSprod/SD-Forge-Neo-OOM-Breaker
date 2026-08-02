"""Fake Forge / Torch modules so the guard can be tested without a GPU.

The extension only touches a small, well-defined slice of Forge's backend, so
that slice is reproduced here faithfully enough to exercise every code path:

* ``torch.cuda.mem_get_info``           - driver-reported free/total VRAM
* ``backend.memory_management``         - Forge's combined free-memory number,
                                          ``unload_all_models``, ``soft_empty_cache``
                                          and the real ``is_oom`` logic
* ``modules_forge.main_thread``         - ``Task`` and ``last_exception``
* ``modules.shared.opts``               - settings storage

``install()`` must be called before importing anything from ``vram_guard``.
"""

import sys
import types
from typing import Any, Optional

MB = 1024 * 1024


class FakeDevice:
    def __init__(self, type_: str = "cuda", index: int = 0):
        self.type = type_
        self.index = index

    def __repr__(self):
        return f"{self.type}:{self.index}"


class FakeTensor:
    def __init__(self, shape, device: Optional[FakeDevice] = None):
        self.shape = tuple(shape)
        self.device = device if device is not None else FakeDevice()


class MemoryModel:
    """Stand-in for Forge's ``KModel``: an estimate and an ``apply_model``."""

    def __init__(self, bytes_per_pixel_unit: float = 1.0, forward_result: Any = "OUTPUT"):
        self.bytes_per_pixel_unit = bytes_per_pixel_unit
        self.forward_result = forward_result
        self.apply_model_calls: list[tuple] = []

    def memory_required(self, input_shape) -> float:
        area = input_shape[0]
        for dim in input_shape[2:]:
            area *= dim
        return area * self.bytes_per_pixel_unit

    def apply_model(self, x, t, **c):
        self.apply_model_calls.append((x, t, c))
        return self.forward_result


class FakeUnetPatcher:
    """Minimal ``ModelPatcher`` surface used by the guard."""

    def __init__(self, model: Optional[MemoryModel] = None):
        self.model = model if model is not None else MemoryModel()
        self.model_options: dict[str, Any] = {"transformer_options": {}}

    def set_model_unet_function_wrapper(self, wrapper):
        self.model_options["model_function_wrapper"] = wrapper

    def set_model_sampler_pre_cfg_function(self, fn, disable_cfg1_optimization=False):
        self.model_options["sampler_pre_cfg_function"] = (
            self.model_options.get("sampler_pre_cfg_function", []) + [fn]
        )


class FakeForgeObjects:
    def __init__(self, unet):
        self.unet = unet


class FakeProcessing:
    """Stand-in for Forge's ``StableDiffusionProcessing``."""

    def __init__(self, unet):
        self.sd_model = types.SimpleNamespace(forge_objects=FakeForgeObjects(unet))


class _State:
    """Mutable knobs the tests use to steer the fake environment."""

    driver_free = 8000 * MB
    driver_total = 12000 * MB
    forge_free = 8000 * MB
    torch_reusable = 0
    mem_get_info_error: Optional[Exception] = None
    get_free_memory_error: Optional[Exception] = None

    unload_calls = 0
    empty_cache_calls = 0
    unload_error: Optional[Exception] = None

    synchronize_calls = 0
    empty_cache_direct_calls = 0

    @classmethod
    def reset(cls):
        cls.driver_free = 8000 * MB
        cls.driver_total = 12000 * MB
        cls.forge_free = 8000 * MB
        cls.torch_reusable = 0
        cls.mem_get_info_error = None
        cls.get_free_memory_error = None
        cls.unload_calls = 0
        cls.empty_cache_calls = 0
        cls.unload_error = None
        cls.synchronize_calls = 0
        cls.empty_cache_direct_calls = 0


state = _State


class FakeOutOfMemoryError(Exception):
    """Stands in for ``torch.OutOfMemoryError``."""


def _build_torch() -> types.ModuleType:
    torch = types.ModuleType("torch")
    cuda = types.ModuleType("torch.cuda")

    def mem_get_info(device=None):
        if _State.mem_get_info_error is not None:
            raise _State.mem_get_info_error
        return _State.driver_free, _State.driver_total

    def synchronize(device=None):
        _State.synchronize_calls += 1

    def empty_cache():
        _State.empty_cache_direct_calls += 1

    cuda.mem_get_info = mem_get_info
    cuda.synchronize = synchronize
    cuda.empty_cache = empty_cache
    cuda.is_available = lambda: True

    torch.cuda = cuda
    torch.OutOfMemoryError = FakeOutOfMemoryError
    # Deliberately no torch.AcceleratorError: this is the Torch shape in which
    # Forge's is_oom() falls back to RuntimeError, the case that makes the base
    # class of VRAMGuardAbort matter.
    return torch


def _build_memory_management() -> types.ModuleType:
    import logging

    module = types.ModuleType("backend.memory_management")

    OOM_EXCEPTION = FakeOutOfMemoryError
    ACCELERATOR_ERROR = RuntimeError

    def is_oom(e: Exception) -> bool:
        """Copied verbatim from Forge Neo's memory_management.is_oom()."""
        if isinstance(e, OOM_EXCEPTION):
            return True
        if isinstance(e, ACCELERATOR_ERROR) or "out of memory" in str(e).lower():
            return True
        return False

    def get_free_memory(dev=None, torch_free_too: bool = False):
        if _State.get_free_memory_error is not None:
            raise _State.get_free_memory_error
        if torch_free_too:
            return (_State.forge_free, _State.torch_reusable)
        return _State.forge_free

    def unload_all_models():
        _State.unload_calls += 1
        if _State.unload_error is not None:
            raise _State.unload_error

    def soft_empty_cache(force=False):
        _State.empty_cache_calls += 1

    module.is_oom = is_oom
    module.get_free_memory = get_free_memory
    module.unload_all_models = unload_all_models
    module.soft_empty_cache = soft_empty_cache
    module.OOM_EXCEPTION = OOM_EXCEPTION
    module.ACCELERATOR_ERROR = ACCELERATOR_ERROR
    module.logger = logging.getLogger("memory_management")

    return module


def _build_main_thread() -> types.ModuleType:
    import traceback

    module = types.ModuleType("modules_forge.main_thread")
    module.last_exception = None

    class Task:
        def __init__(self, task_id, func, args, kwargs):
            self.task_id = task_id
            self.func = func
            self.args = args
            self.kwargs = kwargs
            self.result = None

        def work(self):
            """Copied from Forge Neo's Task.work(), including its OOM branch."""
            try:
                self.result = self.func(*self.args, **self.kwargs)
                module.last_exception = None
            except Exception as e:
                from backend.memory_management import is_oom, logger

                if is_oom(e):
                    logger.error("Encountered Out of Memory during Sampling; Unloading all Models...")
                    module.last_exception = "OOM"
                else:
                    if isinstance(e, ModuleNotFoundError) and "recognize" in str(e):
                        logger.error("Failed to recognize diffusion model...")
                    else:
                        traceback.print_exc()
                    module.last_exception = f"{type(e).__name__}: {e}"

    module.Task = Task
    return module


class FakeOptions:
    def __init__(self):
        self._data: dict[str, Any] = {}

    def __getattr__(self, item):
        data = self.__dict__.get("_data", {})
        if item in data:
            return data[item]
        raise AttributeError(item)

    def set_option(self, key, value):
        self._data[key] = value

    def clear(self):
        self._data.clear()


def _build_shared() -> types.ModuleType:
    module = types.ModuleType("modules.shared")
    module.opts = FakeOptions()
    return module


def _build_patcher_modules() -> tuple[types.ModuleType, types.ModuleType]:
    base = types.ModuleType("backend.patcher.base")
    unet = types.ModuleType("backend.patcher.unet")

    class ModelPatcher:
        def set_model_unet_function_wrapper(self, wrapper):
            self.model_options["model_function_wrapper"] = wrapper

        def set_model_sampler_pre_cfg_function(self, fn, disable_cfg1_optimization=False):
            self.model_options["sampler_pre_cfg_function"] = (
                self.model_options.get("sampler_pre_cfg_function", []) + [fn]
            )

    class UnetPatcher(ModelPatcher):
        pass

    base.ModelPatcher = ModelPatcher
    unet.UnetPatcher = UnetPatcher
    return base, unet


INSTALLED_MODULES = (
    "torch",
    "backend",
    "backend.memory_management",
    "backend.patcher",
    "backend.patcher.base",
    "backend.patcher.unet",
    "modules",
    "modules.shared",
    "modules_forge",
    "modules_forge.main_thread",
)


def install() -> None:
    """Install the fake modules into ``sys.modules``."""
    _State.reset()

    backend = types.ModuleType("backend")
    backend.__path__ = []
    patcher = types.ModuleType("backend.patcher")
    patcher.__path__ = []
    modules_pkg = types.ModuleType("modules")
    modules_pkg.__path__ = []
    modules_forge = types.ModuleType("modules_forge")
    modules_forge.__path__ = []

    memory_management = _build_memory_management()
    patcher_base, patcher_unet = _build_patcher_modules()
    main_thread = _build_main_thread()
    shared = _build_shared()

    backend.memory_management = memory_management
    backend.patcher = patcher
    patcher.base = patcher_base
    patcher.unet = patcher_unet
    modules_pkg.shared = shared
    modules_forge.main_thread = main_thread

    sys.modules["torch"] = _build_torch()
    sys.modules["backend"] = backend
    sys.modules["backend.memory_management"] = memory_management
    sys.modules["backend.patcher"] = patcher
    sys.modules["backend.patcher.base"] = patcher_base
    sys.modules["backend.patcher.unet"] = patcher_unet
    sys.modules["modules"] = modules_pkg
    sys.modules["modules.shared"] = shared
    sys.modules["modules_forge"] = modules_forge
    sys.modules["modules_forge.main_thread"] = main_thread


def set_memory(driver_free_mb: float, forge_free_mb: float, torch_reusable_mb: float = 0.0) -> None:
    _State.driver_free = int(driver_free_mb * MB)
    _State.forge_free = int(forge_free_mb * MB)
    _State.torch_reusable = int(torch_reusable_mb * MB)
