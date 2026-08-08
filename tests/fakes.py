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


# --------------------------------------------------------------------------
# Reference-image state (the slice ``vram_guard.references`` touches)
# --------------------------------------------------------------------------
class FakeEngine:
    """Stand-in for ``ForgeDiffusionEngine``'s reference holders.

    Only the two attributes matter: ``ini_latent`` is where every edit engine
    stashes the img2img input image, and ``ref_latents`` is where ImageStitch's
    references accumulate.
    """

    def __init__(self, ini_latent=None, ref_latents=None):
        self.ini_latent = ini_latent
        self.ref_latents = list(ref_latents) if ref_latents else []


class FakeImageStitch:
    """Stand-in for the built-in ImageStitch script.

    Reproduces the two things ``references`` depends on: the class name, and
    ``cached_parameters`` being a *class* attribute shared by the txt2img and
    img2img instances - which is exactly why a stale key survives a tab switch.
    """

    cached_parameters = None

    def __init__(self, args_from: int = 0, args_to: int = 3):
        self.args_from = args_from
        self.args_to = args_to

    @staticmethod
    def reset_references(p):
        p.clear_prompt_cache()
        p.sd_model.clear_references()


class FakeScriptRunner:
    def __init__(self, alwayson_scripts=None):
        self.alwayson_scripts = list(alwayson_scripts) if alwayson_scripts else []


class FakePass:
    """Stand-in for a live ``StableDiffusionProcessing``.

    ``cached_c`` / ``cached_uc`` default to aliases of the class lists, the way
    Forge's ``__post_init__`` sets them up - so a test can prove that resetting
    only the class attribute would leave this pass reading the old objects.
    """

    def __init__(
        self,
        *,
        init_images=None,
        firstpass_image=None,
        scripts=None,
        script_args=None,
        hires: bool = False,
    ):
        self.init_images = init_images
        self.firstpass_image = firstpass_image
        self.scripts = scripts
        self.script_args = script_args

        processing = sys.modules.get("modules.processing")
        base = processing.StableDiffusionProcessing
        self.cached_c = base.cached_c
        self.cached_uc = base.cached_uc

        if hires:
            txt2img = processing.StableDiffusionProcessingTxt2Img
            self.cached_hr_c = txt2img.cached_hr_c
            self.cached_hr_uc = txt2img.cached_hr_uc


def imagestitch_pass(enable: bool, references_value, **kwargs) -> FakePass:
    """A pass carrying an ImageStitch declaration, args laid out as Forge does."""
    script = FakeImageStitch(args_from=0, args_to=3)
    return FakePass(
        scripts=FakeScriptRunner([script]),
        script_args=[enable, references_value, 1024],
        **kwargs,
    )


def set_engine(engine) -> None:
    """Install ``engine`` as the loaded model ``references`` will find."""
    sys.modules["modules.sd_models"].model_data.sd_model = engine


def dynamic_args():
    return sys.modules["backend.args"].dynamic_args


def cond_caches() -> dict:
    """The four class-level conditioning caches, by name."""
    processing = sys.modules["modules.processing"]
    return {
        "cached_c": processing.StableDiffusionProcessing.cached_c,
        "cached_uc": processing.StableDiffusionProcessing.cached_uc,
        "cached_hr_c": processing.StableDiffusionProcessingTxt2Img.cached_hr_c,
        "cached_hr_uc": processing.StableDiffusionProcessingTxt2Img.cached_hr_uc,
    }


def prime_cond_caches(value="CONDITIONING") -> None:
    """Fill all four caches, so a test can see which ones a reset reaches."""
    processing = sys.modules["modules.processing"]
    processing.StableDiffusionProcessing.cached_c = [("key",), value, {}]
    processing.StableDiffusionProcessing.cached_uc = [("key",), value, {}]
    processing.StableDiffusionProcessingTxt2Img.cached_hr_c = [("key",), value, {}]
    processing.StableDiffusionProcessingTxt2Img.cached_hr_uc = [("key",), value, {}]


def install_scripts(*scripts) -> None:
    """Register always-on scripts on both of Forge's runners."""
    module = sys.modules["modules.scripts"]
    module.scripts_txt2img = FakeScriptRunner(list(scripts))
    module.scripts_img2img = FakeScriptRunner(list(scripts))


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

    # -- deep flush (spec section 17) -------------------------------------
    #: Ordered record of every backend call, so a test can assert on the
    #: *sequence* rather than on outcomes (spec AT-14 / AT-15).
    call_log: list = []

    torch_reserved = 0
    pinned_total = 0
    pinned_entries = 0
    pinned_max = 0
    device_type = "cuda"

    empty_cache_error: Optional[Exception] = None
    synchronize_error: Optional[Exception] = None
    memory_reserved_error: Optional[Exception] = None
    memory_stats: Optional[dict] = None

    #: Populated with FakeLoadedModel instances by the forensics tests.
    current_loaded_models: list = []

    #: Applied to driver_free / torch_reserved when soft_empty_cache() runs, so
    #: a test can model memory actually coming back.
    release_frees_bytes = 0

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

        cls.call_log = []
        cls.torch_reserved = 0
        cls.pinned_total = 0
        cls.pinned_entries = 0
        cls.pinned_max = 0
        cls.device_type = "cuda"
        cls.empty_cache_error = None
        cls.synchronize_error = None
        cls.memory_reserved_error = None
        cls.memory_stats = None
        cls.current_loaded_models = []
        cls.release_frees_bytes = 0

        _sync_memory_management()
        _reset_reference_state()


state = _State


def _reset_reference_state():
    """Return every reference holder to its pristine, nothing-loaded state.

    All of them are process-global in the real Forge, so without this a test
    that leaves a reference behind would hand it to the next one - the very
    failure mode being tested.
    """
    args = sys.modules.get("backend.args")
    if args is not None:
        args.dynamic_args.ref_latents = []
        args.dynamic_args.concat_latent = None
        args.dynamic_args.is_referencing = False

    sd_models = sys.modules.get("modules.sd_models")
    if sd_models is not None:
        sd_models.model_data.sd_model = None

    processing = sys.modules.get("modules.processing")
    if processing is not None:
        processing.StableDiffusionProcessing.cached_c = [None, None, None]
        processing.StableDiffusionProcessing.cached_uc = [None, None, None]
        processing.StableDiffusionProcessingTxt2Img.cached_hr_c = [None, None, None]
        processing.StableDiffusionProcessingTxt2Img.cached_hr_uc = [None, None, None]

    scripts = sys.modules.get("modules.scripts")
    if scripts is not None:
        scripts.scripts_txt2img = FakeScriptRunner()
        scripts.scripts_img2img = FakeScriptRunner()

    FakeImageStitch.cached_parameters = None


def _sync_memory_management():
    """Push the module-level backend constants the forensics code reads."""
    module = sys.modules.get("backend.memory_management")
    if module is None:
        return

    module.current_loaded_models = _State.current_loaded_models
    module.TOTAL_PINNED_MEMORY = _State.pinned_total
    module.PINNED_MEMORY = [None] * _State.pinned_entries
    module.MAX_PINNED_MEMORY = _State.pinned_max


def set_loaded_models(models):
    """Install the fake ``current_loaded_models`` list."""
    _State.current_loaded_models = list(models)
    _sync_memory_management()


def set_pinned_memory(total_mb=0, entries=0, maximum_mb=0):
    _State.pinned_total = int(total_mb * MB)
    _State.pinned_entries = int(entries)
    _State.pinned_max = int(maximum_mb * MB)
    _sync_memory_management()


class FakeModelPatcher:
    """The ``ModelPatcher`` surface the flush and forensics read (spec L-16)."""

    def __init__(self, model=None, size_bytes=1024 * MB, **overrides):
        self.model = model if model is not None else MemoryModel()
        self._size = size_bytes
        self.patches = {}
        self.backup = {}
        self.backup_buffers = {}
        self.object_patches = {}
        self.pinned = []
        self.model_loaded_weight_memory = size_bytes
        self.model_offload_buffer_memory = 0
        self.model_lowvram = False
        self.lowvram_patch_counter = 0
        self.patches_uuid = "uuid-a"
        self.current_weight_patches_uuid = "uuid-a"
        self.model_options = {"transformer_options": {}}

        for key, value in overrides.items():
            setattr(self, key, value)

    def model_size(self):
        return self._size


class FakeLoadedModel:
    """The ``LoadedModel`` surface, including Forge's own leak signal."""

    def __init__(self, patcher=None, dead=False):
        self.model = patcher if patcher is not None else FakeModelPatcher()
        self._dead = dead

    def is_dead(self):
        return self._dead

    def real_model(self):
        return self.model.model

    def model_size(self):
        return self.model.model_size()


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
        _State.call_log.append("torch.cuda.synchronize")
        _State.synchronize_calls += 1
        if _State.synchronize_error is not None:
            raise _State.synchronize_error

    def empty_cache():
        _State.empty_cache_direct_calls += 1

    def memory_reserved(device=None):
        if _State.memory_reserved_error is not None:
            raise _State.memory_reserved_error
        return _State.torch_reserved

    def memory_allocated(device=None):
        return _State.torch_reserved

    def memory_stats(device=None):
        if _State.memory_stats is None:
            return {
                "reserved_bytes.all.current": _State.torch_reserved,
                "reserved_bytes.all.peak": _State.torch_reserved,
                "allocated_bytes.all.current": _State.torch_reserved,
                "num_alloc_retries": 0,
                "num_ooms": 0,
            }
        return dict(_State.memory_stats)

    cuda.mem_get_info = mem_get_info
    cuda.synchronize = synchronize
    cuda.empty_cache = empty_cache
    cuda.memory_reserved = memory_reserved
    cuda.memory_allocated = memory_allocated
    cuda.memory_stats = memory_stats
    cuda.is_available = lambda: True
    cuda.get_device_name = lambda index=0: "FakeGPU 9000"
    cuda.get_device_properties = lambda index=0: types.SimpleNamespace(total_memory=_State.driver_total)

    torch.cuda = cuda
    torch.device = FakeDevice
    torch.version = types.SimpleNamespace(cuda="12.4")
    torch.__version__ = "2.5.0+fake"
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
        _State.call_log.append("unload_all_models")
        _State.unload_calls += 1
        if _State.unload_error is not None:
            raise _State.unload_error

    def soft_empty_cache(force=False):
        _State.call_log.append("soft_empty_cache")
        _State.empty_cache_calls += 1
        if _State.empty_cache_error is not None:
            raise _State.empty_cache_error

        # Model the driver actually handing memory back, so before/after
        # numbers in a FlushReport are not both the same. The budget is
        # consumed, so the two releases in one deep flush share it rather than
        # each returning the full amount.
        if _State.release_frees_bytes:
            released = min(_State.release_frees_bytes, _State.torch_reserved)
            _State.release_frees_bytes -= released
            _State.torch_reserved -= released
            _State.driver_free += released

    def get_torch_device():
        return FakeDevice(_State.device_type)

    module.is_oom = is_oom
    module.get_free_memory = get_free_memory
    module.unload_all_models = unload_all_models
    module.soft_empty_cache = soft_empty_cache
    module.get_torch_device = get_torch_device
    module.OOM_EXCEPTION = OOM_EXCEPTION
    module.ACCELERATOR_ERROR = ACCELERATOR_ERROR
    module.logger = logging.getLogger("memory_management")

    module.current_loaded_models = []
    module.TOTAL_PINNED_MEMORY = 0
    module.PINNED_MEMORY = []
    module.MAX_PINNED_MEMORY = 0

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


def _build_args() -> types.ModuleType:
    """``backend.args``, reproducing the parts of ``dynamic_args`` that matter.

    A bare class with class attributes, exactly like the real one: every holder
    here is process-global, which is the whole reason reference state outlives
    the tab that set it.
    """
    module = types.ModuleType("backend.args")

    class dynamic_args:
        ref_latents: list = []
        concat_latent = None
        is_referencing: bool = False
        krea2: bool = False
        edit: bool = False
        kontext: bool = False

    module.dynamic_args = dynamic_args
    return module


def _build_sd_models() -> types.ModuleType:
    """``modules.sd_models``, holding the loaded engine.

    ``model_data.sd_model`` is a plain attribute here for the same reason the
    extension reads it instead of ``shared.sd_model``: touching it must never
    be able to load a checkpoint.
    """
    module = types.ModuleType("modules.sd_models")

    class SdModelData:
        def __init__(self):
            self.sd_model = None

    module.SdModelData = SdModelData
    module.model_data = SdModelData()
    return module


def _build_processing() -> types.ModuleType:
    """``modules.processing``, with the class-level conditioning caches.

    Reproduces the sharing that makes the bug cross tabs: ``cached_c`` and
    ``cached_uc`` live on the base class, and the two ``_hr_`` caches live on
    the txt2img subclass where Forge's own ``clear_prompt_cache()`` misses them.
    """
    module = types.ModuleType("modules.processing")

    class StableDiffusionProcessing:
        cached_c = [None, None, None]
        cached_uc = [None, None, None]

        def clear_prompt_cache(self):
            self.cached_c = [None, None, None]
            self.cached_uc = [None, None, None]
            StableDiffusionProcessing.cached_c = [None, None, None]
            StableDiffusionProcessing.cached_uc = [None, None, None]

    class StableDiffusionProcessingTxt2Img(StableDiffusionProcessing):
        cached_hr_uc = [None, None, None]
        cached_hr_c = [None, None, None]

    module.StableDiffusionProcessing = StableDiffusionProcessing
    module.StableDiffusionProcessingTxt2Img = StableDiffusionProcessingTxt2Img
    return module


def _build_scripts() -> types.ModuleType:
    module = types.ModuleType("modules.scripts")
    module.scripts_txt2img = FakeScriptRunner()
    module.scripts_img2img = FakeScriptRunner()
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
    "backend.args",
    "backend.memory_management",
    "backend.patcher",
    "backend.patcher.base",
    "backend.patcher.unet",
    "modules",
    "modules.processing",
    "modules.scripts",
    "modules.sd_models",
    "modules.shared",
    "modules_forge",
    "modules_forge.main_thread",
)


_installed = False


def install() -> None:
    """Install the fake modules into ``sys.modules``.

    Idempotent: several test modules import this, and rebuilding the module
    objects on a second call would leave already-imported code pointing at the
    old ones - including ``task_integration``'s captured ``Task.work``.
    """
    global _installed

    if _installed:
        _State.reset()
        return

    _installed = True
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
    args = _build_args()
    sd_models = _build_sd_models()
    processing = _build_processing()
    scripts = _build_scripts()

    backend.args = args
    backend.memory_management = memory_management
    backend.patcher = patcher
    patcher.base = patcher_base
    patcher.unet = patcher_unet
    modules_pkg.processing = processing
    modules_pkg.scripts = scripts
    modules_pkg.sd_models = sd_models
    modules_pkg.shared = shared
    modules_forge.main_thread = main_thread

    sys.modules["torch"] = _build_torch()
    sys.modules["backend"] = backend
    sys.modules["backend.args"] = args
    sys.modules["backend.memory_management"] = memory_management
    sys.modules["backend.patcher"] = patcher
    sys.modules["backend.patcher.base"] = patcher_base
    sys.modules["backend.patcher.unet"] = patcher_unet
    sys.modules["modules"] = modules_pkg
    sys.modules["modules.processing"] = processing
    sys.modules["modules.scripts"] = scripts
    sys.modules["modules.sd_models"] = sd_models
    sys.modules["modules.shared"] = shared
    sys.modules["modules_forge"] = modules_forge
    sys.modules["modules_forge.main_thread"] = main_thread

    _sync_memory_management()
    _reset_reference_state()


def set_memory(driver_free_mb: float, forge_free_mb: float, torch_reusable_mb: float = 0.0) -> None:
    _State.driver_free = int(driver_free_mb * MB)
    _State.forge_free = int(forge_free_mb * MB)
    _State.torch_reusable = int(torch_reusable_mb * MB)


def set_reserved(torch_reserved_mb: float) -> None:
    _State.torch_reserved = int(torch_reserved_mb * MB)


# --------------------------------------------------------------------------
# Deep flush helpers
# --------------------------------------------------------------------------
class RecordingGC:
    """Stand-in for the ``gc`` module that records every collect() call.

    ``vram_guard.flush`` does ``import gc`` and calls ``gc.collect()``, so a
    test can swap the module attribute for one of these and then assert on the
    *interleaving* of collections and cache releases - which is the whole point
    of spec AT-14 and AT-15.
    """

    def __init__(self, results=None):
        #: Values collect() returns, in order; the last one repeats.
        self.results = list(results) if results else [0]
        self.calls = 0

    def collect(self, *args, **kwargs):
        if args or kwargs:
            raise AssertionError("gc.collect() must be called with no generation (spec F-3)")

        _State.call_log.append("gc.collect")
        index = min(self.calls, len(self.results) - 1)
        self.calls += 1
        return self.results[index]


# --------------------------------------------------------------------------
# Synthetic object graph for the attribution tests (spec 18.15)
# --------------------------------------------------------------------------
FAKE_FORGE_ROOT = "/fake/forge"


class LeakTarget:
    """A weakref-able stand-in for a raw model the analysis chases."""

    def __init__(self):
        self.payload = [0] * 8

    def __repr__(self):
        return f"<{type(self).__name__}>"


def named_target(class_name="KModel"):
    """A LeakTarget whose *class name* is what a report would print.

    The analysis records ``type(obj).__name__``, so a test that wants a report
    to read like the real thing needs a real class of that name.
    """
    return type(class_name, (LeakTarget,), {})()


def make_source_module(module_name: str, file_path: str, register: bool = True):
    """A module object that claims to live at ``file_path``."""
    module = types.ModuleType(module_name)
    module.__file__ = file_path
    if register:
        sys.modules[module_name] = module
    return module


def make_holder_class(module):
    """A class whose instances resolve back to ``module``'s file.

    ``attribution.resolve_node`` places an instance through
    ``type(obj).__module__`` and ``sys.modules``, so the module must be
    registered for this to resolve - the caller is responsible for removing it.
    """

    class Holder:
        def __init__(self):
            self.cached_model = None

    Holder.__module__ = module.__name__
    Holder.__qualname__ = "Holder"
    module.Holder = Holder
    return Holder


def forget_source_module(module_name: str) -> None:
    sys.modules.pop(module_name, None)
