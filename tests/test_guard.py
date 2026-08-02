"""Acceptance tests for Forge Neo VRAM Guard (spec section 17).

Run with ``python run_tests.py`` from the extension root. No GPU, no Forge and
no third-party packages required: ``tests/fakes.py`` stands in for the slice of
Forge and Torch the guard touches.

Test-to-spec mapping:

    AT-1  normal generation ............... TestNormalGeneration
    AT-2  hard-floor abort ................ TestHardFloorAbort
    AT-3  estimate/headroom abort ......... TestHeadroomAbort
    AT-4  cleanup after unwind ............ TestCleanupOrdering
    AT-5  immediate usability ............. TestImmediateUsability
    AT-6  no real-OOM dependency .......... TestNoOOMDependency
    AT-7  existing wrapper compatibility .. TestWrapperChaining
    AT-8  no duplicate wrapping ........... TestNoDuplicateWrapping
    AT-9  dry-run mode .................... TestDryRun
    AT-10 extension reload ................ TestTaskPatchLifecycle
    AT-11 incompatible Forge source ....... TestCompatibility
    AT-12 real OOM behaviour unchanged .... TestRealOOMUnchanged
    AT-13 user scenario (108.54 MB free) .. TestReportedUserScenario
"""

import logging
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests import fakes  # noqa: E402

fakes.install()

from vram_guard import MB, compatibility, guard, reporting, settings, state, task_integration  # noqa: E402
from vram_guard.guard import VRAMGuardAbort  # noqa: E402

logging.getLogger("VRAM Guard").setLevel(logging.CRITICAL)


def configure(**overrides):
    """Reset the settings store to defaults, then apply overrides."""
    from modules import shared

    shared.opts.clear()
    for key, value in settings.DEFAULTS.items():
        shared.opts.set_option(key, value)
    for key, value in overrides.items():
        shared.opts.set_option(key, value)


def make_call(shape=(2, 4, 64, 64), device_type="cuda"):
    tensor = fakes.FakeTensor(shape, fakes.FakeDevice(device_type))
    return {
        "input": tensor,
        "timestep": "TIMESTEP",
        "c": {"c_crossattn": "COND"},
        "cond_or_uncond": [0, 1],
    }


class GuardTestCase(unittest.TestCase):
    def setUp(self):
        fakes.state.reset()
        state.reset_state()
        configure()
        # Any cleanup that runs the deep flush mirrors its output to disk;
        # keep that out of the checkout's own logs/ directory.
        logs = tempfile.mkdtemp(prefix="vram-guard-tests-")
        reporting.set_logs_dir(logs)
        self.addCleanup(reporting.set_logs_dir, None)
        self.addCleanup(shutil.rmtree, logs, True)
        # 64 KB per latent element: a (2, 4, 64, 64) batch estimates at 512 MB,
        # which keeps the memory numbers in the tests readable.
        self.model = fakes.MemoryModel(bytes_per_pixel_unit=64 * 1024)
        self.unet = fakes.FakeUnetPatcher(self.model)

    def tearDown(self):
        state.clear_state()

    def install_and_get_wrapper(self):
        guard.install_guard(self.unet)
        return self.unet.model_options["model_function_wrapper"]


# --------------------------------------------------------------------------
# AT-1: normal generation
# --------------------------------------------------------------------------
class TestNormalGeneration(GuardTestCase):
    def test_wrapper_passes_through_and_returns_model_output(self):
        fakes.set_memory(driver_free_mb=8000, forge_free_mb=8000)
        wrapper = self.install_and_get_wrapper()
        call = make_call()

        result = wrapper(self.model.apply_model, call)

        self.assertEqual(result, "OUTPUT")
        self.assertEqual(len(self.model.apply_model_calls), 1)

    def test_apply_model_receives_forge_arguments_unchanged(self):
        fakes.set_memory(driver_free_mb=8000, forge_free_mb=8000)
        wrapper = self.install_and_get_wrapper()
        call = make_call()

        wrapper(self.model.apply_model, call)

        x, t, c = self.model.apply_model_calls[0]
        self.assertIs(x, call["input"])
        self.assertIs(t, call["timestep"])
        self.assertEqual(c, call["c"])

    def test_no_guard_state_recorded(self):
        fakes.set_memory(driver_free_mb=8000, forge_free_mb=8000)
        wrapper = self.install_and_get_wrapper()

        wrapper(self.model.apply_model, make_call())

        self.assertFalse(state.get_state().tripped)

    def test_non_cuda_device_is_skipped(self):
        fakes.set_memory(driver_free_mb=1, forge_free_mb=1)
        wrapper = self.install_and_get_wrapper()

        result = wrapper(self.model.apply_model, make_call(device_type="cpu"))

        self.assertEqual(result, "OUTPUT")

    def test_disabled_guard_is_a_pass_through(self):
        configure(vram_guard_enabled=False)
        fakes.set_memory(driver_free_mb=1, forge_free_mb=1)
        wrapper = self.install_and_get_wrapper()

        result = wrapper(self.model.apply_model, make_call())

        self.assertEqual(result, "OUTPUT")


# --------------------------------------------------------------------------
# AT-2: hard-floor abort
# --------------------------------------------------------------------------
class TestHardFloorAbort(GuardTestCase):
    def test_aborts_when_driver_free_below_floor(self):
        # Forge's combined number looks healthy because Torch is holding a lot
        # of reusable blocks; only the raw driver number reveals the problem.
        fakes.set_memory(driver_free_mb=100, forge_free_mb=6000, torch_reusable_mb=5900)
        wrapper = self.install_and_get_wrapper()

        with self.assertRaises(VRAMGuardAbort) as ctx:
            wrapper(self.model.apply_model, make_call())

        self.assertIn("driver-free memory below the hard floor", str(ctx.exception))

    def test_apply_model_is_never_invoked(self):
        fakes.set_memory(driver_free_mb=100, forge_free_mb=6000, torch_reusable_mb=5900)
        wrapper = self.install_and_get_wrapper()

        with self.assertRaises(VRAMGuardAbort):
            wrapper(self.model.apply_model, make_call())

        self.assertEqual(self.model.apply_model_calls, [])

    def test_floor_boundary_is_exclusive(self):
        # driver_free == floor must NOT abort; one byte below must.
        configure(vram_guard_headroom_mb=0)
        fakes.set_memory(driver_free_mb=256, forge_free_mb=6000)
        wrapper = self.install_and_get_wrapper()
        wrapper(self.model.apply_model, make_call())

        fakes.state.driver_free = 256 * MB - 1
        with self.assertRaises(VRAMGuardAbort):
            wrapper(self.model.apply_model, make_call())


# --------------------------------------------------------------------------
# AT-3: estimate / headroom abort
# --------------------------------------------------------------------------
class TestHeadroomAbort(GuardTestCase):
    def test_aborts_when_projected_headroom_too_small(self):
        # 2*64*64 * 64 bytes = 512 MB estimated; 800 MB free leaves 288 MB,
        # under the 512 MB default headroom. Driver-free stays well above floor.
        fakes.set_memory(driver_free_mb=800, forge_free_mb=800)
        wrapper = self.install_and_get_wrapper()

        with self.assertRaises(VRAMGuardAbort) as ctx:
            wrapper(self.model.apply_model, make_call())

        message = str(ctx.exception)
        self.assertIn("projected headroom below the required safety headroom", message)
        self.assertNotIn("driver-free memory below the hard floor", message)

    def test_estimate_multiplier_can_turn_a_safe_check_into_an_abort(self):
        # 512 MB estimate + 512 MB headroom against 1100 MB free is safe...
        fakes.set_memory(driver_free_mb=1100, forge_free_mb=1100)
        wrapper = self.install_and_get_wrapper()
        wrapper(self.model.apply_model, make_call())

        # ...but a 1.5x multiplier pushes the requirement to 768 MB.
        configure(vram_guard_estimate_multiplier=1.5)
        with self.assertRaises(VRAMGuardAbort):
            wrapper(self.model.apply_model, make_call())

    def test_multiplier_is_clamped_to_the_documented_range(self):
        configure(vram_guard_estimate_multiplier=99.0)
        self.assertEqual(settings.read_settings().multiplier, 2.0)

        configure(vram_guard_estimate_multiplier=0.1)
        self.assertEqual(settings.read_settings().multiplier, 1.0)

    def test_decision_fields_are_populated(self):
        fakes.set_memory(driver_free_mb=800, forge_free_mb=800)
        wrapper = self.install_and_get_wrapper()

        with self.assertRaises(VRAMGuardAbort):
            wrapper(self.model.apply_model, make_call())

        decision = state.get_state().decision
        self.assertTrue(decision.should_abort)
        self.assertEqual(decision.input_shape, [2, 4, 64, 64])
        self.assertEqual(decision.estimated_required_bytes, 512 * MB)
        self.assertEqual(decision.adjusted_required_bytes, 512 * MB)
        self.assertEqual(decision.forge_free_bytes, 800 * MB)
        self.assertEqual(decision.driver_free_bytes, 800 * MB)
        self.assertEqual(decision.total_vram_bytes, 12000 * MB)
        self.assertEqual(decision.safety_headroom_bytes, 512 * MB)
        self.assertEqual(decision.hard_floor_bytes, 256 * MB)
        self.assertEqual(decision.projected_headroom_bytes, 288 * MB)
        self.assertEqual(decision.stage, guard.STAGE_UNET_FORWARD)


# --------------------------------------------------------------------------
# AT-4: cleanup happens only after the sampling stack has unwound
# --------------------------------------------------------------------------
class TestCleanupOrdering(GuardTestCase):
    def setUp(self):
        super().setUp()
        # Pins the *legacy* reclaim path: unload_all_models() followed by one
        # soft_empty_cache(). Spec F-14 requires that path to stay reachable
        # and byte-identical when the deep flush is switched off, and this is
        # the test that proves it. The deep-flush path at the same task
        # boundary is covered in tests/test_flush.py (AT-20).
        configure(vram_guard_deep_flush=False)
        task_integration.install()

    def tearDown(self):
        task_integration.uninstall()
        super().tearDown()

    def _task(self, func):
        from modules_forge import main_thread

        return main_thread.Task(task_id=1, func=func, args=(), kwargs={})

    def test_no_unload_while_the_sampling_stack_is_active(self):
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        wrapper = self.install_and_get_wrapper()

        with self.assertRaises(VRAMGuardAbort):
            wrapper(self.model.apply_model, make_call())

        self.assertEqual(fakes.state.unload_calls, 0)
        self.assertEqual(fakes.state.empty_cache_calls, 0)

    def test_unload_runs_once_the_abort_reaches_the_task_boundary(self):
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        wrapper = self.install_and_get_wrapper()
        observed = []

        def sampling_stack():
            try:
                wrapper(self.model.apply_model, make_call())
            finally:
                observed.append(("unwinding", fakes.state.unload_calls))

        task = self._task(sampling_stack)
        task.work()

        self.assertEqual(observed, [("unwinding", 0)])
        self.assertEqual(fakes.state.unload_calls, 1)
        self.assertEqual(fakes.state.empty_cache_calls, 1)

    def test_cleanup_is_skipped_when_auto_unload_is_off(self):
        configure(vram_guard_auto_unload=False, vram_guard_deep_flush=False)
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        wrapper = self.install_and_get_wrapper()

        task = self._task(lambda: wrapper(self.model.apply_model, make_call()))
        task.work()

        self.assertEqual(fakes.state.unload_calls, 0)
        self.assertIn("Automatic model unload is disabled", self._status())

    def test_cleanup_failure_does_not_hide_the_abort_message(self):
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        fakes.state.unload_error = RuntimeError("unload exploded")
        wrapper = self.install_and_get_wrapper()

        task = self._task(lambda: wrapper(self.model.apply_model, make_call()))
        task.work()

        status = self._status()
        self.assertIn("VRAM Guard stopped generation before GPU allocation.", status)
        self.assertIn("Forge model unload FAILED", status)

    def test_cleanup_runs_at_most_once_per_trip(self):
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        wrapper = self.install_and_get_wrapper()

        task = self._task(lambda: wrapper(self.model.apply_model, make_call()))
        task.work()

        self.assertEqual(fakes.state.unload_calls, 1)

    def test_state_does_not_leak_into_the_next_task(self):
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        wrapper = self.install_and_get_wrapper()
        self._task(lambda: wrapper(self.model.apply_model, make_call())).work()
        self.assertEqual(fakes.state.unload_calls, 1)

        fakes.set_memory(driver_free_mb=8000, forge_free_mb=8000)
        task = self._task(lambda: wrapper(self.model.apply_model, make_call()))
        task.work()

        self.assertEqual(task.result, "OUTPUT")
        self.assertEqual(fakes.state.unload_calls, 1)
        self.assertFalse(state.get_state().tripped)

    def _status(self):
        from modules_forge import main_thread

        return main_thread.last_exception


# --------------------------------------------------------------------------
# AT-5: Forge is usable immediately afterwards
# --------------------------------------------------------------------------
class TestImmediateUsability(GuardTestCase):
    def setUp(self):
        super().setUp()
        task_integration.install()

    def tearDown(self):
        task_integration.uninstall()
        super().tearDown()

    def test_a_smaller_generation_succeeds_right_after_an_abort(self):
        from modules_forge import main_thread

        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        wrapper = self.install_and_get_wrapper()

        aborted = main_thread.Task(1, lambda: wrapper(self.model.apply_model, make_call()), (), {})
        aborted.work()
        self.assertIsNone(aborted.result)

        # Models were unloaded, so memory is back; a smaller latent now fits.
        fakes.set_memory(driver_free_mb=4000, forge_free_mb=4000)
        smaller = main_thread.Task(
            2, lambda: wrapper(self.model.apply_model, make_call(shape=(2, 4, 32, 32))), (), {}
        )
        smaller.work()

        self.assertEqual(smaller.result, "OUTPUT")
        self.assertIsNone(main_thread.last_exception)


# --------------------------------------------------------------------------
# AT-6: the guard never depends on a real CUDA OOM
# --------------------------------------------------------------------------
class TestNoOOMDependency(GuardTestCase):
    def test_abort_is_not_an_oom_exception_type(self):
        self.assertFalse(issubclass(VRAMGuardAbort, fakes.FakeOutOfMemoryError))
        self.assertFalse(issubclass(VRAMGuardAbort, RuntimeError))

    def test_forge_is_oom_does_not_classify_the_abort_as_oom(self):
        """The property that makes the choice of base class load-bearing.

        Forge's ``is_oom()`` treats any ``RuntimeError`` as an OOM when Torch
        has no ``AcceleratorError``, and also string-matches the message. A
        deliberate abort must survive both checks (spec NG-1).
        """
        from backend.memory_management import is_oom

        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        wrapper = self.install_and_get_wrapper()

        try:
            wrapper(self.model.apply_model, make_call())
        except VRAMGuardAbort as exc:
            self.assertFalse(is_oom(exc))
        else:
            self.fail("guard did not abort")

    def test_message_avoids_the_phrase_forge_string_matches_on(self):
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        wrapper = self.install_and_get_wrapper()

        with self.assertRaises(VRAMGuardAbort) as ctx:
            wrapper(self.model.apply_model, make_call())

        self.assertNotIn("out of memory", str(ctx.exception).lower())

    def test_no_cuda_synchronisation_in_the_hot_path(self):
        """Spec P-2: the successful path must not synchronise or flush."""
        fakes.set_memory(driver_free_mb=8000, forge_free_mb=8000)
        wrapper = self.install_and_get_wrapper()

        for _ in range(10):
            wrapper(self.model.apply_model, make_call())

        self.assertEqual(fakes.state.synchronize_calls, 0)
        self.assertEqual(fakes.state.empty_cache_direct_calls, 0)
        self.assertEqual(fakes.state.empty_cache_calls, 0)
        self.assertEqual(fakes.state.unload_calls, 0)


# --------------------------------------------------------------------------
# AT-7: an existing model_function_wrapper keeps working
# --------------------------------------------------------------------------
class TestWrapperChaining(GuardTestCase):
    def test_previous_wrapper_runs_exactly_once_in_order(self):
        order = []

        def other_wrapper(apply_model, call):
            order.append("other")
            return apply_model(call["input"], call["timestep"], **call["c"])

        self.unet.set_model_unet_function_wrapper(other_wrapper)
        fakes.set_memory(driver_free_mb=8000, forge_free_mb=8000)
        wrapper = self.install_and_get_wrapper()

        result = wrapper(self.model.apply_model, make_call())

        self.assertEqual(result, "OUTPUT")
        self.assertEqual(order, ["other"])
        self.assertEqual(len(self.model.apply_model_calls), 1)

    def test_guard_runs_before_the_chained_wrapper(self):
        order = []

        def other_wrapper(apply_model, call):
            order.append("other")
            return apply_model(call["input"], call["timestep"], **call["c"])

        self.unet.set_model_unet_function_wrapper(other_wrapper)
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        wrapper = self.install_and_get_wrapper()

        with self.assertRaises(VRAMGuardAbort):
            wrapper(self.model.apply_model, make_call())

        self.assertEqual(order, [])

    def test_bad_previous_wrapper_signature_is_reported_and_re_raised(self):
        def wrong_signature(only_one_argument):
            raise AssertionError("should never run")

        self.unet.set_model_unet_function_wrapper(wrong_signature)
        fakes.set_memory(driver_free_mb=8000, forge_free_mb=8000)
        wrapper = self.install_and_get_wrapper()

        with self.assertLogs("VRAM Guard", level="ERROR") as captured:
            with self.assertRaises(TypeError):
                wrapper(self.model.apply_model, make_call())

        self.assertTrue(any("rejected Forge's call signature" in line for line in captured.output))

    def test_a_type_error_from_inside_the_chain_is_not_mislabelled(self):
        def raises_inside(apply_model, call):
            raise TypeError("something inside the other extension broke")

        self.unet.set_model_unet_function_wrapper(raises_inside)
        fakes.set_memory(driver_free_mb=8000, forge_free_mb=8000)
        wrapper = self.install_and_get_wrapper()

        logger = logging.getLogger("VRAM Guard")
        with self.assertRaises(TypeError):
            with self.assertNoLogs(logger, level="ERROR"):
                wrapper(self.model.apply_model, make_call())

    def test_a_non_callable_previous_wrapper_is_replaced_not_chained(self):
        self.unet.model_options["model_function_wrapper"] = "not callable"
        fakes.set_memory(driver_free_mb=8000, forge_free_mb=8000)

        with self.assertLogs("VRAM Guard", level="ERROR"):
            wrapper = self.install_and_get_wrapper()

        self.assertEqual(wrapper(self.model.apply_model, make_call()), "OUTPUT")

    def test_previous_wrapper_is_recorded_on_the_guard_wrapper(self):
        def other_wrapper(apply_model, call):
            return apply_model(call["input"], call["timestep"], **call["c"])

        self.unet.set_model_unet_function_wrapper(other_wrapper)
        wrapper = self.install_and_get_wrapper()

        self.assertIs(wrapper._previous_wrapper, other_wrapper)


# --------------------------------------------------------------------------
# AT-8: repeated passes must not grow the wrapper chain
# --------------------------------------------------------------------------
def _chain_depth(wrapper):
    depth = 0
    while wrapper is not None:
        depth += 1
        wrapper = getattr(wrapper, "_previous_wrapper", None)
    return depth


class TestNoDuplicateWrapping(GuardTestCase):
    def test_repeated_installs_keep_the_chain_at_depth_one(self):
        for _ in range(5):
            guard.install_guard(self.unet)

        wrapper = self.unet.model_options["model_function_wrapper"]
        self.assertEqual(_chain_depth(wrapper), 1)

    def test_repeated_installs_keep_one_pre_cfg_hook(self):
        for _ in range(5):
            guard.install_guard(self.unet)

        self.assertEqual(len(self.unet.model_options["sampler_pre_cfg_function"]), 1)

    def test_the_guard_still_checks_after_a_skipped_reinstall(self):
        guard.install_guard(self.unet)
        guard.install_guard(self.unet)
        wrapper = self.unet.model_options["model_function_wrapper"]

        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        with self.assertRaises(VRAMGuardAbort):
            wrapper(self.model.apply_model, make_call())

    def test_wrapper_does_not_pin_the_patcher_it_was_built_for(self):
        """Spec section 8: no strong reference to an obsolete patcher.

        The model is resolved from the bound ``apply_model`` Forge passes in, so
        the guard keeps working after its patcher has been collected.
        """
        import gc
        import weakref

        guard.install_guard(self.unet)
        wrapper = self.unet.model_options["model_function_wrapper"]
        ref = weakref.ref(self.unet)

        self.unet = None
        gc.collect()
        self.assertIsNone(ref())

        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        with self.assertRaises(VRAMGuardAbort):
            wrapper(self.model.apply_model, make_call())


# --------------------------------------------------------------------------
# AT-9: dry-run mode
# --------------------------------------------------------------------------
class TestDryRun(GuardTestCase):
    def test_dry_run_logs_and_continues(self):
        configure(vram_guard_dry_run=True)
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        wrapper = self.install_and_get_wrapper()

        with self.assertLogs("VRAM Guard", level="WARNING") as captured:
            result = wrapper(self.model.apply_model, make_call())

        self.assertEqual(result, "OUTPUT")
        self.assertEqual(len(self.model.apply_model_calls), 1)
        self.assertTrue(any("DRY RUN" in line for line in captured.output))

    def test_dry_run_records_no_trip_and_requests_no_cleanup(self):
        configure(vram_guard_dry_run=True)
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        wrapper = self.install_and_get_wrapper()

        with self.assertLogs("VRAM Guard", level="WARNING"):
            wrapper(self.model.apply_model, make_call())

        self.assertFalse(state.get_state().tripped)
        self.assertFalse(state.get_state().cleanup_requested)
        self.assertEqual(fakes.state.unload_calls, 0)

    def test_dry_run_logs_the_decision_metrics(self):
        configure(vram_guard_dry_run=True)
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        wrapper = self.install_and_get_wrapper()

        with self.assertLogs("VRAM Guard", level="WARNING") as captured:
            wrapper(self.model.apply_model, make_call())

        joined = "\n".join(captured.output)
        for field in ("estimated=", "adjusted=", "forge_free=", "driver_free=", "projected="):
            self.assertIn(field, joined)


# --------------------------------------------------------------------------
# AT-10: Task.work is patched once and cleanly restored
# --------------------------------------------------------------------------
class TestTaskPatchLifecycle(GuardTestCase):
    def tearDown(self):
        task_integration.uninstall()
        super().tearDown()

    def test_install_is_idempotent(self):
        from modules_forge import main_thread

        original = main_thread.Task.work

        task_integration.install()
        patched = main_thread.Task.work
        task_integration.install()
        task_integration.install()

        self.assertIs(main_thread.Task.work, patched)
        self.assertIsNot(patched, original)

    def test_uninstall_restores_the_original_method(self):
        from modules_forge import main_thread

        original = main_thread.Task.work

        task_integration.install()
        task_integration.uninstall()

        self.assertIs(main_thread.Task.work, original)

    def test_reload_cycle_leaves_no_stale_wrapper(self):
        from modules_forge import main_thread

        original = main_thread.Task.work

        for _ in range(3):
            task_integration.install()
            task_integration.uninstall()

        self.assertIs(main_thread.Task.work, original)

    def test_uninstall_without_install_is_a_no_op(self):
        from modules_forge import main_thread

        original = main_thread.Task.work
        task_integration.uninstall()
        self.assertIs(main_thread.Task.work, original)


# --------------------------------------------------------------------------
# AT-11: an incompatible Forge build disables the extension
# --------------------------------------------------------------------------
class TestCompatibility(GuardTestCase):
    def test_all_symbols_present(self):
        report = compatibility.check_compatibility()
        self.assertTrue(report.ok, report.describe())
        self.assertEqual(report.missing, [])

    def test_a_missing_symbol_fails_the_check(self):
        from backend import memory_management

        removed = memory_management.unload_all_models
        del memory_management.unload_all_models
        try:
            report = compatibility.check_compatibility()
        finally:
            memory_management.unload_all_models = removed

        self.assertFalse(report.ok)
        self.assertEqual(len(report.missing), 1)
        self.assertIn("unload_all_models", report.missing[0])

    def test_a_missing_task_work_fails_the_check(self):
        from modules_forge import main_thread

        removed = main_thread.Task
        del main_thread.Task
        try:
            report = compatibility.check_compatibility()
        finally:
            main_thread.Task = removed

        self.assertFalse(report.ok)
        self.assertTrue(any("Task" in item for item in report.missing))

    def test_processing_object_without_forge_objects_is_rejected(self):
        import types as _types

        p = _types.SimpleNamespace(sd_model=_types.SimpleNamespace())
        unet, problem = compatibility.resolve_unet(p)

        self.assertIsNone(unet)
        self.assertIn("forge_objects", problem)

    def test_processing_object_without_memory_required_is_rejected(self):
        class ModelWithoutEstimate:
            pass

        bad_unet = fakes.FakeUnetPatcher()
        bad_unet.model = ModelWithoutEstimate()
        unet, problem = compatibility.resolve_unet(fakes.FakeProcessing(bad_unet))

        self.assertIsNone(unet)
        self.assertIn("memory_required", problem)

    def test_a_valid_processing_object_resolves_the_unet(self):
        unet, problem = compatibility.resolve_unet(fakes.FakeProcessing(self.unet))

        self.assertIs(unet, self.unet)
        self.assertIsNone(problem)


# --------------------------------------------------------------------------
# AT-12: real OOM handling is untouched
# --------------------------------------------------------------------------
class TestRealOOMUnchanged(GuardTestCase):
    def setUp(self):
        super().setUp()
        task_integration.install()

    def tearDown(self):
        task_integration.uninstall()
        super().tearDown()

    def test_real_oom_is_still_reported_as_oom(self):
        from modules_forge import main_thread

        def blows_up():
            raise fakes.FakeOutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")

        task = main_thread.Task(1, blows_up, (), {})
        task.work()

        self.assertEqual(main_thread.last_exception, "OOM")

    def test_real_oom_does_not_run_the_extension_cleanup_path(self):
        from modules_forge import main_thread

        def blows_up():
            raise fakes.FakeOutOfMemoryError("CUDA out of memory")

        main_thread.Task(1, blows_up, (), {}).work()

        self.assertEqual(fakes.state.unload_calls, 0)
        self.assertEqual(fakes.state.empty_cache_calls, 0)

    def test_ordinary_errors_keep_forge_formatting(self):
        from modules_forge import main_thread

        def blows_up():
            raise ValueError("something else went wrong")

        main_thread.Task(1, blows_up, (), {}).work()

        self.assertEqual(main_thread.last_exception, "ValueError: something else went wrong")

    def test_successful_task_clears_last_exception(self):
        from modules_forge import main_thread

        main_thread.last_exception = "OOM"
        task = main_thread.Task(1, lambda: "done", (), {})
        task.work()

        self.assertEqual(task.result, "done")
        self.assertIsNone(main_thread.last_exception)

    def test_forge_special_case_for_unrecognised_models_survives(self):
        from modules_forge import main_thread

        def blows_up():
            raise ModuleNotFoundError("failed to recognize this model")

        main_thread.Task(1, blows_up, (), {}).work()

        self.assertTrue(main_thread.last_exception.startswith("ModuleNotFoundError:"))


# --------------------------------------------------------------------------
# AT-13: the reported user scenario
# --------------------------------------------------------------------------
class TestReportedUserScenario(GuardTestCase):
    def setUp(self):
        super().setUp()
        # As in TestCleanupOrdering: this scenario pins the legacy call counts,
        # so it runs with the deep flush off (spec F-14 / AT-20).
        configure(vram_guard_deep_flush=False)
        task_integration.install()

    def tearDown(self):
        task_integration.uninstall()
        super().tearDown()

    def test_108_mb_free_aborts_before_the_forward_and_unloads(self):
        from modules_forge import main_thread

        fakes.set_memory(driver_free_mb=108.54, forge_free_mb=1210, torch_reusable_mb=1101)
        wrapper = self.install_and_get_wrapper()

        task = main_thread.Task(1, lambda: wrapper(self.model.apply_model, make_call()), (), {})
        task.work()

        self.assertEqual(self.model.apply_model_calls, [])
        self.assertEqual(fakes.state.unload_calls, 1)
        self.assertEqual(fakes.state.empty_cache_calls, 1)
        self.assertIsNone(task.result)

    def test_the_status_message_matches_the_required_format(self):
        from modules_forge import main_thread

        fakes.set_memory(driver_free_mb=108.54, forge_free_mb=1210, torch_reusable_mb=1101)
        wrapper = self.install_and_get_wrapper()
        main_thread.Task(1, lambda: wrapper(self.model.apply_model, make_call()), (), {}).work()

        status = main_thread.last_exception
        self.assertIn("VRAM Guard stopped generation before GPU allocation.", status)
        self.assertIn("Estimated next operation: 512 MB", status)
        self.assertIn("Forge-available memory: 1210 MB", status)
        self.assertIn("Driver-free memory: 108 MB", status)
        self.assertIn("Required safety headroom: 512 MB", status)
        self.assertIn("Forge models were unloaded.", status)
        self.assertIn("Reduce resolution, batch size, or active GPU modules before retrying.", status)

    def test_the_status_message_survives_html_rendering(self):
        """Forge renders last_exception inside a div, so it must be one line."""
        from modules_forge import main_thread

        fakes.set_memory(driver_free_mb=108.54, forge_free_mb=1210, torch_reusable_mb=1101)
        wrapper = self.install_and_get_wrapper()
        main_thread.Task(1, lambda: wrapper(self.model.apply_model, make_call()), (), {}).work()

        self.assertNotIn("\n", main_thread.last_exception)

    def test_the_console_message_is_the_multi_line_spec_format(self):
        fakes.set_memory(driver_free_mb=108.54, forge_free_mb=1210, torch_reusable_mb=1101)
        wrapper = self.install_and_get_wrapper()

        with self.assertRaises(VRAMGuardAbort) as ctx:
            wrapper(self.model.apply_model, make_call())

        lines = str(ctx.exception).split("\n")
        self.assertEqual(lines[0], "VRAM Guard stopped generation before GPU allocation.")
        self.assertEqual(lines[1], "Estimated next operation: 512 MB")
        self.assertEqual(lines[2], "Forge-available memory: 1210 MB")
        self.assertEqual(lines[3], "Driver-free memory: 108 MB")
        self.assertEqual(lines[4], "Required safety headroom: 512 MB")


# --------------------------------------------------------------------------
# Guard-check failure policy (spec S-4)
# --------------------------------------------------------------------------
class TestCheckFailurePolicy(GuardTestCase):
    def test_default_policy_fails_open(self):
        fakes.state.get_free_memory_error = RuntimeError("memory stats unavailable")
        wrapper = self.install_and_get_wrapper()

        with self.assertLogs("VRAM Guard", level="ERROR"):
            result = wrapper(self.model.apply_model, make_call())

        self.assertEqual(result, "OUTPUT")

    def test_fail_open_logs_once_per_task(self):
        fakes.state.get_free_memory_error = RuntimeError("memory stats unavailable")
        wrapper = self.install_and_get_wrapper()

        with self.assertLogs("VRAM Guard", level="ERROR") as captured:
            for _ in range(5):
                wrapper(self.model.apply_model, make_call())

        errors = [line for line in captured.output if line.startswith("ERROR")]
        self.assertEqual(len(errors), 1)

    def test_strict_mode_fails_closed(self):
        configure(vram_guard_strict_mode=True)
        fakes.state.mem_get_info_error = RuntimeError("driver query failed")
        wrapper = self.install_and_get_wrapper()

        with self.assertLogs("VRAM Guard", level="ERROR"):
            with self.assertRaises(VRAMGuardAbort) as ctx:
                wrapper(self.model.apply_model, make_call())

        self.assertIn("memory check itself failed", str(ctx.exception))
        self.assertEqual(self.model.apply_model_calls, [])

    def test_strict_mode_abort_still_triggers_cleanup(self):
        from modules_forge import main_thread

        configure(vram_guard_strict_mode=True)
        fakes.state.mem_get_info_error = RuntimeError("driver query failed")
        task_integration.install()
        self.addCleanup(task_integration.uninstall)
        wrapper = self.install_and_get_wrapper()

        with self.assertLogs("VRAM Guard", level="ERROR"):
            main_thread.Task(1, lambda: wrapper(self.model.apply_model, make_call()), (), {}).work()

        self.assertEqual(fakes.state.unload_calls, 1)
        self.assertIn("Forge models were unloaded.", main_thread.last_exception)


# --------------------------------------------------------------------------
# Optional pre-CFG guard (spec section 13)
# --------------------------------------------------------------------------
class TestPreCfgGuard(GuardTestCase):
    def _pre_cfg(self):
        guard.install_guard(self.unet)
        return self.unet.model_options["sampler_pre_cfg_function"][0]

    def _call(self, pre_cfg, uncond="UNCOND", shape=(1, 4, 64, 64)):
        x = fakes.FakeTensor(shape, fakes.FakeDevice("cuda"))
        return pre_cfg(self.model, "COND", uncond, x, "TIMESTEP", {})

    def test_disabled_by_default(self):
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        pre_cfg = self._pre_cfg()

        result = self._call(pre_cfg)

        self.assertEqual(result[3].shape, (1, 4, 64, 64))

    def test_aborts_before_controlnet_when_enabled(self):
        configure(vram_guard_pre_cfg_guard=True)
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        pre_cfg = self._pre_cfg()

        with self.assertRaises(VRAMGuardAbort) as ctx:
            self._call(pre_cfg)

        self.assertIn("pre-cfg", str(ctx.exception))

    def test_projects_a_cond_plus_uncond_batch(self):
        configure(vram_guard_pre_cfg_guard=True, vram_guard_headroom_mb=0)
        # 2*64*64*64 bytes = 512 MB for the doubled batch; 400 MB free aborts.
        fakes.set_memory(driver_free_mb=400, forge_free_mb=400)
        pre_cfg = self._pre_cfg()

        with self.assertRaises(VRAMGuardAbort):
            self._call(pre_cfg)

        self.assertEqual(state.get_state().decision.input_shape, [2, 4, 64, 64])

    def test_single_batch_when_forge_dropped_uncond(self):
        configure(vram_guard_pre_cfg_guard=True, vram_guard_headroom_mb=0)
        # Same 400 MB, but only the cond pass runs: 256 MB fits.
        fakes.set_memory(driver_free_mb=400, forge_free_mb=400)
        pre_cfg = self._pre_cfg()

        result = self._call(pre_cfg, uncond=None)

        self.assertIsNotNone(result)

    def test_arguments_are_returned_unchanged(self):
        configure(vram_guard_pre_cfg_guard=True)
        fakes.set_memory(driver_free_mb=8000, forge_free_mb=8000)
        pre_cfg = self._pre_cfg()
        x = fakes.FakeTensor((1, 4, 64, 64), fakes.FakeDevice("cuda"))
        options = {"some": "option"}

        result = pre_cfg(self.model, "COND", "UNCOND", x, "TIMESTEP", options)

        self.assertIs(result[0], self.model)
        self.assertEqual(result[1], "COND")
        self.assertEqual(result[2], "UNCOND")
        self.assertIs(result[3], x)
        self.assertEqual(result[4], "TIMESTEP")
        self.assertIs(result[5], options)


# --------------------------------------------------------------------------
# Settings plumbing
# --------------------------------------------------------------------------
class TestSettings(GuardTestCase):
    def test_defaults_match_the_specification(self):
        current = settings.read_settings()

        self.assertTrue(current.enabled)
        self.assertEqual(current.headroom_bytes, 512 * MB)
        self.assertEqual(current.hard_floor_bytes, 256 * MB)
        self.assertTrue(current.auto_unload)
        self.assertFalse(current.dry_run)
        self.assertEqual(current.multiplier, 1.00)

    def test_megabyte_values_are_clamped_to_the_valid_range(self):
        configure(vram_guard_headroom_mb=99999, vram_guard_hard_floor_mb=-50)
        current = settings.read_settings()

        self.assertEqual(current.headroom_bytes, 4096 * MB)
        self.assertEqual(current.hard_floor_bytes, 0)

    def test_malformed_values_fall_back_to_defaults(self):
        configure(vram_guard_headroom_mb="not a number", vram_guard_estimate_multiplier=None)
        current = settings.read_settings()

        self.assertEqual(current.headroom_bytes, 512 * MB)
        self.assertEqual(current.multiplier, 1.00)

    def test_missing_options_fall_back_to_defaults(self):
        from modules import shared

        shared.opts.clear()
        current = settings.read_settings()

        self.assertTrue(current.enabled)
        self.assertEqual(current.headroom_bytes, 512 * MB)


if __name__ == "__main__":
    unittest.main(verbosity=2)
