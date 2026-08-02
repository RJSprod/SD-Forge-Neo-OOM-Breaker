"""Acceptance tests for the deep VRAM flush (spec section 17.9).

Run with ``python run_tests.py``. No GPU, no Forge and no third-party packages:
``tests/fakes.py`` stands in for the slice of Forge and Torch the flush touches,
and ``fakes.RecordingGC`` stands in for the garbage collector so the tests can
assert on the *ordering* of collections and cache releases.

Test-to-spec mapping:

    AT-14 stage order ...................... TestStageOrder
    AT-15 final release after last collect . TestStageOrder
    AT-16 convergent GC loop ............... TestConvergentCollection
    AT-17 a failing stage is recorded ...... TestStageFailures
    AT-18 deep_flush never raises .......... TestNeverRaises
    AT-19 residual threshold / invitation .. TestResidualAssessment
    AT-20 deep flush disabled .............. TestDeepFlushDisabled
    AT-21 dead models are listed ........... TestModelInspection
    AT-22 the report holds no reference .... TestReportHoldsNothing
"""

import gc
import logging
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests import fakes  # noqa: E402

fakes.install()

from vram_guard import MB, flush, reporting, settings, state, task_integration  # noqa: E402

logging.getLogger("VRAM Guard").setLevel(logging.CRITICAL)


def configure(**overrides):
    from modules import shared

    shared.opts.clear()
    for key, value in settings.DEFAULTS.items():
        shared.opts.set_option(key, value)
    for key, value in overrides.items():
        shared.opts.set_option(key, value)


class IsolatedLogsMixin:
    """Keeps every test's diagnostics inside a temp folder.

    Without this a test that trips the residual threshold would write a real
    leak report into the checkout's own ``logs/`` directory.
    """

    def isolate_logs(self):
        directory = tempfile.mkdtemp(prefix="vram-guard-tests-")
        reporting.set_logs_dir(directory)
        self.addCleanup(reporting.set_logs_dir, None)
        self.addCleanup(shutil.rmtree, directory, True)
        return directory


class FlushTestCase(IsolatedLogsMixin, unittest.TestCase):
    def setUp(self):
        fakes.state.reset()
        state.reset_state()
        configure()
        self.isolate_logs()
        self._real_gc = flush.gc
        self._capture_hook = flush._capture_hook
        self._forensics_hook = flush._forensics_hook
        # The forensics hooks are installed by importing vram_guard.forensics.
        # These tests exercise the flush alone, exactly as it ships in spec
        # section 19 stage 1, so both hooks are detached.
        flush.register_capture_hook(None)
        flush.register_forensics_hook(None)

    def tearDown(self):
        flush.gc = self._real_gc
        flush.register_capture_hook(self._capture_hook)
        flush.register_forensics_hook(self._forensics_hook)
        state.clear_state()

    def use_recording_gc(self, results=None):
        recorder = fakes.RecordingGC(results if results is not None else [0])
        flush.gc = recorder
        return recorder


# --------------------------------------------------------------------------
# AT-14 / AT-15: stage order
# --------------------------------------------------------------------------
class TestStageOrder(FlushTestCase):
    def test_sequence_is_unload_collect_empty_collect_empty(self):
        self.use_recording_gc([0])

        flush.deep_flush(flush.REASON_MANUAL)

        self.assertEqual(
            [call for call in fakes.state.call_log if call != "torch.cuda.synchronize"],
            ["unload_all_models", "gc.collect", "soft_empty_cache", "gc.collect", "soft_empty_cache"],
        )

    def test_cuda_is_quiesced_before_anything_is_unloaded(self):
        self.use_recording_gc([0])

        flush.deep_flush(flush.REASON_MANUAL)

        log = fakes.state.call_log
        self.assertEqual(log[0], "torch.cuda.synchronize")
        self.assertLess(log.index("torch.cuda.synchronize"), log.index("unload_all_models"))

    def test_final_release_is_strictly_after_the_last_collect(self):
        """AT-15: the regression test for Forge's inverted ordering.

        ``unload_model_weights()`` releases the cache and *then* collects, so
        whatever that collect frees never gets handed back. This asserts the
        opposite: the last thing the sequence does is release.
        """
        self.use_recording_gc([0])

        flush.deep_flush(flush.REASON_MANUAL)

        log = fakes.state.call_log
        last_collect = max(index for index, call in enumerate(log) if call == "gc.collect")
        last_release = max(index for index, call in enumerate(log) if call == "soft_empty_cache")

        self.assertGreater(last_release, last_collect)
        self.assertEqual(log[-1], "soft_empty_cache")

    def test_a_collect_precedes_the_first_release(self):
        self.use_recording_gc([0])

        flush.deep_flush(flush.REASON_MANUAL)

        log = fakes.state.call_log
        self.assertLess(log.index("gc.collect"), log.index("soft_empty_cache"))

    def test_flush_does_not_import_the_guard(self):
        """Spec F-7: the separation is structural, not a matter of discipline."""
        import inspect

        from vram_guard import guard

        flush_source = inspect.getsource(flush)
        guard_source = inspect.getsource(guard)

        self.assertNotIn("from .guard import", flush_source)
        self.assertNotIn("import guard", flush_source)
        self.assertNotIn("from .flush import", guard_source)
        self.assertNotIn("import flush", guard_source)


# --------------------------------------------------------------------------
# AT-16: convergent collection
# --------------------------------------------------------------------------
class TestConvergentCollection(FlushTestCase):
    def test_loop_stops_early_when_a_pass_collects_nothing(self):
        self.use_recording_gc([41871, 2260, 0, 999])

        report = flush.deep_flush(flush.REASON_MANUAL)

        # Three convergent passes, then the single stage-5 collect.
        self.assertEqual(report.gc_passes, [41871, 2260, 0, 999])

    def test_loop_never_exceeds_the_configured_maximum(self):
        configure(vram_guard_gc_passes=2)
        recorder = self.use_recording_gc([100])

        report = flush.deep_flush(flush.REASON_MANUAL)

        # Two convergent passes plus the one stage-5 collect.
        self.assertEqual(recorder.calls, 3)
        self.assertEqual(report.gc_passes, [100, 100, 100])

    def test_pass_counts_are_all_recorded(self):
        self.use_recording_gc([7, 0])

        report = flush.deep_flush(flush.REASON_MANUAL)

        self.assertEqual(report.gc_passes[:2], [7, 0])
        self.assertTrue(all(isinstance(count, int) for count in report.gc_passes))

    def test_gc_passes_setting_is_clamped(self):
        configure(vram_guard_gc_passes=99)
        self.assertEqual(settings.read_flush_settings().max_gc_passes, 5)

        configure(vram_guard_gc_passes=0)
        self.assertEqual(settings.read_flush_settings().max_gc_passes, 1)

    def test_collect_is_never_called_with_a_generation(self):
        """Spec F-3. RecordingGC raises if a generation argument appears."""
        self.use_recording_gc([0])

        report = flush.deep_flush(flush.REASON_MANUAL)

        self.assertEqual(report.stage_failures, [])


# --------------------------------------------------------------------------
# AT-17: a failing stage is recorded, later stages still run
# --------------------------------------------------------------------------
class TestStageFailures(FlushTestCase):
    def test_unload_failure_is_recorded_and_the_rest_still_runs(self):
        fakes.state.unload_error = RuntimeError("unload exploded")
        self.use_recording_gc([0])

        report = flush.deep_flush(flush.REASON_MANUAL)

        self.assertEqual(len(report.stage_failures), 1)
        stage, message = report.stage_failures[0]
        self.assertEqual(stage, flush.STAGE_UNLOAD)
        self.assertIn("unload exploded", message)
        self.assertEqual(fakes.state.empty_cache_calls, 2)
        self.assertEqual(report.outcome, flush.OUTCOME_PARTIAL)

    def test_release_failure_does_not_stop_the_measurement(self):
        fakes.state.empty_cache_error = RuntimeError("cache release failed")
        self.use_recording_gc([0])

        report = flush.deep_flush(flush.REASON_MANUAL)

        self.assertEqual(len(report.stage_failures), 2)
        self.assertNotEqual(report.driver_free_after_bytes, 0)

    def test_every_stage_can_fail_at_once(self):
        fakes.state.unload_error = RuntimeError("unload exploded")
        fakes.state.empty_cache_error = RuntimeError("cache release failed")
        fakes.state.synchronize_error = RuntimeError("sync failed")
        fakes.state.memory_reserved_error = RuntimeError("reserved query failed")

        report = flush.deep_flush(flush.REASON_MANUAL)

        self.assertEqual(report.outcome, flush.OUTCOME_PARTIAL)
        self.assertGreaterEqual(len(report.stage_failures), 4)

    def test_a_stage_failure_message_never_contains_the_oom_phrase(self):
        """Spec F-17: Forge's is_oom() string-matches on that phrase."""
        fakes.state.unload_error = RuntimeError("CUDA out of memory while unloading")

        report = flush.deep_flush(flush.REASON_MANUAL)

        joined = " ".join(message for _stage, message in report.stage_failures)
        self.assertNotIn("out of memory", joined.lower())
        self.assertNotIn("out of memory", " ".join(report.to_console_lines()).lower())


# --------------------------------------------------------------------------
# AT-18: deep_flush never raises
# --------------------------------------------------------------------------
class TestNeverRaises(FlushTestCase):
    def test_no_single_stage_failure_escapes(self):
        errors = {
            "unload_error": RuntimeError("unload"),
            "empty_cache_error": RuntimeError("release"),
            "synchronize_error": RuntimeError("sync"),
            "memory_reserved_error": RuntimeError("reserved"),
            "mem_get_info_error": RuntimeError("mem_get_info"),
            "get_free_memory_error": RuntimeError("get_free_memory"),
        }

        for attribute, error in errors.items():
            with self.subTest(stage=attribute):
                fakes.state.reset()
                setattr(fakes.state, attribute, error)
                report = flush.deep_flush(flush.REASON_MANUAL)
                self.assertIsInstance(report, flush.FlushReport)

    def test_a_non_cuda_device_is_marked_not_applicable(self):
        fakes.state.device_type = "cpu"

        report = flush.deep_flush(flush.REASON_MANUAL)

        self.assertEqual(report.outcome, flush.OUTCOME_NOT_APPLICABLE)
        self.assertEqual(report.device_type, "cpu")

    def test_a_non_cuda_device_skips_synchronise_and_release(self):
        """Spec F-11: stages 1, 4 and 6 are CUDA-only."""
        fakes.state.device_type = "cpu"

        flush.deep_flush(flush.REASON_MANUAL)

        self.assertEqual(fakes.state.synchronize_calls, 0)
        self.assertEqual(fakes.state.empty_cache_calls, 0)
        self.assertEqual(fakes.state.unload_calls, 1)

    def test_a_concurrent_flush_is_skipped_not_queued(self):
        """Spec F-10."""
        flush._flush_lock.acquire()
        try:
            report = flush.deep_flush(flush.REASON_MANUAL)
        finally:
            flush._flush_lock.release()

        self.assertEqual(report.outcome, flush.OUTCOME_SKIPPED_CONCURRENT)
        self.assertEqual(fakes.state.unload_calls, 0)
        self.assertIn("skipped", report.to_console_lines()[0])

    def test_the_lock_is_released_even_when_a_stage_explodes(self):
        fakes.state.unload_error = RuntimeError("unload exploded")

        flush.deep_flush(flush.REASON_MANUAL)

        self.assertTrue(flush._flush_lock.acquire(blocking=False))
        flush._flush_lock.release()

    def test_a_broken_settings_read_falls_back_to_defaults(self):
        from modules import shared

        class Exploding:
            def __getattr__(self, item):
                raise RuntimeError("settings store is broken")

        original = shared.opts
        shared.opts = Exploding()
        try:
            report = flush.deep_flush(flush.REASON_MANUAL)
        finally:
            shared.opts = original

        self.assertIsInstance(report, flush.FlushReport)
        self.assertEqual(report.residual_threshold_bytes, flush.DEFAULT_RESIDUAL_THRESHOLD_BYTES)


# --------------------------------------------------------------------------
# AT-19: residual assessment and the forensics invitation
# --------------------------------------------------------------------------
class TestResidualAssessment(FlushTestCase):
    def test_residual_above_threshold_invites_forensics_exactly_once(self):
        configure(vram_guard_residual_threshold_mb=512)
        fakes.set_reserved(1892)
        invitations = []

        report = flush.deep_flush(flush.REASON_MANUAL, invite_forensics=invitations.append)

        self.assertTrue(report.residual_over_threshold)
        self.assertEqual(len(invitations), 1)
        self.assertIs(invitations[0], report)

    def test_residual_below_threshold_invites_nothing(self):
        configure(vram_guard_residual_threshold_mb=512)
        fakes.set_reserved(100)
        invitations = []

        report = flush.deep_flush(flush.REASON_MANUAL, invite_forensics=invitations.append)

        self.assertFalse(report.residual_over_threshold)
        self.assertEqual(invitations, [])

    def test_threshold_boundary_is_exclusive(self):
        configure(vram_guard_residual_threshold_mb=512)
        fakes.set_reserved(512)

        self.assertFalse(flush.deep_flush(flush.REASON_MANUAL).residual_over_threshold)

        fakes.state.torch_reserved = 512 * MB + 1
        self.assertTrue(flush.deep_flush(flush.REASON_MANUAL).residual_over_threshold)

    def test_a_failing_forensics_hook_does_not_break_the_flush(self):
        configure(vram_guard_residual_threshold_mb=0)
        fakes.set_reserved(1)

        def explode(_report):
            raise RuntimeError("forensics exploded")

        with self.assertLogs("VRAM Guard", level="ERROR"):
            report = flush.deep_flush(flush.REASON_MANUAL, invite_forensics=explode)

        self.assertTrue(report.forensics_invited)

    def test_reclaimed_and_residual_are_never_conflated(self):
        """Spec F-4: four distinct quantities, four distinct fields."""
        configure(vram_guard_residual_threshold_mb=512)
        fakes.set_memory(driver_free_mb=108, forge_free_mb=1210)
        fakes.set_reserved(7994)
        fakes.set_pinned_memory(total_mb=3072, entries=8, maximum_mb=8192)
        fakes.state.release_frees_bytes = 6102 * MB

        report = flush.deep_flush(flush.REASON_MANUAL)

        self.assertEqual(report.reclaimed_bytes, 6102 * MB)
        self.assertEqual(report.residual_bytes, (7994 - 6102) * MB)
        self.assertEqual(report.pinned_host_after_bytes, 3072 * MB)
        self.assertGreater(report.context_overhead_estimate_bytes, 0)

    def test_pinned_host_memory_is_reported_as_ram_not_vram(self):
        fakes.set_pinned_memory(total_mb=3072, entries=4, maximum_mb=8192)

        lines = flush.deep_flush(flush.REASON_MANUAL).to_console_lines()

        pinned = [line for line in lines if line.startswith("Pinned host memory")]
        self.assertEqual(len(pinned), 1)
        self.assertIn("system RAM", pinned[0])

    def test_the_report_never_claims_a_restored_baseline(self):
        """Spec F-5 / F-6."""
        configure(vram_guard_residual_threshold_mb=0)
        fakes.set_reserved(1892)

        text = " ".join(flush.deep_flush(flush.REASON_MANUAL).to_console_lines()).lower()

        self.assertNotIn("pre-initialisation", text)
        self.assertNotIn("back to normal", text)
        self.assertIn("garbage collection cannot reach", text)
        self.assertIn("process restart", text)

    def test_silent_level_logs_one_line_only_when_over_threshold(self):
        """Spec F-18."""
        configure(vram_guard_flush_log_level="silent", vram_guard_residual_threshold_mb=512)

        fakes.set_reserved(10)
        logger = logging.getLogger("VRAM Guard")
        logger.setLevel(logging.INFO)
        try:
            with self.assertNoLogs(logger, level="INFO"):
                flush.deep_flush(flush.REASON_MANUAL)

            fakes.set_reserved(4096)
            with self.assertLogs(logger, level="WARNING") as captured:
                flush.deep_flush(flush.REASON_MANUAL)
        finally:
            logger.setLevel(logging.CRITICAL)

        self.assertEqual(len(captured.output), 1)

    def test_status_line_survives_html_rendering(self):
        """Forge renders result text in a div, so newlines would collapse."""
        self.assertNotIn("\n", flush.deep_flush(flush.REASON_MANUAL).to_status_line())

    def test_to_dict_is_json_serialisable(self):
        import json

        fakes.set_reserved(1892)
        payload = flush.deep_flush(flush.REASON_MANUAL).to_dict()

        self.assertIsInstance(json.dumps(payload), str)
        self.assertEqual(payload["reason"], flush.REASON_MANUAL)


# --------------------------------------------------------------------------
# AT-20: deep flush disabled restores the previous behaviour exactly
# --------------------------------------------------------------------------
class TestDeepFlushDisabled(IsolatedLogsMixin, unittest.TestCase):
    def setUp(self):
        fakes.state.reset()
        state.reset_state()
        configure()
        self.isolate_logs()
        task_integration.install()
        self.model = fakes.MemoryModel(bytes_per_pixel_unit=64 * 1024)
        self.unet = fakes.FakeUnetPatcher(self.model)

    def tearDown(self):
        task_integration.uninstall()
        state.clear_state()

    def _run_aborting_task(self):
        from modules_forge import main_thread

        from vram_guard import guard

        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        guard.install_guard(self.unet)
        wrapper = self.unet.model_options["model_function_wrapper"]

        call = {
            "input": fakes.FakeTensor((2, 4, 64, 64), fakes.FakeDevice("cuda")),
            "timestep": "TIMESTEP",
            "c": {},
        }
        task = main_thread.Task(1, lambda: wrapper(self.model.apply_model, call), (), {})
        task.work()
        return main_thread.last_exception

    def test_disabled_cleanup_is_the_legacy_two_call_sequence(self):
        configure(vram_guard_deep_flush=False)

        self._run_aborting_task()

        self.assertEqual(fakes.state.call_log, ["unload_all_models", "soft_empty_cache"])

    def test_enabled_cleanup_runs_the_deep_sequence_at_the_task_boundary(self):
        configure(vram_guard_deep_flush=True)

        self._run_aborting_task()

        self.assertEqual(fakes.state.unload_calls, 1)
        self.assertEqual(fakes.state.empty_cache_calls, 2)
        self.assertEqual(fakes.state.call_log[-1], "soft_empty_cache")

    def test_the_abort_message_still_reaches_the_user_with_deep_flush_on(self):
        configure(vram_guard_deep_flush=True)

        status = self._run_aborting_task()

        self.assertIn("VRAM Guard stopped generation before GPU allocation.", status)
        self.assertIn("Forge models were unloaded.", status)

    def test_residual_over_threshold_changes_the_status_note(self):
        configure(vram_guard_deep_flush=True, vram_guard_residual_threshold_mb=0)
        fakes.set_reserved(2048)

        status = self._run_aborting_task()

        self.assertIn("did not come back", status)
        self.assertNotIn("\n", status)

    def test_a_failed_unload_is_still_reported_as_a_failed_cleanup(self):
        configure(vram_guard_deep_flush=True)
        fakes.state.unload_error = RuntimeError("unload exploded")

        status = self._run_aborting_task()

        self.assertIn("Forge model unload FAILED", status)

    def test_a_failed_measurement_is_not_reported_as_a_failed_cleanup(self):
        """A memory statistic that will not read degrades the report, not the reclaim."""
        configure(vram_guard_deep_flush=True)
        fakes.state.memory_reserved_error = RuntimeError("reserved query failed")

        status = self._run_aborting_task()

        self.assertIn("Forge models were unloaded.", status)
        self.assertNotIn("FAILED", status)

    def test_no_flush_happens_while_the_sampling_stack_is_live(self):
        """Spec G-3 / F-7 still hold with the heavier sequence."""
        from vram_guard import guard
        from vram_guard.guard import VRAMGuardAbort

        configure(vram_guard_deep_flush=True)
        fakes.set_memory(driver_free_mb=100, forge_free_mb=100)
        guard.install_guard(self.unet)
        wrapper = self.unet.model_options["model_function_wrapper"]

        call = {
            "input": fakes.FakeTensor((2, 4, 64, 64), fakes.FakeDevice("cuda")),
            "timestep": "TIMESTEP",
            "c": {},
        }
        with self.assertRaises(VRAMGuardAbort):
            wrapper(self.model.apply_model, call)

        self.assertEqual(fakes.state.call_log, [])


# --------------------------------------------------------------------------
# AT-21: dead models are named
# --------------------------------------------------------------------------
class TestModelInspection(FlushTestCase):
    def test_a_dead_model_appears_in_dead_models_after(self):
        alive = fakes.FakeLoadedModel(fakes.FakeModelPatcher(fakes.MemoryModel()))
        dead = fakes.FakeLoadedModel(fakes.FakeModelPatcher(fakes.named_target("KModel")), dead=True)
        fakes.set_loaded_models([alive, dead])

        report = flush.deep_flush(flush.REASON_MANUAL)

        self.assertEqual(report.dead_models_after, ["KModel"])
        self.assertEqual(report.models_after, ["MemoryModel", "KModel"])

    def test_loaded_model_class_names_are_recorded_before_and_after(self):
        fakes.set_loaded_models([fakes.FakeLoadedModel(fakes.FakeModelPatcher(fakes.MemoryModel()))])

        report = flush.deep_flush(flush.REASON_MANUAL)

        self.assertEqual(report.models_before, ["MemoryModel"])
        self.assertEqual(report.models_after, ["MemoryModel"])

    def test_a_broken_is_dead_does_not_break_the_flush(self):
        class Broken(fakes.FakeLoadedModel):
            def is_dead(self):
                raise RuntimeError("is_dead exploded")

        fakes.set_loaded_models([Broken(fakes.FakeModelPatcher())])

        report = flush.deep_flush(flush.REASON_MANUAL)

        self.assertEqual(report.dead_models_after, [])
        self.assertIsInstance(report, flush.FlushReport)

    def test_dead_models_are_named_in_the_console_block(self):
        fakes.set_loaded_models(
            [fakes.FakeLoadedModel(fakes.FakeModelPatcher(fakes.named_target("KModel")), dead=True)]
        )

        lines = flush.deep_flush(flush.REASON_MANUAL).to_console_lines()

        self.assertTrue(any(line.startswith("Models DEAD") for line in lines))


# --------------------------------------------------------------------------
# AT-22: the report pins nothing
# --------------------------------------------------------------------------
class TestReportHoldsNothing(FlushTestCase):
    def test_a_weakrefd_model_is_collectable_with_the_report_still_alive(self):
        """Spec F-13: a diagnostic that pins what it diagnoses is a leak."""
        import weakref

        target = fakes.named_target("KModel")
        loaded = fakes.FakeLoadedModel(fakes.FakeModelPatcher(target))
        fakes.set_loaded_models([loaded])

        reference = weakref.ref(target)

        report = flush.deep_flush(flush.REASON_MANUAL)

        # Forge drops the models; nothing else should be holding them.
        fakes.set_loaded_models([])
        del target, loaded
        gc.collect()

        self.assertIsNotNone(report)
        self.assertIsNone(reference())

    def test_the_report_contains_only_primitives(self):
        fakes.set_loaded_models([fakes.FakeLoadedModel(fakes.FakeModelPatcher(fakes.named_target("KModel")))])

        report = flush.deep_flush(flush.REASON_MANUAL)

        for name, value in vars(report).items():
            with self.subTest(field=name):
                self.assertIsInstance(value, (int, float, str, bool, list, type(None)), name)
                if isinstance(value, list):
                    for item in value:
                        self.assertIsInstance(item, (int, float, str, bool, tuple, list))


if __name__ == "__main__":
    unittest.main(verbosity=2)
