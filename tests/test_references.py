"""Acceptance tests for the reference-image state reset.

Run with ``python run_tests.py``. No GPU, no Forge and no third-party packages:
``tests/fakes.py`` reproduces the slice of Forge that holds reference state,
including the two details that make the bug cross tabs - ``dynamic_args``'s
holders being process-global, and the conditioning caches being class
attributes shared by the txt2img and img2img processing objects.

Test-to-README mapping:

    AT-32 the reported img2img -> txt2img carry-over . TestReportedScenario
    AT-33 a declared reference is never touched ..... TestDeclaredReferences
    AT-34 clearing refs resets ImageStitch's cache .. TestStitchCache
    AT-35 encoded latents and cond cache go together  TestCondCache
    AT-36 an unreadable declaration changes nothing . TestUnreadableDeclaration
    AT-37 a stuck is_referencing flag is reset ...... TestStuckFlag
    AT-38 the manual action clears everything ....... TestManualUnload
    AT-39 neither entry point ever raises .......... TestNeverRaises
    AT-40 the report holds no reference ............ TestReportHoldsNothing
"""

import gc
import logging
import os
import sys
import unittest
import weakref

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests import fakes  # noqa: E402

fakes.install()

from vram_guard import MB, references, settings  # noqa: E402

logging.getLogger("VRAM Guard").setLevel(logging.CRITICAL)


def configure(**overrides):
    from modules import shared

    shared.opts.clear()
    for key, value in settings.DEFAULTS.items():
        shared.opts.set_option(key, value)
    for key, value in overrides.items():
        shared.opts.set_option(key, value)


class ReferenceTestCase(unittest.TestCase):
    """Every test starts from a session with nothing loaded."""

    def setUp(self):
        fakes.state.reset()
        configure()

    # -- helpers ----------------------------------------------------------
    def engine(self, **kwargs):
        engine = fakes.FakeEngine(**kwargs)
        fakes.set_engine(engine)
        return engine

    def load_encoded(self, count: int = 1):
        """Put ``count`` encoded latents where the diffusion forward reads them."""
        fakes.dynamic_args().ref_latents = [f"LATENT{i}" for i in range(count)]


# --------------------------------------------------------------------------
# AT-32
# --------------------------------------------------------------------------
class TestReportedScenario(ReferenceTestCase):
    """The exact sequence from the bug report.

    Generate in img2img with an edit model, then switch to txt2img and run an
    unrelated prompt with no reference image of any kind. The img2img input
    image is still stashed on the engine - Forge only drops it inside
    ``get_learned_conditioning()``, which the persistent conditioning cache
    skips - so without this reset the txt2img pass picks it up and conditions
    on it.
    """

    def test_stale_img2img_input_is_dropped_for_a_txt2img_pass(self):
        engine = self.engine(ini_latent="IMG2IMG_INPUT")
        self.load_encoded(1)

        report = references.clear_stale_references(fakes.imagestitch_pass(False, None))

        self.assertIsNone(engine.ini_latent)
        self.assertEqual(fakes.dynamic_args().ref_latents, [])
        self.assertIn(references.HOLDER_INI_LATENT, report.cleared)
        self.assertIn(references.HOLDER_DYNAMIC_REFS, report.cleared)
        self.assertEqual(report.outcome, references.OUTCOME_OK)

    def test_encoded_latents_alone_are_dropped_when_nothing_is_declared(self):
        # The engine's own holders are already clean; only dynamic_args still
        # carries the latents. This is the state a cache hit leaves behind.
        self.engine()
        self.load_encoded(2)

        report = references.clear_stale_references(fakes.imagestitch_pass(False, None))

        self.assertEqual(fakes.dynamic_args().ref_latents, [])
        self.assertEqual(report.dynamic_refs_cleared, 2)

    def test_a_clean_session_reports_nothing_to_clear(self):
        self.engine()

        report = references.clear_stale_references(fakes.imagestitch_pass(False, None))

        self.assertEqual(report.outcome, references.OUTCOME_NOTHING)
        self.assertEqual(report.cleared, [])

    def test_wan_input_latent_is_dropped_when_nothing_is_declared(self):
        self.engine()
        fakes.dynamic_args().concat_latent = "WAN_INPUT"

        report = references.clear_stale_references(fakes.imagestitch_pass(False, None))

        self.assertIsNone(fakes.dynamic_args().concat_latent)
        self.assertIn(references.HOLDER_CONCAT_LATENT, report.cleared)


# --------------------------------------------------------------------------
# AT-33
# --------------------------------------------------------------------------
class TestDeclaredReferences(ReferenceTestCase):
    """A reference this pass declares is never touched.

    Wiping a reference the user did ask for is a worse failure than leaving a
    stale one, so every rule here is one-directional.
    """

    def test_active_imagestitch_keeps_its_references(self):
        engine = self.engine(ref_latents=["REF_A", "REF_B"])
        self.load_encoded(2)

        report = references.clear_stale_references(fakes.imagestitch_pass(True, ["image.png"]))

        self.assertEqual(engine.ref_latents, ["REF_A", "REF_B"])
        self.assertEqual(len(fakes.dynamic_args().ref_latents), 2)
        self.assertEqual(report.outcome, references.OUTCOME_NOTHING)

    def test_img2img_keeps_its_own_input_image(self):
        engine = self.engine(ini_latent="THIS_PASS_INPUT")
        self.load_encoded(1)

        report = references.clear_stale_references(
            fakes.imagestitch_pass(False, None, init_images=["image.png"])
        )

        self.assertEqual(engine.ini_latent, "THIS_PASS_INPUT")
        self.assertEqual(len(fakes.dynamic_args().ref_latents), 1)
        self.assertEqual(report.outcome, references.OUTCOME_NOTHING)

    def test_txt2img_with_a_firstpass_image_keeps_it(self):
        engine = self.engine(ini_latent="FIRSTPASS_INPUT")

        references.clear_stale_references(
            fakes.imagestitch_pass(False, None, firstpass_image="image.png")
        )

        self.assertEqual(engine.ini_latent, "FIRSTPASS_INPUT")

    def test_imagestitch_enabled_but_empty_declares_nothing(self):
        # The accordion is open but the gallery is empty: ImageStitch itself
        # treats this as disabled, and so must this.
        engine = self.engine(ref_latents=["STALE"])

        references.clear_stale_references(fakes.imagestitch_pass(True, []))

        self.assertEqual(engine.ref_latents, [])

    def test_the_result_does_not_depend_on_imagestitch_having_run(self):
        # Callback dispatch order comes from script load order and metadata.ini,
        # not from sorting_priority, so this must give the same answer whether
        # ImageStitch's own process() has already encoded its references or not.
        for already_encoded in (False, True):
            with self.subTest(imagestitch_ran=already_encoded):
                fakes.state.reset()
                configure()
                engine = self.engine(ref_latents=["REF_A"] if already_encoded else None)
                self.load_encoded(1 if already_encoded else 0)

                references.clear_stale_references(fakes.imagestitch_pass(True, ["image.png"]))

                self.assertEqual(engine.ref_latents, ["REF_A"] if already_encoded else [])
                self.assertEqual(len(fakes.dynamic_args().ref_latents), 1 if already_encoded else 0)

    def test_a_dict_script_args_is_treated_as_unreadable(self):
        # Forge defaults script_args to {} on some paths; slicing it raises.
        engine = self.engine(ref_latents=["REF"])

        pass_obj = fakes.FakePass(
            scripts=fakes.FakeScriptRunner([fakes.FakeImageStitch()]),
            script_args={},
        )
        references.clear_stale_references(pass_obj)

        self.assertEqual(engine.ref_latents, ["REF"])

    def test_stale_stitch_refs_go_even_when_this_pass_has_an_input_image(self):
        # img2img with ImageStitch off: the declared reference is the init
        # image only, so leftover ImageStitch references are still stale.
        engine = self.engine(ini_latent="THIS_PASS_INPUT", ref_latents=["STALE_A"])

        report = references.clear_stale_references(
            fakes.imagestitch_pass(False, None, init_images=["image.png"])
        )

        self.assertEqual(engine.ref_latents, [])
        self.assertEqual(engine.ini_latent, "THIS_PASS_INPUT")
        self.assertEqual(report.model_refs_cleared, 1)


# --------------------------------------------------------------------------
# AT-34
# --------------------------------------------------------------------------
class TestStitchCache(ReferenceTestCase):
    """Clearing ``sd_model.ref_latents`` must always reset ImageStitch's cache.

    ImageStitch returns early when its cache key still matches. Clearing the
    references without resetting the key would make the *next* stitch-enabled
    generation run with no references at all - a worse bug than the one being
    fixed.
    """

    def setUp(self):
        super().setUp()
        self.stitch = fakes.FakeImageStitch()
        fakes.install_scripts(self.stitch)
        self.addCleanup(setattr, fakes.FakeImageStitch, "cached_parameters", None)

    def test_cache_key_is_reset_with_the_references(self):
        self.engine(ref_latents=["STALE"])
        fakes.FakeImageStitch.cached_parameters = ["model", 12345]

        pass_obj = fakes.FakePass(
            scripts=fakes.FakeScriptRunner([self.stitch]),
            script_args=[False, None, 1024],
        )
        report = references.clear_stale_references(pass_obj)

        self.assertIsNone(fakes.FakeImageStitch.cached_parameters)
        self.assertIn(references.HOLDER_STITCH_CACHE, report.cleared)

    def test_cache_key_is_left_alone_when_no_references_were_cleared(self):
        self.engine()
        fakes.FakeImageStitch.cached_parameters = ["model", 12345]

        pass_obj = fakes.FakePass(
            scripts=fakes.FakeScriptRunner([self.stitch]),
            script_args=[True, ["image.png"], 1024],
        )
        references.clear_stale_references(pass_obj)

        self.assertEqual(fakes.FakeImageStitch.cached_parameters, ["model", 12345])

    def test_the_manual_action_resets_it_too(self):
        self.engine()
        fakes.FakeImageStitch.cached_parameters = ["model", 12345]

        report = references.unload_all_references()

        self.assertIsNone(fakes.FakeImageStitch.cached_parameters)
        self.assertIn(references.HOLDER_STITCH_CACHE, report.cleared)


# --------------------------------------------------------------------------
# AT-35
# --------------------------------------------------------------------------
class TestCondCache(ReferenceTestCase):
    """Encoded latents and the conditioning cache are dropped together.

    Dropping the latents while leaving cached conditioning that still carries
    the image would be worse than doing nothing: the cache hit skips the
    re-encode, so the pass runs with the image still in its conditioning.
    """

    def test_all_four_caches_are_reset(self):
        self.engine(ini_latent="STALE")
        fakes.prime_cond_caches()

        references.clear_stale_references(fakes.imagestitch_pass(False, None))

        for name, cache in fakes.cond_caches().items():
            self.assertEqual(cache, [None, None, None], f"{name} was not reset")

    def test_the_hires_caches_forge_own_helper_misses_are_reset(self):
        # StableDiffusionProcessing.clear_prompt_cache() resets cached_c and
        # cached_uc only, so a Hires Fix pass can still reuse conditioning
        # built with a reference image in it. This is the regression test.
        self.engine(ini_latent="STALE")
        fakes.prime_cond_caches()

        pass_obj = fakes.imagestitch_pass(False, None)
        pass_obj.clear_prompt_cache = lambda: None  # prove we do not rely on it

        references.clear_stale_references(pass_obj)

        caches = fakes.cond_caches()
        self.assertEqual(caches["cached_hr_c"], [None, None, None])
        self.assertEqual(caches["cached_hr_uc"], [None, None, None])

    def test_the_live_pass_instance_aliases_are_reset(self):
        # Each pass aliases the class lists at construction, so rebinding the
        # class attribute alone leaves the pass in flight on the old objects.
        fakes.prime_cond_caches()
        self.engine(ini_latent="STALE")

        pass_obj = fakes.imagestitch_pass(False, None, hires=True)
        self.assertEqual(pass_obj.cached_c[1], "CONDITIONING")

        references.clear_stale_references(pass_obj)

        self.assertEqual(pass_obj.cached_c, [None, None, None])
        self.assertEqual(pass_obj.cached_uc, [None, None, None])
        self.assertEqual(pass_obj.cached_hr_c, [None, None, None])
        self.assertEqual(pass_obj.cached_hr_uc, [None, None, None])

    def test_the_cache_is_kept_when_the_pass_declares_its_references(self):
        self.engine()
        fakes.prime_cond_caches()

        references.clear_stale_references(fakes.imagestitch_pass(True, ["image.png"]))

        self.assertEqual(fakes.cond_caches()["cached_c"][1], "CONDITIONING")

    def test_cache_shape_matches_what_forge_indexes(self):
        # get_conds_with_caching() checks len(cache) > 2 before reading the
        # infotext slot, so the replacement must keep three slots.
        self.engine(ini_latent="STALE")
        fakes.prime_cond_caches()

        references.clear_stale_references(fakes.imagestitch_pass(False, None))

        for name, cache in fakes.cond_caches().items():
            self.assertEqual(len(cache), 3, f"{name} lost a slot")


# --------------------------------------------------------------------------
# AT-36
# --------------------------------------------------------------------------
class TestUnreadableDeclaration(ReferenceTestCase):
    """When the declaration cannot be read, nothing that depends on it moves."""

    def test_missing_script_runner_leaves_stitch_references_alone(self):
        engine = self.engine(ref_latents=["REF"])
        self.load_encoded(1)

        report = references.clear_stale_references(fakes.FakePass())

        self.assertEqual(engine.ref_latents, ["REF"])
        self.assertEqual(len(fakes.dynamic_args().ref_latents), 1)
        self.assertEqual(report.outcome, references.OUTCOME_NOTHING)

    def test_truncated_script_args_leave_stitch_references_alone(self):
        engine = self.engine(ref_latents=["REF"])

        stitch = fakes.FakeImageStitch(args_from=0, args_to=1)
        pass_obj = fakes.FakePass(
            scripts=fakes.FakeScriptRunner([stitch]),
            script_args=[True],
        )
        references.clear_stale_references(pass_obj)

        self.assertEqual(engine.ref_latents, ["REF"])

    def test_a_stale_input_image_still_goes(self):
        # ini_latent is this pass's own input image and has nothing to do with
        # ImageStitch, so an unreadable declaration does not protect it.
        engine = self.engine(ini_latent="STALE")

        references.clear_stale_references(fakes.FakePass())

        self.assertIsNone(engine.ini_latent)

    def test_imagestitch_not_installed_counts_as_declaring_nothing(self):
        engine = self.engine(ref_latents=["REF"])

        pass_obj = fakes.FakePass(scripts=fakes.FakeScriptRunner([]), script_args=[])
        references.clear_stale_references(pass_obj)

        self.assertEqual(engine.ref_latents, [])


# --------------------------------------------------------------------------
# AT-37
# --------------------------------------------------------------------------
class TestStuckFlag(ReferenceTestCase):
    """``is_referencing`` stuck on is a session-long silent corruption.

    ImageStitch sets it True, loops, then sets it False - with no try/finally.
    Any exception in that loop leaves it True, and from then on every img2img
    input image is appended to ``ref_latents`` instead of becoming the init
    image.
    """

    def test_it_is_reset_and_reported(self):
        self.engine()
        fakes.dynamic_args().is_referencing = True

        report = references.clear_stale_references(fakes.imagestitch_pass(False, None))

        self.assertFalse(fakes.dynamic_args().is_referencing)
        self.assertTrue(report.stuck_flag_reset)
        self.assertIn(references.HOLDER_IS_REFERENCING, report.cleared)

    def test_it_is_reset_even_when_the_pass_declares_references(self):
        # Safe unconditionally: this hook runs before ImageStitch's process(),
        # which is the only thing that legitimately sets the flag.
        self.engine()
        fakes.dynamic_args().is_referencing = True

        references.clear_stale_references(fakes.imagestitch_pass(True, ["image.png"]))

        self.assertFalse(fakes.dynamic_args().is_referencing)

    def test_the_explanation_reaches_the_user(self):
        self.engine()
        fakes.dynamic_args().is_referencing = True

        report = references.clear_stale_references(fakes.imagestitch_pass(False, None))

        self.assertTrue(any("is_referencing was stuck on" in line for line in report.to_console_lines()))


# --------------------------------------------------------------------------
# AT-38
# --------------------------------------------------------------------------
class TestManualUnload(ReferenceTestCase):
    """The button clears every holder, whatever any pass would have declared."""

    def test_every_holder_is_cleared(self):
        engine = self.engine(ini_latent="INPUT", ref_latents=["A", "B"])
        self.load_encoded(3)
        fakes.dynamic_args().concat_latent = "WAN"
        fakes.dynamic_args().is_referencing = True
        fakes.prime_cond_caches()

        report = references.unload_all_references()

        self.assertIsNone(engine.ini_latent)
        self.assertEqual(engine.ref_latents, [])
        self.assertEqual(fakes.dynamic_args().ref_latents, [])
        self.assertIsNone(fakes.dynamic_args().concat_latent)
        self.assertFalse(fakes.dynamic_args().is_referencing)
        for name, cache in fakes.cond_caches().items():
            self.assertEqual(cache, [None, None, None], f"{name} was not reset")

        self.assertEqual(report.model_refs_cleared, 2)
        self.assertEqual(report.dynamic_refs_cleared, 3)
        self.assertEqual(report.outcome, references.OUTCOME_OK)

    def test_nothing_loaded_reports_nothing_to_clear(self):
        self.engine()

        report = references.unload_all_references()

        self.assertEqual(report.outcome, references.OUTCOME_NOTHING)
        self.assertFalse(report.released_cache)
        self.assertIn("nothing to unload", report.to_status_line())

    def test_the_cache_is_released_after_the_collect_not_before(self):
        # Same lesson the deep flush encodes: releasing first leaves whatever
        # the collect frees parked in Torch's allocator with nothing to hand it
        # back to the driver.
        self.engine(ini_latent="INPUT")
        recording = fakes.RecordingGC([1])
        original = references.gc
        references.gc = recording
        self.addCleanup(setattr, references, "gc", original)

        references.unload_all_references()

        log = [entry for entry in fakes.state.call_log if entry in ("gc.collect", "soft_empty_cache")]
        self.assertEqual(log, ["gc.collect", "soft_empty_cache"])

    def test_models_are_not_unloaded(self):
        # Clearing a reference image must not cost a checkpoint reload.
        self.engine(ini_latent="INPUT")

        references.unload_all_references()

        self.assertEqual(fakes.state.unload_calls, 0)

    def test_reclaimed_memory_is_measured_not_asserted(self):
        self.engine(ini_latent="INPUT")
        fakes.set_reserved(900 * MB)
        fakes.state.release_frees_bytes = 400 * MB
        before = fakes.state.driver_free

        report = references.unload_all_references()

        self.assertTrue(report.released_cache)
        self.assertEqual(report.driver_free_before_bytes, before)
        self.assertEqual(report.reclaimed_bytes, 400 * MB)
        self.assertTrue(any("Reclaimed:" in line for line in report.to_console_lines()))

    def test_release_can_be_skipped(self):
        self.engine(ini_latent="INPUT")

        report = references.unload_all_references(release_cache=False)

        self.assertFalse(report.released_cache)
        self.assertEqual(fakes.state.empty_cache_calls, 0)

    def test_a_non_cuda_device_still_clears_the_holders(self):
        fakes.state.device_type = "cpu"
        engine = self.engine(ini_latent="INPUT")

        report = references.unload_all_references()

        self.assertIsNone(engine.ini_latent)
        self.assertFalse(report.released_cache)
        self.assertEqual(fakes.state.empty_cache_calls, 0)

    def test_a_missing_model_is_not_an_error(self):
        # Forge parks a placeholder object here before the first checkpoint
        # load, and None once weights are unloaded.
        fakes.set_engine(None)
        self.load_encoded(1)

        report = references.unload_all_references()

        self.assertEqual(report.dynamic_refs_cleared, 1)
        self.assertEqual(report.stage_failures, [])


# --------------------------------------------------------------------------
# AT-39
# --------------------------------------------------------------------------
class TestNeverRaises(ReferenceTestCase):
    """Neither entry point may raise.

    One escaping ``scripts.process()`` is reported by Forge as a broken
    extension on every generation; one escaping the UI callback leaves the
    button dead for the session.
    """

    class Exploding:
        """An engine whose holders raise on every access."""

        @property
        def ini_latent(self):
            raise RuntimeError("boom")

        @ini_latent.setter
        def ini_latent(self, value):
            raise RuntimeError("boom")

        @property
        def ref_latents(self):
            raise RuntimeError("boom")

    def test_the_manual_action_survives_an_exploding_model(self):
        fakes.set_engine(self.Exploding())

        report = references.unload_all_references()

        self.assertEqual(report.outcome, references.OUTCOME_PARTIAL)
        self.assertTrue(report.stage_failures)

    def test_the_automatic_pass_survives_an_exploding_model(self):
        fakes.set_engine(self.Exploding())

        report = references.clear_stale_references(fakes.imagestitch_pass(False, None))

        self.assertEqual(report.outcome, references.OUTCOME_PARTIAL)

    def test_a_failing_holder_does_not_stop_the_others(self):
        fakes.set_engine(self.Exploding())
        self.load_encoded(2)
        fakes.dynamic_args().concat_latent = "WAN"

        report = references.unload_all_references()

        self.assertEqual(fakes.dynamic_args().ref_latents, [])
        self.assertIsNone(fakes.dynamic_args().concat_latent)
        self.assertEqual(report.dynamic_refs_cleared, 2)

    def test_a_failing_cache_release_is_recorded_not_raised(self):
        self.engine(ini_latent="INPUT")
        fakes.state.empty_cache_error = RuntimeError("release failed")

        report = references.unload_all_references()

        self.assertEqual(report.outcome, references.OUTCOME_PARTIAL)
        self.assertTrue(any(stage == "release-cache" for stage, _ in report.stage_failures))

    def test_a_missing_backend_module_is_survivable(self):
        original = sys.modules.pop("backend.args")
        self.addCleanup(sys.modules.__setitem__, "backend.args", original)
        self.engine(ini_latent="INPUT")

        report = references.unload_all_references()

        # The engine holder is independent of backend.args and still goes.
        self.assertIsNone(fakes.sys.modules["modules.sd_models"].model_data.sd_model.ini_latent)
        self.assertEqual(report.outcome, references.OUTCOME_PARTIAL)

    def test_the_oom_phrase_never_reaches_the_console(self):
        # Forge's is_oom() string-matches on the phrase, so no message this
        # extension emits may contain it.
        self.engine(ini_latent="INPUT")
        fakes.state.empty_cache_error = RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")

        report = references.unload_all_references()

        for line in report.to_console_lines():
            self.assertNotIn("out of memory", line.lower())


# --------------------------------------------------------------------------
# AT-40
# --------------------------------------------------------------------------
class TestReportHoldsNothing(ReferenceTestCase):
    """A report that pins the latents it dropped is itself the leak."""

    def test_the_dropped_latents_become_collectable(self):
        latent = fakes.LeakTarget()
        handle = weakref.ref(latent)

        engine = self.engine(ini_latent=latent, ref_latents=[latent])
        fakes.dynamic_args().ref_latents = [latent]

        report = references.unload_all_references()

        del latent
        del engine
        gc.collect()

        self.assertIsNone(handle(), "the report is still holding the latent it dropped")
        self.assertEqual(report.model_refs_cleared, 1)

    def test_the_report_contains_only_primitives(self):
        self.engine(ini_latent="INPUT", ref_latents=["A"])
        self.load_encoded(1)

        payload = references.unload_all_references().to_dict()

        def check(value, path="report"):
            if isinstance(value, dict):
                for key, item in value.items():
                    self.assertIsInstance(key, str, path)
                    check(item, f"{path}.{key}")
            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    check(item, f"{path}[{index}]")
            else:
                self.assertIsInstance(value, (str, int, float, bool, type(None)), path)

        check(payload)


if __name__ == "__main__":
    unittest.main()
