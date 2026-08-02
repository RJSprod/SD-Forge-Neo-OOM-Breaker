"""Acceptance tests for leak attribution logging (spec section 18.15).

A synthetic object graph - a fake "extension" module holding a reference to a
fake model - lets attribution be tested without a GPU, without Forge and
without a real leak.

Test-to-spec mapping:

    AT-23 extension attribution ............ TestOwnerAttribution
    AT-24 forge-backend attribution ........ TestOwnerAttribution
    AT-25 weakref-only means no leak ....... TestNoReferenceLeak
    AT-26 equal chains are inconclusive .... TestInconclusive
    AT-27 traversal holds nothing .......... TestTraversalHoldsNothing
    AT-28 the analyzer never self-reports .. TestAnalyzerExcludesItself
    AT-29 depth/node/time limits truncate .. TestLimits
    AT-30 path table on both platforms ..... TestPathAttributionTable
    AT-31 redaction and degradation ........ TestPrivacy / TestDegradedFilesystem
"""

import gc
import logging
import os
import shutil
import sys
import tempfile
import unittest
import weakref

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests import fakes  # noqa: E402

fakes.install()

from vram_guard import MB, attribution, environment, flush, forensics, reporting, settings  # noqa: E402
from vram_guard.attribution import Owner  # noqa: E402

logging.getLogger("VRAM Guard").setLevel(logging.CRITICAL)

FORGE = fakes.FAKE_FORGE_ROOT


def configure(**overrides):
    from modules import shared

    shared.opts.clear()
    for key, value in settings.DEFAULTS.items():
        shared.opts.set_option(key, value)
    for key, value in overrides.items():
        shared.opts.set_option(key, value)


class ForensicsTestCase(unittest.TestCase):
    """Points the analysis at a synthetic Forge tree and a temp logs folder."""

    def setUp(self):
        fakes.state.reset()
        configure()

        self.logs = tempfile.mkdtemp(prefix="vram-guard-tests-")
        reporting.set_logs_dir(self.logs)

        self._real_forge_root = environment.forge_root
        environment.forge_root = lambda: FORGE

        self._modules = []
        forensics._captured = []
        forensics._lora_activity.clear()
        forensics._last_lora_value = None

    def tearDown(self):
        environment.forge_root = self._real_forge_root
        reporting.set_logs_dir(None)
        for name in self._modules:
            fakes.forget_source_module(name)
        forensics._captured = []
        shutil.rmtree(self.logs, ignore_errors=True)
        gc.collect()

    def holder_in(self, relative_path, module_name):
        """A live instance whose class resolves to ``<FORGE>/<relative_path>``."""
        module = fakes.make_source_module(module_name, f"{FORGE}/{relative_path}")
        self._modules.append(module_name)
        return fakes.make_holder_class(module)()

    def capture(self, target):
        """Make ``target`` the analysis subject, as flush stage 0 would."""
        patcher = fakes.FakeModelPatcher(target, size_bytes=11842 * MB)
        loaded = fakes.FakeLoadedModel(patcher)
        fakes.set_loaded_models([loaded])
        forensics.capture_targets()
        # Forge drops the models during the flush; the holder keeps one alive.
        fakes.set_loaded_models([])
        del patcher, loaded


# --------------------------------------------------------------------------
# AT-23 / AT-24: who is holding it
# --------------------------------------------------------------------------
class TestOwnerAttribution(ForensicsTestCase):
    def test_an_extension_holder_is_named_by_its_directory(self):
        holder = self.holder_in("extensions/foo/scripts/bar.py", "fake_ext_foo")
        target = fakes.named_target("KModel")
        holder.cached_model = target
        self.capture(target)
        del target

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        self.assertEqual(report.verdict, forensics.VERDICT_PRIMARY)
        self.assertEqual(report.primary_suspect_kind, attribution.KIND_EXTENSION)
        self.assertEqual(report.primary_suspect_name, "foo")
        del holder

    def test_a_backend_holder_is_not_blamed_on_an_extension(self):
        holder = self.holder_in("backend/patcher/base.py", "fake_backend_base")
        target = fakes.named_target("KModel")
        holder.cached_model = target
        self.capture(target)
        del target

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        self.assertEqual(report.primary_suspect_kind, attribution.KIND_FORGE_BACKEND)
        self.assertEqual(report.primary_suspect_name, "backend.patcher")
        self.assertNotEqual(report.primary_suspect_kind, attribution.KIND_EXTENSION)
        del holder

    def test_forge_core_is_reported_as_itself(self):
        """Spec L-9: a leak in Forge is not deflected onto a third party."""
        holder = self.holder_in("modules/sd_models.py", "fake_forge_core")
        target = fakes.named_target("KModel")
        holder.cached_model = target
        self.capture(target)
        del target

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        self.assertEqual(report.primary_suspect_kind, attribution.KIND_FORGE_CORE)
        self.assertTrue(any("Forge Neo's own code" in note for note in report.notes))
        del holder

    def test_the_chain_is_rendered_from_the_target_outwards(self):
        holder = self.holder_in("extensions/foo/scripts/bar.py", "fake_ext_chain")
        target = fakes.named_target("KModel")
        holder.cached_model = target
        self.capture(target)
        del target

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        # The retained class first, then one line per hop out towards the
        # culprit, then the culprit's file and the position inside it.
        self.assertEqual(report.primary_chain[0], "KModel")
        self.assertTrue(any(line.strip().startswith("<-") for line in report.primary_chain[1:]))
        self.assertTrue(any("extensions/foo/scripts/bar.py" in line for line in report.primary_chain))
        del holder

    def test_a_container_hop_is_shown_as_its_own_link(self):
        holder = self.holder_in("extensions/foo/scripts/bar.py", "fake_ext_hop")
        target = fakes.named_target("KModel")
        holder.cached_model = [target]  # target <- list <- holder
        self.capture(target)
        del target

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        self.assertEqual(report.primary_suspect_name, "foo")
        self.assertTrue(any(line.strip().startswith("<- list") for line in report.primary_chain))
        self.assertEqual(report.shortest_chain, 2)
        del holder

    def test_the_verdict_block_names_the_suspect_and_the_retained_size(self):
        holder = self.holder_in("extensions/foo/scripts/bar.py", "fake_ext_verdict")
        target = fakes.named_target("KModel")
        holder.cached_model = target
        self.capture(target)
        del target

        lines = forensics.analyze(forensics.TRIGGER_MANUAL).verdict_lines()

        self.assertIn('Primary suspect: extension "foo"', lines[0])
        self.assertTrue(any("11,842 MB" in line for line in lines))
        self.assertTrue(any("evidence, not a verdict" in line for line in lines))
        del holder

    def test_a_fingerprint_id_is_stable_for_the_same_inputs(self):
        first = environment.fingerprint_id("extension:foo", "extension:foo|dict>instance", "KModel", "abc123")
        second = environment.fingerprint_id("extension:foo", "extension:foo|dict>instance", "KModel", "abc123")
        third = environment.fingerprint_id("extension:bar", "extension:bar|dict>instance", "KModel", "abc123")

        self.assertEqual(first, second)
        self.assertNotEqual(first, third)
        self.assertEqual(len(first), 8)


# --------------------------------------------------------------------------
# AT-25: a weakref is not a leak
# --------------------------------------------------------------------------
class TestNoReferenceLeak(ForensicsTestCase):
    def test_an_object_held_only_by_a_weakref_yields_no_leak(self):
        target = fakes.named_target("KModel")
        keeper = weakref.ref(target)
        self.capture(target)

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        # The local ``target`` is the only strong reference and it lives in this
        # test's frame, which is not part of the Forge tree.
        self.assertIsNotNone(keeper())
        self.assertNotEqual(report.verdict, forensics.VERDICT_PRIMARY)

    def test_nothing_retained_reports_fragmentation_not_a_leak(self):
        target = fakes.named_target("KModel")
        self.capture(target)
        del target
        gc.collect()

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        self.assertEqual(report.verdict, forensics.VERDICT_NO_LEAK)
        text = " ".join(report.verdict_lines())
        self.assertIn("fragmentation", text)
        self.assertIn("context overhead", text)

    def test_a_weakref_node_is_classified_non_retaining(self):
        target = fakes.named_target("KModel")
        location = attribution.resolve_node(weakref.ref(target))

        self.assertEqual(location.node_type, attribution.NODE_WEAKREF)
        self.assertFalse(location.retaining)
        self.assertEqual(attribution.node_quality(location.node_type), 0)

    def test_every_weakref_family_type_is_non_retaining(self):
        """Spec L-1: weakrefs, proxies, finalizers and weak containers."""
        target = fakes.named_target("KModel")
        store = weakref.WeakValueDictionary()
        store["model"] = target
        keys = weakref.WeakKeyDictionary()
        finalizer = weakref.finalize(target, lambda: None)

        for obj in (weakref.ref(target), weakref.proxy(target), store, keys, finalizer):
            with self.subTest(node=type(obj).__name__):
                location = attribution.resolve_node(obj)
                self.assertFalse(location.retaining)
                self.assertEqual(location.node_type, attribution.NODE_WEAKREF)

        finalizer.detach()

    def test_a_weakly_held_object_has_no_retaining_referrer(self):
        """A weakref does not traverse to its referent, so it never shows up.

        This is why spec L-1 matters in the other direction too: an object that
        appears *only* behind weak references has no culprit to name.
        """
        target = fakes.named_target("KModel")
        store = weakref.WeakValueDictionary()
        store["model"] = target
        self.capture(target)

        referrers = gc.get_referrers(target)
        located = [attribution.resolve_node(referrer) for referrer in referrers]

        self.assertNotIn(id(store), {id(referrer) for referrer in referrers})
        self.assertTrue(all(item.node_type != attribution.NODE_WEAKREF for item in located))


# --------------------------------------------------------------------------
# AT-26: two owners at equal distance
# --------------------------------------------------------------------------
class TestInconclusive(ForensicsTestCase):
    def test_equal_chain_lengths_name_no_primary_suspect(self):
        first = self.holder_in("extensions/alpha/scripts/a.py", "fake_ext_alpha")
        second = self.holder_in("extensions/beta/scripts/b.py", "fake_ext_beta")

        target = fakes.named_target("KModel")
        first.cached_model = target
        second.cached_model = target
        self.capture(target)
        del target

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        self.assertEqual(report.verdict, forensics.VERDICT_INCONCLUSIVE)
        self.assertEqual(report.primary_suspect_name, "")
        names = {row[0] for row in report.owner_rows}
        self.assertIn("alpha", names)
        self.assertIn("beta", names)
        del first, second

    def test_the_inconclusive_verdict_lists_the_tied_owners(self):
        first = self.holder_in("extensions/alpha/scripts/a.py", "fake_ext_alpha2")
        second = self.holder_in("extensions/beta/scripts/b.py", "fake_ext_beta2")

        target = fakes.named_target("KModel")
        first.cached_model = target
        second.cached_model = target
        self.capture(target)
        del target

        lines = forensics.analyze(forensics.TRIGGER_MANUAL).verdict_lines()

        self.assertIn("Inconclusive", lines[0])
        self.assertIn("2 owners at equal distance", lines[0])
        del first, second

    def test_a_strictly_shorter_chain_wins(self):
        near = self.holder_in("extensions/near/scripts/a.py", "fake_ext_near")
        far = self.holder_in("extensions/far/scripts/b.py", "fake_ext_far")

        target = fakes.named_target("KModel")
        near.cached_model = target
        far.cached_model = [target]  # one extra hop through a list
        self.capture(target)
        del target

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        self.assertEqual(report.verdict, forensics.VERDICT_PRIMARY)
        self.assertEqual(report.primary_suspect_name, "near")
        self.assertLess(report.shortest_chain, report.runner_up_chain)
        del near, far


# --------------------------------------------------------------------------
# AT-27 / AT-28: the analyzer's own safety
# --------------------------------------------------------------------------
class TestTraversalHoldsNothing(ForensicsTestCase):
    def test_the_target_is_collectable_once_the_holder_lets_go(self):
        """Spec L-10 / L-11: nothing from get_referrers() outlives the walk."""
        holder = self.holder_in("extensions/foo/scripts/bar.py", "fake_ext_hold")
        target = fakes.named_target("KModel")
        holder.cached_model = target
        self.capture(target)

        reference = weakref.ref(target)
        del target

        report = forensics.analyze(forensics.TRIGGER_MANUAL)
        self.assertEqual(report.verdict, forensics.VERDICT_PRIMARY)

        holder.cached_model = None
        del holder
        gc.collect()

        self.assertIsNone(reference(), "the analysis is still holding the object it analysed")

    def test_the_leak_report_contains_no_objects(self):
        holder = self.holder_in("extensions/foo/scripts/bar.py", "fake_ext_prim")
        target = fakes.named_target("KModel")
        holder.cached_model = target
        self.capture(target)
        del target

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        for name, value in vars(report).items():
            with self.subTest(field=name):
                self.assertIsInstance(value, (int, float, str, bool, list, dict, type(None)), name)
        del holder

    def test_a_capture_carries_forward_targets_forge_has_already_dropped(self):
        """The case the whole feature exists for.

        By the time a user presses "Diagnose VRAM leak now", the flush that
        first noticed the problem has already popped the leaked model out of
        ``current_loaded_models``. A capture that rebuilt itself from Forge's
        list alone would forget it and report nothing retained.
        """
        holder = self.holder_in("extensions/foo/scripts/bar.py", "fake_ext_carry")
        target = fakes.named_target("KModel")
        holder.cached_model = target
        self.capture(target)  # first flush: captured, then dropped by Forge
        del target

        # A second flush runs stage 0 again with Forge's list now empty.
        self.assertGreater(forensics.capture_targets(), 0)

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        self.assertEqual(report.verdict, forensics.VERDICT_PRIMARY)
        self.assertEqual(report.primary_suspect_name, "foo")
        del holder

    def test_a_carried_target_drops_out_once_it_is_actually_freed(self):
        target = fakes.named_target("KModel")
        self.capture(target)
        # The patcher is captured too, but nothing holds it once capture() has
        # returned, so only the model itself is still retained here.
        self.assertEqual([item.kind for item in forensics.retained_targets()], ["model"])

        del target
        gc.collect()
        forensics.capture_targets()

        self.assertEqual(forensics.retained_targets(), [])

    def test_the_capture_list_stays_bounded(self):
        holders = []
        for index in range(forensics.CAPTURE_LIMIT + 20):
            target = fakes.named_target("KModel")
            holders.append(target)
            fakes.set_loaded_models([fakes.FakeLoadedModel(fakes.FakeModelPatcher(target))])
            forensics.capture_targets()

        self.assertLessEqual(len(forensics._captured), forensics.CAPTURE_LIMIT)
        del holders

    def test_captured_targets_are_weak_only(self):
        target = fakes.named_target("KModel")
        reference = weakref.ref(target)
        self.capture(target)
        del target
        gc.collect()

        self.assertIsNone(reference())
        self.assertEqual(forensics.retained_targets(), [])


class TestAnalyzerExcludesItself(ForensicsTestCase):
    def test_the_analyzer_never_appears_in_its_own_results(self):
        """Spec L-12."""
        holder = self.holder_in("extensions/foo/scripts/bar.py", "fake_ext_self")
        target = fakes.named_target("KModel")
        holder.cached_model = target
        self.capture(target)
        del target

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        for row in report.owner_rows:
            self.assertNotEqual(row[1], attribution.KIND_SELF)
            self.assertNotIn("vram_guard", row[0])

        rendered = "\n".join(report.primary_chain)
        self.assertNotIn("forensics.py", rendered)
        self.assertNotIn("attribution.py", rendered)
        del holder

    def test_self_references_are_counted_not_ranked(self):
        """Spec L-5: the extension can still be audited for being the leak."""
        holder = self.holder_in("extensions/foo/scripts/bar.py", "fake_ext_count")
        target = fakes.named_target("KModel")
        holder.cached_model = target
        self.capture(target)
        del target

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        self.assertGreaterEqual(report.self_references, 0)
        self.assertIsInstance(report.self_references, int)
        del holder

    def test_self_wins_over_extension_for_this_extensions_own_files(self):
        own = os.path.join(FORGE, "extensions", "sd-forge-neo-oom-breaker")
        owner = attribution.attribute(
            f"{own}/vram_guard/forensics.py", forge_root=FORGE, self_root=own
        )

        self.assertEqual(owner.kind, attribution.KIND_SELF)


# --------------------------------------------------------------------------
# AT-29: limits
# --------------------------------------------------------------------------
class TestLimits(ForensicsTestCase):
    def _deep_graph(self, depth):
        """A chain of nested lists ending at a fake extension holder."""
        target = fakes.named_target("KModel")
        node = target
        for _ in range(depth):
            node = [node]
        holder = self.holder_in("extensions/deep/scripts/a.py", f"fake_ext_deep_{depth}")
        holder.cached_model = node
        return target, holder

    def test_the_depth_limit_truncates(self):
        configure(vram_guard_forensics_depth=2)
        target, holder = self._deep_graph(6)
        self.capture(target)
        del target

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        self.assertTrue(report.truncated)
        self.assertTrue(any("depth limit" in note for note in report.notes))
        del holder

    def test_the_node_budget_truncates(self):
        original = forensics.NODE_BUDGET
        forensics.NODE_BUDGET = 3
        try:
            target, holder = self._deep_graph(8)
            self.capture(target)
            del target

            report = forensics.analyze(forensics.TRIGGER_MANUAL)
        finally:
            forensics.NODE_BUDGET = original

        self.assertTrue(report.truncated)
        self.assertTrue(any("node budget" in note for note in report.notes))
        del holder

    def test_the_time_budget_truncates(self):
        configure(vram_guard_forensics_budget_s=1.0)
        target, holder = self._deep_graph(4)
        self.capture(target)
        del target

        # A clock that jumps an hour per reading: whatever deadline the analysis
        # computes, the very next reading is already past it.
        import itertools

        real_time = forensics.time
        ticks = itertools.count(0.0, 3600.0)

        class _Clock:
            @staticmethod
            def monotonic():
                return next(ticks)

            def __getattr__(self, item):
                return getattr(real_time, item)

        forensics.time = _Clock()
        try:
            report = forensics.analyze(forensics.TRIGGER_MANUAL)
        finally:
            forensics.time = real_time

        self.assertTrue(report.truncated)
        self.assertTrue(any("time budget" in note for note in report.notes))
        del holder

    def test_depth_and_budget_settings_are_clamped(self):
        configure(vram_guard_forensics_depth=99, vram_guard_forensics_budget_s=999)
        current = settings.read_flush_settings()

        self.assertEqual(current.forensics_depth, 8)
        self.assertEqual(current.forensics_time_budget_s, 60.0)


# --------------------------------------------------------------------------
# AT-30: the path table, on both platforms
# --------------------------------------------------------------------------
class TestPathAttributionTable(unittest.TestCase):
    """Pure string mapping - no Forge, no Torch, no filesystem (spec L-36)."""

    POSIX_ROOT = "/home/someone/forge"
    WINDOWS_ROOT = r"C:\Users\Someone\forge"

    def check(self, relative, expected, *, root=POSIX_ROOT, self_root=None):
        owner = attribution.attribute(
            f"{root}/{relative}", forge_root=root, self_root=self_root
        )
        self.assertEqual(owner, expected, f"{relative} -> {owner}")

    def test_extension(self):
        self.check("extensions/sd-webui-thing/scripts/x.py", Owner("extension", "sd-webui-thing"))

    def test_extension_builtin(self):
        self.check(
            "extensions-builtin/Lora/lora.py", Owner("extension-builtin", "Lora")
        )

    def test_forge_core(self):
        self.check("modules/sd_models.py", Owner("forge-core", "modules"))
        self.check("modules_forge/main_thread.py", Owner("forge-core", "modules_forge"))

    def test_forge_backend(self):
        self.check("backend/patcher/base.py", Owner("forge-backend", "backend.patcher"))
        self.check("backend/memory_management.py", Owner("forge-backend", "backend"))

    def test_site_packages_is_a_library(self):
        self.check("venv/lib/python3.10/site-packages/torch/nn/module.py", Owner("library", "torch"))
        self.check("venv/lib/python3.10/site-packages/safetensors.py", Owner("library", "safetensors"))

    def test_stdlib(self):
        owner = attribution.attribute(
            "/usr/lib/python3.10/threading.py", forge_root=self.POSIX_ROOT
        )
        self.assertEqual(owner.kind, "stdlib")
        self.assertEqual(owner.name, "threading")

    def test_this_extension_is_self(self):
        self_root = f"{self.POSIX_ROOT}/extensions/sd-forge-neo-oom-breaker"
        self.check(
            "extensions/sd-forge-neo-oom-breaker/vram_guard/flush.py",
            Owner("self", "vram_guard"),
            self_root=self_root,
        )

    def test_windows_paths_map_the_same_way(self):
        for relative, expected in (
            (r"extensions\sd-webui-thing\scripts\x.py", Owner("extension", "sd-webui-thing")),
            (r"backend\patcher\base.py", Owner("forge-backend", "backend.patcher")),
            (r"modules\sd_models.py", Owner("forge-core", "modules")),
            (r"venv\Lib\site-packages\torch\nn\module.py", Owner("library", "torch")),
        ):
            with self.subTest(path=relative):
                owner = attribution.attribute(
                    f"{self.WINDOWS_ROOT}\\{relative}", forge_root=self.WINDOWS_ROOT
                )
                self.assertEqual(owner, expected)

    def test_windows_drive_case_does_not_matter(self):
        owner = attribution.attribute(
            r"c:\users\someone\forge\modules\sd_models.py", forge_root=self.WINDOWS_ROOT
        )
        self.assertEqual(owner, Owner("forge-core", "modules"))

    def test_a_forge_root_containing_the_word_extensions(self):
        """The AT-30 trap: the root itself has 'extensions' in its name."""
        root = "/home/someone/my-extensions/forge"
        owner = attribution.attribute(f"{root}/modules/sd_models.py", forge_root=root)

        self.assertEqual(owner, Owner("forge-core", "modules"))

    def test_a_forge_root_literally_named_extensions(self):
        root = "/srv/extensions/forge"
        self.assertEqual(
            attribution.attribute(f"{root}/backend/patcher/base.py", forge_root=root),
            Owner("forge-backend", "backend.patcher"),
        )

    def test_an_unknown_path_is_recorded_not_dropped(self):
        owner = attribution.attribute("/somewhere/else/thing.py", forge_root=self.POSIX_ROOT)
        self.assertEqual(owner.kind, "unknown")

    def test_pseudo_filenames_do_not_crash(self):
        self.assertEqual(attribution.attribute("<string>").kind, "unknown")
        self.assertEqual(attribution.attribute("<frozen importlib._bootstrap>").kind, "stdlib")
        self.assertEqual(attribution.attribute("").kind, "unknown")
        self.assertEqual(attribution.attribute(None).kind, "unknown")

    def test_frames_outrank_every_other_node_type(self):
        """Spec L-3."""
        best = attribution.node_quality(attribution.NODE_FRAME)
        for node_type in attribution.NODE_QUALITY:
            if node_type != attribution.NODE_FRAME:
                self.assertLess(attribution.node_quality(node_type), best)

    def test_only_actionable_owners_can_be_suspects(self):
        self.assertFalse(Owner("self", "vram_guard").is_suspect_eligible())
        self.assertFalse(Owner("unknown", "unknown").is_suspect_eligible())
        self.assertTrue(Owner("extension", "foo").is_suspect_eligible())
        self.assertTrue(Owner("forge-backend", "backend.patcher").is_suspect_eligible())


# --------------------------------------------------------------------------
# AT-31: privacy and graceful degradation
# --------------------------------------------------------------------------
class TestPrivacy(ForensicsTestCase):
    """Everything under spec 18.9, plus the stricter rules this build adds."""

    def _render(self, redact=True):
        """Render through the real write path and read the file back."""
        holder = self.holder_in(
            "extensions/foo/scripts/bar.py", f"fake_ext_privacy_{'r' if redact else 'n'}"
        )
        target = fakes.named_target("KModel")
        holder.cached_model = target
        self.capture(target)
        del target

        configure(vram_guard_forensics_redact_paths=redact)
        flush_report = flush.FlushReport(reason=flush.REASON_MANUAL)
        flush_report.finalise(512 * MB)

        # The Redactor reads the real home directory; pin it so the assertions
        # are about the mechanism, not about this machine's account name.
        real_build = reporting.Redactor.build

        def build(redact_paths=True):
            redactor = real_build(redact_paths=redact_paths)
            redactor.home_path = "/home/someone"
            redactor.user_name = "someone"
            redactor.forge_root_path = FORGE
            return redactor

        reporting.Redactor.build = staticmethod(build)
        try:
            forensics._run(flush_report, forensics.TRIGGER_MANUAL, settings.read_flush_settings())
        finally:
            reporting.Redactor.build = real_build

        del holder

        name = next(n for n in os.listdir(self.logs) if n.startswith(reporting.REPORT_PREFIX))
        with open(os.path.join(self.logs, name), "r", encoding="utf-8") as handle:
            return handle.read()

    @staticmethod
    def _body(rendered):
        """The report without its explanatory footer."""
        return rendered.split("### What this file contains")[0]

    def test_the_forge_root_and_home_directory_are_replaced(self):
        rendered = self._render()

        self.assertNotIn(FORGE, rendered)
        self.assertNotIn("/home/someone", rendered)
        self.assertIn("<FORGE>", rendered)

    def test_a_fingerprint_id_is_written_into_the_report(self):
        rendered = self._render()

        header = rendered.splitlines()[1]
        self.assertTrue(header.startswith("fingerprint_id: "))
        self.assertEqual(len(header.split(": ", 1)[1]), 8)

    def test_the_event_log_is_appended_alongside_the_report(self):
        import json

        self._render()

        with open(os.path.join(self.logs, reporting.EVENTS_FILENAME), "r", encoding="utf-8") as handle:
            events = [json.loads(line) for line in handle if line.strip()]

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["forensics"]["primary_suspect_name"], "foo")
        self.assertNotIn(FORGE, json.dumps(events[0]))

    def test_no_model_file_name_can_survive_rendering(self):
        redactor = reporting.Redactor.build()
        for name in (
            "myFavouriteModel_v3.safetensors",
            "anime-style.ckpt",
            "/models/Lora/secret_person.safetensors",
            "vae-ft-mse.pt",
            "embedding_of_a_person.bin",
        ):
            with self.subTest(name=name):
                scrubbed = redactor.scrub(f"loaded {name} ok")
                self.assertNotIn(name, scrubbed)
                self.assertIn("<model-file>", scrubbed)

    def test_the_report_body_contains_no_prompt_seed_or_image_name(self):
        """Spec L-24. The footer is excluded: it *names* these to say they are absent."""
        body = self._body(self._render()).lower()

        for forbidden in ("prompt", "negative", "seed", "cfg scale", ".png", ".jpg", ".webp"):
            self.assertNotIn(forbidden, body)

    def test_the_report_body_names_no_model_file(self):
        body = self._body(self._render()).lower()

        for suffix in (".safetensors", ".ckpt", ".gguf", ".pt\b"):
            self.assertNotIn(suffix.replace("\\b", ""), body)

    def test_the_oom_phrase_never_reaches_a_report(self):
        redactor = reporting.Redactor.build()
        self.assertNotIn("out of memory", redactor.scrub("CUDA out of memory").lower())

    def test_commandline_values_are_dropped_not_just_paths(self):
        flags, dropped = environment.summarise_commandline(
            [
                "--pin-shared-memory",
                "--ckpt",
                "/home/someone/models/private.safetensors",
                "--port=7860",
                "--gradio-auth=someone:hunter2",
            ]
        )

        joined = " ".join(flags)
        self.assertIn("--pin-shared-memory", joined)
        self.assertIn("--port=7860", joined)
        self.assertNotIn("private", joined)
        self.assertNotIn("hunter2", joined)
        self.assertNotIn("someone", joined)
        self.assertEqual(dropped, 2)

    def test_lora_activity_is_recorded_as_a_digest_not_a_name(self):
        from modules import shared

        shared.sd_model = type("FakeSD", (), {"current_lora_hash": "an-obviously-secret-lora-name"})()
        try:
            forensics.note_lora_state()
            forensics.note_lora_state()  # a repeat must not be recorded twice
        finally:
            del shared.sd_model

        activity = forensics.lora_activity()
        self.assertEqual(len(activity), 1)
        self.assertEqual(len(activity[0]["digest"]), 8)
        self.assertNotIn("secret", str(activity))

    def test_the_footer_says_what_the_file_holds(self):
        """Spec L-28."""
        rendered = self._render()

        self.assertIn("What this file contains", rendered)
        self.assertIn("Nothing was uploaded", rendered)
        self.assertIn("It does not contain", rendered)

    def test_disabling_redaction_warns_in_the_report_itself(self):
        rendered = self._render(redact=False)

        self.assertIn("Path redaction is DISABLED", rendered)
        self.assertIn("should not be shared", rendered)

    def test_disabling_redaction_still_scrubs_model_file_names(self):
        redactor = reporting.Redactor.build(redact_paths=False)

        scrubbed = redactor.scrub("/home/someone/models/private.safetensors")

        self.assertNotIn("private.safetensors", scrubbed)
        self.assertIn("<model-file>", scrubbed)

    def test_a_shallow_root_is_never_substituted(self):
        """A root like /home would mangle every unrelated path in the report."""
        for root in ("/", "/home", "/root", "/usr", "C:/", "", "/opt/"):
            with self.subTest(root=root):
                self.assertEqual(reporting._safe_root(root), "")

        self.assertEqual(reporting._safe_root("/home/someone/forge"), "/home/someone/forge")
        self.assertEqual(reporting._safe_root(r"C:\Users\Someone"), r"C:\Users\Someone")

    def test_the_console_mirror_is_redacted_too(self):
        reporting.mirror_console([f"model at {FORGE}/models/private.safetensors reloaded"])

        with open(os.path.join(self.logs, reporting.CONSOLE_MIRROR), "r", encoding="utf-8") as handle:
            content = handle.read()

        self.assertNotIn("private.safetensors", content)
        self.assertIn("<model-file>", content)

    def test_the_redactor_resolves_the_forge_root_at_call_time(self):
        """Bound at import time it would keep a stale root for the session."""
        real = environment.forge_root
        environment.forge_root = lambda: "/somewhere/else/forge"
        try:
            self.assertEqual(reporting.Redactor.build().forge_root_path, "/somewhere/else/forge")
        finally:
            environment.forge_root = real

    def test_the_report_path_is_shown_relative_only_when_it_is_ours(self):
        inside = os.path.join(environment.extension_root(), "logs", "leak-report-x.md")
        self.assertEqual(forensics._display_path(inside), "logs/leak-report-x.md")

        outside = os.path.join(self.logs, "leak-report-x.md")
        self.assertEqual(forensics._display_path(outside), outside)

    def test_the_extension_contains_no_network_code(self):
        """Spec L-27: reports are written to disk only."""
        import vram_guard

        package_dir = os.path.dirname(os.path.abspath(vram_guard.__file__))
        forbidden = ("import requests", "urllib.request", "http.client", "socket.socket", "urlopen")

        for name in sorted(os.listdir(package_dir)):
            if not name.endswith(".py"):
                continue
            with open(os.path.join(package_dir, name), "r", encoding="utf-8") as handle:
                source = handle.read()
            for needle in forbidden:
                self.assertNotIn(needle, source, f"{name} contains {needle}")


class TestReportOutput(ForensicsTestCase):
    def test_a_report_is_written_atomically_and_can_be_read_back(self):
        path = reporting.write_report("# hello\n", max_reports=20)

        self.assertIsNotNone(path)
        with open(path, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "# hello\n")
        self.assertEqual([name for name in os.listdir(self.logs) if name.startswith(".")], [])

    def test_two_reports_in_the_same_second_do_not_collide(self):
        first = reporting.write_report("# first\n")
        second = reporting.write_report("# second\n")

        self.assertNotEqual(first, second)
        with open(first, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "# first\n")
        with open(second, "r", encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "# second\n")

    def test_retention_keeps_only_the_newest_reports(self):
        for index in range(6):
            reporting._atomic_write(self.logs, f"leak-report-2026080{index}-000000.md", "x")

        reporting.prune_reports(max_reports=3)

        remaining = [name for name in os.listdir(self.logs) if name.startswith("leak-report-")]
        self.assertEqual(len(remaining), 3)
        self.assertIn("leak-report-20260805-000000.md", remaining)

    def test_events_are_appended_as_json_lines(self):
        import json

        reporting.append_event({"a": 1})
        reporting.append_event({"a": 2})

        with open(os.path.join(self.logs, reporting.EVENTS_FILENAME), "r", encoding="utf-8") as handle:
            lines = [json.loads(line) for line in handle if line.strip()]

        self.assertEqual([entry["a"] for entry in lines], [1, 2])

    def test_the_event_log_rotates_when_it_grows(self):
        path = os.path.join(self.logs, reporting.EVENTS_FILENAME)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("x" * (reporting.EVENTS_MAX_BYTES + 1))

        reporting.append_event({"a": 1})

        self.assertTrue(os.path.exists(os.path.join(self.logs, reporting.EVENTS_ROTATED)))
        self.assertLess(os.path.getsize(path), reporting.EVENTS_MAX_BYTES)

    def test_the_console_mirror_is_written(self):
        reporting.mirror_console(["first line", "second line"])

        with open(os.path.join(self.logs, reporting.CONSOLE_MIRROR), "r", encoding="utf-8") as handle:
            content = handle.read()

        self.assertIn("first line", content)
        self.assertIn("second line", content)

    def test_the_verdict_block_comes_first(self):
        """Spec L-32."""
        flush_report = flush.FlushReport(reason=flush.REASON_MANUAL)
        flush_report.finalise(0)
        rendered = reporting.render_report(flush_report, None, None, reporting.Redactor.build())

        self.assertLess(rendered.index("## Verdict"), rendered.index("## Flush result"))


class TestDegradedFilesystem(ForensicsTestCase):
    def test_an_unusable_logs_location_warns_once_and_does_not_raise(self):
        """Spec L-30: degrade to console-only, one warning, no exception.

        The logs path is an ordinary file here rather than a chmod'd directory,
        because the test suite may be running as a user that can write through
        its own permission bits.
        """
        blocked = os.path.join(self.logs, "not-a-directory")
        with open(blocked, "w", encoding="utf-8") as handle:
            handle.write("in the way")
        reporting.set_logs_dir(blocked)

        logger = logging.getLogger("VRAM Guard")
        logger.setLevel(logging.WARNING)
        try:
            with self.assertLogs(logger, level="WARNING") as captured:
                first = reporting.write_report("# report\n")
                second = reporting.write_report("# report\n")
                event = reporting.append_event({"a": 1})
                reporting.mirror_console(["line"])
        finally:
            logger.setLevel(logging.CRITICAL)

        self.assertIsNone(first)
        self.assertIsNone(second)
        self.assertIsNone(event)
        self.assertEqual(len(captured.output), 1)
        self.assertIn("console-only", captured.output[0])

    def test_a_missing_logs_directory_is_created_on_demand(self):
        nested = os.path.join(self.logs, "a", "b", "logs")
        reporting.set_logs_dir(nested)

        path = reporting.write_report("# report\n")

        self.assertIsNotNone(path)
        self.assertTrue(os.path.isdir(nested))


# --------------------------------------------------------------------------
# Supplementary evidence and the auto-hook
# --------------------------------------------------------------------------
class TestSupplementaryEvidence(ForensicsTestCase):
    def test_patcher_counts_are_recorded_without_the_objects(self):
        """Spec L-16."""
        patcher = fakes.FakeModelPatcher(
            fakes.named_target("KModel"),
            patches={"a": 1, "b": 2},
            backup={"w": object()},
            model_lowvram=True,
            lowvram_patch_counter=17,
            current_weight_patches_uuid="uuid-b",
        )
        fakes.set_loaded_models([fakes.FakeLoadedModel(patcher)])

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        state = report.patcher_states[0]
        self.assertEqual(state["patches"], 2)
        self.assertEqual(state["backup"], 1)
        self.assertTrue(state["model_lowvram"])
        self.assertEqual(state["lowvram_patch_counter"], 17)
        self.assertFalse(state["patches_uuid_matches"])
        self.assertNotIn("model", state)

    def test_pinned_host_memory_and_allocator_stats_are_recorded(self):
        """Spec L-18 / L-19."""
        fakes.set_pinned_memory(total_mb=3072, entries=5, maximum_mb=8192)

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        self.assertEqual(report.memory_state["TOTAL_PINNED_MEMORY"], "3,072 MB")
        self.assertEqual(report.memory_state["PINNED_MEMORY_entries"], 5)
        self.assertIn("num_ooms", report.memory_state)

    def test_unavailable_allocator_fields_are_marked_unsupported(self):
        fakes.state.memory_stats = {"num_ooms": 3}

        report = forensics.analyze(forensics.TRIGGER_MANUAL)

        self.assertEqual(report.memory_state["num_ooms"], "3")
        self.assertEqual(report.memory_state["reserved_bytes.all.current"], "unsupported")


class TestForgeLeakListener(ForensicsTestCase):
    def tearDown(self):
        forensics.remove_forge_leak_listener()
        forensics.consume_pending()
        super().tearDown()

    def test_forges_leak_record_schedules_a_pass_without_running_it(self):
        """Spec L-34: never inline, that logger fires on the hot path."""
        from backend import memory_management

        self.assertTrue(forensics.install_forge_leak_listener())
        memory_management.logger.setLevel(logging.WARNING)
        memory_management.logger.warning("Potential memory leak detected with model KModel")

        self.assertEqual(forensics.consume_pending(), forensics.TRIGGER_FORGE_SIGNAL)
        self.assertEqual(fakes.state.unload_calls, 0)

    def test_the_listener_disables_itself_after_repeated_non_matches(self):
        """Spec L-35: tolerate a reworded or removed message."""
        from backend import memory_management

        forensics.install_forge_leak_listener()
        memory_management.logger.setLevel(logging.WARNING)
        for _ in range(4):
            memory_management.logger.warning("something else entirely")

        self.assertTrue(forensics._listener.disabled)
        self.assertIsNone(forensics.consume_pending())

    def test_a_scheduled_pass_does_nothing_when_auto_is_off(self):
        configure(vram_guard_forensics_auto=False)
        forensics.schedule(forensics.TRIGGER_FORGE_SIGNAL)

        self.assertIsNone(forensics.run_pending())
        self.assertEqual(fakes.state.unload_calls, 0)

    def test_installing_the_listener_twice_is_a_no_op(self):
        self.assertTrue(forensics.install_forge_leak_listener())
        self.assertTrue(forensics.install_forge_leak_listener())

        from backend import memory_management

        installed = [
            handler
            for handler in memory_management.logger.handlers
            if isinstance(handler, forensics._ForgeLeakListener)
        ]
        self.assertEqual(len(installed), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
