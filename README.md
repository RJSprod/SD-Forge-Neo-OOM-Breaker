# Forge Neo VRAM Guard

Stops a generation **before** the diffusion model forward when the GPU does not
have enough free VRAM to run it, then unloads Forge's models and releases the
unused CUDA cache — so Forge goes straight back to an idle, usable state instead
of grinding through a step that has silently spilled into system RAM.

This is **pre-allocation prevention, not out-of-memory recovery.** The guard
never waits for a real `torch.cuda.OutOfMemoryError`, never catches one, and
never uses Forge's normal step-boundary interrupt (which cannot take effect
until the current sampling step finishes — precisely the step you are trying to
avoid).

It also ships two things that grew out of the same work: a
[deep VRAM flush](#deep-vram-flush) with [leak attribution](#leak-attribution-logging)
for when memory does not come back, and an
[unload for reference images](#unloading-reference-images) for when an edit
model keeps conditioning on a picture you are no longer showing it.

- **Target:** [Haoming02/sd-webui-forge-classic](https://github.com/Haoming02/sd-webui-forge-classic), branch `neo`
- **Verified against:** commit `e847857c5307b99969678f0edfcd1242f769afc3` (2026-08-02)
- **Dependencies:** none beyond what Forge Neo already ships

---

## The problem it solves

When VRAM runs low, NVIDIA's driver does not fail the allocation — by default it
falls back to *shared system memory*. The generation keeps "working", but a
single sampling step that should take a fraction of a second can take minutes,
and Forge stays busy for the whole time.

Forge Neo already reads free memory in `calc_cond_uncond_batch()` and asks the
model for an estimate via `model.memory_required(input_shape)`. But the batch
choice is initialised to the smallest candidate *before* the fit test, so when
nothing fits, Forge proceeds with the smallest candidate anyway. Forge's
existing "free memory is below 1536 MB" message is a warning only — it does not
stop anything.

The guard adds the missing step: check, and if the next forward cannot safely
fit, raise immediately so the sampling stack unwinds before any of it runs.

---

## Installation

Clone into your Forge Neo `extensions` directory and restart the WebUI:

```
cd sd-webui-forge-classic/extensions
git clone https://github.com/RJSprod/SD-Forge-Neo-OOM-Breaker.git
```

On startup you should see, in the console:

```
Forge Neo VRAM Guard: compatibility checks passed (8 symbols, tested against Forge Neo e847857c53)
Forge Neo VRAM Guard: task abort handler installed
Forge Neo VRAM Guard: enabled=True headroom=512MB hard_floor=256MB auto_unload=True dry_run=False multiplier=1.00 pre_cfg_guard=False strict_mode=False
Forge Neo VRAM Guard: auto_clear_references=False
```

If your Forge build is missing a symbol the guard depends on, it prints one
clear error naming the symbol, disables itself completely, and Forge continues
normally — no half-installed patches.

---

## Settings

**Settings → System → VRAM Guard.** They are global safety limits, not
generation parameters: nothing here touches seeds, prompts, sampler state, or
infotext.

| Setting | Default | What it does |
| --- | --- | --- |
| **Enable VRAM Guard** | on | Master switch. When off, the hooks stay installed but pass straight through. |
| **Required safety headroom (MB)** | 512 | Abort when *Forge-available memory − estimated requirement* drops below this. Range 0–4096. |
| **Hard driver-free VRAM floor (MB)** | 256 | Abort when *raw driver-free* VRAM is below this, regardless of the estimate. Range 0–4096. |
| **Auto-unload Forge models after a guard abort** | on | Run `unload_all_models()` + `soft_empty_cache()` once the abort has unwound. |
| **Estimate multiplier** | 1.00 | Scale Forge's estimate up for models whose `memory_required()` reads low. Range 1.00–2.00. |
| **Also check before ControlNet (pre-CFG guard)** | off | Adds an earlier check — see [ControlNet and other pre-wrapper allocations](#controlnet-and-other-pre-wrapper-allocations). |
| **Dry-run logging** | off | Log what *would* have been aborted and continue anyway. Calibration only. |
| **Strict mode** | off | If the guard's own check throws, abort instead of proceeding unprotected. |
| **Debug logging** | off | One console line per sampling step. Very verbose. |

And, for [deep flush](#deep-vram-flush) and [leak reports](#leak-attribution-logging):

| Setting | Default | What it does |
| --- | --- | --- |
| **Use deep flush after a guard abort** | on | Run the measured reclaim sequence instead of the plain unload + cache release. |
| **Maximum GC passes per flush** | 3 | Upper bound on the convergent collection loop. Range 1–5. |
| **Residual VRAM that counts as a leak (MB)** | 512 | Allocator-reserved memory still held after a full flush, above which a leak report is written. Range 0–8192. |
| **Flush console verbosity** | `summary` | `silent` logs only a residual over threshold; `verbose` adds a per-stage line. |
| **Write a leak report when memory is not reclaimed** | on | Walk the reference graph and name the holder. Written to `logs/`, never uploaded. |
| **Also run when Forge reports a leak itself** | off | Watch Forge's own *"Potential memory leak detected"* log record and analyse at the next task boundary. |
| **Referrer graph depth** | 4 | How many hops out from the retained model the analysis looks. Range 1–8. |
| **Analysis time budget (s)** | 10.0 | The walk stops and marks itself `truncated` rather than running past this. Range 1–60. |
| **Leak reports to keep** | 20 | Older reports in `logs/` are deleted. Range 1–200. |
| **Redact your home directory in reports** | on | Replace your home directory with `~` and the Forge folder with `<FORGE>`. Turn off only for local debugging. |

And, for [reference images](#unloading-reference-images):

| Setting | Default | What it does |
| --- | --- | --- |
| **Automatically unload reference images a generation did not ask for** | off | At the start of each generation, drop reference state carried over from an earlier one. A generation that declares its own references is never touched. |

Three buttons live on the **VRAM Guard** tab: **Deep flush VRAM now**,
**Diagnose VRAM leak now** and **Unload reference images**.

### The abort rule

```
estimated_required = model.memory_required(actual_input_shape)
adjusted_required  = ceil(estimated_required * estimate_multiplier)
forge_free         = memory_management.get_free_memory(device)
driver_free        = torch.cuda.mem_get_info(device)[0]
projected_headroom = forge_free - adjusted_required

abort if  projected_headroom < required_safety_headroom
      or  driver_free        < hard_driver_free_floor
```

The first condition is operation-specific. The second is an emergency physical
circuit breaker — it is what catches a state like *108 MB actually free* even
when reusable Torch blocks make Forge's combined number look comfortable.

### Forge-free vs driver-free memory

These are two different numbers, and the difference is the whole point of
having two conditions:

- **Driver-free** — `torch.cuda.mem_get_info()[0]`. What the CUDA driver says is
  physically unallocated on the device *right now*. This is roughly what
  `nvidia-smi` shows as free.
- **Forge-available** — what `memory_management.get_free_memory()` returns:
  driver-free **plus** the blocks PyTorch's caching allocator has already
  reserved but is not currently using (`reserved − active`). Those blocks are
  genuinely reusable by PyTorch, which is why Forge counts them, but they are
  *not* free as far as the driver is concerned.

So Forge can report 1210 MB available while the driver has only 108 MB left. A
guard that watched only Forge's number would happily launch the forward; a
guard that watched only the driver's number would abort on healthy runs where
PyTorch is simply holding a warm cache. Hence: headroom on the Forge number,
hard floor on the driver number.

### Tuning

Start with the defaults. If you still hit system-memory fallback:

1. Turn on **Dry-run logging** and run the generation that fails. Every check
   logs `estimated=`, `adjusted=`, `forge_free=`, `driver_free=` and
   `projected=`. Compare the estimate against what actually gets used.
2. If the estimate is consistently *lower* than real usage, raise **Estimate
   multiplier** (1.10–1.30 is usually plenty).
3. If the estimate looks right but you are still landing close to the edge,
   raise **Required safety headroom**.
4. If aborts land too late — the driver is already nearly empty when the check
   runs — raise the **hard driver-free floor**.
5. Turn dry-run back **off**. It provides no protection.

Aborting too eagerly? Lower the headroom or the floor. Setting either to `0`
disables that condition.

---

## What it actually protects

**Protected:** the Forge diffusion model forward (`model.apply_model`), on every
sampling pass, including the Hires Fix second pass, for CUDA devices.

**Not protected in the MVP:** VAE decode, external upscalers, and arbitrary
third-party CUDA operations. Those allocate outside this hook and are out of
scope; if one of them exhausts VRAM you get Forge's normal behaviour.

### ControlNet and other pre-wrapper allocations

Forge calls `control.get_control(...)` **before** it invokes the
`model_function_wrapper`. The default guard therefore cannot prevent a
system-memory fallback caused specifically by ControlNet's own allocation — by
the time the guard runs, that allocation has already happened.

The optional **pre-CFG guard** closes most of that gap. It hooks
`sampler_pre_cfg_function`, a public patcher API that fires at the top of
`sampling_function_inner()`, before `calc_cond_uncond_batch()` and therefore
before ControlNet. It is off by default because it has to be more conservative:
at that point the batch has not been selected yet, so it projects a full
cond+uncond batch (the same shape `sampling_prepare()` uses), which can abort
runs the per-forward check would have allowed. Turn it on if you use ControlNet
and are still seeing fallback.

The long-term fix belongs upstream: a public callback at that point in
`calc_cond_uncond_batch()`, or a dedicated pre-allocation exception in place of
Forge's current smallest-candidate fallback. This extension deliberately does
**not** copy or monkey-patch `calc_cond_uncond_batch()` — it is core sampling
logic and it will keep evolving.

---

## What you see when it trips

Console:

```
VRAM Guard stopped generation before GPU allocation.
Estimated next operation: 1840 MB
Forge-available memory: 1210 MB
Driver-free memory: 108 MB
Required safety headroom: 512 MB
Hard driver-free floor: 256 MB
Trigger: driver-free memory below the hard floor (checked at unet-forward)
Forge models were unloaded. Reduce resolution, batch size, or active GPU modules before retrying.
```

The same content appears in the WebUI error box, joined with ` | ` — Forge
renders that status inside an HTML `div`, where newlines would collapse into
spaces and run the fields together.

The message always distinguishes three things the spec calls out: **stopped
before allocation** (not "out of memory"), **Forge-available** memory vs **raw
driver-free** memory, and **cleanup succeeded** vs **cleanup failed** vs
**auto-unload disabled**.

No traceback is printed. A guard trip is a deliberate decision, not a crash.

### Recovering

Nothing to restart. Models are unloaded, the CUDA cache is released, and the
next generation reloads what it needs. Start a smaller one and it will begin
immediately.

---

## Deep VRAM flush

Preventing the allocation is only half the job. Getting the memory *back* is the
other half, and Forge Neo's own reclaim path has three defects:

1. **Inverted ordering.** `modules/sd_models.py::unload_model_weights()` calls
   `soft_empty_cache()` and *then* `gc.collect()`. Whatever that final collect
   frees stays parked in PyTorch's caching allocator with no later
   `empty_cache()` to hand it back. The **Settings → Actions → Unload models**
   button and `POST /sdapi/v1/unload-checkpoint` both inherit this.
2. **The flush can be skipped.** `free_memory()` only releases the cache
   unconditionally when at least one model was actually popped. When nothing
   unloads — precisely the stuck-model case — a heuristic can decline to flush.
3. **One `gc.collect()` is too few.** `ModelPatcher` defines `__del__` and
   `LoadedModel` installs `weakref.finalize` callbacks. Finalizers run *during*
   a collection pass, so objects that only become unreachable *because* a
   finalizer ran are not collected until the next pass.

The deep flush is a measured sequence that fixes all three:

| # | Stage | Why |
| --- | --- | --- |
| 0 | Measure | Nothing is reclaimed without a before/after number. |
| 1 | `torch.cuda.synchronize()` | Pending async work holds blocks. Cheap here, forbidden in the hot path. |
| 2 | `unload_all_models()` | Forge's own model eviction. |
| 3 | `gc.collect()` ×N | Run finalizers and drop cycles **before** releasing the cache. Stops early when a pass collects zero. |
| 4 | `soft_empty_cache()` | Return now-unreferenced blocks to the driver. |
| 5 | `gc.collect()` | Catch what stage 4 and its finalizers released. |
| 6 | `soft_empty_cache()` | **The step Forge is missing:** hand back what stage 5 freed. |
| 7 | Measure | Compute reclaimed and residual. |
| 8 | Assess | Decide whether to write a leak report. |

It runs at three places only — after a guard abort has unwound, from the manual
button, or from an explicit call. Never under a live sampling stack: `flush.py`
imports nothing from `guard.py`, and vice versa. It never raises; a stage that
fails records itself and the rest still runs.

```
VRAM Guard deep flush (guard-abort) completed in 1.84s
Reclaimed: 6104 MB    Residual: 1892 MB    Threshold: 512 MB
Driver-free: 108 MB -> 6212 MB    Torch reserved: 7994 MB -> 1892 MB
Pinned host memory: 3072 MB (system RAM; not released by cache flush)
GC passes: 3 (collected 41871, 2260, 0)
Models still loaded: KModel, JointTextEncoder
Models DEAD (raw model outlived its patcher): KModel
Residual is above threshold: 1892 MB is held by a live reference that garbage collection cannot reach.
A process restart is the only in-session remedy; the CUDA context itself (estimated 612 MB) never returns before process exit.
Leak attribution report written to: logs/leak-report-20260802-141233.md
```

### "Back to what it was before initialisation" is not achievable

The extension reports deltas and never claims otherwise. Three things never come
back in-process, and the report keeps them in separate columns:

| Component | Typical size | Released by |
| --- | --- | --- |
| CUDA context (driver, kernels, cuBLAS/cuDNN workspaces) | ~300–800 MB | Process exit only |
| Pinned host allocations | up to 45% of system RAM on Windows with `--pin-shared-memory` | `unpin_memory()`, **not** `empty_cache()`. This is system RAM, not VRAM — and it is what "forced into system RAM" usually means. |
| Live tensors held by a third party | unbounded | Nothing, until the holder lets go |

If residual VRAM stays above the threshold after a full sequence, that memory is
held by a live reference garbage collection cannot reach, and a process restart
is the only in-session remedy. The report says exactly that.

---

## Leak attribution logging

When memory does not come back, the useful question is not *how much leaked* but
**who is holding it, and where in their code.**

Python cannot free an object that is still referenced, and `gc.get_referrers()`
returns the objects that reference it. The analysis walks that graph a few hops
out from the retained model, resolves each node back to a source file, and maps
the file to an owner:

| Path | Owner |
| --- | --- |
| `extensions/<name>/…` | that extension, by the directory name you would type to disable it |
| `extensions-builtin/<name>/…` | that built-in extension |
| `modules/…`, `modules_forge/…` | Forge core |
| `backend/…` | Forge backend, down to the subpackage |
| `venv/…/site-packages/<pkg>/…` | that library |

Owners are ranked by shortest chain, then by node quality (a live frame is an
exact call site and beats a bare `dict`), then by chain count. **A suspect is
named only when its shortest chain is strictly shorter than the runner-up's** —
on a tie the report says *inconclusive* and lists them, because a confident
wrong answer is worse than an honest ambiguous one. Forge itself is eligible: if
the leak is in `ModelPatcher.backup` or `current_loaded_models`, the report says
so instead of blaming whichever extension happens to be nearest.

The report also captures what discriminates between known failure modes:
`ModelPatcher` counts (`patches`, `backup`, `backup_buffers`, `object_patches`,
`pinned`, lowvram flags, whether `patches_uuid` still matches), the count of
modules carrying a `WeightPatch` weight/bias function, pinned host memory, and
`torch.cuda.memory_stats()` including `num_alloc_retries` and `num_ooms`.

### The analyzer's own safety

`gc.get_referrers()` is the most dangerous call in this design: it hands out
strong references to arbitrary live objects, so careless use turns the
diagnostic into the leak. Therefore:

- Every node is converted to strings at the moment of visit and the reference is
  dropped. The frontier is a bounded transient list cleared in a `finally`.
- Targets are captured as **weak** references only.
- The analyzer excludes its own frames and module by filename, so it can never
  appear in its own results — but nodes attributed to this extension are still
  counted, so it can be audited for being the leak itself.
- Weak references, `weakref.finalize` callbacks and `WeakValueDictionary`
  internals are classified non-retaining and are never named as culprits.
- After the walk a further `gc.collect()` re-checks the targets. If an object
  became collectable only *because* the analysis ran, the report is marked
  `analysis_perturbed` and downgraded to advisory.
- Depth, node-count and wall-clock budgets each terminate the walk and mark the
  report `truncated`.
- It never runs during sampling, never on a timer, and never at startup.

### Output

Written to `<extension>/logs/`, which is gitignored:

| File | Purpose |
| --- | --- |
| `leak-report-<YYYYMMDD-HHMMSS>.md` | One human-readable report per event, paste-ready. Written atomically, so a half-written report is never handed to an analyst. |
| `leak-events.jsonl` | Append-only, one JSON object per event. Machine-diffable across sessions; rotates at 8 MB. |
| `vram-guard.log` | Rolling console mirror at verbose level. |

Each report carries a `fingerprint_id` — a short hash over the suspect, the
chain shape, the retained class and the Forge commit — so two users hitting the
same bug file collapsible reports. The inventory of every installed extension
with its exact commit is what makes a suspect's name actionable.

A read-only or full filesystem logs **one** console warning and degrades to
console-only output. Failure to write a diagnostic never breaks a generation.

### What the logs contain, and what they never contain

Reports are designed to be pasted verbatim into a GitHub issue, so they carry no
personally identifying information:

**Never written.** Prompts, negative prompts, seeds, image data, generated-image
filenames — none of these are ever *read*, so none can leak. Neither is the name
of any checkpoint, LoRA, VAE or embedding file. Where the spec this was built
from asked for a LoRA basename, the implementation writes a short one-way digest
instead: two reports can still be compared, and neither names a file. Every
string on its way to disk passes a final scrub that replaces anything ending in
a model-file extension, so a name cannot survive even by accident.

**Model "names" that do appear** are Python class names from Forge's own source
— `KModel`, `IntegratedAutoencoderKL`, `ModelPatcher`. They identify the
architecture in play and are necessary for the diagnosis; they never identify a
file you loaded.

**Command-line arguments** keep their flag names, because those change memory
behaviour and are the point of the fingerprint. Every value that is not plainly
numeric is *dropped*, not merely redacted — stronger than filtering
"path-bearing" arguments, and it means a path, a model name or a credential
cannot survive whatever the flag was called.

**Paths** have your home directory replaced with `~` and the Forge folder with
`<FORGE>`, and your account name is replaced with `<user>` wherever it appears.
Turning **Redact your home directory in reports** off is for local debugging
only; the report then opens with a warning saying it should not be shared, and
still scrubs model file names.

**Nothing is uploaded.** The extension contains no network code at all — a test
asserts this by scanning its own source.

---

## Unloading reference images

**Symptom:** you generate in **img2img** with an edit model — Krea2 Edit,
Qwen-Image-Edit, Flux Kontext, Flux.2 Klein, Anima Edit — then switch to
**txt2img**, type a completely unrelated prompt with no reference image
anywhere on screen, and the result is still visibly influenced by the img2img
input image.

It is not your imagination and it is not the LoRA. Reference state in Forge Neo
is **process-global**. It does not belong to the tab, the task or the prompt,
and nothing in a normal txt2img generation is guaranteed to clear it.

### Why it happens

Five holders, none of them scoped to a generation:

| Holder | What it is | Cleared by |
| --- | --- | --- |
| `sd_model.ini_latent` | Your img2img input image | Only `get_learned_conditioning()`, as it consumes it |
| `sd_model.ref_latents` | ImageStitch's reference images | Only `clear_references()`, which only ImageStitch calls |
| `dynamic_args.ref_latents` | The encoded latents the diffusion forward actually reads | Only the `else` branch of `get_learned_conditioning()` |
| `dynamic_args.concat_latent` | The Wan 2.2 I2V input latent | Only a checkpoint reload |
| `dynamic_args.is_referencing` | ImageStitch's "this encode is a reference" flag | ImageStitch, at the end of its own loop |

Every per-generation entry in that right-hand column runs inside
`get_learned_conditioning()` — and Forge only calls that on a **conditioning
cache miss**. The cache (`cached_c` / `cached_uc`) is a *class* attribute shared
by the txt2img and img2img processing objects, and **Persistent Cond Cache** is
on by default, so it survives across generations and across tabs.

That is the whole bug, in three steps:

1. **img2img, first run.** `p.init()` stashes your input image in `ini_latent`.
   The cache misses, `get_learned_conditioning()` runs, consumes `ini_latent`
   and sets it back to `None`. Correct.
2. **img2img, second run** — same prompt, new seed or a different denoise, which
   is the normal way anyone works. `p.init()` stashes the input image again. The
   cache **hits**, so `get_learned_conditioning()` never runs, so `ini_latent` is
   never consumed. The generation still looks right, because the encoded latents
   from step 1 are still in `dynamic_args`. Nothing appears wrong.
3. **txt2img, brand-new prompt.** The cache misses,
   `get_learned_conditioning()` runs — and picks up the `ini_latent` left over
   from step 2. Your unrelated prompt is now conditioned on the img2img image,
   in the vision-language encoder *and* in the latent stream.

There is a second, nastier path. ImageStitch sets `is_referencing = True`, loops
over your references encoding each one, then sets it back to `False` — with no
`try`/`finally`. Any exception in that loop (a VAE OOM condition on a large
reference, an interrupt, a guard abort) leaves the flag **stuck on for the rest
of the session**. From then on every img2img input image is *appended* to
`ref_latents` instead of becoming the init image, and that list only ever grows.

### What this extension does about it

**Unload reference images** — the button on the VRAM Guard tab — clears all five
holders, resets the conditioning cache built from them, and resets ImageStitch's
own encode cache. Then it collects and releases the allocator cache, because the
encoded latents live on the GPU. It reports what it dropped and what came back:

```
VRAM Guard unloaded reference state (manual) in 0.14s
Cleared: img2img input image, encoded reference latents, conditioning cache
Dropped: 2 encoded latent(s)
Driver-free: 4210 MB -> 4602 MB    Torch reserved: 9312 MB -> 8920 MB
Reclaimed: 392 MB (models stay loaded - the next generation does not reload the checkpoint)
```

**Automatically unload reference images a generation did not ask for** — the
setting, **off by default** — does it for you, at the start of every generation,
but only for state the generation did not declare. It is off by default because
clearing reference state changes what a generation is conditioned on, and this
extension does not do that uninvited.

The rules it applies, in order:

| | Condition | Action |
| --- | --- | --- |
| R-1 | `is_referencing` is on before any script has set it | Reset it, and say so — it means an earlier ImageStitch pass failed part-way |
| R-2 | ImageStitch is off or empty for this pass | Clear `sd_model.ref_latents`, and reset ImageStitch's encode cache |
| R-3 | This pass has no input image of its own | Clear `sd_model.ini_latent` |
| R-4 | This pass declares no reference of any kind | Clear `dynamic_args.ref_latents` and `concat_latent` |
| R-5 | Anything above actually cleared something | Clear the conditioning cache built from it |

R-5 is not optional and not separable. Dropping the latents while leaving cached
conditioning that still carries the image would be **worse than doing nothing**:
the cache hit skips the re-encode, so the image stays in the conditioning with
nothing left to explain it. The same coupling runs the other way in R-2 —
ImageStitch returns early when its cache key still matches, so clearing its
references without resetting that key would make the *next* stitch-enabled
generation run with no references at all.

Three things follow from the design, and are worth knowing:

- **A generation that declares its own references is never touched.** Every rule
  is one-directional. Wiping a reference you did ask for is a far worse failure
  than leaving a stale one, so where the declaration cannot be read — a Forge
  build that lays out script arguments differently, an API call that passes them
  as a dict — the answer is "leave everything alone", not a guess.
- **A clean generation costs nothing.** No holder set, no cache reset, no prompt
  re-encode. The re-encode only happens on a generation that was actually
  carrying stale state, which is exactly the one that was going to come out
  wrong anyway.
- **It does not depend on running before ImageStitch.** `sorting_priority`
  orders the settings-accordion layout, not the callback dispatch order — that
  comes from script load order and `metadata.ini`. What the pass declares is
  read from `p.script_args`, the values you set in the UI, so the answer is the
  same whether ImageStitch has encoded them yet or not.

### If you would rather fix it in Forge

This extension works around the defect from outside; it is not the right place
for the fix. Upstream, three changes would remove the class of bug:

1. Wrap ImageStitch's encode loop in `try`/`finally` so `is_referencing` cannot
   stick. One line, no behaviour change, and it removes the session-long
   failure mode entirely.
2. Consume `ini_latent` where it is set rather than where it is read, so a
   conditioning cache hit cannot strand it.
3. Include `cached_hr_c` / `cached_hr_uc` in `clear_prompt_cache()`. It resets
   `cached_c` and `cached_uc` only, so Hires Fix can still reuse conditioning
   built with a reference image in it.

---

## Defense in depth: turn off NVIDIA's sysmem fallback

The guard covers the diffusion forward. For everything it cannot see, configure
the driver to fail fast instead of silently spilling to system RAM (Windows,
NVIDIA):

> NVIDIA Control Panel → Manage 3D settings → Program Settings → select Forge
> Neo's `python.exe` → **CUDA - Sysmem Fallback Policy** → **Prefer No Sysmem
> Fallback**

This is a backstop, not a replacement — and the extension will never change
this setting for you. See
[NVIDIA's documentation](https://nvidia.custhelp.com/app/answers/detail/a_id/5490).

---

## How it works

| Piece | File | Role |
| --- | --- | --- |
| `VRAMGuardAbort` | `vram_guard/guard.py` | Dedicated exception. Raised before allocation; immediate control transfer. |
| `GuardDecision` | `vram_guard/guard.py` | Structured diagnostics for one check — every number in the message. |
| Guard wrapper | `vram_guard/guard.py` | `model_function_wrapper` installed on the UNet patcher, chaining anything already there. |
| Pre-CFG guard | `vram_guard/guard.py` | Optional earlier check via `sampler_pre_cfg_function`. |
| Per-task state | `vram_guard/state.py` | `threading.local`, so a trip can never leak into an unrelated task. |
| Task integration | `vram_guard/task_integration.py` | Adds a `VRAMGuardAbort` branch to `Task.work`; runs cleanup after unwind. |
| Compatibility | `vram_guard/compatibility.py` | Startup symbol sweep and per-pass processing-object checks. |
| Settings | `vram_guard/settings.py` | Settings-tab options and the hot-path settings snapshot. |
| Deep flush | `vram_guard/flush.py` | `deep_flush()` and `FlushReport`. Imports nothing from `guard.py`. |
| Leak analysis | `vram_guard/forensics.py` | Weak target capture, referrer traversal, ranking, supplementary evidence. |
| Attribution | `vram_guard/attribution.py` | Pure path→owner and node→location mapping. No Forge, Torch or filesystem. |
| Reporting | `vram_guard/reporting.py` | Redaction, Markdown/JSONL rendering, atomic writes, rotation. |
| Environment | `vram_guard/environment.py` | Fingerprint and extension inventory. |
| Entry point | `scripts/vram_guard.py` | Forge script; installs hooks in `process_before_every_sampling`; hosts the two action buttons. |

**Ordering matters.** Cleanup never runs inside the wrapper — unloading models
while the sampler is still on the stack is exactly what the design forbids. The
wrapper only records the decision and raises; `Task.work` unloads once the
exception has reached the task boundary, at most once per trip.

**Chaining, not clobbering.** Several built-in extensions (MultiDiffusion,
Spectrum, Radial) install a `model_function_wrapper` and overwrite whatever was
there. The guard chains whatever it finds, and `metadata.ini` asks Forge to load
it after those extensions so it ends up in front of the forward. Repeated
sampling passes never grow the chain: hooks carry a marker and install once per
patcher.

**No pinned patchers.** The wrapper resolves the model from the bound
`apply_model` Forge hands it, so it keeps working across checkpoint swaps
without holding a strong reference to an obsolete patcher.

### Deliberate deviations from the spec

1. **`VRAMGuardAbort` derives from `Exception`, not `RuntimeError`.** Forge's
   `memory_management.is_oom()` reads:

   ```python
   ACCELERATOR_ERROR = getattr(torch, "AcceleratorError", RuntimeError)
   ...
   if isinstance(e, ACCELERATOR_ERROR) or "out of memory" in str(e).lower():
       return True
   ```

   On any Torch build without `torch.AcceleratorError`, that makes *every*
   `RuntimeError` an OOM. The spec's illustrative `RuntimeError` base would have
   made a deliberate abort classifiable as an out-of-memory error the moment it
   reached Forge's generic handler. For the same reason the abort message never
   contains the phrase `is_oom()` string-matches on — both properties are pinned
   by tests.

2. **`backend.patcher.base.UnetPatcher` does not exist.** `UnetPatcher` lives in
   `backend.patcher.unet` and inherits `set_model_unet_function_wrapper` from
   `ModelPatcher` in `backend.patcher.base`. The compatibility check verifies
   both the definition site and the class the sampler actually uses.

3. **The flush reads its own settings snapshot.** The spec has `deep_flush()`
   take a `GuardSettings`. `GuardSettings` is rebuilt on *every sampling step*,
   so every field added to it costs a settings lookup per step forever. The ten
   flush and forensics options live on a separate `FlushSettings`, read at most
   once per flush, and the hot-path snapshot is unchanged.

4. **The action buttons live on a tab, not in the settings section.** The spec
   asks for them inside Settings → System → VRAM Guard. Forge exposes no
   supported way for an extension to add a *clickable* component to a settings
   section — `OptionInfo` builds value widgets, and the Actions block in
   `modules/ui_settings.py` is hardcoded — and the rule that Forge's own UI
   stays Forge's rules out patching it. The settings themselves are registered
   exactly where the spec asks; only the buttons moved.

5. **LoRA references are digests, not basenames.** The spec asks for the last N
   LoRA filenames, basename only. A basename is still a name the user chose, so
   the implementation records a short one-way digest instead. It preserves the
   only property the spec wanted from it — telling whether two reports ran the
   same stack — while writing no name at all.

6. **`self` is matched before `extension`, not after.** The spec's attribution
   table lists "path of this extension" last. This extension *lives* under
   `extensions/`, so any other order would file its own frames under `extension`
   and defeat the exclusion the spec requires two rules later.

7. **AT-14–AT-31 live in `tests/test_flush.py` and `tests/test_forensics.py`.**
   The spec says to extend `tests/test_guard.py`; at 990 lines it was already at
   the limit of what one file should hold. `run_tests.py` discovers all three,
   so `python run_tests.py` and `python run_tests.py <TestCase>` are unchanged.
   Two existing classes — `TestCleanupOrdering` and `TestReportedUserScenario` —
   now set `vram_guard_deep_flush=False` explicitly, because they assert the
   exact *legacy* call counts, which is what the spec wanted preserved. The
   deep-flush path at the same task boundary has its own tests.

### If the guard's own check fails

Default policy is **fail open**: the check is skipped, the generation proceeds
unprotected, and the console says so loudly (once per task, not once per step).
Enable **Strict mode** to fail closed and abort instead.

---

## Tests

```
python run_tests.py          # 179 tests, no GPU, no Forge, no dependencies
python run_tests.py -v
python run_tests.py TestDryRun
python run_tests.py test_flush
```

`tests/fakes.py` stands in for the slice of Forge and Torch the guard touches —
including a verbatim copy of Forge's `is_oom()` and `Task.work()`, so the tests
exercise the real interaction and not a friendlier version of it. It also
provides a recording stand-in for `gc`, so stage *ordering* can be asserted
directly, and a synthetic object graph — a fake "extension" module holding a
fake model — so attribution is tested without a GPU, without Forge and without a
real leak.

Coverage maps 1:1 onto the specification's acceptance tests:

| Test | Covers |
| --- | --- |
| AT-1 | Normal generation is untouched; arguments reach `apply_model` unchanged |
| AT-2 | Hard-floor abort, including the exclusive boundary |
| AT-3 | Estimate/headroom abort and the estimate multiplier |
| AT-4 | No unload while the sampling stack is live; unload after unwind; cleanup failure does not hide the message |
| AT-5 | A smaller generation runs immediately after an abort |
| AT-6 | Forge's `is_oom()` does not classify an abort as OOM; no CUDA sync or cache flush in the hot path |
| AT-7 | A pre-existing wrapper runs exactly once, in order, after the guard |
| AT-8 | Wrapper chain depth stays at 1 across passes; the patcher is not pinned |
| AT-9 | Dry-run logs all decision metrics and continues |
| AT-10 | `Task.work` patched once, restored cleanly, reload-safe |
| AT-11 | A missing symbol disables the extension |
| AT-12 | Real OOM still reports `OOM`; ordinary errors keep Forge's formatting |
| AT-13 | The reported 108.54 MB scenario, end to end, including message format |
| AT-14 | Stage order is exactly unload → collect → empty → collect → empty |
| AT-15 | The final `soft_empty_cache()` is strictly after the last `gc.collect()` — the regression test for Forge's inverted ordering |
| AT-16 | The GC loop stops early at zero, never exceeds the maximum, records every count |
| AT-17 | A failing stage is recorded; later stages still run |
| AT-18 | `deep_flush()` never raises — any stage, any combination, non-CUDA device, concurrent call, broken settings store |
| AT-19 | Residual above threshold invites forensics exactly once; below threshold, never |
| AT-20 | With deep flush off the call sequence is the legacy two calls; with it on, the deep sequence runs at the same boundary |
| AT-21 | A `LoadedModel` whose `is_dead()` is true is named in `dead_models_after` |
| AT-22 | The `FlushReport` holds no strong reference and contains only primitives |
| AT-23 | A model held from `extensions/foo/…` is attributed to extension `foo` |
| AT-24 | A model held from `backend/patcher/base.py` is attributed to the Forge backend, not an extension |
| AT-25 | Weakrefs, proxies, finalizers and weak containers are non-retaining; nothing retained means fragmentation, not a leak |
| AT-26 | Two owners at equal distance produce `inconclusive` and name no suspect |
| AT-27 | After `analyze()` returns, a weakref'd target is collectable with the report still alive |
| AT-28 | The analyzer's own module and frames never appear in its results |
| AT-29 | Depth, node-budget and time-budget limits each terminate the walk and set `truncated` |
| AT-30 | The path table on POSIX and Windows paths, including `extensions-builtin`, `site-packages`, and a Forge root containing the word "extensions" |
| AT-31 | Redaction removes home and Forge root; no prompt, seed, image or model filename appears; an unusable `logs/` degrades to console with one warning |
| AT-32 | The reported img2img → txt2img carry-over, end to end; a clean session reports nothing to clear |
| AT-33 | A reference the pass declares is never touched — active ImageStitch, an img2img input image, a txt2img first-pass image — and the answer does not change with ImageStitch's dispatch order |
| AT-34 | Clearing `ref_latents` always resets ImageStitch's encode cache, so the next stitch-enabled generation re-encodes instead of running with none |
| AT-35 | Encoded latents and the conditioning cache are dropped together, including the two `_hr_` caches Forge's own `clear_prompt_cache()` misses and the live pass's instance aliases |
| AT-36 | An unreadable declaration — no script runner, truncated args, a dict `script_args` — changes nothing that depends on it |
| AT-37 | A stuck `is_referencing` flag is reset, reported, and explained in the console line |
| AT-38 | The manual action clears every holder, releases the cache strictly after the collect, and does not unload models |
| AT-39 | Neither entry point raises — exploding holders, a failing release, a missing backend module — and no message contains the phrase `is_oom()` matches on |
| AT-40 | The `ReferenceReport` holds no strong reference to the latents it dropped and contains only primitives |

AT-2, AT-3 and AT-13 are also worth reproducing on real hardware: set the hard
floor above your card's actual free VRAM (e.g. 24000 MB) and start any
generation — the guard should trip before the first step advances. AT-15 is the
one change worth proposing upstream: reordering those two lines in
`unload_model_weights()` fixes the defect for every Forge Neo user, extension or
not.

---

## Limitations

- CUDA only. Non-CUDA devices pass straight through.
- Protects the diffusion forward. VAE decode, upscalers and third-party CUDA
  work are not covered.
- ControlNet allocates before the default hook — see the pre-CFG guard.
- An extension that loads *after* this one and overwrites
  `model_function_wrapper` without chaining will displace the guard for that
  pass; the guard re-installs itself in front of theirs on the next pass. Add
  its name to `After` in `metadata.ini` to fix the ordering permanently.
- "Flushing VRAM" means unloading Forge-managed models and releasing unused
  PyTorch cache blocks. It does not destroy the CUDA context, free another
  process's memory, or free live tensors a leaking extension is still holding.
  `nvidia-smi` will not read 0 MB afterwards.
- The deep flush reclaims what is reclaimable and measures the rest. It does not
  fix a leak, unload a third party's tensors, kill the process, or disable an
  extension.
- A leak report is **evidence, not a verdict**. It says "this file holds a
  reference", which may be entirely legitimate. It never asserts a bug in the
  named extension and never blames by reputation.
- Attribution is by source path. Code that holds a model from a C extension, a
  compiled callback or a thread with no Python frame can leave the analysis with
  nothing to name; the report says `inconclusive` rather than guessing.
- Unloading reference images clears the state Forge Neo carries between
  generations. It does not change *how* an edit model uses a reference you did
  declare, and it cannot help with an image that is genuinely still on screen.
- Like the other two buttons, **Unload reference images** acts the moment you
  press it. Pressing it *during* an edit-model generation drops the references
  out of the remaining sampling steps — it will not crash anything, but the
  image you get back will not be the one you asked for. Use it between
  generations, or use the setting, which only ever runs at a generation
  boundary.
- The automatic unload reads what a generation declares from ImageStitch's
  arguments. An extension that supplies reference images by some other route is
  invisible to it, and will be treated as declaring nothing — turn the setting
  off if you use one.
- Turning the automatic unload on while a conditioning cache built with a
  reference image is already warm leaves that one entry in place; the next
  generation to clear a holder also clears it. Press the button once after
  enabling the setting to skip the window entirely.
- The guard does not fix the underlying VRAM leak or unexpected retained
  allocation that put you in this state — that belongs in Forge Neo itself.
- It will not retry for you: no automatic resolution reduction, batch-size
  change, precision switch, or extension disabling. Aborting is the whole
  feature.
- It patches an internal Forge method (`Task.work`) because Forge exposes no
  public task-exception callback. Forge's backend APIs carry no stability
  guarantee; if a future revision breaks a check, the extension disables itself
  and says which symbol went missing.
