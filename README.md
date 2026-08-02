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
| Entry point | `scripts/vram_guard.py` | Forge script; installs hooks in `process_before_every_sampling`. |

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

### Two deliberate deviations from the spec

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

### If the guard's own check fails

Default policy is **fail open**: the check is skipped, the generation proceeds
unprotected, and the console says so loudly (once per task, not once per step).
Enable **Strict mode** to fail closed and abort instead.

---

## Tests

```
python run_tests.py          # 65 tests, no GPU, no Forge, no dependencies
python run_tests.py -v
python run_tests.py TestDryRun
```

`tests/fakes.py` stands in for the slice of Forge and Torch the guard touches —
including a verbatim copy of Forge's `is_oom()` and `Task.work()`, so the tests
exercise the real interaction and not a friendlier version of it.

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

AT-2, AT-3 and AT-13 are also worth reproducing on real hardware: set the hard
floor above your card's actual free VRAM (e.g. 24000 MB) and start any
generation — the guard should trip before the first step advances.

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
- The guard does not fix the underlying VRAM leak or unexpected retained
  allocation that put you in this state — that belongs in Forge Neo itself.
- It will not retry for you: no automatic resolution reduction, batch-size
  change, precision switch, or extension disabling. Aborting is the whole
  feature.
- It patches an internal Forge method (`Task.work`) because Forge exposes no
  public task-exception callback. Forge's backend APIs carry no stability
  guarantee; if a future revision breaks a check, the extension disables itself
  and says which symbol went missing.
