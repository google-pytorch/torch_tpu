---
name: tt-add-precompiled-kernels
description: >-
  Adds precompiled unbounded dynamic kernels to TorchTPU: Mosaic kernels written
  in Kiln that the compilation cache loads on an eager cache miss instead of
  compiling a static kernel per shape. Covers the kernel and its buffer
  contract, adding missing Pallas features to Kiln, the canonical storage key,
  kernel ids, compatibility predicate and builder, registration, end-to-end tests
  (dynamic_ops_test.py and @also_run_static in ops_test.py), C++ unit tests
  only for what end-to-end tests can't cover, and retiring
  the dynamic_ops_test.py cases once the op is fully implemented. Use when
  adding, extending or testing a kernel in
  csrc/experimental/precompiled_kernels/, like the nonzero kernels. Don't use
  for bounded dynamism in op lowerings (use tt-support-dynamism) or for an op's
  ATen kernel and StableHLO lowering (use tt-implement-ops).
---

# Adding Precompiled Kernels

Precompiled unbounded dynamic kernels are Mosaic kernels, written in Kiln, whose
executables accept unbounded dimension sizes: on an eager compilation cache
miss, the cache loads a compatible registered kernel instead of compiling the
traced graph for the new shape. This skill adds one end to end, with the nonzero
kernels as the worked example. All paths are relative to the TorchTPU root, the
directory that holds `csrc/` and `tests/`.

## How a Kernel Is Found

*   On an eager compilation cache miss, `Traversal::Compile`
    (`csrc/eager/traversal.cc`) passes `UnboundedDynamicOpInfo` (`op_name` and
    `op_param_cache_keys`) to `CompilationCache::GetOrCompile` only when
    `UnboundedKernelPolicy::kAllow` is set, there is no device assignment or
    pinned-host buffer, `core_pinning_mode_` is `CorePinningMode::kUnpinned`,
    there are no top-level or op-level donated inputs,
    `execution_order_.size() == 1` (`IsSimpleNodeTraversal`), and the op's
    inputs match the traversal's arguments positionally 1:1.
*   `CompilationCache` skips bounded-dynamic shapes
    (`on_device_shape_is_dynamic()` or non-empty `dynamic_dimensions()`) and
    queries `UnboundedDynamicKernelRegistry::FindUnboundedDynamicKernel`
    (`csrc/common/unbounded_dynamic_kernel_registry.h`) with an
    `UnboundedDynamicKernelRequest` (`op_name`, `input_shapes`, `output_shapes`,
    and `op_param_cache_keys`). The registry stores at most one
    `KernelBuilderRegistration` per `OpName`. If one is registered for
    `request.op_name` and its `is_compatible(request)` returns `true`, it calls
    `builder(request)` to produce an `UnboundedDynamicKernel` (canonical storage
    `key`, `build` callback, lazy `make_metadata` factory invoked only on a
    tier-1 miss, and `enabled_by_default`). Multiple variants can share one
    executable by returning the same canonical storage `key` from `builder`.
    torch.compile never uses these kernels.
*   So a kernel only serves eligible single-op eager graphs. If eager execution
    fuses the op with neighboring ops (making `execution_order_.size() > 1`),
    `unbounded_dynamic_op_info` is not populated and a static kernel is
    compiled.
*   Kernels in the registry are marked as either `enabled_by_default=true` or
    `enabled_by_default=false`.
    `TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS`, read once per process,
    selects the kernels: `default` (or unset) loads those with
    `enabled_by_default=true`, `all` also loads the `enabled_by_default=false`
    ones, and `none` loads none.

## Reference Implementation: nonzero

*   Kernels, compatibility, storage keys and metadata:
    `csrc/experimental/precompiled_kernels/nonzero_indices.{h,cc}`.
*   Registration: `kernel_registration.cc` and `BUILD` in the same directory.
*   Compatibility unit test: `nonzero_indices_test.cc`, also there.
*   The ATen kernel whose `OpName`, op params and shapes `is_compatible` checks:
    `csrc/ops/nonzero/nonzero_aten_kernels.cc`.
*   End-to-end tests: `tests/dynamic_ops_test.py`, and `test_nonzero` in
    `tests/ops_test.py`.
*   Kiln: `csrc/internal/mosaic/kiln/kiln.h` maps its concepts to Pallas,
    `lib/pipeline.h` declares `EmitPipeline`, and `kiln_test.cc` and
    `kiln_e2e_test.cc` hold small kernels.
*   A kernel that shares one executable across op param values:
    `csrc/experimental/precompiled_kernels/sort/sort.{h,cc}`, whose single
    `OpName::kSortValuesStable` registration accepts both stable and unstable
    sorts and returns the same storage key.

nonzero is not fully implemented (step 7): its kernels serve F32 inputs of rank
1 to 8 in their default layouts, and other inputs fall back to static kernels.

## Workflow

Kiln features that the kernel needs go in a parent commit (step 2), and steps
1–7 make the kernel commit.

### 1. Scope the Kernel

Decide, and document in the header, before writing code:

*   **The ops it serves**: for each ATen overload, its `OpName` (e.g.
    `nonzero.out` records `kNonzeroOut`, not `kNonzero`), plus the supported
    ranks, dtypes and op param values. Each `OpName` gets one
    `KernelBuilderRegistration`, so its `is_compatible` and `builder` cover all
    supported variants of that `OpName`. Each distinct compiled executable needs
    its own canonical storage key.
*   **The buffer contract**: the on-device layout of every input and output, any
    physical view of the outputs, and the arithmetic bounds the caller checks
    (see `nonzero_indices.h`). XLA's default layouts can depend on sizes: the
    tile of a 1-D F32 array is N rounded up to a power of two in [128, 1024],
    and S64[K,D] switches to a row-major layout when K <= D rounded up to a
    power of two.
*   **What stays static**: inputs outside the contract (other layouts, sizes or
    dtypes) fall back to static kernels. They become the not-served cases of
    step 5.

### 2. Write the Kernel in Kiln

Add `csrc/experimental/precompiled_kernels/{kernel}.{h,cc}` (e.g.
`nonzero_indices`), following `nonzero_indices.cc`:

*   **Kernel**: `kiln::CreateKernel` with `kiln::InSpec::Hbm` and
    `kiln::OutSpec::Hbm` specs of `kiln::kDynamic` dimensions
    (`BuildNonzeroIndices`). The C++ runs once, at build time: `kiln::Scalar`
    and `kiln::Tile` are device values, `kiln::For` and `kiln::If` emit device
    control flow, and C++ loops unroll. Stream HBM operands through VMEM with
    `kiln::EmitPipeline`.
*   **Parameters**: the payloads as unbounded-dynamic shapes with the contract's
    tiled layouts (`MakeUnbounded`), then, for each dynamic payload, an
    S32[rank] shape with layout `{0:T(128)}` that receives its runtime
    dimensions (`NonzeroParameters`).
*   **Outputs**: `Execute` allocates the outputs whose size the host knows (e.g.
    nonzero's K) and donates them: list them in `donated_output_params` and
    alias the kernel's result to them. Mosaic has no S64 memrefs, so write int64
    outputs through an S32 view: `physical_shape_fn` maps the logical shape to
    the view, and `output_transform` bitcasts the result back
    (`DestinationPhysicalShape` and `BitcastToLogicalIndices`).
*   **Metadata**: `Make{Op}DynamicMetadata()` returns the kernel's
    `UnboundedDynamicExecutionMetadata` (`csrc/common/compilation.h`): the
    parameter of each logical input, the donated outputs, the metadata parameter
    of each dynamic payload (`metadata_params`), the parameter shapes, and the
    output transform (`is_compatible` lives on `KernelBuilderRegistration`, not
    here). Its `physical_shape_fn` and `output_transform` hooks are plain
    function pointers cached with the executable, so pass per-kernel constants
    as template parameters, not captures. Return the metadata lazily from
    `UnboundedDynamicKernel::make_metadata`, which runs synchronously under
    `CompilationCache`'s mutex only on a tier-1 miss and must capture
    specialization parameters by value.
*   **Build function**: build the `kiln::Kernel` and compile it with
    `CompileMosaicKernel` (`kernel_utils.h`), as `BuildNonzeroIndicesExecutable`
    does. It serializes the kernel, wraps it with `BuildMosaicCustomCall`
    (`mosaic_custom_call.h`; `operand_to_metadata` maps each operand to its
    metadata parameter, -1 for none, and `aliased_parameter` names the donated
    output's parameter), sets `set_run_backend_only(true)` so that no HLO pass
    rewrites the custom call, sets the result layout and `argument_layouts`, and
    compiles with `client.CompileAndLoad`, wrapped in `WrapXlaError`.
*   **Header**: exposes only `Get{Op}UnboundedDynamicKernel()`, returning one
    `KernelBuilderRegistration` (for a single `OpName`, like nonzero, sort, or
    matmul), or `Get{Op}UnboundedDynamicKernels()`, returning a
    `std::vector<KernelBuilderRegistration>` (for multiple `OpName`s, like
    unique), and documents each kernel's buffer contract. Each
    `KernelBuilderRegistration` pairs an `op_name` with its `is_compatible`
    predicate and `builder` callback (step 3).

**Missing Kiln features**: Kiln mirrors Pallas TPU (see the concept map in
`kiln.h`). If the kernel needs something that Pallas TPU has but Kiln lacks
(e.g. a primitive, a DMA or control-flow form, or a memory space), don't work
around the gap in the kernel, e.g. by emulating it with other ops or emitting
MLIR directly. Add it to Kiln in a parent commit of the kernel commit, so that
it is reviewed and lands on its own, then write the kernel with it:

1.  Mirror the Pallas API and its semantics, and lower it to the Mosaic ops that
    Pallas emits (JAX's
    [`jax/_src/pallas/mosaic/lowering.py`](https://github.com/jax-ml/jax/blob/main/jax/_src/pallas/mosaic/lowering.py)
    and `primitives.py`).
2.  Put core concepts in `core/` and higher-level helpers, like `EmitPipeline`,
    in `lib/`. Keep MLIR out of Kiln's public headers, which `kiln_test.cc`
    checks. Export new headers from `kiln.h` and its `:kiln` target, and add the
    Pallas mapping to the concept map.
3.  Test the emitted MLIR with FileCheck in `kiln_test.cc`, and the results on a
    TPU in `kiln_e2e_test.cc`.

### 3. Split Keys, Ids and Compatibility

`UnboundedDynamicKernelRegistry` looks up a registration by `request.op_name`,
validates it with `is_compatible(request)`, and builds an
`UnboundedDynamicKernel` with `builder(request)`. Both callbacks run
synchronously under `CompilationCache`'s mutex, so they must be thread-safe,
lightweight, non-blocking, and never call back into `CompilationCache`. Each
built kernel is identified by its canonical storage `key`,
`MakeUnboundedDynamicKernelCacheKey(extentless_key, id)` (`kernel_utils.h`),
which names its executable in tier-1 (`unbounded_dynamic_cache_`), tier-2 and
tier-3 caches (it is not used for registry lookup). Split responsibilities
across these three:

*   **Canonical storage key** (the `ExtentlessKey` argument): computed lazily in
    `builder` as a stable fingerprint of the specialization fields that
    distinguish executables, e.g.
    `ExtentlessKey(FingerprintCat(OpName::kNonzero, dtype, rank))` in
    `nonzero_indices.cc` or
    `ExtentlessKey(Fingerprint(OpName::kSortValuesStable))` in `sort.cc`. Do not
    build a dummy `GraphSignature` at registration time, and do not use
    `absl::Hash` or raw enum integers: tier-2/3 caches persist this key across
    processes and builds (salted only with `kTorchTpuBinaryVersion` and the PJRT
    version).
*   **`is_compatible`** (`UnboundedDynamicCompatibilityFn`): because the
    registry only matches `request.op_name`,
    `is_compatible(const UnboundedDynamicKernelRequest&)` **must** validate
    everything else — operand counts, ranks, dtypes, `op_param_cache_keys`
    (treating `nullptr` as empty; see `IsUnaryRequestWithoutOpParams` in
    `kernel_utils.h`, or cached
    `static const absl::NoDestructor<OpParamCacheKeys>` constants in `sort.cc`
    and `matmul.cc`), arithmetic bounds, runtime prerequisites, and on-device
    layouts (compared with the buffer contract by `HasDeviceLayouts` in
    `kernel_utils.h`, which resolves them with `ResolveXlaLayouts`).
    `CompilationCache` excludes bounded-dynamic shapes before calling the
    registry.
*   **Kernel id** (the `id_key`): tells apart kernels that share the same
    storage `ExtentlessKey`, so name each id after the property outside that
    fingerprint that its kernel requires or selects, never after rank, dtype or
    op params. For example, `kNonzeroKGreaterThan2` names the 2-D kernel's K > 2
    requirement, and `kNonzeroInputMinorTile1024` to `kNonzeroInputMinorTile128`
    name the kernels' input tiles. Declare the ids in an
    `enum class {Op}KernelId : int` with explicit non-negative values
    (`MakeUnboundedDynamicKernelCacheKey` rejects negative values). They are
    persisted in tier-2 cache entry names, so never reuse or renumber them; -1
    is reserved for keys that don't identify a kernel.

Only one `KernelBuilderRegistration` may be registered per `OpName`; there is no
registration-order scan. When an `OpName` has multiple kernel variants (like
nonzero's 1-D tiles), `is_compatible` checks that a variant accepts the request
and `builder` selects the matching variant, returning non-null `build` and
`make_metadata` callbacks that capture specialization parameters by value
(`builder` may return `std::nullopt` only defensively if building cannot
complete, and `build` runs later on the compilation thread pool outside the
cache mutex).

When one kernel serves multiple variants of an `OpName`, e.g. a stable sort
kernel that serves both `torch.sort(x)` and `torch.sort(x, stable=True)`, accept
all of them in `is_compatible` and return the same canonical storage `key` from
`builder` so that it compiles once and they share its executable (to share
across distinct `OpName`s, register one `KernelBuilderRegistration` per `OpName`
returning the same `key`). When merging existing kernels this way, keep the
`key` of one of them, so that its persisted cache entries stay valid, and retire
the other ids with a comment in the enum.

### 4. Register

*   **BUILD**: add a `torch_tpu_cc_library` for `{kernel}` to
    `csrc/experimental/precompiled_kernels/BUILD` (or to a subpackage's `BUILD`,
    like `sort/`), and make it a dep of `:kernel_registration`, which
    `csrc/eager:tpu_aten_kernels` already links in (`alwayslink`).
*   **Registration**: in `kernel_registration.cc`, add
    `TT_REGISTER_DYNAMIC_KERNEL(Get{Op}UnboundedDynamicKernel());` for a single
    `OpName`, or
    `TT_REGISTER_DYNAMIC_KERNELS(Get{Op}UnboundedDynamicKernels());` for a
    `std::vector<KernelBuilderRegistration>`. The argument runs during static
    initialization, so it must not read flags, the environment or other
    registries. Registering two builders for the same `OpName` (or a null
    `is_compatible` or `builder`) crashes at startup.
*   **`enabled_by_default`**: `true` only if the op's static path compiles once
    per data-dependent output shape, as nonzero's does per K. Otherwise, leave
    the kernel opt-in (`false`, loaded with `all`) until benchmarks show that it
    beats the static kernels.
*   **C++ unit tests, only for what end-to-end tests can't cover**: steps 5 and
    6 test the kernel through the path that users hit (key, registration,
    compatibility and execution), so don't repeat that in C++. Add a C++ unit
    test, like nonzero's parameterized `IsCompatible` test in
    `nonzero_indices_test.cc`, only for behavior that no end-to-end test can
    reach, e.g. custom layouts set with `Shape::set_layout`, and limit it to
    that behavior. Make it a `torch_tpu_cc_test` named `{kernel}_test`, with the
    same `BUILD` attributes as `nonzero_indices_test` (e.g. its TPU tag).

### 5. Test End to End in `tests/dynamic_ops_test.py`

Add, next to existing helpers:

*   **Cases**: a helper (e.g. `_{op}_case`) that builds deterministic inputs,
    and the `_{OP}_SERVED_CASES` and `_{OP}_NOT_SERVED_CASES` tuples of
    `(name, input, ...)` cases. Comment each group of cases with the kernel edge
    it covers: each kernel id, tile and scratch-window boundaries, masked tails,
    the smallest and largest sizes, and for not-served cases, each reason
    (layout, dtype, rank, sizes outside the contract).
*   **`test_{op}_served`**: run the op once on an input of the same shape that
    the same kernel serves, to load the kernel and any static graph the op also
    needs (nonzero's count graph). Then call
    `self.run_and_check_cache(op, *inputs, served=True)`, which compares the
    result with the CPU's, checks that the inputs are unmodified, and expects 1
    dynamic hit and 0 compilations. Pin the buffer contract by asserting
    `torch.tpu.get_device_layout_if_materialized` of the inputs and the result.
*   **`test_{op}_not_served`**: call `torch.tpu._clear_cache()`, warm up only
    the other graphs, then call `run_and_check_cache` with `served=False` and
    the expected number of static compilations.
*   **Warm-up inputs**: create them on the CPU and copy them to the TPU, since a
    TPU factory op could fuse into the op's graph, making it a multi-op graph
    that bypasses the registry.
*   **Mode**: the `dynamic_ops_test` target in `tests/BUILD` runs in the `all`
    mode so all dynamic kernels can be run.

### 6. Mark the Op's Test in `tests/ops_test.py`

*   If the added kernel runs by default, decorate `test_{op}` with
    `@also_run_static`, above any `@category`, as on `test_nonzero`. The default
    targets run the op's OpInfo samples on its enabled kernels wherever they are
    compatible. `ops_test_static` sets the mode to `none` and runs only the
    marked tests, on static kernels, asserting that no lookup was served
    dynamically, so the static lowering stays covered.
*   If the op has no `test_{op}` yet, add one first, following the
    `tt-write-tests` skill.
*   Raise the `shard_count` of `ops_test_static` in `tests/BUILD` if the target
    nears its timeout.

### 7. Check Whether the Op Is Fully Implemented

The op is fully implemented when its kernels serve every input that `test_{op}`
runs in eager mode, so that `_{OP}_NOT_SERVED_CASES` would only hold inputs that
compile nothing (e.g. nonzero with K = 0, which skips the index graph). Check:

*   every dtype that `test_{op}` doesn't exclude, and every rank;
*   every variant it checks: functional, `out=` (`check_out_variant`) and
    in-place, each with its own `OpName`;
*   the default layouts at every size, including the sizes where they change;
*   every output size, including the edge cases.

If the op is fully implemented, delete its case helper, case tuples and tests
from `tests/dynamic_ops_test.py`: from then on, `test_{op}` in
`tests/ops_test.py` covers the kernels on all its samples, and `ops_test_static`
covers the static path. If no op is left in `dynamic_ops_test.py`, delete it and
its target. Otherwise, keep the cases.

## Verification

Build and test as `AGENTS.md` describes, one command at a time.
`torch_tpu_py_test` targets with `run_on_accelerators` only exist as per-TPU
variants (e.g. `dynamic_ops_test_tpu-v5lite` on GitHub).

*   Kiln parent commit: `kiln_test` and `kiln_e2e_test` in
    `csrc/internal/mosaic/kiln/BUILD`.
*   Steps 2–4: `{kernel}` and `:kernel_registration` in
    `csrc/experimental/precompiled_kernels/BUILD`, and `{kernel}_test` if you
    added one.
*   Steps 5 and 7: `dynamic_ops_test` in `tests/BUILD`.
*   Steps 6 and 7, with `--test_filter=test_{op}`: the `tests/BUILD` target that
    runs `test_{op}` in CI (`ops_test`, or the op's category target, e.g.
    `nonzero_ops_test`) and `ops_test_static`.
