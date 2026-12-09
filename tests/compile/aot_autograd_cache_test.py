# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""AOTAutogradCache integration tests for the TPU backend.

The parent test (`ParentAotAutogradCacheTest`, run when `--test_mode` is unset)
spawns one isolated worker subprocess per simulated process start with the
cache environment it wants, and the worker (`AotAutogradCacheTest`, selected
via `--test_mode`) compiles with the TPU backend. See
`torch_tpu.tests.subprocess_test_utils` for the shared scaffolding.
"""

from collections.abc import Mapping, Sequence
import contextlib
import enum
import glob
import os
import shutil
from typing import NamedTuple
import uuid

from absl import flags
from absl.testing import absltest
import torch
from torch._dynamo.utils import counters
from torch_tpu._internal import compile as tpu_compile
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.utils import test_utils as utils
from torch_tpu._internal.distributed import multiprocessing
from tests import seed_test_utils
from tests import subprocess_test_utils


class TestMode(enum.Enum):
  """Enum for the different test modes."""

  FALLBACK = "fallback"
  MEDIUM = "medium"
  HIGHEST = "highest"
  ASYNC_HIGHEST_CONTEXT = "async_highest_context"
  HIGHEST_CONTEXT = "highest_context"
  COMPILER_OPTIONS_DEFAULT = "compiler_options_default"
  COMPILER_OPTIONS_O1 = "compiler_options_o1"
  ASYNC_COMPILER_OPTIONS_O1 = "async_compiler_options_o1"
  TRAIN_EXTERNAL_BACKWARD = "train_external_backward"
  BOUNDED_DYNAMIC = "bounded_dynamic"
  NON_DEFAULT_LAYOUT = "non_default_layout"


_PRECISION_MODES = frozenset({
    TestMode.MEDIUM,
    TestMode.HIGHEST,
    TestMode.ASYNC_HIGHEST_CONTEXT,
    TestMode.HIGHEST_CONTEXT,
})
_WARM_START_MODES = frozenset({
    TestMode.COMPILER_OPTIONS_DEFAULT,
    TestMode.COMPILER_OPTIONS_O1,
    TestMode.ASYNC_COMPILER_OPTIONS_O1,
    TestMode.TRAIN_EXTERNAL_BACKWARD,
    TestMode.BOUNDED_DYNAMIC,
    TestMode.NON_DEFAULT_LAYOUT,
})


# The --test_mode flag controls whether the process runs as the parent test
# (when None) or as a worker subprocess running a specific
# AotAutogradCacheTest mode (when set to FALLBACK).
_TEST_MODE = flags.DEFINE_enum_class(
    "test_mode", None, TestMode, "The test mode to run."
)


class AotAutogradCacheTest(seed_test_utils.RepeatableTest):
  """Tests that run only inside worker subprocesses with `--test_mode` set."""

  def setUp(self) -> None:
    # When running in the parent process, --test_mode is None. Skip these tests
    # so that only ParentAotAutogradCacheTest executes in the parent process.
    if _TEST_MODE.value != TestMode.FALLBACK:
      self.skipTest("test_mode flag not set to FALLBACK.")
    super().setUp()
    tt_testing.reset_eager_state()

  def test_fallback_key_entry_stays_in_memory(self) -> None:
    """Compiles without a torch AOTAutogradCache key, like vLLM does."""
    self.assertEqual(_TEST_MODE.value, TestMode.FALLBACK)
    # With torch's autograd cache disabled torch provides no cache key, so the
    # backend builds the bundled entry under its own `torchtpu_` fallback key.
    self.assertEqual(os.environ.get("TORCHINDUCTOR_AUTOGRAD_CACHE"), "0")
    model = torch.nn.Sequential(
        torch.nn.LayerNorm(64),
        torch.nn.Linear(64, 256),
        torch.nn.GELU(),
        torch.nn.Linear(256, 64),
    ).eval()
    x = torch.randn(4, 16, 64)
    expected = model(x)
    # float32 matmuls run as bfloat16 passes on TPU by default.
    torch.set_float32_matmul_precision("highest")
    device = torch.accelerator.current_accelerator()
    x = x.to(device)
    with torch.inference_mode():
      # Async compile offloads the AOTAutogradCache save to a background
      # thread; the warmup resolves the compilation and flushes those saves.
      compiled = tpu_compile.async_compile(model.to(device), [(x,)])
      out = compiled(x)
    utils.assert_close(out.cpu(), expected, rtol=1e-4, atol=1e-4)


# Under DEFAULT (bf16 math), squaring this matrix rounds the diagonal to 1.0.
# Under HIGHEST (f32 math), the diagonal keeps the bits below bf16 precision.
_EXPECTED_HIGHEST = 1.0 + 2**-7 + 2**-16


def _assert_expected_cache_lookup(
    test_case: seed_test_utils.RepeatableTest,
) -> None:
  # "hit" or "miss", set by the parent for this process start.
  lookup = os.environ["AOT_AUTOGRAD_CACHE_TEST_EXPECTED_LOOKUP"]
  test_case.assertEqual(counters["aot_autograd"][f"autograd_cache_{lookup}"], 1)


class _ProcessStart(NamedTuple):
  mode: TestMode
  lookup: str
  extra_env: Mapping[str, str] | None = None


class _ParentAotAutogradCacheBase(
    subprocess_test_utils.SubprocessTestMixin,
    seed_test_utils.MultiProcessRepeatableTest,
):
  """Shared parent harness running process starts against one cache dir."""

  def setUp(self) -> None:
    super().setUp()
    tt_testing.reset_eager_state()
    if _TEST_MODE.value is not None:
      self.skipTest("Skipping parent test in sub-test mode.")

  def _run_process_starts(self, starts: Sequence[_ProcessStart]) -> None:
    """Runs process starts on one shared AOTAutogradCache directory."""
    env_updates = {
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
        "TORCHINDUCTOR_CACHE_DIR": self.create_tempdir().full_path,
        "TORCH_TPU_TIER2_COMPILATION_CACHE": "disabled",
    }
    for start in starts:
      self.run_sub_test(
          start.mode,
          env_updates={
              **env_updates,
              **(start.extra_env or {}),
              "AOT_AUTOGRAD_CACHE_TEST_EXPECTED_LOOKUP": start.lookup,
          },
      )


class AotAutogradCachePrecisionTest(seed_test_utils.RepeatableTest):
  """Compiles one graph at the matmul precision named by `--test_mode`."""

  def setUp(self) -> None:
    if _TEST_MODE.value not in _PRECISION_MODES:
      self.skipTest("test_mode flag not set to a precision mode.")
    super().setUp()
    tt_testing.reset_eager_state()
    device = torch.accelerator.current_accelerator()
    self.a = torch.eye(256, device=device) * (1 + 2**-8)
    counters.clear()

  def _compile_at_precision(self) -> None:
    mode = _TEST_MODE.value
    assert mode is not None
    precision = mode.value
    expected = _EXPECTED_HIGHEST if precision == "highest" else 1.0
    saved = torch.get_float32_matmul_precision()
    try:
      torch.set_float32_matmul_precision(precision)
      with torch.inference_mode():
        actual = torch.compile(lambda a: a @ a)(self.a)[0, 0].item()
    finally:
      torch.set_float32_matmul_precision(saved)
    self.assertEqual(actual, expected)
    _assert_expected_cache_lookup(self)

  def test_medium_precision_program(self) -> None:
    self._compile_at_precision()

  def test_highest_precision_program(self) -> None:
    self._compile_at_precision()

  def test_async_highest_context_precision_program(self) -> None:
    # The worker thread inherits the calling thread's HIGHEST context and
    # caches the compiled program under HIGHEST precision.
    with torch.tpu.precision(torch.tpu.Precision.HIGHEST):
      compiled = tpu_compile.async_compile(lambda a: a @ a, [(self.a,)])
      actual = compiled(self.a)[0, 0].item()
    self.assertEqual(actual, _EXPECTED_HIGHEST)
    _assert_expected_cache_lookup(self)

  def test_highest_context_precision_program(self) -> None:
    # The same graph and grad mode as the async start, compiled synchronously.
    with torch.tpu.precision(torch.tpu.Precision.HIGHEST), torch.no_grad():
      compiled = torch.compile(
          lambda a: a @ a, backend="tpu", fullgraph=True, dynamic=False
      )
      actual = compiled(self.a)[0, 0].item()
    self.assertEqual(actual, _EXPECTED_HIGHEST)
    _assert_expected_cache_lookup(self)


class ParentAotAutogradCachePrecisionTest(_ParentAotAutogradCacheBase):
  """Process starts at different precisions share one AOTAutogradCache dir."""

  WORKER_TEST_METHOD_TEMPLATE = (
      "AotAutogradCachePrecisionTest.test_{mode.value}_precision_program"
  )

  def test_precision_is_part_of_the_cache_key(self) -> None:
    """A warm cache entry from one precision must not serve another."""
    # The highest start must miss the medium entry, and the second medium start
    # must still hit the first one.
    self._run_process_starts((
        _ProcessStart(TestMode.MEDIUM, "miss"),
        _ProcessStart(TestMode.HIGHEST, "miss"),
        _ProcessStart(TestMode.MEDIUM, "hit"),
    ))

  def test_async_compile_entry_keys_on_lowering_precision(self) -> None:
    """Async HIGHEST shares its cache entry with sync HIGHEST, not medium."""
    # The async start propagates HIGHEST to its worker, so a synchronous start
    # under HIGHEST hits the same entry while a medium start misses it.
    self._run_process_starts((
        _ProcessStart(TestMode.ASYNC_HIGHEST_CONTEXT, "miss"),
        _ProcessStart(TestMode.HIGHEST_CONTEXT, "hit"),
        _ProcessStart(TestMode.MEDIUM, "miss"),
    ))


class ParentAotAutogradCacheTest(
    subprocess_test_utils.SubprocessTestMixin,
    seed_test_utils.MultiProcessRepeatableTest,
):
  """Spawns isolated worker subprocesses, one per simulated process start."""

  WORKER_TEST_METHOD_TEMPLATE = (
      "AotAutogradCacheTest.test_{mode.value}_key_entry_stays_in_memory"
  )

  def setUp(self) -> None:
    super().setUp()
    tt_testing.reset_eager_state()
    # In worker subprocesses (--test_mode is set), skip the parent test so only
    # the target AotAutogradCacheTest method is executed.
    if _TEST_MODE.value is not None:
      self.skipTest("Skipping parent test in sub-test mode.")

  def _create_tier2_cache_name(self) -> str:
    """Returns a Tier-2 compilation cache name that no other process uses."""
    name = f"aot_autograd_cache_test_{uuid.uuid4().hex}"
    self.addCleanup(
        shutil.rmtree,
        os.path.join("/dev/shm/torch_tpu_cache", name),
        ignore_errors=True,
    )
    return name

  def test_fallback_entries_not_persisted_across_process_starts(self) -> None:
    """Two process starts sharing a cache dir leave no `torchtpu_` entries."""
    cache_dir = self.create_tempdir().full_path
    env_updates = {
        # No torch AOTAutogradCache key: the backend uses its `torchtpu_` key.
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
        "TORCHINDUCTOR_CACHE_DIR": cache_dir,
        "TORCH_TPU_TIER2_COMPILATION_CACHE": self._create_tier2_cache_name(),
    }
    # google-pytorch/torch_tpu#4892: every process start used to add one unread
    # `aotautograd/torchtpu_*/<hash>` file per compile (torch never looks the key
    # up and the file name hashes a per-start timestamp), so a shared cache dir
    # grew without bound. Asserting after both children exited also rules out a
    # race with their background cache saves.
    for _ in range(2):
      self.run_sub_test(TestMode.FALLBACK, env_updates=env_updates)
    self.assertEmpty(
        glob.glob(os.path.join(cache_dir, "aotautograd", "*", "*"))
    )


class AotAutogradCacheWarmStartWorkerTest(seed_test_utils.RepeatableTest):
  """Worker tests exercising AOTAutogradCache across isolated process starts."""

  def setUp(self) -> None:
    if _TEST_MODE.value not in _WARM_START_MODES:
      self.skipTest("test_mode flag not set to a warm-start mode.")
    super().setUp()
    tt_testing.reset_eager_state()
    counters.clear()

  def _run_compiler_options_program(
      self, opt_level: str | None, *, async_compile: bool = False
  ) -> None:
    def fn(x: torch.Tensor) -> torch.Tensor:
      return torch.tanh(x * 2.0 + 5.0) + x

    x = torch.ones(64, 64, device="tpu")
    expected = fn(x.cpu())
    if opt_level is not None:
      ctx = torch.tpu.compiler.custom_compiler_options(
          {"xla_optimization_level": opt_level}
      )
    else:
      ctx = contextlib.nullcontext()
    with ctx, torch.inference_mode():
      if async_compile:
        compiled = tpu_compile.async_compile(fn, [(x,)], no_grad=False)
      else:
        compiled = torch.compile(
            fn, backend="tpu", fullgraph=True, dynamic=False
        )
      actual = compiled(x)
    utils.assert_close(actual.cpu(), expected)
    _assert_expected_cache_lookup(self)

  def test_compiler_options_default(self) -> None:
    self._run_compiler_options_program(None)

  def test_compiler_options_o1(self) -> None:
    self._run_compiler_options_program("O1")

  def test_async_compiler_options_o1(self) -> None:
    self._run_compiler_options_program("O1", async_compile=True)

  def test_train_external_backward(self) -> None:
    torch.manual_seed(0)
    eager_model = torch.nn.Sequential(
        torch.nn.Linear(32, 32),
        torch.nn.Tanh(),
        torch.nn.Linear(32, 1),
    ).to("tpu")
    torch.manual_seed(0)
    comp_model = torch.nn.Sequential(
        torch.nn.Linear(32, 32),
        torch.nn.Tanh(),
        torch.nn.Linear(32, 1),
    ).to("tpu")
    x = torch.ones(8, 32, device="tpu")

    eager_loss = eager_model(x).sum()
    eager_loss.backward()

    compiled = torch.compile(
        comp_model, backend="tpu", fullgraph=True, dynamic=False
    )
    comp_loss = compiled(x).sum()
    comp_loss.backward()

    utils.assert_close(comp_loss.detach().cpu(), eager_loss.detach().cpu())
    for p_eager, p_comp in zip(
        eager_model.parameters(), comp_model.parameters(), strict=True
    ):
      utils.assert_close(p_comp.grad.cpu(), p_eager.grad.cpu())
    _assert_expected_cache_lookup(self)

  def test_bounded_dynamic(self) -> None:
    def fn(t: torch.Tensor) -> torch.Tensor:
      return torch.tanh(t * 2.0 + 5.0) + t

    compiled = torch.compile(fn, backend="tpu", fullgraph=True, dynamic=None)
    tokens = torch.ones(2, 64, device="tpu")
    torch._dynamo.mark_dynamic(tokens, 1, min=32, max=128)
    with torch.inference_mode():
      actual = compiled(tokens)
    utils.assert_close(actual.cpu(), fn(tokens.cpu()))
    _assert_expected_cache_lookup(self)

    # Verify a second dynamic length executes cleanly on the compiled program.
    tokens_alt = torch.ones(2, 96, device="tpu") * 2.0
    torch._dynamo.mark_dynamic(tokens_alt, 1, min=32, max=128)
    with torch.inference_mode():
      actual_alt = compiled(tokens_alt)
    utils.assert_close(actual_alt.cpu(), fn(tokens_alt.cpu()))

  def test_non_default_layout(self) -> None:
    def fn(x: torch.Tensor) -> torch.Tensor:
      return x * 2.0 + 1.0

    t = torch.arange(128 * 128, dtype=torch.float32).reshape(128, 128) / 1000.0
    layout = torch.tpu.TpuLayout(minor_to_major=[0, 1], tiles=[[8, 128]])
    with torch.tpu.LayoutContext(layout):
      x = t.to("tpu")
    with torch.inference_mode():
      actual = torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)(
          x
      )
    utils.assert_close(actual.cpu(), fn(t))
    _assert_expected_cache_lookup(self)


class ParentAotAutogradCacheWarmStartTest(_ParentAotAutogradCacheBase):
  """Spawns isolated process starts sharing one AOTAutogradCache directory."""

  WORKER_TEST_METHOD_TEMPLATE = (
      "AotAutogradCacheWarmStartWorkerTest.test_{mode.value}"
  )

  def test_compiler_options_are_part_of_the_cache_key(self) -> None:
    self._run_process_starts((
        _ProcessStart(TestMode.COMPILER_OPTIONS_DEFAULT, "miss"),
        _ProcessStart(TestMode.COMPILER_OPTIONS_O1, "miss"),
        _ProcessStart(TestMode.COMPILER_OPTIONS_DEFAULT, "hit"),
    ))

  def test_internal_xla_options_env_is_part_of_the_cache_key(self) -> None:
    self._run_process_starts((
        _ProcessStart(TestMode.COMPILER_OPTIONS_DEFAULT, "miss"),
        _ProcessStart(
            TestMode.COMPILER_OPTIONS_DEFAULT,
            "miss",
            {"TORCH_TPU_INTERNAL_XLA_OPTIONS": "xla_optimization_level=O1"},
        ),
        _ProcessStart(TestMode.COMPILER_OPTIONS_DEFAULT, "hit"),
    ))

  def test_async_compile_compiler_options_key_matches_worker(self) -> None:
    # Async workers inherit custom_compiler_options, so sync O1 hits and sync
    # default misses the entry saved by async compile under O1.
    self._run_process_starts((
        _ProcessStart(TestMode.ASYNC_COMPILER_OPTIONS_O1, "miss"),
        _ProcessStart(TestMode.COMPILER_OPTIONS_O1, "hit"),
        _ProcessStart(TestMode.COMPILER_OPTIONS_DEFAULT, "miss"),
    ))

  # TODO(b/594846758): Remove once bundled autograd caching supports external
  # backward().
  @absltest.expectedFailure
  def test_compiled_forward_with_external_backward_hits_cache(self) -> None:
    self._run_process_starts((
        _ProcessStart(TestMode.TRAIN_EXTERNAL_BACKWARD, "miss"),
        _ProcessStart(TestMode.TRAIN_EXTERNAL_BACKWARD, "hit"),
    ))

  # TODO(b/594846761): Remove once DynamicExecutable is serializable and uses
  # AOTAutogradCache.
  @absltest.expectedFailure
  def test_bounded_dynamic_hits_cache_across_processes(self) -> None:
    self._run_process_starts((
        _ProcessStart(TestMode.BOUNDED_DYNAMIC, "miss"),
        _ProcessStart(TestMode.BOUNDED_DYNAMIC, "hit"),
    ))

  # TODO(b/594847175): Remove once input device layouts are folded into
  # AOTAutogradCache keys.
  @absltest.expectedFailure
  def test_non_default_layout_hits_cache_across_processes(self) -> None:
    self._run_process_starts((
        _ProcessStart(TestMode.NON_DEFAULT_LAYOUT, "miss"),
        _ProcessStart(TestMode.NON_DEFAULT_LAYOUT, "hit"),
    ))


if __name__ == "__main__":
  # Use multiprocessing.handle_test_main to ensure compatibility with
  # absltest in multi-process Google3 test environments.
  multiprocessing.handle_test_main(absltest.main)
