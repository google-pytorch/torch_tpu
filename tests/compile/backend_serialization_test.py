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

# pylint: disable=g-unsafe-pickle-load

import copy
import gc
import glob
import importlib.metadata
import os
import pickle
import random
import tempfile
from unittest import mock

from absl.testing import absltest
import torch
from torch._dynamo.backends import registry
from torch._dynamo.functional_export import dynamo_graph_capture_for_export
from torch._dynamo.utils import counters
from torch._functorch import config as functorch_config
from torch._functorch._aot_autograd.aot_autograd_result import (
    deserialize_bundled_cache_entry,
)
from torch._inductor.runtime.cache_dir_utils import temporary_cache_dir
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.compile import _backend
from torch_tpu._internal.compile import compiler
from torch_tpu._internal.compile import torch_tpu_compiled_executable as tce
from torch_tpu._internal.utils import test_utils as utils
from tests import seed_test_utils


class BackendSerializationTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    tt_testing.reset_eager_state()
    # Set a fixed random seed to avoid flakes.
    random.seed(42)
    torch.manual_seed(42)

  def check_serialization(self, f, inputs):
    inputs_tpu = _backend.to_device(inputs, torch.device("tpu"))
    gm = dynamo_graph_capture_for_export(f)(*inputs_tpu)

    backend = _backend.TpuBackend()
    compiled_fn = backend(gm, inputs_tpu)

    result = compiled_fn(*inputs_tpu)
    result = _backend.to_device(result, "cpu")
    utils.assert_close(result[0], inputs[0] + inputs[1])
    utils.assert_close(result[1], inputs[0] * inputs[1])

    entry = compiled_fn.serialize()
    self.assertIsNotNone(entry)
    pickled = pickle.dumps(entry)
    restored_entry = pickle.loads(pickled)

    restored_fn = deserialize_bundled_cache_entry(restored_entry)
    self.assertTrue(callable(restored_fn))

    restored_result = restored_fn(*inputs_tpu)
    restored_result = _backend.to_device(restored_result, "cpu")
    utils.assert_close(restored_result[0], inputs[0] + inputs[1])
    utils.assert_close(restored_result[1], inputs[0] * inputs[1])

  def test_simple(self):
    def simple(x, y):
      return x + y, x * y

    inputs = [torch.randn(4, 4), torch.randn(4, 4)]
    self.check_serialization(simple, inputs)

  def _compile_simple_with_registered_backend(self):
    torch._dynamo.reset()
    counters.clear()

    def simple(x, y):
      return x + y, x * y

    x = torch.randn(4, 4).to(torch.device("tpu"))
    y = torch.randn(4, 4).to(torch.device("tpu"))
    compiled_fn = torch.compile(
        simple,
        backend="tpu",
        fullgraph=True,
        dynamic=False,
    )
    result = compiled_fn(x, y)
    result = _backend.to_device(result, "cpu")
    utils.assert_close(result[0], x.cpu() + y.cpu())
    utils.assert_close(result[1], x.cpu() * y.cpu())

    return dict(counters["aot_autograd"])

  def test_registered_backend_uses_aot_autograd_cache(self):
    self.assertIsNotNone(registry.lookup_backend("tpu"))

    with tempfile.TemporaryDirectory() as cache_dir:
      with temporary_cache_dir(cache_dir):
        first_run = self._compile_simple_with_registered_backend()
        self.assertEqual(first_run.get("autograd_cache_miss"), 1)
        self.assertEqual(first_run.get("autograd_cache_saved"), 1)

        second_run = self._compile_simple_with_registered_backend()
        self.assertEqual(second_run.get("autograd_cache_hit"), 1)

  def test_float4_e2m1fn_x2_uses_aot_autograd_cache(self):
    # Packed shape [100, 64] corresponds to unpacked XLA shape [100, 128];
    # without unpacking in PyGetDefaultLayout, this default-layout FP4 input is
    # misclassified as non-default and AOTAutogradCache is disabled.
    def add_one_bytes(x):
      return x.view(torch.uint8) + 1

    def run_once():
      torch._dynamo.reset()
      counters.clear()
      fp4_x = (
          torch.zeros(100, 64, dtype=torch.uint8)
          .view(torch.float4_e2m1fn_x2)
          .to(torch.device("tpu"))
      )
      compiled_fn = torch.compile(
          add_one_bytes,
          backend="tpu",
          fullgraph=True,
          dynamic=False,
      )
      result = compiled_fn(fp4_x).cpu()
      utils.assert_close(result, torch.ones(100, 64, dtype=torch.uint8))
      return dict(counters["aot_autograd"])

    with tempfile.TemporaryDirectory() as cache_dir:
      with temporary_cache_dir(cache_dir):
        first_run = run_once()
        self.assertEqual(first_run.get("autograd_cache_miss"), 1)
        self.assertEqual(first_run.get("autograd_cache_saved"), 1)

        second_run = run_once()
        self.assertEqual(second_run.get("autograd_cache_hit"), 1)

  def test_fallback_key_entry_stays_in_memory(self):
    # With no torch cache key (autograd cache disabled) the backend builds the
    # bundled entry under its own `torchtpu_` key, which torch never looks up:
    # `.serialize()` must still round-trip and nothing may be written to the
    # local AOTAutogradCache (google-pytorch/torch_tpu#4892).
    def simple(x, y):
      return x + y, x * y

    inputs = [torch.randn(4, 4), torch.randn(4, 4)]
    with tempfile.TemporaryDirectory() as cache_dir:
      with temporary_cache_dir(cache_dir), functorch_config.patch(
          enable_autograd_cache=False
      ):
        self.check_serialization(simple, inputs)
      self.assertEmpty(
          glob.glob(os.path.join(cache_dir, "aotautograd", "*", "*"))
      )

  def test_int_scalar_input(self):
    def simple(x, y):
      return x + y, x * y

    inputs = [torch.randn(4, 4), 4]
    self.check_serialization(simple, inputs)

  def test_input_mutation(self):
    def inplace_update(x, cache):
      cache.add_(x.sum())
      return (cache + 0,)

    inputs_tpu = _backend.to_device(
        [torch.randn(4, 4), torch.zeros(8, 8)], torch.device("tpu")
    )
    gm = dynamo_graph_capture_for_export(inplace_update)(*inputs_tpu)

    backend = _backend.TpuBackend()
    compiled_fn = backend(gm, inputs_tpu)

    x = torch.randn(4, 4).to(torch.device("tpu"))
    cache = torch.zeros(8, 8).to(torch.device("tpu"))
    result = compiled_fn(x, cache)
    result_cpu = _backend.to_device(result, "cpu")
    expected = x.cpu().sum().item()
    utils.assert_close(result_cpu[0], torch.full((8, 8), expected))

    entry = compiled_fn.serialize()
    self.assertIsNotNone(entry)
    restored_fn = deserialize_bundled_cache_entry(
        pickle.loads(pickle.dumps(entry))
    )

    cache2 = torch.zeros(8, 8).to(torch.device("tpu"))
    restored_result = restored_fn(x, cache2)
    restored_result_cpu = _backend.to_device(restored_result, "cpu")
    utils.assert_close(restored_result_cpu[0], torch.full((8, 8), expected))

  def test_different_shapes_produce_different_cache_keys(self):
    def simple(x):
      return (x * 2,)

    backend = _backend.TpuBackend()

    x_small = torch.randn(4, 4).to(torch.device("tpu"))
    gm_small = dynamo_graph_capture_for_export(simple)(x_small)
    compiled_small = backend(gm_small, [x_small])
    result_small = compiled_small(x_small)
    result_small_cpu = _backend.to_device(result_small, "cpu")
    utils.assert_close(result_small_cpu[0], x_small.cpu() * 2)

    x_large = torch.randn(8, 8).to(torch.device("tpu"))
    gm_large = dynamo_graph_capture_for_export(simple)(x_large)
    compiled_large = backend(gm_large, [x_large])
    result_large = compiled_large(x_large)
    result_large_cpu = _backend.to_device(result_large, "cpu")
    utils.assert_close(result_large_cpu[0], x_large.cpu() * 2)

    entry_small = compiled_small.serialize()
    entry_large = compiled_large.serialize()
    self.assertIsNotNone(entry_small)
    self.assertIsNotNone(entry_large)

    restored_small = deserialize_bundled_cache_entry(
        pickle.loads(pickle.dumps(entry_small))
    )
    restored_large = deserialize_bundled_cache_entry(
        pickle.loads(pickle.dumps(entry_large))
    )

    r_small = _backend.to_device(restored_small(x_small), "cpu")
    r_large = _backend.to_device(restored_large(x_large), "cpu")
    utils.assert_close(r_small[0], x_small.cpu() * 2)
    utils.assert_close(r_large[0], x_large.cpu() * 2)

  def test_different_storage_offsets_produce_different_cache_keys(self):
    def simple(x):
      return (x + x,)

    base = torch.arange(129, dtype=torch.int32, device="tpu")
    x_128 = base[128]
    x_125 = base[125]

    backend = _backend.TpuBackend(enable_serialization=True)
    gm_128 = dynamo_graph_capture_for_export(simple)(x_128)
    compiled_128 = backend(gm_128, [x_128])
    entry_128 = compiled_128.serialize()

    gm_125 = dynamo_graph_capture_for_export(simple)(x_125)
    compiled_125 = backend(gm_125, [x_125])
    entry_125 = compiled_125.serialize()

    self.assertIsNotNone(entry_128)
    self.assertIsNotNone(entry_125)

    restored_128 = deserialize_bundled_cache_entry(
        pickle.loads(pickle.dumps(entry_128))
    )
    restored_125 = deserialize_bundled_cache_entry(
        pickle.loads(pickle.dumps(entry_125))
    )
    self.assertEqual(
        _backend.to_device(restored_128(x_128), "cpu")[0].item(), 256
    )
    self.assertEqual(
        _backend.to_device(restored_125(x_125), "cpu")[0].item(), 250
    )

    with tempfile.TemporaryDirectory() as cache_dir:
      with temporary_cache_dir(cache_dir):
        # First run compiles for storage_offset=128 (miss & save)
        torch._dynamo.reset()
        counters.clear()
        compiled_fn_1 = torch.compile(
            simple,
            backend="tpu",
            fullgraph=True,
            dynamic=False,
        )
        res_1 = compiled_fn_1(x_128)
        self.assertEqual(res_1[0].cpu().item(), 256)
        c1 = dict(counters["aot_autograd"])
        self.assertEqual(c1.get("autograd_cache_miss"), 1)
        self.assertEqual(c1.get("autograd_cache_hit", 0), 0)

        # Second run with different storage_offset=125 in a fresh Dynamo session
        # must result in a cache MISS (no key collision) and compile cleanly.
        torch._dynamo.reset()
        counters.clear()
        compiled_fn_2 = torch.compile(
            simple,
            backend="tpu",
            fullgraph=True,
            dynamic=False,
        )
        res_2 = compiled_fn_2(x_125)
        self.assertEqual(res_2[0].cpu().item(), 250)
        c2 = dict(counters["aot_autograd"])
        self.assertEqual(c2.get("autograd_cache_miss"), 1)
        self.assertEqual(c2.get("autograd_cache_hit", 0), 0)

        # Subsequent run for storage_offset=128 hits the autograd cache
        torch._dynamo.reset()
        counters.clear()
        compiled_fn_3 = torch.compile(
            simple,
            backend="tpu",
            fullgraph=True,
            dynamic=False,
        )
        res_3 = compiled_fn_3(x_128)
        self.assertEqual(res_3[0].cpu().item(), 256)
        c3 = dict(counters["aot_autograd"])
        self.assertEqual(c3.get("autograd_cache_hit"), 1)

  def test_multiple_serialization_roundtrips(self):
    def simple(x):
      return (x + 1,)

    x = torch.randn(4, 4).to(torch.device("tpu"))
    gm = dynamo_graph_capture_for_export(simple)(x)
    backend = _backend.TpuBackend()
    compiled_fn = backend(gm, [x])

    entry = compiled_fn.serialize()
    self.assertIsNotNone(entry)

    for _ in range(3):
      pickled = pickle.dumps(entry)
      entry = pickle.loads(pickled)
      restored_fn = deserialize_bundled_cache_entry(entry)
      result = _backend.to_device(restored_fn(x), "cpu")
      utils.assert_close(result[0], x.cpu() + 1)

  def test_pickling_constant_attribute_tensor_on_tpu(self):
    pickled = pickle.dumps(torch.tensor(2.0, device="tpu"))
    restored = pickle.loads(pickled).cpu()
    utils.assert_close(restored, torch.tensor(2.0))

  def test_pickle_tensor_does_not_blow_up_memory(self):
    """Pickling a TPU tensor must not allocate far more HBM than the tensor."""
    const_bytes = 4096 * 64 * 128 * 4

    gc.collect()
    torch.accelerator.synchronize()
    mem_base = torch.accelerator.memory_allocated()

    expected = torch.arange(4096 * 64 * 128, dtype=torch.float32).view(
        4096, 64, 128
    )
    t = expected.to("tpu")
    torch.accelerator.synchronize()
    mem_after_alloc = torch.accelerator.memory_allocated() - mem_base
    self.assertAlmostEqual(mem_after_alloc, const_bytes, delta=1024 * 1024)

    # We look at peak memory because the regression is a transient allocation
    # that is freed before the next call to memory_allocated().
    torch.accelerator.reset_peak_memory_stats()
    payload = pickle.dumps(t)
    torch.accelerator.synchronize()
    peak_after_dumps = torch.accelerator.max_memory_allocated()
    # D2H streams straight out of the existing buffer, so the tensor itself
    # should be the only live allocation. We leave extra space for staging
    # buffers.
    self.assertLess(peak_after_dumps, 1.5 * const_bytes)

    del t
    gc.collect()
    torch.accelerator.synchronize()

    torch.accelerator.reset_peak_memory_stats()
    t_loaded = pickle.loads(payload)
    torch.accelerator.synchronize()
    peak_after_loads = torch.accelerator.max_memory_allocated()
    # H2D may hold a staging buffer alongside the destination.
    self.assertLess(peak_after_loads, 2.5 * const_bytes)

    torch.accelerator.reset_peak_memory_stats()
    t_deepcopied = copy.deepcopy(t_loaded)
    torch.accelerator.synchronize()
    peak_after_deepcopy = torch.accelerator.max_memory_allocated()
    # t_loaded stays resident, and a device-to-device copy of a whole buffer
    # costs at most one more copy on top of it.
    self.assertLess(peak_after_deepcopy, 2.5 * const_bytes)

    utils.assert_close(t_loaded.cpu(), expected)
    utils.assert_close(t_deepcopied.cpu(), expected)

    del t_loaded, t_deepcopied
    gc.collect()
    torch.accelerator.synchronize()

  def test_compile_inside_tracing_context_without_dynamo_source(self):
    def simple(x):
      return (x + 1,)

    x = torch.randn(4, 4, device="tpu")
    gm = dynamo_graph_capture_for_export(simple)(x)
    # Ensure placeholder nodes do not have _dynamo_source attribute (e.g. from
    # non-Dynamo or piecewise/export frontends like vLLM).
    for node in gm.graph.find_nodes(op="placeholder"):
      if hasattr(node, "_dynamo_source"):
        delattr(node, "_dynamo_source")

    backend = _backend.TpuBackend(enable_serialization=True)
    tracing_ctx = torch._guards.TracingContext(None)
    with torch._guards.tracing(tracing_ctx):
      compiled_fn = backend(gm, [x])
    res = _backend.to_device(compiled_fn(x), "cpu")
    utils.assert_close(res[0], x.cpu() + 1)

  # AOTAutograd cache hits drop the backend serializer attribute; fixed by
  # returning a SerializableCallable on both cache misses and cache hits.
  @absltest.expectedFailure
  def test_cache_hit_callable_is_serializable(self):
    def fn(x: torch.Tensor) -> torch.Tensor:
      return torch.tanh(x * 2.0 + 5.0) + x

    x = torch.ones(16, 16, device="tpu")
    expected = fn(x.cpu())
    seen_callables = []
    orig_call = _backend.TpuBackend.__call__

    def spy_call(self_backend, *args, **kwargs):
      result = orig_call(self_backend, *args, **kwargs)
      seen_callables.append(result)
      return result

    with (
        tempfile.TemporaryDirectory() as cache_dir,
        temporary_cache_dir(cache_dir),
        mock.patch.object(
            _backend.TpuBackend, "__call__", autospec=True, side_effect=spy_call
        ),
    ):
      torch._dynamo.reset()
      counters.clear()
      out_miss = torch.compile(
          fn, backend="tpu", fullgraph=True, dynamic=False
      )(x)
      utils.assert_close(out_miss.cpu(), expected)
      self.assertEqual(counters["aot_autograd"]["autograd_cache_miss"], 1)
      self.assertTrue(hasattr(seen_callables[-1], "serialize"))

      torch._dynamo.reset()
      counters.clear()
      out_hit = torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)(
          x
      )
      utils.assert_close(out_hit.cpu(), expected)
      self.assertEqual(counters["aot_autograd"]["autograd_cache_hit"], 1)

      hit_callable = seen_callables[-1]
      self.assertTrue(hasattr(hit_callable, "serialize"))
      entry = hit_callable.serialize()
      self.assertIsNotNone(entry)
      restored_fn = deserialize_bundled_cache_entry(
          pickle.loads(pickle.dumps(entry))
      )
      restored_out = _backend.to_device(restored_fn(x), "cpu")
      utils.assert_close(restored_out[0], expected)

  # Forward-with-grad graphs are not serialized by the TPU backend yet; fixed
  # by enabling bundled autograd caching with eager backward lowering.
  @absltest.skipIf(
      not hasattr(torch._dynamo.config, "enable_aot_compile"),
      "enable_aot_compile is not available in this PyTorch version.",
  )
  @absltest.expectedFailure
  def test_aot_compile_forward_with_grad(self):
    def fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
      return torch.tanh(x @ w).sum()

    x_eager = torch.randn(8, 16, device="tpu", requires_grad=True)
    w_eager = torch.randn(16, 8, device="tpu", requires_grad=True)
    loss_eager = fn(x_eager, w_eager)
    loss_eager.backward()

    x_aot = x_eager.detach().clone().requires_grad_(True)
    w_aot = w_eager.detach().clone().requires_grad_(True)
    with torch._dynamo.config.patch(enable_aot_compile=True):
      compiled = torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)
      aot_fn = compiled.aot_compile(((x_aot, w_aot), {}))
      loss_aot = aot_fn(x_aot, w_aot)
      loss_aot.backward()

    utils.assert_close(loss_aot.detach().cpu(), loss_eager.detach().cpu())
    utils.assert_close(x_aot.grad.cpu(), x_eager.grad.cpu())
    utils.assert_close(w_aot.grad.cpu(), w_eager.grad.cpu())

  # TorchTpuCompiledExecutable falls back to __reduce__ on deepcopy; fixed by
  # implementing __deepcopy__ to share the loaded device executable.
  @absltest.expectedFailure
  def test_deepcopy_compiled_executable_does_not_reload(self):
    def fn(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
      return (x * 2.0 + 1.0,)

    x = torch.randn(8, 8, device="tpu")
    gm = dynamo_graph_capture_for_export(fn)(x)
    executable = compiler.StaticCompiler()(gm, [x])

    with mock.patch.object(
        tce.tpu_torch_compile,
        "load_serialized_executable",
        wraps=tce.tpu_torch_compile.load_serialized_executable,
    ) as mock_load:
      copied = copy.deepcopy(executable)
      self.assertEqual(mock_load.call_count, 0)
    utils.assert_close(copied([x])[0].cpu(), (x.cpu() * 2.0 + 1.0))

    compiled_fn = _backend.TpuBackend()(gm, [x])
    pickled = pickle.dumps(compiled_fn.serialize())
    with mock.patch.object(
        tce.tpu_torch_compile,
        "load_serialized_executable",
        wraps=tce.tpu_torch_compile.load_serialized_executable,
    ) as mock_load:
      restored = deserialize_bundled_cache_entry(pickle.loads(pickled))
      self.assertEqual(mock_load.call_count, 1)
    utils.assert_close(restored(x)[0].cpu(), (x.cpu() * 2.0 + 1.0))

  # Saved compiled artifacts carry no compiler-options verification header;
  # fixed by validating recorded compiler options at load time.
  @absltest.skipIf(
      not hasattr(torch.compiler, "load_compiled_function")
      or not hasattr(torch._dynamo.config, "enable_aot_compile"),
      "load_compiled_function or enable_aot_compile is not available in this"
      " PyTorch version.",
  )
  @absltest.expectedFailure
  def test_load_compiled_function_rejects_mismatched_compiler_options(self):
    def fn(x: torch.Tensor) -> torch.Tensor:
      return torch.tanh(x * 2.0 + 5.0) + x

    x = torch.ones(16, 16, device="tpu")
    expected = fn(x.cpu())
    artifact_path = os.path.join(
        self.create_tempdir().full_path, "compiled.pt2"
    )
    with torch._dynamo.config.patch(enable_aot_compile=True):
      aot_fn = torch.compile(
          fn, backend="tpu", fullgraph=True, dynamic=False
      ).aot_compile(((x,), {}))
      aot_fn.save_compiled_function(artifact_path)

    # Positive control: loading under matching default options must succeed.
    with open(artifact_path, "rb") as f:
      loaded = torch.compiler.load_compiled_function(f)
    utils.assert_close(loaded(x).cpu(), expected)

    with (
        torch.tpu.compiler.custom_compiler_options(
            {"xla_optimization_level": "O1"}
        ),
        open(artifact_path, "rb") as f,
    ):
      with self.assertRaises(  # ASSERT_RAISES_OK=load rejects mismatch.
          (RuntimeError, ValueError)
      ):
        torch.compiler.load_compiled_function(f)

  def test_single_device_tag_isolates_dual_core_chip(self):
    gm = torch.fx.symbolic_trace(lambda x: x + 1)
    self.addCleanup(_backend._default_device_assignment.cache_clear)

    with (
        mock.patch.object(
            _backend.tpu_distributed,
            "global_device_count",
            autospec=True,
            return_value=1,
        ),
        mock.patch.object(
            _backend.tpu_distributed,
            "all_global_device_ids",
            autospec=True,
            return_value=[0, 1],
        ),
    ):
      _backend._default_device_assignment.cache_clear()
      with mock.patch.object(
          _backend.tpu_distributed,
          "global_device_id",
          autospec=True,
          return_value=0,
      ):
        tag_dev0 = _backend._device_cache_key_tag(gm)

      _backend._default_device_assignment.cache_clear()
      with mock.patch.object(
          _backend.tpu_distributed,
          "global_device_id",
          autospec=True,
          return_value=1,
      ):
        tag_dev1 = _backend._device_cache_key_tag(gm)

    self.assertNotEmpty(tag_dev0)
    self.assertNotEmpty(tag_dev1)
    self.assertNotEqual(tag_dev0, tag_dev1)

  def test_default_device_assignment_slices_to_global_device_count(self):
    self.addCleanup(_backend._default_device_assignment.cache_clear)
    _backend._default_device_assignment.cache_clear()
    with (
        mock.patch.object(
            _backend.tpu_distributed,
            "global_device_count",
            autospec=True,
            return_value=2,
        ),
        mock.patch.object(
            _backend.tpu_distributed,
            "all_global_device_ids",
            autospec=True,
            return_value=[0, 1, 2, 3],
        ),
    ):
      self.assertEqual(_backend._default_device_assignment(), (0, 1))

  def test_runtime_cache_key_tag_tracks_versions_binary_and_device_kind(self):
    self.addCleanup(_backend._tpu_runtime_cache_key_tag.cache_clear)
    _backend._tpu_runtime_cache_key_tag.cache_clear()

    real_tag = _backend._tpu_runtime_cache_key_tag()
    self.assertEqual(real_tag, _backend._tpu_runtime_cache_key_tag())
    real_binary = _backend.compiler_options_impl.get_torch_tpu_binary_key()
    self.assertIn(f"tpu_binary={real_binary}", real_tag)
    self.assertIn(
        f"tpu_version={torch.tpu.get_device_properties().name}", real_tag
    )
    real_kind = _backend._device_module.get_local_device_attributes().get(
        "device_kind", ""
    )
    if real_kind:
      self.assertIn(f"device_kind={real_kind}", real_tag)

    _backend._tpu_runtime_cache_key_tag.cache_clear()
    with mock.patch.object(
        importlib.metadata,
        "version",
        autospec=True,
        return_value="99.0.0-test",
    ):
      diff_version = _backend._tpu_runtime_cache_key_tag()

    _backend._tpu_runtime_cache_key_tag.cache_clear()
    with mock.patch.object(
        _backend.compiler_options_impl,
        "get_torch_tpu_binary_key",
        autospec=True,
        return_value=f"{int(real_binary, 16) ^ 1:016x}",
    ):
      diff_binary = _backend._tpu_runtime_cache_key_tag()

    _backend._tpu_runtime_cache_key_tag.cache_clear()
    with mock.patch.object(
        _backend._device_module,
        "get_local_device_attributes",
        autospec=True,
        return_value={"device_kind": f"{real_kind}_other"},
    ):
      diff_kind = _backend._tpu_runtime_cache_key_tag()

    _backend._tpu_runtime_cache_key_tag.cache_clear()
    with mock.patch.object(
        _backend._device_module,
        "get_local_device_attributes",
        autospec=True,
        return_value={},
    ):
      no_kind = _backend._tpu_runtime_cache_key_tag()

    _backend._tpu_runtime_cache_key_tag.cache_clear()
    with mock.patch.object(
        _backend._device_module,
        "get_local_device_attributes",
        autospec=True,
        return_value={"device_kind": ""},
    ):
      empty_kind = _backend._tpu_runtime_cache_key_tag()

    self.assertNotEqual(real_tag, diff_version)
    self.assertNotEqual(real_tag, diff_binary)
    self.assertNotEqual(real_tag, diff_kind)
    self.assertNotEqual(diff_kind, no_kind)
    self.assertEqual(no_kind, empty_kind)
    self.assertNotIn("device_kind=", no_kind)


if __name__ == "__main__":
  absltest.main()
