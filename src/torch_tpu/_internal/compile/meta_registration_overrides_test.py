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

"""Unit tests for `meta_registration_overrides.register_meta_override`."""

import warnings as py_warnings

from absl.testing import absltest
import torch
from torch import _decomp
from torch._dynamo import source as dynamo_source
from torch._subclasses import fake_tensor
from torch.fx.experimental import symbolic_shapes
from torch_tpu._internal import warnings as tt_warning_types
from torch_tpu._internal.compile import meta_registration_overrides
from tests import seed_test_utils

# CPU-only test hosts do not auto-register the TPU PrivateUse1 backend name.
if torch._C._get_privateuse1_backend_name() != "tpu":  # pylint: disable=protected-access
  torch.utils.rename_privateuse1_backend("tpu")

_TEST_NS = "_tt_meta_override_test"
_TEST_LIB = torch.library.Library(_TEST_NS, "DEF")
_TEST_LIB.define("custom.v2(Tensor x) -> Tensor")
_TEST_LIB.define("empty_overload_default(Tensor x) -> Tensor")
_TEST_LIB.define("empty_overload_tpu_only(Tensor x) -> Tensor")
_TEST_LIB.define("tpu_only_meta(Tensor x) -> Tensor")
_TEST_LIB.define("tpu_only_meta_table(Tensor x) -> Tensor")
_TEST_LIB.define("tpu_only_kw_and_scalar(Tensor scalar, *, Tensor x) -> Tensor")
_TEST_LIB.define("tpu_only_tensor_list(Tensor[] xs) -> Tensor")
_TEST_LIB.define("tpu_only_decomp_only(Tensor x) -> Tensor")
_TEST_LIB.define("tpu_only_no_upstream(Tensor x) -> Tensor")
_TEST_LIB.define("tpu_only_native_meta(Tensor x) -> Tensor")
_TEST_LIB.define("tpu_only_native_meta_with_table(Tensor x) -> Tensor")
_TEST_LIB.define("tpu_only_py_meta_precedence(Tensor x) -> Tensor")
_TEST_LIB.define("tpu_only_composite(Tensor x) -> Tensor")
_TEST_LIB.define("tpu_only_composite_explicit(Tensor x) -> Tensor")
_TEST_LIB.define(
    "tpu_only_composite_explicit_non_functional(Tensor x) -> Tensor"
)
_TEST_LIB.define("tpu_only_py_composite(Tensor x) -> Tensor")
_TEST_LIB.define("tpu_only_view(Tensor(a) x) -> Tensor(a)")
_NATIVE_META_LIB = torch.library.Library(_TEST_NS, "IMPL", "Meta")
_NATIVE_META_LIB.impl(
    "tpu_only_native_meta",
    lambda x: torch.empty((9,), dtype=x.dtype, device=x.device),
)
_NATIVE_META_LIB.impl(
    "tpu_only_native_meta_with_table",
    lambda x: torch.empty((15,), dtype=x.dtype, device=x.device),
)
_COMPOSITE_LIB = torch.library.Library(
    _TEST_NS, "IMPL", "CompositeImplicitAutograd"
)
_COMPOSITE_LIB.impl(
    "tpu_only_composite",
    lambda x: torch.empty((11,), dtype=x.dtype, device=x.device),
)
_COMPOSITE_EXPLICIT_LIB = torch.library.Library(
    _TEST_NS, "IMPL", "CompositeExplicitAutograd"
)
_COMPOSITE_EXPLICIT_LIB.impl(
    "tpu_only_composite_explicit",
    lambda x: torch.empty((12,), dtype=x.dtype, device=x.device),
)
_COMPOSITE_EXPLICIT_NF_LIB = torch.library.Library(
    _TEST_NS, "IMPL", "CompositeExplicitAutogradNonFunctional"
)
_COMPOSITE_EXPLICIT_NF_LIB.impl(
    "tpu_only_composite_explicit_non_functional",
    lambda x: torch.empty((13,), dtype=x.dtype, device=x.device),
)
torch.ops._tt_meta_override_test.tpu_only_py_composite.default.py_impl(  # pylint: disable=protected-access
    torch._C.DispatchKey.CompositeImplicitAutograd
)(
    lambda x: torch.empty((14,), dtype=x.dtype, device=x.device)
)


def _dummy_meta(x: torch.Tensor) -> torch.Tensor:
  return x


class MetaRegistrationOverridesTest(seed_test_utils.RepeatableTest):

  def test_missing_namespace_op_and_overload_no_op(self):
    self.assertFalse(
        meta_registration_overrides.register_meta_override(
            "foo", _dummy_meta, namespace="_nonexistent_tt_meta_ns"
        )
    )
    self.assertNotIn("_nonexistent_tt_meta_ns", vars(torch.ops))
    self.assertFalse(
        meta_registration_overrides.register_meta_override(
            "_nonexistent_tt_meta_op", _dummy_meta
        )
    )
    self.assertFalse(
        meta_registration_overrides.register_meta_override(
            "abs", _dummy_meta, overload="no_such_overload"
        )
    )

  def test_custom_namespace_and_overload(self):
    self.assertTrue(
        meta_registration_overrides.register_meta_override(
            "custom",
            lambda x: torch.empty(
                (x.shape[0], 7), dtype=x.dtype, device=x.device
            ),
            overload="v2",
            namespace=_TEST_NS,
        )
    )
    with fake_tensor.FakeTensorMode():
      out = torch.ops._tt_meta_override_test.custom.v2(torch.empty((3, 2)))
      self.assertEqual(out.shape, (3, 7))

  def test_empty_string_overload_normalizes_to_default(self):
    default_packet = torch.ops._tt_meta_override_test.empty_overload_default
    default_packet.default.py_impl(torch._C.DispatchKey.Meta)(  # pylint: disable=protected-access
        lambda x: torch.empty((1,), dtype=x.dtype, device=x.device)
    )
    self.addCleanup(_decomp.meta_table.pop, default_packet.default, None)
    self.assertTrue(
        meta_registration_overrides.register_meta_override(
            "empty_overload_default",
            lambda x: torch.empty((16,), dtype=x.dtype, device=x.device),
            overload="",
            namespace=_TEST_NS,
        )
    )
    self.assertNotIn("", vars(default_packet))
    self.assertIn(default_packet.default, _decomp.meta_table)
    with fake_tensor.FakeTensorMode():
      out = default_packet.default(torch.empty((4,), device="cpu"))
      self.assertEqual(out.shape, (16,))

    tpu_packet = torch.ops._tt_meta_override_test.empty_overload_tpu_only
    tpu_packet.default.py_impl(torch._C.DispatchKey.Meta)(  # pylint: disable=protected-access
        lambda x: torch.empty((2,), dtype=x.dtype, device=x.device)
    )
    self.addCleanup(_decomp.meta_table.pop, tpu_packet.default, None)
    self.assertTrue(
        meta_registration_overrides.register_meta_override(
            "empty_overload_tpu_only",
            lambda x: torch.empty((17,), dtype=x.dtype, device=x.device),
            overload="",
            namespace=_TEST_NS,
            tpu_only=True,
        )
    )
    self.assertNotIn("", vars(tpu_packet))
    with fake_tensor.FakeTensorMode():
      tpu_out = tpu_packet.default(torch.empty((4,), device="tpu"))
      cpu_out = tpu_packet.default(torch.empty((4,), device="cpu"))
      self.assertEqual(tpu_out.shape, (17,))
      self.assertEqual(cpu_out.shape, (2,))

  def test_tpu_only_routes_to_tpu_and_upstream_meta(self):
    op = torch.ops._tt_meta_override_test.tpu_only_meta.default
    op.py_impl(torch._C.DispatchKey.Meta)(  # pylint: disable=protected-access
        lambda x: torch.empty((2,), dtype=x.dtype, device=x.device)
    )
    self.assertTrue(
        meta_registration_overrides.register_meta_override(
            "tpu_only_meta",
            lambda x: torch.empty((6,), dtype=x.dtype, device=x.device),
            namespace=_TEST_NS,
            tpu_only=True,
        )
    )
    with fake_tensor.FakeTensorMode():
      tpu_out = torch.ops._tt_meta_override_test.tpu_only_meta(
          torch.empty((4,), device="tpu")
      )
      cpu_out = torch.ops._tt_meta_override_test.tpu_only_meta(
          torch.empty((4,), device="cpu")
      )
      self.assertEqual(tpu_out.shape, (6,))
      self.assertEqual(cpu_out.shape, (2,))

  def test_tpu_only_scans_kwargs_nested_lists_and_after_cpu_scalar(self):
    kw_op = torch.ops._tt_meta_override_test.tpu_only_kw_and_scalar.default
    _decomp.meta_table[kw_op] = lambda scalar, *, x: torch.empty(
        (2,), dtype=x.dtype, device=x.device
    )
    self.addCleanup(_decomp.meta_table.pop, kw_op, None)
    self.assertTrue(
        meta_registration_overrides.register_meta_override(
            "tpu_only_kw_and_scalar",
            lambda scalar, *, x: torch.empty(
                (10,), dtype=x.dtype, device=x.device
            ),
            namespace=_TEST_NS,
            tpu_only=True,
        )
    )

    list_op = torch.ops._tt_meta_override_test.tpu_only_tensor_list.default
    _decomp.meta_table[list_op] = lambda xs: torch.empty(
        (3,), dtype=xs[0].dtype, device=xs[0].device
    )
    self.addCleanup(_decomp.meta_table.pop, list_op, None)
    self.assertTrue(
        meta_registration_overrides.register_meta_override(
            "tpu_only_tensor_list",
            lambda xs: torch.empty(
                (11,), dtype=xs[0].dtype, device=xs[0].device
            ),
            namespace=_TEST_NS,
            tpu_only=True,
        )
    )

    with fake_tensor.FakeTensorMode():
      # Leading 0-D CPU scalar must not mask a TPU tensor in kwargs.
      tpu_kw = torch.ops._tt_meta_override_test.tpu_only_kw_and_scalar(
          torch.empty((), device="cpu"), x=torch.empty((4,), device="tpu")
      )
      cpu_kw = torch.ops._tt_meta_override_test.tpu_only_kw_and_scalar(
          torch.empty((), device="cpu"), x=torch.empty((4,), device="cpu")
      )
      self.assertEqual(tpu_kw.shape, (10,))
      self.assertEqual(cpu_kw.shape, (2,))

      # Nested Tensor[] lists must route to TPU when any leaf is on TPU.
      tpu_list = torch.ops._tt_meta_override_test.tpu_only_tensor_list([
          torch.empty((), device="cpu"),
          torch.empty((4,), device="tpu"),
      ])
      cpu_list = torch.ops._tt_meta_override_test.tpu_only_tensor_list([
          torch.empty((4,), device="cpu"),
          torch.empty((4,), device="cpu"),
      ])
      self.assertEqual(tpu_list.shape, (11,))
      self.assertEqual(cpu_list.shape, (3,))

  def test_tpu_only_skips_decomposition_table_only_op(self):
    op = torch.ops._tt_meta_override_test.tpu_only_decomp_only.default
    seen_devices: list[str] = []

    def _upstream_decomp(x: torch.Tensor) -> torch.Tensor:
      seen_devices.append(x.device.type)
      return torch.empty((4,), dtype=x.dtype, device=x.device)

    _decomp.decomposition_table[op] = _upstream_decomp
    self.addCleanup(_decomp.decomposition_table.pop, op, None)
    # Mirror `activate_meta()` populating `op.py_kernels[Meta]` at import time.
    op.py_impl(torch._C.DispatchKey.Meta)(_upstream_decomp)  # pylint: disable=protected-access
    self.addCleanup(op.py_kernels.pop, torch._C.DispatchKey.Meta, None)  # pylint: disable=protected-access

    with py_warnings.catch_warnings(record=True) as caught:
      py_warnings.simplefilter("always")
      registered = meta_registration_overrides.register_meta_override(
          "tpu_only_decomp_only",
          lambda x: torch.empty((99,), dtype=x.dtype, device=x.device),
          namespace=_TEST_NS,
          tpu_only=True,
      )
    self.assertFalse(registered)
    expected_category = tt_warning_types.get_builtin_category(
        tt_warning_types.TORCH_TPU
    )
    self.assertTrue(
        any(
            warning.category is expected_category
            and "tpu_only_decomp_only" in str(warning.message)
            and "not installed" in str(warning.message)
            for warning in caught
        )
    )
    shape_env = symbolic_shapes.ShapeEnv()
    with fake_tensor.FakeTensorMode(shape_env=shape_env):
      s0 = shape_env.create_unbacked_symint()
      cpu_out = torch.ops._tt_meta_override_test.tpu_only_decomp_only(
          torch.empty((s0,), device="cpu")
      )
      self.assertEqual(cpu_out.shape, (4,))
      self.assertEqual(seen_devices, ["cpu"])

  def test_tpu_only_without_upstream_raises_for_non_tpu(self):
    self.assertTrue(
        meta_registration_overrides.register_meta_override(
            "tpu_only_no_upstream",
            lambda x: torch.empty((7,), dtype=x.dtype, device=x.device),
            namespace=_TEST_NS,
            tpu_only=True,
        )
    )
    with fake_tensor.FakeTensorMode():
      tpu_out = torch.ops._tt_meta_override_test.tpu_only_no_upstream(
          torch.empty((4,), device="tpu")
      )
      self.assertEqual(tpu_out.shape, (7,))
      with self.assertRaisesRegex(
          fake_tensor.UnsupportedOperatorException, "tpu_only_no_upstream"
      ):
        torch.ops._tt_meta_override_test.tpu_only_no_upstream(
            torch.empty((4,), device="cpu")
        )
    with self.assertRaisesRegex(
        NotImplementedError, "No upstream Meta implementation"
    ):
      torch.ops._tt_meta_override_test.tpu_only_no_upstream(
          torch.empty((4,), device="meta")
      )

  def test_tpu_only_delegates_to_meta_table_entry(self):
    op = torch.ops._tt_meta_override_test.tpu_only_meta_table.default
    _decomp.meta_table[op] = lambda x: torch.empty(
        (5,), dtype=x.dtype, device=x.device
    )
    self.addCleanup(_decomp.meta_table.pop, op, None)
    self.assertTrue(
        meta_registration_overrides.register_meta_override(
            "tpu_only_meta_table",
            lambda x: torch.empty((8,), dtype=x.dtype, device=x.device),
            namespace=_TEST_NS,
            tpu_only=True,
        )
    )
    with fake_tensor.FakeTensorMode():
      tpu_out = torch.ops._tt_meta_override_test.tpu_only_meta_table(
          torch.empty((4,), device="tpu")
      )
      cpu_out = torch.ops._tt_meta_override_test.tpu_only_meta_table(
          torch.empty((4,), device="cpu")
      )
      self.assertEqual(tpu_out.shape, (8,))
      self.assertEqual(cpu_out.shape, (5,))

  def test_tpu_only_skips_non_python_meta_and_composite_kernels(self):
    for op_name, expected_shape in (
        ("tpu_only_native_meta", (9,)),
        ("tpu_only_composite", (11,)),
        ("tpu_only_composite_explicit", (12,)),
        ("tpu_only_composite_explicit_non_functional", (13,)),
        ("tpu_only_py_composite", (14,)),
    ):
      with self.subTest(op_name=op_name):
        with py_warnings.catch_warnings(record=True) as caught:
          py_warnings.simplefilter("always")
          registered = meta_registration_overrides.register_meta_override(
              op_name,
              lambda x: torch.empty((99,), dtype=x.dtype, device=x.device),
              namespace=_TEST_NS,
              tpu_only=True,
          )
        self.assertFalse(registered)
        expected_category = tt_warning_types.get_builtin_category(
            tt_warning_types.TORCH_TPU
        )
        self.assertTrue(
            any(
                warning.category is expected_category
                and op_name in str(warning.message)
                and "not installed" in str(warning.message)
                for warning in caught
            )
        )
        with fake_tensor.FakeTensorMode():
          op = getattr(torch.ops._tt_meta_override_test, op_name)
          cpu_out = op(torch.empty((4,), device="cpu"))
          self.assertEqual(cpu_out.shape, expected_shape)

  def test_tpu_only_skips_view_op_even_with_py_meta(self):
    view_op = torch.ops._tt_meta_override_test.tpu_only_view.default
    view_op.py_impl(torch._C.DispatchKey.Meta)(lambda x: x.view_as(x))  # pylint: disable=protected-access
    self.addCleanup(view_op.py_kernels.pop, torch._C.DispatchKey.Meta, None)  # pylint: disable=protected-access
    with py_warnings.catch_warnings(record=True) as caught:
      py_warnings.simplefilter("always")
      registered = meta_registration_overrides.register_meta_override(
          "tpu_only_view",
          lambda x: torch.empty((99,), dtype=x.dtype, device=x.device),
          namespace=_TEST_NS,
          tpu_only=True,
      )
    self.assertFalse(registered)
    expected_category = tt_warning_types.get_builtin_category(
        tt_warning_types.TORCH_TPU
    )
    self.assertTrue(
        any(
            warning.category is expected_category
            and "tpu_only_view" in str(warning.message)
            and "not installed" in str(warning.message)
            for warning in caught
        )
    )

  def test_tpu_only_skips_native_meta_even_with_meta_table_entry(self):
    op = (
        torch.ops._tt_meta_override_test.tpu_only_native_meta_with_table.default
    )
    _decomp.meta_table[op] = lambda x: torch.empty(
        (3,), dtype=x.dtype, device=x.device
    )
    self.addCleanup(_decomp.meta_table.pop, op, None)
    with py_warnings.catch_warnings(record=True) as caught:
      py_warnings.simplefilter("always")
      registered = meta_registration_overrides.register_meta_override(
          "tpu_only_native_meta_with_table",
          lambda x: torch.empty((99,), dtype=x.dtype, device=x.device),
          namespace=_TEST_NS,
          tpu_only=True,
      )
    self.assertFalse(registered)
    expected_category = tt_warning_types.get_builtin_category(
        tt_warning_types.TORCH_TPU
    )
    self.assertTrue(
        any(
            warning.category is expected_category
            and "tpu_only_native_meta_with_table" in str(warning.message)
            and "not installed" in str(warning.message)
            for warning in caught
        )
    )
    with fake_tensor.FakeTensorMode():
      cpu_out = op(torch.empty((4,), device="cpu"))
      self.assertEqual(cpu_out.shape, (15,))

  def test_tpu_only_prefers_active_py_kernel_over_stale_meta_table(self):
    op = torch.ops._tt_meta_override_test.tpu_only_py_meta_precedence.default
    _decomp.meta_table[op] = lambda x: torch.empty(
        (3,), dtype=x.dtype, device=x.device
    )
    self.addCleanup(_decomp.meta_table.pop, op, None)
    op.py_impl(torch._C.DispatchKey.Meta)(  # pylint: disable=protected-access
        lambda x: torch.empty((18,), dtype=x.dtype, device=x.device)
    )
    self.assertTrue(
        meta_registration_overrides.register_meta_override(
            "tpu_only_py_meta_precedence",
            lambda x: torch.empty((19,), dtype=x.dtype, device=x.device),
            namespace=_TEST_NS,
            tpu_only=True,
        )
    )
    with fake_tensor.FakeTensorMode():
      tpu_out = op(torch.empty((4,), device="tpu"))
      cpu_out = op(torch.empty((4,), device="cpu"))
      self.assertEqual(tpu_out.shape, (19,))
      self.assertEqual(cpu_out.shape, (18,))

  def test_tpu_quantize_meta_rejects_precalculated_scale(self):
    nn_functional = torch.nn.functional
    if not hasattr(nn_functional, "quantize_tensor"):
      self.skipTest("PyTorch predates quantize_tensor")
    single = torch.ops.aten._quantize_tensor.default
    dual = torch.ops.aten._quantize_tensor_dual.default
    # pylint: disable=protected-access
    if "precalculated_scale" not in {a.name for a in single._schema.arguments}:
      self.skipTest("PyTorch predates precalculated_scale (PR #208182)")
    # pylint: enable=protected-access
    meta_registration_overrides.register()
    kwargs = dict(
        dim=[-2, -1],
        scaling_type=nn_functional.ScalingType.BlockWise1x32.value,
        qdata_dtype=torch.float8_e4m3fn,
        scaling_algorithm=nn_functional.ScalingAlgorithm.MXFP_E8M0_RU.value,
        swizzle_type=nn_functional.SwizzleType.SWIZZLE_32_4_4.value,
    )
    with fake_tensor.FakeTensorMode():
      x = torch.empty((64, 64), dtype=torch.bfloat16, device="tpu")
      scale = torch.ones((), dtype=torch.float32, device="tpu")
      # Without outer scales, the TPU override traces both ops.
      self.assertLen(single(x, **kwargs), 2)
      self.assertLen(dual(x, **kwargs), 4)
      for op, name in (
          (single, "precalculated_scale"),
          (dual, "precalculated_scale"),
          (dual, "precalculated_scale_reverse"),
      ):
        with self.subTest(op=op, name=name):
          with self.assertRaisesRegex(
              ValueError,
              f"expected {name} to be None for MXFP quantization, got a list"
              " of tensors",
          ):
            op(x, **kwargs, **{name: [scale]})

  def test_baddbmm_dtype_static_and_out(self):
    meta_registration_overrides.register()
    dtype_cases = (
        (torch.bfloat16, torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.float32, torch.float32),
        (torch.float16, torch.float16, torch.float32),
        (torch.float16, torch.float32, torch.float32),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16),
    )
    # Sweep dtypes on a representative non-zero scale/shape, then sweep
    # self_shapes, beta=0 scaling, and zero-element out= resizing on one dtype.
    cases = [
        (mat_dtype, self_dtype, out_dtype, (2, 3, 5), 2.0, 0.5, (2, 3, 5))
        for mat_dtype, self_dtype, out_dtype in dtype_cases
    ]
    cases.extend(
        (torch.bfloat16, torch.bfloat16, torch.float32, shape, 1, 1, (2, 3, 5))
        for shape in ((1, 3, 5), (2, 1, 5), (5,))
    )
    cases.extend([
        (
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            (2, 3, 5),
            0,
            2.0,
            (2, 3, 5),
        ),
        (
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            (2, 3, 5),
            1,
            1,
            (0,),
        ),
    ])

    with fake_tensor.FakeTensorMode():
      for (
          mat_dtype,
          self_dtype,
          out_dtype,
          self_shape,
          beta,
          alpha,
          out_shape,
      ) in cases:
        with self.subTest(
            mat_dtype=mat_dtype,
            self_dtype=self_dtype,
            out_dtype=out_dtype,
            self_shape=self_shape,
            beta=beta,
            alpha=alpha,
            out_shape=out_shape,
        ):
          b1 = torch.empty((2, 3, 4), dtype=mat_dtype, device="tpu")
          b2 = torch.empty((2, 4, 5), dtype=mat_dtype, device="tpu")
          self_t = torch.empty(self_shape, dtype=self_dtype, device="tpu")
          res = torch.ops.aten.baddbmm.dtype(
              self_t, b1, b2, out_dtype, beta=beta, alpha=alpha
          )
          self.assertEqual(res.shape, (2, 3, 5))
          self.assertEqual(res.dtype, out_dtype)
          self.assertEqual(res.device.type, "tpu")
          self.assertTrue(res.is_contiguous())

          out_buf = torch.empty(out_shape, dtype=out_dtype, device="tpu")
          returned = torch.ops.aten.baddbmm.dtype_out(
              self_t,
              b1,
              b2,
              out_dtype,
              beta=beta,
              alpha=alpha,
              out=out_buf,
          )
          self.assertIs(returned, out_buf)
          self.assertEqual(out_buf.shape, (2, 3, 5))
          self.assertEqual(out_buf.dtype, out_dtype)

      # Default beta/alpha, non-contiguous self, and rejecting wider self.
      b1 = torch.empty((2, 3, 4), dtype=torch.bfloat16, device="tpu")
      b2 = torch.empty((2, 4, 5), dtype=torch.bfloat16, device="tpu")
      strided_self = torch.empty(
          (2, 5, 3), dtype=torch.float32, device="tpu"
      ).transpose(1, 2)
      default_res = torch.ops.aten.baddbmm.dtype(
          strided_self, b1, b2, torch.float32
      )
      self.assertEqual(default_res.shape, (2, 3, 5))
      self.assertEqual(default_res.dtype, torch.float32)
      self.assertTrue(default_res.is_contiguous())

      wider_self = torch.empty((4, 3, 5), dtype=torch.float32, device="tpu")
      with self.assertRaisesRegex(RuntimeError, "expand"):
        torch.ops.aten.baddbmm.dtype(wider_self, b1, b2, torch.float32)

    # Direct Meta dispatch outside FakeTensorMode.
    meta_self = torch.empty((1, 3, 5), dtype=torch.bfloat16, device="meta")
    meta_b1 = torch.empty((2, 3, 4), dtype=torch.bfloat16, device="meta")
    meta_b2 = torch.empty((2, 4, 5), dtype=torch.bfloat16, device="meta")
    meta_res = torch.ops.aten.baddbmm.dtype(
        meta_self, meta_b1, meta_b2, torch.float32, beta=0.5, alpha=2.0
    )
    self.assertEqual(meta_res.shape, (2, 3, 5))
    self.assertEqual(meta_res.dtype, torch.float32)
    meta_out = torch.empty((0,), dtype=torch.float32, device="meta")
    meta_ret = torch.ops.aten.baddbmm.dtype_out(
        meta_self, meta_b1, meta_b2, torch.float32, out=meta_out
    )
    self.assertIs(meta_ret, meta_out)
    self.assertEqual(meta_out.shape, (2, 3, 5))
    self.assertEqual(meta_out.dtype, torch.float32)

  def test_baddbmm_dtype_symbolic_shapes(self):
    meta_registration_overrides.register()
    shape_env = symbolic_shapes.ShapeEnv()
    with fake_tensor.FakeTensorMode(shape_env=shape_env):
      b = shape_env.create_unbacked_symint()
      m = shape_env.create_unbacked_symint()
      k = shape_env.create_unbacked_symint()
      n = shape_env.create_unbacked_symint()
      b_expr, m_expr, k_expr, n_expr = (
          b.node.expr,
          m.node.expr,
          k.node.expr,
          n.node.expr,
      )

      b1 = torch.empty((b, m, k), dtype=torch.bfloat16, device="tpu")
      b2 = torch.empty((b, k, n), dtype=torch.bfloat16, device="tpu")
      self_cases = (
          torch.empty((b, m, n), dtype=torch.float32, device="tpu"),
          torch.empty((1, m, n), dtype=torch.bfloat16, device="tpu"),
          torch.empty((n,), dtype=torch.float32, device="tpu"),
      )

      for self_t in self_cases:
        for kwargs in (
            {},
            {"beta": 0, "alpha": 2.0},
            {"beta": 0.5, "alpha": 2.0},
        ):
          res = torch.ops.aten.baddbmm.dtype(
              self_t, b1, b2, torch.float32, **kwargs
          )
          self.assertEqual(res.dtype, torch.float32)
          self.assertEqual(res.size(0).node.expr, b_expr)
          self.assertEqual(res.size(1).node.expr, m_expr)
          self.assertEqual(res.size(2).node.expr, n_expr)

    for sym_expr in (b_expr, m_expr, k_expr, n_expr):
      self.assertNotIn(sym_expr, shape_env.replacements)

    # Test `dtype_out` (both pre-sized and zero-element `out=` resizing) with
    # backed SymInts: on PyTorch 2.11, `copy_` inside `out_wrapper._safe_copy_out`
    # guards `Eq(dim, 1)` and raises `GuardOnDataDependentSymNode` on unbacked
    # SymInts.
    backed_env = symbolic_shapes.ShapeEnv(duck_shape=False)
    with fake_tensor.FakeTensorMode(shape_env=backed_env):
      s_b, s_m, s_k, s_n = (
          backed_env.create_symintnode(
              backed_env.create_symbol(
                  val, source=dynamo_source.LocalSource(name)
              ),
              hint=val,
          )
          for name, val in (("b", 2), ("m", 3), ("k", 4), ("n", 5))
      )
      b1 = torch.empty((s_b, s_m, s_k), dtype=torch.bfloat16, device="tpu")
      b2 = torch.empty((s_b, s_k, s_n), dtype=torch.bfloat16, device="tpu")
      self_t = torch.empty((1, s_m, s_n), dtype=torch.float32, device="tpu")
      for out_shape in ((s_b, s_m, s_n), (0,)):
        out_buf = torch.empty(out_shape, dtype=torch.float32, device="tpu")
        returned = torch.ops.aten.baddbmm.dtype_out(
            self_t, b1, b2, torch.float32, beta=0.5, alpha=2.0, out=out_buf
        )
        self.assertIs(returned, out_buf)
        self.assertEqual(out_buf.dtype, torch.float32)
        self.assertEqual(out_buf.size(0).node.expr, s_b.node.expr)
        self.assertEqual(out_buf.size(1).node.expr, s_m.node.expr)
        self.assertEqual(out_buf.size(2).node.expr, s_n.node.expr)

    for sym in (s_b, s_m, s_k, s_n):
      self.assertNotIn(sym.node.expr, backed_env.replacements)

  def test_bmm_dtype_symbolic_shapes(self):
    meta_registration_overrides.register()
    shape_env = symbolic_shapes.ShapeEnv()
    with fake_tensor.FakeTensorMode(shape_env=shape_env):
      b = shape_env.create_unbacked_symint()
      m = shape_env.create_unbacked_symint()
      k = shape_env.create_unbacked_symint()
      n = shape_env.create_unbacked_symint()
      b_expr, m_expr, k_expr, n_expr = (
          b.node.expr,
          m.node.expr,
          k.node.expr,
          n.node.expr,
      )
      b1 = torch.empty((b, m, k), dtype=torch.bfloat16, device="tpu")
      b2 = torch.empty((b, k, n), dtype=torch.bfloat16, device="tpu")
      res = torch.ops.aten.bmm.dtype(b1, b2, torch.float32)
      self.assertEqual(res.dtype, torch.float32)
      self.assertEqual(res.size(0).node.expr, b_expr)
      self.assertEqual(res.size(1).node.expr, m_expr)
      self.assertEqual(res.size(2).node.expr, n_expr)

    for sym_expr in (b_expr, m_expr, k_expr, n_expr):
      self.assertNotIn(sym_expr, shape_env.replacements)

    # Test `bmm.dtype_out` with backed SymInts (see comment above on PyTorch
    # 2.11 `copy_` guarding `Eq(dim, 1)` on unbacked SymInts).
    backed_env = symbolic_shapes.ShapeEnv(duck_shape=False)
    with fake_tensor.FakeTensorMode(shape_env=backed_env):
      s_b, s_m, s_k, s_n = (
          backed_env.create_symintnode(
              backed_env.create_symbol(
                  val, source=dynamo_source.LocalSource(name)
              ),
              hint=val,
          )
          for name, val in (("b", 2), ("m", 3), ("k", 4), ("n", 5))
      )
      b1 = torch.empty((s_b, s_m, s_k), dtype=torch.bfloat16, device="tpu")
      b2 = torch.empty((s_b, s_k, s_n), dtype=torch.bfloat16, device="tpu")
      for out_shape in ((s_b, s_m, s_n), (0,)):
        out_buf = torch.empty(out_shape, dtype=torch.float32, device="tpu")
        returned = torch.ops.aten.bmm.dtype_out(
            b1, b2, torch.float32, out=out_buf
        )
        self.assertIs(returned, out_buf)
        self.assertEqual(out_buf.dtype, torch.float32)
        self.assertEqual(out_buf.size(0).node.expr, s_b.node.expr)
        self.assertEqual(out_buf.size(1).node.expr, s_m.node.expr)
        self.assertEqual(out_buf.size(2).node.expr, s_n.node.expr)

    for sym in (s_b, s_m, s_k, s_n):
      self.assertNotIn(sym.node.expr, backed_env.replacements)

  def test_tpu_quantize_meta_rejects_unsupported_formats(self):
    nn_functional = torch.nn.functional
    if not hasattr(nn_functional, "quantize_tensor"):
      self.skipTest("PyTorch predates quantize_tensor")
    single = torch.ops.aten._quantize_tensor.default
    dual = torch.ops.aten._quantize_tensor_dual.default
    meta_registration_overrides.register()
    mxfp8 = dict(
        dim=[-2, -1],
        scaling_type=nn_functional.ScalingType.BlockWise1x32.value,
        qdata_dtype=torch.float8_e4m3fn,
        scaling_algorithm=nn_functional.ScalingAlgorithm.MXFP_E8M0_RU.value,
        swizzle_type=nn_functional.SwizzleType.SWIZZLE_32_4_4.value,
    )
    with fake_tensor.FakeTensorMode():
      x = torch.empty((64, 64), dtype=torch.bfloat16, device="tpu")
      # Upstream only classifies MXFP4 as a format since PyTorch 2.17; older
      # builds reject float4 before the TPU override's format check runs.
      with self.subTest("mxfp4"):
        with self.assertRaisesRegex(
            ValueError,
            "quantize_tensor on TPU supports only the MXFP8 format"
            "|unsupported quantization format",
        ):
          single(x, **(mxfp8 | dict(qdata_dtype=torch.float4_e2m1fn_x2)))
      # Pre-pytorch/pytorch#207889 upstream validation rejects it first.
      with self.subTest("dual_square"):
        with self.assertRaisesRegex(
            ValueError,
            "quantize_tensor_dual does not support square scaling"
            "|dual mxfp8 quantization does not yet support 32x32",
        ):
          dual(x, **mxfp8, scaling_type_use_square_block_size=True)


if __name__ == "__main__":
  absltest.main()
