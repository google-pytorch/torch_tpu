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

from collections.abc import Callable
from typing import Any

from absl.testing import absltest
from absl.testing import parameterized
import torch
from torch._functorch._aot_autograd import descriptors as _aot_descriptors
from torch._subclasses import fake_tensor as fake_tensor_mod
from torch.fx.experimental import symbolic_shapes
from torch_tpu._internal.compile import _backend
from torch_tpu._internal.compile import compiler
from tests import seed_test_utils

# CPU-only test hosts do not auto-register the TPU PrivateUse1 backend name.
if torch._C._get_privateuse1_backend_name() != "tpu":  # pylint: disable=protected-access
  torch.utils.rename_privateuse1_backend("tpu")


class CompilerHelpersTest(seed_test_utils.RepeatableTest):

  @parameterized.named_parameters(
      dict(
          testcase_name="contiguous_full_storage",
          make_value=lambda: torch.zeros(4, 8),
          expected=True,
      ),
      dict(
          testcase_name="scalar",
          make_value=lambda: torch.tensor(1.0),
          expected=True,
      ),
      dict(
          testcase_name="empty",
          make_value=lambda: torch.empty(0, 4),
          expected=True,
      ),
      dict(
          testcase_name="none",
          make_value=lambda: None,
          expected=False,
      ),
      dict(
          testcase_name="int",
          make_value=lambda: 42,
          expected=False,
      ),
      dict(
          testcase_name="sparse_non_strided",
          make_value=lambda: torch.sparse_coo_tensor(
              torch.tensor([[0], [1]]), torch.tensor([1.0]), (2, 2)
          ),
          expected=False,
      ),
      dict(
          testcase_name="nonzero_storage_offset",
          make_value=lambda: torch.zeros(4, 8)[1:],
          expected=False,
      ),
      dict(
          testcase_name="partial_slice_zero_offset",
          make_value=lambda: torch.zeros(4, 8)[:2],
          expected=False,
      ),
      dict(
          testcase_name="transposed",
          make_value=lambda: torch.zeros(4, 8).t(),
          expected=False,
      ),
      dict(
          testcase_name="strided_slice",
          make_value=lambda: torch.zeros(4, 8)[:, ::2],
          expected=False,
      ),
  )
  def test_is_full_storage_contiguous(
      self, make_value: Callable[[], Any], expected: bool
  ):
    self.assertEqual(
        compiler.is_full_storage_contiguous(make_value()), expected
    )

  def test_is_full_storage_contiguous_symbolic_fake_tensor(self):
    shape_env = symbolic_shapes.ShapeEnv()
    with fake_tensor_mod.FakeTensorMode(shape_env=shape_env):
      sym_dim = shape_env.create_unbacked_symint()
      symbolic_tensor = torch.empty((sym_dim, 8))
      self.assertFalse(compiler.is_full_storage_contiguous(symbolic_tensor))

  def test_mark_pinned_host_inputs_preserves_descriptor_without_top_level_reload(
      self,
  ):
    graph = torch.fx.Graph()
    p0 = graph.placeholder("p0")
    p1 = graph.placeholder("p1")
    desc0 = _aot_descriptors.PlainAOTInput(0)
    desc1 = _aot_descriptors.PlainAOTInput(1)
    p0.meta["desc"] = desc0
    p1.meta["desc"] = desc1
    graph.output((p0, p1))
    gm = torch.fx.GraphModule({}, graph)

    with fake_tensor_mod.FakeTensorMode():
      fake_inputs = [
          torch.empty((4,), device="tpu"),
          torch.empty((4,), device="tpu"),
      ]
      fake_inputs[0]._is_pinned_host = True  # pylint: disable=protected-access
      pinned_descs = _backend._get_pinned_host_inputs(fake_inputs[0], desc0)  # pylint: disable=protected-access
      self.assertEqual(pinned_descs, {desc0})
      self.assertEmpty(_backend._get_pinned_host_inputs(fake_inputs[1], desc1))  # pylint: disable=protected-access

      fresh_fakes = [
          torch.empty((4,), device="tpu"),
          torch.empty((4,), device="tpu"),
      ]
      _backend._mark_pinned_host_inputs(gm, fresh_fakes, pinned_descs)  # pylint: disable=protected-access
      self.assertTrue(compiler.is_pinned_host_tensor(fresh_fakes[0]))
      self.assertFalse(compiler.is_pinned_host_tensor(fresh_fakes[1]))

  @parameterized.named_parameters(
      dict(
          testcase_name="tpu_pinned_copies_both",
          src_device="tpu",
          src_layout="src_layout",
          src_pinned=True,
          dst_layout=None,
          dst_pinned=False,
          expected_layout="src_layout",
          expected_pinned=True,
      ),
      dict(
          testcase_name="tpu_unpinned_leaves_unset",
          src_device="tpu",
          src_layout=None,
          src_pinned=False,
          dst_layout=None,
          dst_pinned=False,
          expected_layout=None,
          expected_pinned=False,
      ),
      dict(
          testcase_name="cpu_pinned_attr_copied",
          src_device="cpu",
          src_layout=None,
          src_pinned=True,
          dst_layout=None,
          dst_pinned=False,
          expected_layout=None,
          expected_pinned=True,
      ),
      dict(
          testcase_name="preserves_existing_dst_metadata",
          src_device="tpu",
          src_layout="src_layout",
          src_pinned=False,
          dst_layout="dst_layout",
          dst_pinned=True,
          expected_layout="dst_layout",
          expected_pinned=True,
      ),
  )
  def test_copy_tpu_tensor_metadata(
      self,
      src_device: str,
      src_layout: str | None,
      src_pinned: bool,
      dst_layout: str | None,
      dst_pinned: bool,
      expected_layout: str | None,
      expected_pinned: bool,
  ):
    with fake_tensor_mod.FakeTensorMode():
      src = torch.empty((4,), device=src_device)
      dst = torch.empty((4,), device="tpu")
    if src_layout is not None:
      setattr(src, "_tpu_device_layout", src_layout)
    if src_pinned:
      setattr(src, "_is_pinned_host", True)
    if dst_layout is not None:
      setattr(dst, "_tpu_device_layout", dst_layout)
    if dst_pinned:
      setattr(dst, "_is_pinned_host", True)

    compiler.copy_tpu_tensor_metadata(src, dst)

    self.assertEqual(getattr(dst, "_tpu_device_layout", None), expected_layout)
    self.assertEqual(compiler.is_pinned_host_tensor(dst), expected_pinned)

  def test_copy_tpu_tensor_metadata_non_tensor_src(self):
    with fake_tensor_mod.FakeTensorMode():
      dst = torch.empty((4,), device="tpu")

    compiler.copy_tpu_tensor_metadata(42, dst)

    self.assertFalse(hasattr(dst, "_tpu_device_layout"))
    self.assertFalse(compiler.is_pinned_host_tensor(dst))


if __name__ == "__main__":
  absltest.main()
