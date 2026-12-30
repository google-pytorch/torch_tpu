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

"""API for providing XLA specific annotations on torch tensors."""

from collections.abc import Sequence
import dataclasses
import torch
from torch_tpu._internal.device_utils import annotations_py
from torch_tpu._internal.utils import annotations as api_annotations

field = dataclasses.field
dataclass = dataclasses.dataclass


@api_annotations.experimental("On-device layout of TPU tensors.")
@dataclass
class TpuLayout:
  """Mimics layout class from xla/layout.h.

  Attributes:
    minor_to_major: The minor-to-major ordering of dimensions.
    tiles: The tiling of the layout. Each tile is a list of integers
      representing the tile dimensions.
    element_size_in_bits: The size of the element in bits, if it is a sub-byte
      type.
  """

  minor_to_major: list[int]
  tiles: list[list[int]] = field(default_factory=list)
  element_size_in_bits: int = 0

  __tt_api_stages__ = {
      "minor_to_major": api_annotations.ApiStageInfo(
          stage=api_annotations.Stage.EXPERIMENTAL,
          reason="Minor-to-major ordering of dimensions.",
      ),
      "tiles": api_annotations.ApiStageInfo(
          stage=api_annotations.Stage.EXPERIMENTAL,
          reason="Tiling of the layout.",
      ),
      "element_size_in_bits": api_annotations.ApiStageInfo(
          stage=api_annotations.Stage.EXPERIMENTAL,
          reason="Element size in bits, for sub-byte types.",
      ),
  }


@api_annotations.forbid_in_torch_compile(
    "The layout hint only applies to eager host-to-device copies, which never "
    "occur inside a compiled graph."
)
@api_annotations.experimental(
    "Context manager for setting the layout hint for TPU tensors."
)
class LayoutContext:
  """Context manager to set the layout hint for TPU tensors.

  Usage:
    layout = TpuLayout(minor_to_major=[1, 0], tiles=[[16, 128], [2, 1]])
    with LayoutContext(layout):
      # All TPU tensors created in this block will be created with the
      # specified layout.
      ...
  """

  def __init__(self, layout: TpuLayout):
    """Initializes the LayoutContext.

    Usage:
      with LayoutContext(layout):
        ...

    Args:
      layout: The TpuLayout instance.
    """
    if not isinstance(layout, TpuLayout):
      raise TypeError("layout must be an instance of TpuLayout")
    self._layout = layout

  def __enter__(self):
    annotations_py.enter_layout_context(
        self._layout.minor_to_major,
        self._layout.tiles,
        self._layout.element_size_in_bits,
    )

  def __exit__(self, *args):
    annotations_py.exit_layout_context()


@api_annotations.experimental("Getter for the on-device layout of TPU tensors.")
def get_device_layout_if_materialized(
    tensor: torch.Tensor,
) -> tuple[Sequence[int], Sequence[Sequence[int]], int] | None:
  """Returns the fields of the `TpuLayout` of a TPU tensor's device buffer.

  Args:
    tensor: A TPU tensor.

  Returns:
    The `(minor_to_major, tiles, element_size_in_bits)` fields of the tensor's
    `TpuLayout`, or None if the tensor has no device buffer yet, e.g. because
    the computation that produces it hasn't started.
  """
  from torch_tpu._internal.compile import tpu_torch_compile  # pylint: disable=g-import-not-at-top

  return tpu_torch_compile.get_device_layout_if_materialized(tensor)


@api_annotations.experimental(
    "Getter for the default PJRT device layout of a TPU tensor shape and dtype."
)
def get_default_layout(
    dtype: torch.dtype,
    shape: Sequence[int],
) -> tuple[Sequence[int], Sequence[Sequence[int]], int]:
  """Returns the default PJRT device layout for `(dtype, shape)`.

  Args:
    dtype: Element `torch.dtype` of the tensor.
    shape: Tensor dimensions (e.g. `tensor.shape` or a sequence of ints).

  Returns:
    The `(minor_to_major, tiles, element_size_in_bits)` fields of the default
    PJRT `TpuLayout` for `(dtype, shape)`.

  Raises:
    RuntimeError: If `dtype` or `shape` is invalid or the TPU runtime is
      unavailable.
  """
  from torch_tpu._internal.compile import tpu_torch_compile  # pylint: disable=g-import-not-at-top

  return tpu_torch_compile.get_default_layout(
      dtype, list(shape), fallback_on_unavailable=False
  )
