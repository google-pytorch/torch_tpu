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

"""TorchTPU-specific configs for PyTorch device-generic tests.

For official documentation and guidance, see
https://github.com/pytorch/pytorch/blob/main/docs/source/accelerator/testing.md.
"""

from collections.abc import Mapping, Sequence
from typing import Final, TypeAlias, TypeVar
import unittest

import torch
from torch.testing._internal.opinfo import core as opinfo_core
from torch_tpu._internal.utils import hardware
from torch_tpu._internal.utils import utils


def _xfail(
    cls_name: str,
    test_name: str,
    *,
    dtypes: Sequence[torch.dtype] | None = None,
) -> opinfo_core.DecorateInfo:
  """Marks TPU variants of `@ops` / `@modules` tests as expected failures."""
  return opinfo_core.DecorateInfo(
      unittest.expectedFailure, cls_name, test_name, dtypes=dtypes
  )


def _skip(
    cls_name: str,
    test_name: str,
    *,
    dtypes: Sequence[torch.dtype] | None = None,
) -> opinfo_core.DecorateInfo:
  """Skips TPU variants of `@ops` / `@modules` tests, e.g. crashing ones."""
  return opinfo_core.DecorateInfo(
      unittest.skip("Skipped on TPU"), cls_name, test_name, dtypes=dtypes
  )


# Decorators applied to OpInfo-based tests, i.e. tests parametrized by `@ops`,
# for TPU.
#
# Keyed by test module and then by `OpInfo.full_name`, e.g.
# "div.floor_rounding". Each `DecorateInfo` applies its decorators, e.g.
# `unittest.skip`, `unittest.expectedFailure`, `toleranceOverride`, to the TPU
# variants of the given generic test class and method, optionally narrowed down
# by dtypes, e.g.
#
#   DecorateInfo(
#       unittest.expectedFailure, "TestCommon", "test_out", dtypes=(torch.int8,)
#   )
#
# Unlike `TEST_EXCLUSIONS`, which cannot tell apart the ops of an `@ops` test,
# this targets individual ops and dtypes of a test method.
OP_OVERRIDES: Final[
    Mapping[str, Mapping[str, Sequence[opinfo_core.DecorateInfo]]]
] = {
    # go/keep-sorted start block=yes
    # go/keep-sorted end
}

# Decorators applied to ModuleInfo-based tests, i.e. tests parametrized by
# `@modules`, for TPU.
#
# Same as `OP_OVERRIDES`, but keyed by test module and then by
# `ModuleInfo.name`, e.g. "nn.Linear".
MODULE_OVERRIDES: Final[
    Mapping[str, Mapping[str, Sequence[opinfo_core.DecorateInfo]]]
] = {
    # go/keep-sorted start block=yes
    "test_modules": {
        "nn.AdaptiveMaxPool1d": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.AdaptiveMaxPool2d": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.AdaptiveMaxPool3d": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_forward",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_save_load",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.BCEWithLogitsLoss": [
            _xfail("TestModule", "test_forward", dtypes=(torch.float32,)),
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.BatchNorm2d": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.BatchNorm3d": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.Bilinear": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _xfail("TestModule", "test_forward", dtypes=(torch.float32,)),
        ],
        "nn.CTCLoss": [
            _skip("TestModule", "test_cpu_gpu_parity", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_forward",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.ConstantPad2d": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.ConstantPad3d": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.Conv1d": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
        ],
        "nn.Conv2d": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.Conv3d": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _skip("TestModule", "test_grad", dtypes=(torch.float64,)),
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.ConvTranspose1d": [
            _skip(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.complex128,)
            ),
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.complex32, torch.complex64, torch.float32),
            ),
            _xfail(
                "TestModule", "test_factory_kwargs", dtypes=(torch.complex32,)
            ),
            _skip("TestModule", "test_forward", dtypes=(torch.complex128,)),
            _xfail("TestModule", "test_forward", dtypes=(torch.complex32,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.complex32,),
            ),
            _skip(
                "TestModule", "test_memory_format", dtypes=(torch.complex128,)
            ),
            _xfail(
                "TestModule", "test_memory_format", dtypes=(torch.complex32,)
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.complex32,),
            ),
            _skip(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.complex128,),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.complex32,),
            ),
            _xfail("TestModule", "test_repr", dtypes=(torch.complex32,)),
            _skip("TestModule", "test_save_load", dtypes=(torch.complex128,)),
            _xfail("TestModule", "test_save_load", dtypes=(torch.complex32,)),
            _xfail("TestModule", "test_to", dtypes=(torch.float32,)),
        ],
        "nn.ConvTranspose2d": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.complex32, torch.complex64, torch.float32),
            ),
            _xfail(
                "TestModule", "test_factory_kwargs", dtypes=(torch.complex32,)
            ),
            _skip("TestModule", "test_forward", dtypes=(torch.complex128,)),
            _xfail("TestModule", "test_forward", dtypes=(torch.complex32,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.complex32,),
            ),
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.complex32,),
            ),
            _skip(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.complex128,),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.complex32,),
            ),
            _xfail("TestModule", "test_repr", dtypes=(torch.complex32,)),
            _skip("TestModule", "test_save_load", dtypes=(torch.complex128,)),
            _xfail("TestModule", "test_save_load", dtypes=(torch.complex32,)),
            _xfail("TestModule", "test_to", dtypes=(torch.float32,)),
        ],
        "nn.ConvTranspose3d": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.complex32, torch.complex64, torch.float32),
            ),
            _xfail(
                "TestModule", "test_factory_kwargs", dtypes=(torch.complex32,)
            ),
            _skip("TestModule", "test_forward", dtypes=(torch.complex128,)),
            _xfail("TestModule", "test_forward", dtypes=(torch.complex32,)),
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.complex32,),
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.complex32,),
            ),
            _skip(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.complex128,),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.complex32,),
            ),
            _xfail("TestModule", "test_repr", dtypes=(torch.complex32,)),
            _skip("TestModule", "test_save_load", dtypes=(torch.complex128,)),
            _xfail("TestModule", "test_save_load", dtypes=(torch.complex32,)),
            _xfail("TestModule", "test_to", dtypes=(torch.float32,)),
        ],
        "nn.CrossEntropyLoss": [
            _skip("TestModule", "test_cpu_gpu_parity", dtypes=(torch.float64,)),
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float16,)
            ),
            _xfail(
                "TestModule",
                "test_errors",
                dtypes=(torch.float16, torch.float32, torch.float64),
            ),
            _skip("TestModule", "test_forward", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_forward", dtypes=(torch.float16,)),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _skip(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float64,),
            ),
            _skip(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float64,),
            ),
            _skip("TestModule", "test_save_load", dtypes=(torch.float64,)),
        ],
        "nn.Embedding": [
            _xfail(
                "TestModule",
                "test_errors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.FractionalMaxPool2d": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_forward",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_save_load",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.FractionalMaxPool3d": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_forward",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_save_load",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.GELU": [
            _skip("TestModule", "test_grad", dtypes=(torch.float64,)),
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.GRU": [
            _skip("TestModule", "test_cpu_gpu_parity", dtypes=(torch.float64,)),
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _skip("TestModule", "test_forward", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _skip("TestModule", "test_memory_format", dtypes=(torch.float64,)),
            _skip(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float64,),
            ),
            _skip(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float64,),
            ),
            _skip("TestModule", "test_save_load", dtypes=(torch.float64,)),
        ],
        "nn.GRUCell": [
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.GroupNorm": [
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(
                    torch.bfloat16,
                    torch.float16,
                    torch.float32,
                    torch.float64,
                ),
            ),
        ],
        "nn.Hardshrink": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_forward",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_save_load",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.Hardswish": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.HuberLoss": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_forward",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_save_load",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.LSTM": [
            _skip("TestModule", "test_cpu_gpu_parity", dtypes=(torch.float64,)),
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _skip("TestModule", "test_forward", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _skip("TestModule", "test_memory_format", dtypes=(torch.float64,)),
            _skip(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float64,),
            ),
            _skip(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
            _skip("TestModule", "test_save_load", dtypes=(torch.float64,)),
        ],
        "nn.LSTMCell": [
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.LazyConv1d": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
        ],
        "nn.LazyConv2d": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.LazyConv3d": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.LazyConvTranspose1d": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
        ],
        "nn.LazyConvTranspose2d": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.LazyConvTranspose3d": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
        ],
        "nn.Linear": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
        ],
        "nn.LinearCrossEntropyLoss": [
            _skip("TestModule", "test_cpu_gpu_parity", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.bfloat16, torch.float32),
            ),
            _xfail(
                "TestModule",
                "test_errors",
                dtypes=(
                    torch.bfloat16,
                    torch.float16,
                    torch.float32,
                    torch.float64,
                ),
            ),
            _skip("TestModule", "test_forward", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_forward", dtypes=(torch.float32,)),
            _skip("TestModule", "test_memory_format", dtypes=(torch.float64,)),
            _skip(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(
                    torch.bfloat16,
                    torch.float16,
                    torch.float32,
                    torch.float64,
                ),
            ),
            _skip(
                "TestModule",
                "test_save_load",
                dtypes=(torch.bfloat16, torch.float16, torch.float64),
            ),
        ],
        "nn.LogSigmoid": [
            _xfail("TestModule", "test_forward", dtypes=(torch.float32,)),
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.LogSoftmax": [
            _xfail("TestModule", "test_forward", dtypes=(torch.float32,)),
        ],
        "nn.MaxPool1d": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float64,)
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_memory_format", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float64,),
            ),
        ],
        "nn.MaxPool2d": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float64,)
            ),
            _xfail(
                "TestModule",
                "test_errors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float64,),
            ),
        ],
        "nn.MaxPool3d": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float64,)
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float64,),
            ),
        ],
        "nn.Mish": [
            _xfail(
                "TestModule",
                "test_check_inplace",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_forward",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_save_load",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.MultiLabelMarginLoss": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_forward",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_save_load",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.MultiMarginLoss": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_errors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_forward",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_save_load",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.MultiheadAttention": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _skip("TestModule", "test_grad", dtypes=(torch.float64,)),
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.NLLLoss": [
            _xfail(
                "TestModule",
                "test_errors",
                dtypes=(torch.float32, torch.float64),
            ),
            _skip("TestModule", "test_forward", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.PReLU": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.RMSNorm": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.RNN": [
            _skip("TestModule", "test_grad", dtypes=(torch.float64,)),
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _skip(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.float64,),
            ),
            _skip(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float64,),
            ),
        ],
        "nn.ReLU": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.ReLU6": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.ReflectionPad2d": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.ReflectionPad3d": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.ReplicationPad2d": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.ReplicationPad3d": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.SELU": [
            _skip("TestModule", "test_grad", dtypes=(torch.float64,)),
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.SiLU": [
            _skip("TestModule", "test_grad", dtypes=(torch.float64,)),
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.Sigmoid": [
            _skip("TestModule", "test_grad", dtypes=(torch.float64,)),
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.SmoothL1Loss": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_forward",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_save_load",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.Softplus": [
            _skip("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.Softshrink": [
            _xfail(
                "TestModule",
                "test_cpu_gpu_parity",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_forward",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _xfail(
                "TestModule",
                "test_if_train_and_eval_modes_differ",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_multiple_device_transfer",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float32, torch.float64),
            ),
            _xfail(
                "TestModule",
                "test_save_load",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.Transformer": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _skip("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _skip(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float64,),
            ),
        ],
        "nn.TransformerDecoderLayer": [
            _skip("TestModule", "test_cpu_gpu_parity", dtypes=(torch.float64,)),
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _skip("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
            _skip(
                "TestModule",
                "test_non_contiguous_tensors",
                dtypes=(torch.float64,),
            ),
        ],
        "nn.TransformerEncoder": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _skip("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.TransformerEncoderLayer": [
            _xfail(
                "TestModule", "test_cpu_gpu_parity", dtypes=(torch.float32,)
            ),
            _skip("TestModule", "test_forward", dtypes=(torch.float32,)),
            _skip("TestModule", "test_grad", dtypes=(torch.float64,)),
            _xfail("TestModule", "test_gradgrad", dtypes=(torch.float64,)),
        ],
        "nn.ZeroPad2d": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
        "nn.ZeroPad3d": [
            _xfail(
                "TestModule",
                "test_memory_format",
                dtypes=(torch.float32, torch.float64),
            ),
        ],
    },
    # go/keep-sorted end
}

# Generic test classes or methods excluded from instantiation for TPU.
#
# Keyed by test module, tests are identified by their generic class and method
# names, e.g. `TestOps` instead of `TestOpsTPU`. In this way, one entry covers
# all instantiated variants of a test. Use "*" to exclude a whole class.
#
# To exclude only certain dtype variants generated by `@dtypes` / `@dtypesIf`,
# map method names to `{"dtypes": [...]}` (or "*" for all variants), e.g.
#
#   "TestTorchDeviceType": {
#       "test_broadcast": "*",
#       "test_bytes_to_scalar": { "dtypes": [torch.complex64] }
#   }
# `torch.float8_e5m3fnu` was added in PyTorch 2.16; guard the lookup so this
# module still imports on older supported PyTorch releases (e.g., 2.15).
_FLOAT8_E5M3FNU_DTYPES: Final[Sequence[torch.dtype]] = (
    (getattr(torch, "float8_e5m3fnu"),)
    if hasattr(torch, "float8_e5m3fnu")
    else ()
)

_T = TypeVar("_T")

_TPU_SPEC: Final = hardware.get_tpu_spec()


def _if_tpu_v7(v7_value: _T, other_value: _T) -> _T:
  """Returns `v7_value` on TPU v7x and `other_value` otherwise."""
  if _TPU_SPEC is not None and _TPU_SPEC.version == hardware.TpuVersion.V7:
    return v7_value
  return other_value


def _only_before_libtpu(
    min_version: tuple[int, ...], exclusions: Mapping[str, _T]
) -> dict[str, _T]:
  """Returns `exclusions` when OSS libtpu is older than `min_version`."""
  version = utils.libtpu_version()
  if version is not None and version < min_version:
    return dict(exclusions)
  return {}


def _if_oss(oss_value: _T, internal_value: _T) -> _T:
  """Returns `oss_value` in OSS, or `internal_value` in Google-internal build.

  Python counterpart of `if_oss` in build_files/build_defs.bzl, e.g. to exclude
  tests that fail due to Google-specific test environment issues only, which
  still run in OSS:

    "TestFoo": [
        "test_bar",
        *_if_oss([], ["test_baz"]),
    ]

  Args:
    oss_value: The value to return in OSS.
    internal_value: The value to return in Google-internal build.
  """
  return oss_value  # copybara:comment(oss-only)
  # copybara:uncomment return internal_value


_MethodExclusion: TypeAlias = str | Mapping[str, Sequence[torch.dtype]]
_ClassExclusions: TypeAlias = (
    str | Sequence[str] | Mapping[str, _MethodExclusion]
)
_TestExclusions: TypeAlias = Mapping[str, Mapping[str, _ClassExclusions]]

TEST_EXCLUSIONS: Final[_TestExclusions] = {
    # TODO(b/573758862): track per-test exclusion reasons and triage.
    # go/keep-sorted start block=yes
    "distributed/_composable/fsdp/test_fully_shard_comm": {
        # TODO(b/581257203): Re-enable once multi-threaded FSDP stream sync is fixed.
        "TestFullyShardCustomAllocation": ["test_strided_allocation"],
    },
    "distributed/pipelining/test_microbatch": {
        "MicrobatchTestsDevices": [
            "test_split_block_mask",
        ],
    },
    "distributed/test_multi_threaded_pg": {
        "TestCollectivesWithBaseClassDevice": [
            "test_collectives_issued_from_side_stream",
        ],
    },
    "distributions/test_constraints": {
        "TestConstraintsDevice": ["test_constraint"],
    },
    "dynamo/test_activation_checkpointing": {
        "ActivationCheckpointingRngStateTests": [
            "test_compile_checkpoint_random_op_input_dim_matches_rng_state",
        ],
        "ActivationCheckpointingViaTagsTests": [
            "test_autocast_flash_attention",
            "test_compile_selective_checkpoint_random_op",
            "test_pattern_matcher",
            "test_tags_dropout",
            "test_tags_rand",
            "test_tags_recomputed_rand",
        ],
    },
    "dynamo/test_debug_utils": {
        "TestInductorConfigOverrideIntegration": [
            "test_config_override_backward_propagation",
        ],
    },
    "dynamo/test_functions": {
        "FunctionTestsDevice": [
            "test_capture_triton_handled_during_tracing",
            "test_device_manual_seed",
            "test_wrap_triton_handled_during_tracing",
        ],
    },
    "dynamo/test_fx_annotate": {
        "AnnotateTestsDevice": [
            "test_flex_attention_backward_tag_does_not_leak"
        ],
    },
    "dynamo/test_repros": {
        "ReproTestsDevice": [
            "test_layer_norm_mixed_dtype_aot_eager_decomp_partition_errors",
            "test_mem_leak_guards",
            "test_memleak_when_graph_input_has_tensor_attr",
            "test_tensor_set_data_cross_device",
            "test_tensor_set_data_cross_device_placeholder_metadata",
            "test_torch_device_is_initialized",
            *_if_oss(
                [],
                [
                    "test_custom_op_mutation_with_noop_add",
                    "test_data_attr_mutation_with_noop_add",
                ],
            ),
        ],
    },
    "dynamo/test_streams": {
        "TestStreams": [
            "test_event_record_wait_on_default_stream",
            "test_event_synchronize_control_deps_e2e",
            "test_event_synchronize_inductor_lowering",
            "test_inductor_lowering",
            "test_nested_compile_in_backend_preserves_user_objects",
            "test_record_stream_inductor_output_code",
            "test_synchronize_explicit_none_matches_no_arg",
        ],
    },
    "export/test_experimental": {
        "TestExperimentDevice": [
            "test_aot_export_flex_attention_with_blockmask_placeholders",
        ],
    },
    "export/test_export": {
        "TestExportDevice": [
            "test_non_strict_export_distribution_validation",
        ],
    },
    "functorch/test_eager_transforms": {
        "TestCompileTransforms": [
            "test_compile_dynamic_grad_vjp_trace_pytree",
            "test_compile_vmap_hessian",
            "test_grad_deprecated_api",
        ],
        "TestCompileTransformsDevice": [
            "test_compile_dynamic_grad_vjp_trace_pytree",
            "test_compile_vmap_hessian",
            "test_grad_deprecated_api",
        ],
        "TestExamplesCorrectness": [
            "test_maml_omniglot",
            "test_resnet18_per_sample_grads",
        ],
        "TestExamplesCorrectnessDevice": [
            "test_maml_omniglot",
            "test_resnet18_per_sample_grads",
        ],
        "TestFunctionalize": [
            "test_multioutput_inplace_slice_view",
        ],
        "TestFunctionalizeDevice": [
            "test_multioutput_inplace_slice_view",
        ],
        "TestHessian": [
            "test_hessian_vectorize_correctness_multi_input",
        ],
        "TestHessianDevice": [
            "test_hessian_vectorize_correctness_multi_input",
        ],
        "TestHigherOrderOperatorInteraction": [
            "test_basic_sum",
            "test_grad_grad_sum",
            "test_grad_sum",
            "test_no_grad_inside_grad",
            "test_no_grad_outside_grad",
            "test_vmap_grad_sum",
            "test_vmap_sum",
        ],
        "TestJac": [
            "test_against_reference_multi_input",
            "test_against_reference_multi_input_multi_output",
        ],
        "TestJacDevice": [
            "test_against_reference_multi_input",
            "test_against_reference_multi_input_multi_output",
        ],
        "TestVmapOfGrad": [
            "test_per_sample_grads_embeddingnet",
            "test_per_sample_grads_simple",
        ],
        "TestVmapOfGradDevice": [
            "test_per_sample_grads_embeddingnet",
            "test_per_sample_grads_simple",
        ],
    },
    "inductor/test_flex_attention": {
        "TestBlockMask": [
            "test_backward_error_with_none_q_indices",
            "test_block_mask_check_does_not_specialize_backed_dynamic_length",
            "test_block_mask_vs_sequence_lengths",
            "test_broadcasted_head_block_mask",
            "test_compiling_create_block_mask_no_recompile",
            "test_create_is_cuda_graphable",
            "test_eager_tracing_correctness",
            "test_flex_attention_poison_mod_bwd",
            "test_flex_attention_poison_mod_fwd",
            "test_flex_attention_poisoned_rel_logits",
            "test_forward_pass_with_none_q_indices",
            "test_upcast_appropriately",
        ],
        "TestFlexAttention": "*",
        "TestLearnableBiases": "*",
        "TestPagedAttention": "*",
    },
    "inductor/test_slice_scatter_chunking": {
        "TestSliceScatterChunking": [
            "test_functionalized_copy_chain_compile",
            "test_nested_region_output_fusibility",
        ],
    },
    "nn/test_convolution": {
        "TestConvolutionNNDevice": [
            "test_Conv2d_depthwise_naive_groups",
            "test_Conv2d_inconsistent_types_on_accelerator_without_cudnn",
            "test_Conv2d_size_1_kernel",
            "test_Conv3d_depthwise_naive_groups",
            "test_ConvTranspose2d_size_1_kernel",
            "test_conv1d_vs_scipy",
            # TODO(b/587476687): Re-enable once conv preserves channels_last.
            "test_conv2d_depthwise_large_filter",
            # TODO(b/587476687): Re-enable once conv preserves channels_last.
            "test_conv2d_nhwc",
            "test_conv2d_vs_scipy",
            # TODO(b/587476687): Re-enable once conv preserves channels_last_3d.
            "test_conv3d_ndhwc",
            "test_conv3d_same_padding_backward",
            "test_conv3d_vs_scipy",
            "test_conv_backend",
            "test_conv_empty_channel",
            "test_conv_inputs_device_mismatch",
            "test_conv_mismatch_memory_format",
            # TODO(b/587476687): Re-enable once conv preserves channels_last.
            "test_conv_not_mutate_stride",
            "test_convert_conv2d_weight_memory_format",
            "test_convert_conv3d_weight_memory_format",
            "test_slow_conv_dilated2d_unbatched",
            "test_slow_conv_dilated3d_unbatched",
            "test_slow_conv_transpose3d_kernel_size_mismatch",
            "test_thnn_conv_strided_padded_dilated",
        ],
    },
    "nn/test_dropout": {
        "TestDropoutNNDeviceType": [
            "test_Dropout",
        ],
    },
    "nn/test_embedding": {
        "TestEmbeddingNNDeviceType": [
            "test_EmbeddingBag_empty_per_sample_weights_and_offsets",
            "test_EmbeddingBag_per_sample_weights_and_new_offsets",
            "test_EmbeddingBag_per_sample_weights_and_no_offsets",
            "test_EmbeddingBag_per_sample_weights_and_offsets",
            "test_embedding_backward_atomic_accumulate_kernel",
            "test_embedding_bag_device",
            "test_embedding_bag_out_of_bounds_idx",
            "test_embedding_dense_grad",
            "test_embedding_float_indices_error",
            "test_embedding_scalar_weight_error",
        ],
    },
    "nn/test_init": {
        "TestNNInitDevice": [
            "test_trunc_normal_narrow_interval",
            "test_trunc_normal_unique_values",
        ],
    },
    "nn/test_multihead_attention": {
        "TestMultiheadAttentionNNDeviceType": [
            "test_fast_path_check_with_mask_does_not_break_in_compile",
            "test_multihead_attn_fast_path_query_and_bias_have_different_dtypes",
            "test_multihead_self_attn_two_masks_fast_path",
        ],
    },
    "nn/test_pooling": {
        "TestPoolingNNDevice": [
            "test_AdaptiveMaxPool1d_indices",
            "test_AdaptiveMaxPool2d_indices",
            "test_AdaptiveMaxPool3d_indices",
            "test_AdaptiveMaxPool_zero_batch_dim",
            "test_FractionalMaxPool2d_zero_batch",
            "test_FractionalMaxPool2d_zero_out_size",
            "test_FractionalMaxPool2d_zero_samples",
            "test_FractionalMaxPool3d_zero_batch",
            "test_FractionalMaxPool3d_zero_out_size",
            "test_FractionalMaxPool3d_zero_samples",
            "test_MaxPool_zero_batch_dim",
            "test_MaxPool3d_errors",
            "test_MaxUnpool_zero_batch_dim",
            "test_adaptive_avg_pooling_backward_fails",
            "test_adaptive_avg_pooling_nhwc_overflow",
            "test_adaptive_avg_pooling_overflow",
            "test_adaptive_pooling_avg_nhwc",
            "test_adaptive_pooling_avg_nhwc_non_contiguous",
            "test_adaptive_pooling_empty_output_size",
            "test_adaptive_pooling_max_nhwc",
            "test_adaptive_pooling_no_suppot_input",
            "test_fractional_max_pool2d",
            "test_fractional_max_pool3d",
            "test_fractional_max_pool_nan_inf",
            "test_max_pool3d_ndhwc",
            "test_max_pool_nan_inf",
            "test_maxpool_indices_no_batch_dim",
            "test_pool_invalid_size",
            "test_pooling_bfloat16",
            "test_pooling_zero_stride",
        ],
    },
    "profiler/test_execution_trace": {
        "TestExecutionTrace": [
            "test_execution_trace_env_enabled_with_kineto",
            "test_execution_trace_with_kineto",
        ],
    },
    "profiler/test_profiler": {
        "TestProfilerDevice": [
            "test_activity_filter_empty_list",
            "test_basic_chrome_trace",
            "test_basic_profile",
            "test_dynamic_toggle",
            "test_kineto_kernel_metadata_in_trace",
            "test_kineto_profiler_with_environment_variable",
            "test_memory_profiler",
            "test_overhead_activities_own_no_device_time",
            "test_profile_all_threads",
            "test_region_device_time",
            "test_trace_only_export_matches_default",
        ],
        "TestProfilerEventsParityDevice": [
            "test_profiler_flow_events_parity",
        ],
        "TestPythonChromeTraceExport": [
            "test_python_export_gzip",
            "test_python_export_matches_kineto",
            "test_python_export_plain_json",
        ],
    },
    "quantization/core/experimental/test_bits": {
        "TestBits": [
            "test_cat",
            "test_types",
        ],
    },
    "quantization/core/experimental/test_floatx": {
        "TestFloat4Dtype": [
            "test_cast_raises_on_host",
            "test_float4_e2m1fn_x2",
            # TPU stores float4_e2m1fn_x2 unpacked along the stride-1 dim, so
            # transposed views do not preserve packed-byte equality.
            "test_float4_e2m1fn_x2_bytes",
        ],
        "TestFloat6E2M3FNx4": "*",
        "TestFloat8Dtype": {
            "test_cast_round_trip": "*",
            "test_cat": {"dtypes": _FLOAT8_E5M3FNU_DTYPES},
            "test_creation_with_zeros": {"dtypes": _FLOAT8_E5M3FNU_DTYPES},
            "test_empty": {"dtypes": _FLOAT8_E5M3FNU_DTYPES},
            "test_float8_e8m0fnu_rne_rounding": "*",
            # Renamed from test_float8_e8m0fnu_rne_rounding in PyTorch PR #204208;
            # TPU float32 -> float8_e8m0fnu subnormal rounding differs.
            "test_float8_e8m0fnu_rounding": "*",
            "test_save_load": {"dtypes": _FLOAT8_E5M3FNU_DTYPES},
            "test_special_numbers": {"dtypes": _FLOAT8_E5M3FNU_DTYPES},
            "test_to_string": {"dtypes": _FLOAT8_E5M3FNU_DTYPES},
            "test_type_promotion_fails": {"dtypes": _FLOAT8_E5M3FNU_DTYPES},
        },
        "TestFloat8E5M3FNU": "*",
    },
    "test_accelerator": {
        "TestAccelerator": [
            "test_memory_stats",
        ],
    },
    "test_ao_sparsity": {
        "TestBaseStructuredSparsifierDevice": [
            "test_prune_linear_activation_linear",
            "test_prune_linear_bias_linear",
        ],
    },
    "test_autograd": {
        "TestAutogradDeviceType": [
            "test_checkpointing_without_reentrant_dataparallel",
            "test_graph_save_on_cpu",
            "test_graph_save_on_cpu_device",
            "test_min_max_aminmax_median_backprops_to_all_values",
            "test_pdist_gradgrad",
            "test_pdist_gradgrad_small_p",
            "test_pow_real_negative_base_complex_exponent",
            "test_pyscalar_conversions",
            "test_reentrant_parent_error_on_cpu",
            "test_resize_version_bump",
            "test_scatter_index_reduce_amin_amax_aminmax_backprops_to_all_values",
            "test_sparse_backward",
            "test_sparse_ctor_getter_backward",
            "test_sparse_mask_autograd",
            "test_unused_output_device",
        ],
        "TestAutogradMultipleDispatch": [
            "test_autograd_composite_implicit_and_dispatch_registration",
            "test_autograd_composite_implicit_and_dispatch_registration_nested",
            "test_autograd_multiple_dispatch_registrations",
            "test_autograd_multiple_dispatch_registrations_nested",
        ],
        "TestAutogradThreadShutdown": [
            "test_thread_shutdown",
        ],
        "TestInputGradBuffers": [
            "test_lookup_does_not_deadlock_with_python_dispatch",
        ],
        "TestMultithreadAutogradDevice": [
            "test_dataparallel_saved_tensors_hooks",
        ],
    },
    "test_custom_ops": {
        "TestCustomOpTesting": [
            "test_autograd_registration_check_autograd_kernel",
            "test_autograd_registration_check_compositeimplicitautograd",
            "test_autograd_registration_check_incorrect",
            "test_autograd_registration_check_incorrect_composite",
            "test_incorrect_schema_mutation",
        ],
    },
    "test_dataloader": {
        "TestDataLoaderDevice": [
            "test_custom_batch_pin",
            "test_nested_tensor_multiprocessing",
            "test_sparse_tensor_multiprocessing",
            "test_string_shuffle_pin_memory",
        ],
        "TestDataLoaderMultiProcessingDevice": [
            "test_multiprocessing_contexts",
        ],
    },
    "test_dlpack": {
        "TestTorchDlPack": [
            "test_dlpack_exchange_api",
            "test_dlpack_exchange_api_sliced",
            "test_dlpack_protocol_conversion",
            "test_from_dlpack",
            "test_from_dlpack_dtype",
            "test_from_dlpack_noncontinguous",
        ],
        "TestTorchDlPackDevice": [
            "test_automatically_select_in_creation",
            "test_copy",
            "test_dlpack_conversion_with_diff_streams",
            "test_dlpack_conversion_with_diff_streams_narrow_precision",
            "test_dlpack_conversion_with_streams",
            "test_dlpack_conversion_with_streams_narrow_precision",
            "test_dlpack_exchange_api",
            "test_dlpack_exchange_api_sliced",
            "test_dlpack_protocol_conversion",
            "test_from_dlpack",
            "test_from_dlpack_dtype",
            "test_from_dlpack_noncontinguous",
            "test_needs_copy_error",
            "test_no_copy",
            "test_readonly_wrapper_bare_capsule_is_valid",
        ],
    },
    "test_dynamic_shapes": {
        "TestUnbackedOpsDevice": [
            "test_narrow_with_tensor_start",
        ],
    },
    "test_expanded_weights": {
        "TestExpandedWeightFunctional": [
            "test_cnn_model_mean",
            "test_cnn_model_sum",
            "test_embedding_model",
            "test_expanded_weight_forward",
            "test_group_norm_model",
            "test_instance_norm_model",
            "test_layer_norm_model",
        ],
        "TestExpandedWeightModule": [
            "test_module",
        ],
    },
    "test_fake_tensor": {
        "PropagateRealTensorsTestFakeTensorDevice": "*",
        "TestFakeTensorDevice": [
            "test_aten_set_data_multi_device",
            "test_conv_mismatched_device_error_matches_eager",
            "test_gru",
            "test_index_put_error",
            "test_lstm",
            # Calls aten::upsample_trilinear3d.out, which is not yet implemented for TPU.
            "test_upsample_channels_last_small_channels",
            "test_upsample_channels_last_view_with_size1_batch",
        ],
    },
    "test_indexing": {
        "NumpyTestsDevice": [
            "test_boolean_assignment_value_mismatch",
            "test_boolean_list_indexing",
            "test_broaderrors_indexing",
            "test_trivial_fancy_out_of_bounds",
        ],
        "TestIndexingDevice": (
            dict.fromkeys(
                [
                    "test_advancedindex",
                    "test_bool_indices",
                    "test_byte_mask",
                    "test_byte_mask_accumulate",
                    "test_byte_tensor_assignment",
                    "test_empty_ndim_index",
                    "test_gather_take_along_dim_cross_device",
                    "test_index_add_excluded_dtypes",
                    "test_index_add_smem_stage_alignment_regression",
                    "test_index_copy",
                    "test_index_copy_deterministic",
                    "test_index_copy_scalars",
                    "test_index_fill",
                    "test_index_no_defined_indices",
                    "test_index_put_accumulate_large_tensor",
                    "test_index_put_deterministic_with_optional_tensors",
                    # TODO(https://github.com/pytorch/pytorch/issues/205534): remove
                    # once the upstream test uses a float32 reference.
                    *_if_tpu_v7(["test_index_put_large_indices"], []),
                    "test_index_put_no_defined_indices",
                    "test_index_put_src_datatype",
                    "test_index_reduce",
                    "test_index_select",
                    "test_multi_dimensional_bool_mask",
                    "test_multi_dimensional_bool_mask_assignment",
                    "test_multiple_bool_indices",
                    "test_multiple_byte_mask",
                    "test_setitem_uint64_above_int64_max",
                    "test_take_along_dim",
                ],
                "*",
            )
            # Non-contiguous complex128 views miscopy planes on libtpu < 0.0.54.
            | _only_before_libtpu(
                (0, 0, 54),
                {
                    "test_index_single_dim_element_gather": {
                        "dtypes": [torch.complex128]
                    }
                },
            )
        ),
    },
    "test_legacy_vmap": {
        "TestVmapBatchedGradientLegacyDevice": [
            "test_sigmoid",
            "test_trace",
        ],
    },
    "test_matmul_cuda": {
        "TestMatmulCuda": [
            "test_grouped_gemm_doubly_non_contiguous",
            "test_grouped_gemm_rocm_ck_flag",
        ],
    },
    "test_native_mha": {
        "TestMHADevice": [
            "test_native_multihead_self_attention",
            "test_transform_bias_rescale_qkv",
            "test_transform_bias_rescale_qkv_nested",
        ],
    },
    "test_nn": {
        "TestNNDeviceType": {
            "test_CTCLoss_critical_target_len": "*",
            "test_CTCLoss_lengthchecks": "*",
            "test_CTCLoss_max_threads_launch_bounds": "*",
            "test_CTCLoss_no_batch_dim": "*",
            "test_CTCLoss_zero_infinity": "*",
            "test_CTCLoss_zero_lengths": "*",
            "test_GRU_grad_and_gradgrad": "*",
            "test_InstanceNorm1d_general": "*",
            "test_InstanceNorm2d_general": "*",
            "test_InstanceNorm3d_general": "*",
            "test_LSTM_grad_and_gradgrad": "*",
            "test_MarginLoss_empty": "*",
            "test_MarginLoss_race": "*",
            "test_MarginLoss_warnings": "*",
            "test_Pad_backward_channel_mismatch": "*",
            "test_RNN_input_size_zero": "*",
            "test_ReflectionPad_empty": "*",
            "test_ReflectionPad_fails": "*",
            "test_TransformerEncoderLayer_empty": "*",
            "test_Unfold_empty": "*",
            "test_activations_bfloat16": "*",
            "test_affine_2d_rotate45": "*",
            "test_affine_2d_rotate90": "*",
            "test_affine_2d_rotateRandom": "*",
            "test_affine_3d_rotateRandom": "*",
            "test_batchnorm": "*",
            "test_batchnorm_simple_average": "*",
            "test_batchnorm_simple_average_mixed": "*",
            "test_batchnorm_update_stats": "*",
            "test_clip_grad_norm": "*",
            "test_clip_grad_norm_error_if_nonfinite": "*",
            "test_cross_entropy_label_smoothing_errors": "*",
            "test_ctc_loss_error": "*",
            "test_grid_sample_3d": "*",
            "test_grid_sample_3d_bicubic_double_backward_low_precision": "*",
            "test_grid_sample_3d_bicubic_far_coordinates": "*",
            "test_grid_sample_3d_bicubic_forward_ad": "*",
            "test_grid_sample_3d_bicubic_last_voxel_of_a_wide_axis": "*",
            "test_grid_sample_3d_bicubic_matches_2d": "*",
            "test_grid_sample_3d_bicubic_non_finite": "*",
            "test_grid_sample_3d_bicubic_one_sided_grad": "*",
            "test_grid_sample_backward_error_checking": "*",
            "test_grid_sample_bfloat16_precision": "*",
            "test_grid_sample_double_backward_drops_masked_taps": "*",
            "test_grid_sample_error_checking": "*",
            "test_grid_sample_half_precision": "*",
            "test_grid_sample_large": "*",
            "test_gumbel_softmax": {"dtypes": [torch.float64]},
            "test_hardswish_inplace_overlap": "*",
            "test_huber_loss_mixed_dtype_grad": "*",
            "test_instancenorm_mixed_dtype_backward": "*",
            "test_invalid_reduction_strings": "*",
            "test_leaky_relu_inplace_with_neg_slope": "*",
            "test_linear_autograd": "*",
            # TPU default bf16 MXU precision vs @tf32_on_and_off(0.005) (which
            # does not widen tolerance on TPU).
            "test_linear_cross_entropy_batch_invariance": "*",
            # TPU default bf16 MXU precision vs strict fp32 3*eps / ULP caps.
            "test_linear_cross_entropy_loss_default": "*",
            # Uses @parametrize_test("dtype", ...); fp16 exceeds 3*eps on bf16
            # MXU and bf16 accurate bias=False exceeds 4-ULP cap.
            "test_linear_cross_entropy_loss_none_reduction_with_acc_dtype": "*",
            # TPU default bf16 MXU precision vs strict fp32 3*eps / 16*eps caps.
            "test_linear_cross_entropy_loss_prob_target": "*",
            "test_linear_cross_entropy_loss_prob_target_none_reduction": "*",
            # Uses @parametrize_test("dtype", ...); bf16 passes 6/6, fp16
            # exceeds 3*eps on bf16 MXU.
            "test_linear_cross_entropy_loss_prob_target_none_reduction_with_acc_dtype": (
                "*"
            ),
            # Uses @parametrize_test("dtype", ...); fp16 exceeds 3*eps on bf16
            # MXU and bf16 accurate bias=False exceeds ULP cap.
            "test_linear_cross_entropy_loss_prob_target_with_acc_dtype": "*",
            "test_linear_cross_entropy_loss_with_acc_dtype": "*",
            # Unchunked dtype-mismatch fallback delegates to
            # aten::cross_entropy_loss(fp16_logits, fp32_prob_target), which
            # currently returns fp16 instead of promoted fp32.
            "test_linear_cross_entropy_prob_target_dispatch": "*",
            "test_linear_inplace_activation": "*",
            "test_linear_sparse_inplace_activation": "*",
            "test_mse_loss_mixed_dtype_grad": "*",
            "test_mse_loss_reduced_storage": "*",
            "test_nll_loss_1d_input_1d_target_invalid_size": "*",
            "test_nll_loss_1d_input_backward": "*",
            "test_nll_loss_invalid_target_dim": "*",
            "test_nll_loss_invalid_weights": "*",
            "test_nll_loss_mismatched_batch": "*",
            "test_nn_empty": "*",
            "test_nn_scalars": "*",
            "test_nn_scalars_reductions": "*",
            "test_normalization_mixed_dtype": "*",
            "test_pad": "*",
            "test_pdist_empty_row": "*",
            "test_rnn_fused": {"dtypes": [torch.float32]},
            "test_rrelu_bounds_validation": "*",
            "test_smooth_l1_loss_bfloat16": "*",
            "test_smooth_l1_loss_reduced_broadcast": "*",
            "test_smooth_l1_loss_reduced_out_storage": "*",
            "test_smooth_l1_loss_reduced_storage": "*",
            "test_smooth_l1_loss_vs_huber_loss": "*",
            "test_smoothl1loss_intergral_target": "*",  # go/LEGACY_TYPO
            "test_softmax_results": "*",
            "test_softplus_inplace_overlap": "*",
            "test_softplus_low_threshold": "*",
            "test_softshrink_inplace_overlap": "*",
            "test_sync_batchnorm_accuracy": "*",
            "test_sync_batchnorm_backward_elemt": "*",
            "test_threshold_inplace_overlap": "*",
            "test_transformerdecoder": "*",
            "test_transformerdecoderlayer": "*",
            "test_transformerencoderlayer": "*",
            "test_transformerencoderlayer_gelu": "*",
            "test_type": "*",
            "test_unfold_invalid_arg": "*",
            "test_upsamplingBiMode2d": "*",
            "test_upsamplingBiMode2d_aa_empty": "*",
            "test_upsamplingBiMode2d_consistency": "*",
            "test_upsamplingBiMode2d_nonsupported_dtypes": "*",
            "test_upsamplingNearest2d_launch_fail": "*",
            "test_upsamplingTrilinear3d": "*",
            "test_variable_sequence": "*",
        },
    },
    "test_numpy_interop": {
        "TestNumPyInterop": ["test_to_numpy_force_argument"],
    },
    "test_opaque_obj_v2": {
        "TestOpaqueGeneratorDevice": ["test_make_fx_with_generator"],
    },
    "test_optim": {
        "TestOptimRenewed": [
            "test_can_load_from_to_named_state_dict",
            "test_can_load_older_state_dict",
            "test_complex",
            "test_complex_2d",
            "test_deepcopy_copies_all_public_attrs",
            "test_foreach_large_tensor",
            "test_foreach_matches_forloop",
            "test_forloop_goes_right_direction",
            "test_forloop_goes_right_direction_multigpu",
            "test_grads_are_never_inplaced_into",
            "test_load_nontensor_step",
            "test_non_empty_state",
            "test_param_group_with_lrscheduler_goes_right_direction",
            "test_param_groups_lr",
            "test_param_groups_weight_decay",
            "test_peak_memory_foreach",
            "test_save_load_equality_with_weights_only",
            "test_set_default_dtype_works_with_foreach",
            "test_state_dict_cross_device",
            "test_state_dict_deterministic",
            "test_step_is_noop_for_zero_grads",
            "test_tensor_lr",
        ],
        "TestSWAUtils": ["test_update_bn_cnn", "test_update_bn_dnn"],
    },
    "test_out_dtype_op": {
        "TestOutDtypeOpDevice": [
            "test_out_dtype_inductor_decomp",
            "test_out_dtype_inductor_decomp_trace",
        ],
    },
    "test_precompile": {
        "TestPrecompileNumerics": [
            "test_batchnorm_train_buffer_mutation",
            "test_batchnorm_train_with_backward",
            "test_channels_last_marked_input_roundtrips",
            "test_dynamic_shapes_runs_across_sizes",
            "test_dynamic_shapes_shared_shape_id",
        ],
    },
    "test_prims": {
        "TestPrimsDevice": [
            "test_cbrt_prim",
            "test_fft_meta_layout",
            "test_functional_rng_wrappers",
        ],
    },
    "test_scaled_matmul_cuda": {
        "TestFP8MatmulDevice": [
            "test_float32_output_errors_with_bias",
            "test_float8_error_messages",
            "test_float8_scale_fast_accum",
            # Uses torch.cuda.CUDAGraph.
            "test_scaled_addmm_cudagraph",
            # Asserts Inductor Triton codegen via run_and_get_code.
            "test_scaled_addmm_fullgraph",
            # Asserts CUDA-specific ValueError regexes; covered in
            # errors_test.py.
            "test_scaled_addmm_validation",
            # TODO(https://github.com/pytorch/pytorch/issues/210109): remove
            # once the upstream test computes its float32 reference on CPU.
            *_if_tpu_v7(["test_scaled_addmm_wgrad_accumulation"], []),
            "test_scaled_mm_block_wise_numerics",
            "test_scaled_mm_change_stride",
            "test_scaled_mm_few_rows",
            "test_scaled_mm_vs_emulated",
            "test_scaled_mm_vs_emulated_block_wise_verify_small_shapes",
            "test_scaled_mm_vs_emulated_row_wise",
            "test_zero_dim_tensorwise",
        ],
    },
    "test_serialization": {
        "TestSerializationAccelerator": [
            "test_save_different_dtype_unallocated",
            "test_skip_data_serialization",
        ],
    },
    "test_shape_ops": {
        "TestShapeOps": [
            "test_flip",
            "test_flip_errors",
            "test_movedim",
            "test_movedim_invalid",
            "test_nonzero",
            "test_trace",
            "test_unfold_backward_errors",
            "test_unfold_errors",
        ],
    },
    "test_sort_and_select": {
        "TestSortAndSelectCUDA": [
            "test_select_ties_at_dtype_extremes",
            "test_topk_deterministic_ties",
        ],
        "TestSortAndSelectDevice": [
            "test_kthvalue",
            "test_kthvalue_scalar",
            "test_stable_sort_against_numpy",
            "test_topk_nonfinite",
            "test_unique",
            "test_unique_dim",
        ],
    },
    "test_testing": {
        "TestMakeTensor": [
            "test_exclude_zero",
            "test_low_ge_high",
            "test_low_high_default_smoke",
            "test_low_high_smoke",
            "test_memory_format",
            "test_noncontiguous",
            "test_requires_grad",
            "test_smoke",
        ],
        "TestTesting": [
            "test_get_supported_dtypes",
            "test_isclose_complex",
            "test_isclose_nan_equality_shortcut",
            "test_setup_and_teardown_run_for_device_specific_tests",
        ],
    },
    "test_torch": {
        "TestTorchDeviceType": {
            "test__local_scalar_dense_with_empty_tensor": "*",
            "test_addcmul": "*",
            "test_assertRaisesRegex_ignore_msg_non_native_device": "*",
            "test_bernoulli_mem_overlap": "*",
            "test_bmm_matmul_mixed_dtype_error": "*",
            "test_broadcast": "*",
            "test_bytes_to_scalar": {
                "dtypes": [torch.complex128, torch.complex64, torch.float64]
            },
            "test_cauchy": "*",
            "test_cauchy_kstest": "*",
            "test_cdist_large": "*",
            "test_cdist_non_contiguous": "*",
            "test_cdist_non_contiguous_batch": "*",
            "test_cdist_norm": "*",
            "test_cdist_norm_batch": "*",
            "test_clamp_integral_out_of_range_bounds": "*",
            "test_complex_half_experimental_warning": "*",
            "test_copy_": "*",
            "test_copy_all_dtypes_and_devices": "*",
            "test_copy_math_view": "*",
            "test_copy_mem_overlap": "*",
            "test_copy_transpose_math_view": "*",
            "test_corrcoef": "*",
            "test_cov": "*",
            "test_cummax_cummin": "*",
            "test_deepcopy": {"dtypes": [torch.complex64]},
            "test_deterministic_empty": {
                "dtypes": [
                    torch.complex128,
                    torch.complex32,
                    torch.complex64,
                    torch.uint64,
                ]
            },
            "test_deterministic_resize": "*",
            "test_device_guard": "*",
            "test_diff": {"dtypes": [torch.complex128]},
            "test_diff_noncontig": {"dtypes": [torch.complex128]},
            "test_dim_function_empty": "*",
            "test_exponential_no_zero": "*",
            "test_fill_barebones_unsigned": {"dtypes": [torch.uint64]},
            "test_gather_backward_deterministic_path": "*",
            "test_geometric": "*",
            "test_geometric_kstest": "*",
            "test_grad_scale_will_not_overflow": "*",
            "test_grad_scaler_deprecated_warning": "*",
            "test_grad_scaler_pass_itself": "*",
            "test_grad_scaling_accumulation": "*",
            "test_grad_scaling_autocast": "*",
            "test_grad_scaling_clipping": "*",
            "test_grad_scaling_clipping_separate_unscale": "*",
            "test_grad_scaling_multiple": "*",
            "test_grad_scaling_penalty": "*",
            "test_grad_scaling_state_dict": "*",
            "test_grad_scaling_unscale_sparse": "*",
            "test_grad_scaling_update_scale": "*",
            **_if_tpu_v7(
                {"test_gradient_all": {"dtypes": [torch.float32]}}, {}
            ),
            "test_has_storage_data": "*",
            "test_index_add_all_dtypes": "*",
            "test_index_add_large_inputs": "*",
            "test_index_fill_mem_overlap": "*",
            "test_index_put_mem_overlap": "*",
            "test_invalid_shapes_grid_sampler": "*",
            "test_is_set_to": "*",
            "test_item": {"dtypes": [torch.complex32]},
            "test_log_normal": "*",
            "test_logcumsumexp": "*",
            "test_lognormal_kstest": "*",
            "test_masked_fill_mem_overlap": "*",
            "test_masked_scatter": "*",
            "test_masked_scatter_mem_overlap": "*",
            "test_masked_select": "*",
            "test_memory_format_empty_like": "*",
            "test_memory_format_operators": "*",
            "test_multinomial_device_constrain": "*",
            "test_nondeterministic_alert_AdaptiveMaxPool2d": "*",
            "test_nondeterministic_alert_FractionalMaxPool2d": "*",
            "test_nondeterministic_alert_FractionalMaxPool3d": "*",
            "test_nondeterministic_alert_MaxUnpool1d": "*",
            "test_nondeterministic_alert_MaxUnpool2d": "*",
            "test_nondeterministic_alert_MaxUnpool3d": "*",
            "test_nondeterministic_alert_interpolate_trilinear": "*",
            "test_nondeterministic_alert_median": "*",
            "test_nondeterministic_alert_put": "*",
            "test_normal_shape": "*",
            "test_normal_small_std_kstest": {"dtypes": [torch.bfloat16]},
            "test_normal_tail_reach": "*",
            "test_params_invalidated_with_grads_invalidated_and_graph_partition": (
                "*"
            ),
            "test_params_invalidated_with_grads_invalidated_between_unscale_and_step": (
                "*"
            ),
            "test_put": {
                "dtypes": [torch.complex128, torch.float64, torch.int64]
            },
            "test_put_accumulate": {"dtypes": [torch.complex128]},
            "test_put_mem_overlap": "*",
            "test_scalar_check": "*",
            "test_scatter_add_one_dim_deterministic": "*",
            "test_scatter_reduce_multiply_unsupported_dtypes": "*",
            "test_scatter_reduce_non_unique_index": {
                "dtypes": [torch.complex128]
            },
            "test_scatter_reduce_operations_to_large_input": {
                "dtypes": [torch.complex128]
            },
            "test_scatter_reduce_scalar": {"dtypes": [torch.complex128]},
            "test_shift_mem_overlap": "*",
            "test_storage": "*",
            "test_strides_propagation": "*",
            "test_take_empty": "*",
            "test_tensor_set_errors_cross_device": "*",
            "test_tensor_set_errors_multigpu": "*",
            "test_tensor_storage_type": "*",
            "test_ternary_op_mem_overlap": "*",
            "test_to_with_tensor": "*",
            "test_uniform_unique_values": "*",
            "test_where_scalar_handcrafted_values": "*",
            "test_zero_dtypes_without_fill_kernel": "*",
        },
    },
    "test_transformers": {
        "TestSDPAFailureModes": [
            "test_dispatch_fails_no_backend",
        ],
        "TestTransformersAccelerator": [
            "test_disable_fastpath",
            "test_multiheadattention_fastpath_attn_mask",
            "test_multiheadattention_fastpath_fp16_head_dim_alignment",
            "test_scaled_dot_product_attention",
            "test_transformer_encoder_layer_fwd_fake",
            "test_transformerencoder",
            "test_transformerencoder_fastpath",
            "test_transformerencoder_square_input",
            "test_with_nested_tensor_input",
        ],
    },
    "test_type_promotion": {
        "TestTypePromotionDevice": [
            "test_cat_out_different_dtypes",
            "test_clamp_type_promotion",
            "test_complex_assertraises",
            "test_complex_half",
            "test_complex_promotion",
            "test_integer_addcdiv_deprecated",
            "test_many_promotions",
            "test_sparse_add",
            "test_sparse_div",
            "test_sparse_div_promotion",
            "test_sparse_mul",
            "test_sparse_sub",
            "test_unary_op_out_casting",
        ],
    },
    "test_utils": {
        "TestDeviceLazyInit": [
            "test_fork_poison_on_lazy_init",
        ],
        "TestDeviceUtils": [
            "test_get_default_device_more",
        ],
    },
    "test_view_ops": {
        "TestOldViewOpsDeviceType": [
            "test_as_strided_overflow_storage_offset",
            "test_atleast",
            "test_crow_col_indices",
            "test_flatten",
            "test_memory_format_resize_",
            "test_ravel",
            "test_resize_as_preserves_strides",
            "test_resize_overflow",
            "test_t",
            "test_transpose_invalid",
            "test_transpose_vs_numpy",
            "test_view",
        ],
        "TestViewOps": [
            "test_conj_imag_view",
            "test_real_imag_view",
            "test_resize_view_preserves_storage",
            "test_view_as_complex",
            "test_view_as_real",
            "test_view_dtype_new",
            "test_view_tensor_dsplit",
            "test_view_tensor_hsplit",
            "test_view_tensor_vsplit",
        ],
    },
    # go/keep-sorted end
}
