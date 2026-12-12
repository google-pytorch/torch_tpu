# Copyright 2025 Google LLC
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

"""Public API for torch_tpu._internal.compile."""

import torch
from torch._dynamo.backends import registry
from torch._functorch._aot_autograd import utils as aot_utils
from torch_tpu._internal.compile import flex_attention_redirect
from torch_tpu._internal.compile import grouped_mm_meta
from torch_tpu._internal.compile import meta_registration_overrides
from torch_tpu._internal.compile._backend import async_compile
from torch_tpu._internal.compile._backend import AsyncCompilationSubmitted
from torch_tpu._internal.compile._backend import clear_cache
from torch_tpu._internal.compile._backend import resolve_compilations
from torch_tpu._internal.compile._backend import TpuBackend
from torch_tpu._internal.compile.debug import TpuCompileDebug

# Register "tpu" backend
registry.register_backend(compiler_fn=TpuBackend(), name="tpu")  # pyrefly: ignore[bad-argument-type]


def _initialize_graphsafe_rng():
  """Initializes graphsafe RNG operations for TPU.

  Registers 'privateuseone' (TPU) for graphsafe RNG and enables
  necessary config flags.
  """
  aot_utils.register_graphsafe_rng_device_type("privateuseone")
  # Add "tpu" to the supported device types for graphsafe RNG, as torch_tpu
  # renames "privateuseone" to "tpu".
  aot_utils._GRAPHSAFE_RNG_DEVICE_TYPES.add("tpu")  # pylint: disable=protected-access

  # pylint: disable=protected-access
  torch._functorch.config.graphsafe_rng_functionalization = True
  torch._functorch.config.functionalize_rng_ops = False
  # pylint: enable=protected-access


# TODO: b/585211199 - Remove if-condition once minimum OSS PyTorch is >= 2.13.0
# (pytorch/pytorch#182391).
if hasattr(aot_utils, "register_graphsafe_rng_device_type"):
  _initialize_graphsafe_rng()


# New Dynamo flag that enables tracing through the `backward` function call.
# This enables the possibility of generating of a single fx graph containing
# both forward and backward subgraphs, rather than a discrete fx graph for each.
# See b/480979694 for details.
# pylint: disable=protected-access
if hasattr(torch._dynamo.config, "trace_autograd_ops"):
  torch._dynamo.config.trace_autograd_ops = True
# Disables PyTorch Dynamo's default graph break on RNN, LSTM, and GRU modules,
# allowing Dynamo to trace recurrent layers into aten::lstm and aten::gru nodes
# for lowering to TorchTPU's StableHLO kernels.
if hasattr(torch._dynamo.config, "allow_rnn"):
  torch._dynamo.config.allow_rnn = True
# pylint: enable=protected-access


def _register_scan_operator() -> None:
  """Registers the custom scan operator implementation for TPU."""
  from torch_tpu._internal.compile import scan as _  # pylint: disable=g-import-not-at-top  # ruff: ignore[unused-import]


_register_scan_operator()
flex_attention_redirect.patch()
grouped_mm_meta.register()
meta_registration_overrides.register()


def _register_nested_compile_region_operator() -> None:
  """Registers the nested compile region operator implementation for TPU."""
  from torch_tpu._internal.compile import nested_compile_region as _  # pylint: disable=g-import-not-at-top  # noqa: F401


_register_nested_compile_region_operator()


def _register_while_loop_operator() -> None:
  """Registers the custom while_loop operator implementation for TPU."""
  from torch_tpu._internal.compile import while_loop as _  # pylint: disable=g-import-not-at-top  # noqa: F401


_register_while_loop_operator()


# PEP 8 requires this to be a list of strings, not a tuple or a list of objects.
__all__ = [
    # go/keep-sorted start
    "AsyncCompilationSubmitted",
    "TpuBackend",
    "TpuCompileDebug",
    "async_compile",
    "clear_cache",
    "resolve_compilations",
    # go/keep-sorted end
]
