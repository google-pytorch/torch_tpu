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

"""Scoped PyTorch monkey-patches used by the FakeTensorMode CPU smoke test."""

from collections.abc import Callable, Iterator
import contextlib
import functools
from typing import Any

import torch
from torch._subclasses import fake_tensor
from torch.jit import _builtins as jit_builtins


@contextlib.contextmanager
def _override_attr(obj: Any, name: str, value: Any) -> Iterator[None]:
  """Temporarily replaces an existing attribute, preserving dict ownership."""
  getattr(obj, name)  # Fail loudly if upstream removes or renames `name`.
  had_own = name in obj.__dict__
  orig = obj.__dict__.get(name)
  setattr(obj, name, value)
  try:
    yield
  finally:
    if had_own:
      setattr(obj, name, orig)
    else:
      delattr(obj, name)


def _with_constant_data(
    factory: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
  """Wraps `torch.tensor` or `torch.as_tensor` to read constants in its data.

  These read the values of the tensors in a nested sequence, e.g. the 0-d
  tensors of Qwen2.5-VL's `torch.tensor(mrope_position_deltas)`, without
  dispatching, which fails for fake tensors even if they are constants. The
  wrapper passes their constants instead.

  Args:
    factory: `torch.tensor` or `torch.as_tensor`.
  """

  @functools.wraps(factory)
  def wrapper(data: Any, *args: Any, **kwargs: Any) -> torch.Tensor:
    return factory(_with_constants(data), *args, **kwargs)

  return wrapper


def _with_constants(data: Any) -> Any:
  """Returns `data` with its nested fake tensors replaced by their constants."""
  if not isinstance(data, (list, tuple)):
    return data
  return [
      x.constant
      if isinstance(x, fake_tensor.FakeTensor) and x.constant is not None
      else _with_constants(x)
      for x in data
  ]


@contextlib.contextmanager
def disable_fake_tensor_memoization(
    mode: fake_tensor.FakeTensorMode,
) -> Iterator[None]:
  """Drops weakref memoization on `mode.fake_tensor_converter`."""
  # `nn.Module._apply` (e.g. `model.to(dtype)`) always replaces FakeTensor
  # parameters with `torch.utils.swap_tensors`, whatever the `torch.__future__`
  # conversion flags, and `swap_tensors` refuses tensors that have weakrefs. The
  # converter keeps weakrefs to every fake it makes: in its tensor memo (a
  # WeakValueDictionary) and, for constants such as CLIP's
  # `torch.tensor(2.6592)` logit scale, in its constant storage mapping.
  # Dropping both and keeping fakes strongly instead lets the swap succeed. The
  # cost, fine for a one-step smoke: a real tensor converted twice yields two
  # unrelated fakes, converted fakes live as long as the mode, and an op that
  # writes fake values to a constant leaves the constants of its other views
  # stale (`_SmokeFakeTensorMode` clears the constant of the tensor written to).
  # These patch converter internals; `test_converts_constant_parameters` in
  # mode_test is the canary for upstream changes to them.
  converter = mode.fake_tensor_converter
  with contextlib.ExitStack() as stack:
    stack.enter_context(
        _override_attr(converter, "set_tensor_memo", lambda t, v: None)
    )
    stack.enter_context(
        _override_attr(
            converter,
            "add_constant_storage_mapping",
            lambda *args, **kwargs: None,
        )
    )
    stack.enter_context(
        _override_attr(converter.meta_converter, "tensor_memo", {})
    )
    yield


@contextlib.contextmanager
def noop_trunc_normal() -> Iterator[None]:
  """Makes `torch.nn.init._no_grad_trunc_normal_` a no-op process-wide."""
  # `trunc_normal_` (e.g. in the HuggingFace ViT position embedding init)
  # rejection-samples with data-dependent control flow (`.item()`,
  # `mask.any()`), which FakeTensorMode cannot evaluate. The values do not
  # matter for fake tensors. This patches the private helper that
  # `trunc_normal_` calls rather than `trunc_normal_` itself, because modules
  # such as transformers v5 bind `trunc_normal_` at import time, so patching the
  # public name would miss them (e.g. v5 ViT). If upstream renames the helper,
  # this fails loudly with an AttributeError.
  orig_trunc_normal = torch.nn.init._no_grad_trunc_normal_  # pylint: disable=protected-access
  torch.nn.init._no_grad_trunc_normal_ = (  # pylint: disable=protected-access
      lambda tensor, *args, **kwargs: tensor
  )
  try:
    yield
  finally:
    torch.nn.init._no_grad_trunc_normal_ = orig_trunc_normal  # pylint: disable=protected-access


@contextlib.contextmanager
def constant_numel_limit(limit: int) -> Iterator[None]:
  """Temporarily overrides `fake_tensor.CONSTANT_NUMEL_LIMIT` process-wide."""
  # FakeTensorMode keeps the values only of tensors with at most
  # `CONSTANT_NUMEL_LIMIT` elements, by default 1. Raise it so that it also
  # keeps them for e.g. the per-stage slices of the drop-path rates
  # (`torch.linspace(0, drop_path_rate, sum(depths)).split(depths)`) and the
  # values computed from the token IDs of the benchmark inputs.
  orig_limit = fake_tensor.CONSTANT_NUMEL_LIMIT
  # `CONSTANT_NUMEL_LIMIT` is typed as a module constant in PyTorch stubs.
  fake_tensor.CONSTANT_NUMEL_LIMIT = limit  # pyrefly: ignore[bad-assignment]
  try:
    yield
  finally:
    fake_tensor.CONSTANT_NUMEL_LIMIT = orig_limit


@contextlib.contextmanager
def disable_distribution_arg_validation() -> Iterator[None]:
  """Temporarily disables `torch.distributions.Distribution` validation."""
  # `torch.distributions` checks the parameters of a distribution, e.g. the
  # logits of the `Categorical` in the TAPAS cell selection loss, with
  # data-dependent control flow, which FakeTensorMode cannot evaluate.
  orig_validate_args = torch.distributions.Distribution._validate_args  # pylint: disable=protected-access
  torch.distributions.Distribution.set_default_validate_args(False)
  try:
    yield
  finally:
    torch.distributions.Distribution.set_default_validate_args(
        orig_validate_args
    )


@contextlib.contextmanager
def patch_tensor_factories_for_constants() -> Iterator[None]:
  """Wraps `torch.tensor` and `torch.as_tensor` to unwrap fake constants."""
  # `torch.tensor` and `torch.as_tensor` cannot read the constants of fake
  # tensors in their data (see `_with_constant_data`), so patch them. A
  # TorchFunctionMode would see every torch call, including those of
  # FakeTensorMode itself, which made the smoke test about 15% slower (and
  # Qwen2.5-VL about 8x slower). TorchScript compiles a call to a function only
  # if it knows it as a builtin, e.g. in the `@torch.jit.script` helpers of
  # DeBERTa v2, which transformers imports while it builds the model, so
  # register the wrappers as the builtins of the originals.
  orig_factories = (torch.tensor, torch.as_tensor)
  wrappers = tuple(_with_constant_data(f) for f in orig_factories)
  builtin_table = jit_builtins._get_builtin_table()  # pylint: disable=protected-access
  registered_ids = []
  try:
    for orig, wrapper in zip(orig_factories, wrappers):
      builtin_table[id(wrapper)] = builtin_table[id(orig)]
      registered_ids.append(id(wrapper))
    # Monkey-patching `torch.tensor` / `torch.as_tensor` with wrapped callables
    # narrows past PyTorch's overloaded stub signatures.
    torch.tensor, torch.as_tensor = wrappers  # pyrefly: ignore[bad-assignment]
    yield
  finally:
    torch.tensor, torch.as_tensor = orig_factories
    for wrapper_id in registered_ids:
      del builtin_table[wrapper_id]


@contextlib.contextmanager
def smoke_fake_tensor_patches(
    mode: fake_tensor.FakeTensorMode,
    *,
    max_constant_numel: int,
) -> Iterator[None]:
  """Applies all process-wide and mode-level patches for CPU smoke mode."""
  with contextlib.ExitStack() as stack:
    stack.enter_context(disable_fake_tensor_memoization(mode))
    stack.enter_context(noop_trunc_normal())
    stack.enter_context(constant_numel_limit(max_constant_numel))
    stack.enter_context(disable_distribution_arg_validation())
    stack.enter_context(patch_tensor_factories_for_constants())
    yield
