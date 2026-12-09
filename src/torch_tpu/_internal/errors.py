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

"""Unified error construction, prefixing, and format checking for Python code.

All user-facing Python errors raised by TorchTPU library code should be built
through `tt_error()`, e.g.:

  if not isinstance(session_id, str):
    raise errors.tt_error(
        TypeError,
        f"expected session_id to be a str, got"
        f" {errors.to_string(type(session_id))}",
    )

This guarantees that Python-raised errors go through the same C++
`ErrorFormatChecker` guidelines and automatic `<api>(): ` prefixing as C++
errors (`TT_ERROR` / `TT_RET_CHECK` / `TT_CHECK_THROW`), while preserving
native Python `raise` semantics (`raise ... from exc`, lazy f-string
formatting, clean tracebacks, and type-checker control-flow narrowing).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import contextvars
import inspect
import os
import sys
import types
from typing import Any, Final, TypeVar

import torch
from torch_tpu._internal import errors_impl

_E = TypeVar("_E", bound=BaseException)
_T = TypeVar("_T")

# Env var set by error coverage runs so `tt_error()` attaches an origin note via
# `BaseException.add_note()` for cross-process (mp.spawn / torchrun) coverage.
COLLECT_PY_ERROR_COV_ENV_VAR: Final[str] = (
    "TORCH_TPU_INTERNAL_COLLECT_PY_ERROR_COV"
)

# Note prefix attached by `tt_error()` when `COLLECT_PY_ERROR_COV_ENV_VAR=1`.
PY_ERROR_ORIGIN_NOTE_PREFIX: Final[str] = "TorchTPU python error origin: "

# Attribute name stamped on exceptions created via `tt_error()` with a tuple of
# `"<canonical_path>:<line>"` strings for in-process error coverage collection.
ERROR_LOCS_ATTR: Final[str] = "__tt_error_locs__"

# Maps a Python code object to its canonical public API name (without `()`).
# Populated with zero runtime wrapper overhead via `@api_name(...)` and lazily
# by `public_api.py`.
_API_NAME_BY_CODE: dict[types.CodeType, str] = {}

# Optional dynamic override for scopes where stack walking cannot infer a name
# (e.g. background worker threads or dynamically generated closures).
_ACTIVE_API_SCOPE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "tt_errors_active_api_scope", default=None
)

# Modules that are internal plumbing (or stdlib wrappers like `contextlib`
# traversed by `@contextlib.contextmanager`) and should be skipped when walking
# up to the outermost TorchTPU API boundary frame.
_PLUMBING_MODULES: Final[frozenset[str]] = frozenset({
    "contextlib",
    "torch_tpu._internal.errors",
    "torch_tpu._internal.utils.annotations",
})

# Path markers used to canonicalize `__file__` / `co_filename` into a
# repository-relative path (identical across google3, Bazel, and wheel builds).
_REPO_PATH_MARKERS: Final[tuple[str, ...]] = (
    "third_party/py/torch_tpu/",
    "src/torch_tpu/",
    "torch_tpu/",
)


def canonicalize_source_path(filename: str) -> str:
  """Canonicalizes a Python source filename to a torch_tpu-relative path."""
  normalized = filename.replace("\\", "/")
  for marker in _REPO_PATH_MARKERS:
    idx = normalized.rfind(marker)
    if idx != -1:
      rel = normalized[idx + len(marker) :]
      if rel.startswith("oss/torch_tpu/"):
        rel = rel.removeprefix("oss/torch_tpu/")
      return rel
  return normalized


def to_string(value: Any) -> str:
  """Formats common PyTorch and Python values per TorchTPU error guidelines.

  Parallel to C++ `torch_tpu::ToString()`:
  - `torch.dtype` -> plain dtype name without `torch.` (e.g. `"float32"`).
  - `torch.Size` -> bracketed list (e.g. `"[2, 3]"`).
  - `type` -> class name (e.g. `"int"`, `"TpuLayout"`).
  - `str` -> single-quoted string (e.g. `"'foo'"`).
  """
  if isinstance(value, torch.dtype):
    return str(value).removeprefix("torch.")
  if isinstance(value, torch.Size):
    return f"[{', '.join(str(d) for d in value)}]"
  if isinstance(value, type):
    return value.__name__
  if isinstance(value, str):
    return repr(value)
  return str(value)


def register_api_name(target: Any, name: str) -> None:
  """Associates `target`'s code object(s) with `name` without wrapping it."""
  if isinstance(target, type):
    init = target.__dict__.get("__init__")
    if init is not None:
      register_api_name(init, name)
    new = target.__dict__.get("__new__")
    if new is not None:
      register_api_name(new, name)
    return

  if isinstance(target, property):
    for accessor in (target.fget, target.fset, target.fdel):
      if accessor is not None:
        register_api_name(accessor, name)
    return

  if isinstance(target, (staticmethod, classmethod)):
    register_api_name(target.__func__, name)
    return

  unwrapped = inspect.unwrap(target)
  code = getattr(unwrapped, "__code__", None)
  if isinstance(code, types.CodeType):
    _API_NAME_BY_CODE[code] = name


def api_name(name: str) -> Callable[[_T], _T]:
  """Decorator that registers `name` as the error prefix for a function/class.

  Returns the original object unchanged (zero happy-path overhead, preserves
  `is` identity, and never causes TorchDynamo graph breaks).
  """

  def decorator(target: _T) -> _T:
    register_api_name(target, name)
    return target

  return decorator


@contextlib.contextmanager
def api_scope(name: str) -> Iterator[None]:
  """Temporarily overrides the error API prefix for the current context."""
  token = _ACTIVE_API_SCOPE.set(name)
  try:
    yield
  finally:
    _ACTIVE_API_SCOPE.reset(token)


def _is_test_module(module_name: str) -> bool:
  """Returns whether `module_name` belongs to a TorchTPU test or test-helper module."""
  if (
      module_name == "torch_tpu.tests"
      or module_name.startswith("torch_tpu.tests.")
      or "._test" in module_name
  ):
    return True
  leaf = module_name.rsplit(".", 1)[-1]
  return (
      leaf.endswith(("_test", "_test_utils", "_test_lib"))
      or leaf.startswith("test_")
      or leaf == "testing"
  )


def _is_library_frame(frame: types.FrameType) -> bool:
  """Returns whether `frame` executes inside non-test TorchTPU library code."""
  mod = frame.f_globals.get("__name__")
  if not isinstance(mod, str) or not mod:
    return False
  if _is_test_module(mod):
    return False
  return mod == "torch_tpu" or mod.startswith("torch_tpu.")


def _normalize_qualname(qualname: str) -> str:
  """Normalizes `code.co_qualname` into a clean API prefix name."""
  if not qualname or qualname == "<module>":
    return ""
  # Strip inner local closure suffixes (e.g. "foo.<locals>.bar" -> "foo").
  qualname = qualname.split(".<locals>.", 1)[0]
  if qualname.endswith(".__init__"):
    qualname = qualname.removesuffix(".__init__")
  elif qualname.endswith(".__new__"):
    qualname = qualname.removesuffix(".__new__")
  return qualname


def _resolve_api_name(caller_frame: types.FrameType) -> str:
  """Walks the call stack to find the outermost TorchTPU API boundary name."""
  if (scoped := _ACTIVE_API_SCOPE.get()) is not None:
    return scoped

  boundary_frame: types.FrameType | None = None
  frame: types.FrameType | None = caller_frame
  while frame is not None:
    mod = frame.f_globals.get("__name__", "")
    if mod in _PLUMBING_MODULES:
      frame = frame.f_back
      continue
    if not _is_library_frame(frame):
      break
    boundary_frame = frame
    frame = frame.f_back

  if boundary_frame is None:
    # Fallback when called directly from test code (not inside a library frame).
    return _normalize_qualname(caller_frame.f_code.co_qualname)

  registered = _API_NAME_BY_CODE.get(boundary_frame.f_code)
  if registered is not None:
    return registered

  return _normalize_qualname(boundary_frame.f_code.co_qualname)


def _build_error(
    exc_type: type[_E],
    message: str,
    *,
    is_user_message: bool,
    explicit_api_name: str | None,
    kwargs: dict[str, Any],
) -> _E:
  """Validates `message`, prepends the API prefix, and builds `exc_type`."""
  if torch.compiler.is_compiling():
    # TorchDynamo cannot trace `sys._getframe()` or pybind format checks.
    prefix_name = explicit_api_name or ""
    full_message = f"{prefix_name}(): {message}" if prefix_name else message
    return exc_type(full_message, **kwargs)

  # Walk past internal frames in this module to find the actual caller.
  caller: types.FrameType | None = sys._getframe(1)  # pylint: disable=protected-access
  try:
    while caller is not None and caller.f_globals.get("__name__") == __name__:
      caller = caller.f_back
    if caller is not None:
      file_path = canonicalize_source_path(caller.f_code.co_filename)
      lineno = caller.f_lineno
      func_name = caller.f_code.co_qualname
      prefix_name = (
          explicit_api_name
          if explicit_api_name is not None
          else _resolve_api_name(caller)
      )
    else:
      file_path = "<unknown>"
      lineno = 0
      func_name = "<unknown>"
      prefix_name = explicit_api_name or ""
  finally:
    del caller

  if not is_user_message:
    errors_impl.maybe_check_error_message_format_or_die(
        message, file_path, lineno, func_name
    )

  full_message = f"{prefix_name}(): {message}" if prefix_name else message
  exc = exc_type(full_message, **kwargs)
  origin = f"{file_path}:{lineno}"
  setattr(exc, ERROR_LOCS_ATTR, (origin,))
  if (
      os.environ.get(  # PY_ENVIRON_OK=test-only error coverage collector flag.
          COLLECT_PY_ERROR_COV_ENV_VAR
      )
      == "1"
  ):
    exc.add_note(f"{PY_ERROR_ORIGIN_NOTE_PREFIX}{origin}")
  return exc


def tt_error(
    exc_type: type[_E],
    message: str,
    *,
    is_user_message: bool = False,
    api_name: str | None = None,  # pylint: disable=redefined-outer-name
    **kwargs: Any,
) -> _E:
  """Constructs a format-checked, API-prefixed exception ready to `raise`.

  Mirrors C++ `TT_ERROR` for Python-raised user-facing errors.

  Args:
    exc_type: The exception class to instantiate (e.g. `ValueError`,
      `TypeError`, `RuntimeError`).
    message: The core error message (without the `<api>(): ` prefix), following
      TorchTPU error message guidelines.
    is_user_message: If True, skips format validation (for messages authored by
      end users, analogous to C++ `SetIsUserMessage()`).
    api_name: Optional explicit API prefix override (without `(): `). When None,
      inferred automatically from the outermost TorchTPU library frame.
    **kwargs: Additional keyword arguments forwarded to `exc_type(...)` (e.g.
      `name=...` for `ImportError`).

  Returns:
    An instance of `exc_type` ready to be raised.
  """
  return _build_error(
      exc_type,
      message,
      is_user_message=is_user_message,
      explicit_api_name=api_name,
      kwargs=kwargs,
  )


def internal_check(condition: bool, message: str | Callable[[], str]) -> None:
  """Checks an internal TorchTPU invariant (not stripped by `python -O`).

  Like C++ `ABSL_CHECK`, failures indicate a TorchTPU bug rather than invalid
  user input; unlike `ABSL_CHECK`, this raises `AssertionError` rather than
  terminating the process.
  """
  if condition:
    return
  msg = message() if callable(message) else message
  if not msg.endswith("This is a TorchTPU bug."):
    msg = f"{msg.rstrip('.')}. This is a TorchTPU bug."
  raise AssertionError(  # RAW_RAISE_OK=internal invariant check; ERROR_COV_INFEASIBLE=internal invariant check (TorchTPU bug).
      msg
  )
