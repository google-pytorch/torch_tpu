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

"""TorchTPU API lifecycle stage annotations and decorators.

This module provides decorators (@experimental, @stable, @deprecated) to mark
the lifecycle stage of TorchTPU Python APIs. These decorators attach stage
metadata (__tt_api_stage__, __tt_api_stage_reason__,
__tt_api_deprecated_version__) to functions, methods, or classes for automatic
inspection by scanner tools, and emit standard Python runtime warnings
(UserWarning, DeprecationWarning) on the first invocation per process.
Warnings are suppressed when the caller is within the torch or torch_tpu
internal framework packages.

The @internal_or_experimental decorator marks a TorchTPU Python API as either
experimental or internal, depending on a condition (e.g. the PyTorch version).
An internal API is treated like one with a `_` prefix in its path. It's meant to
be called only by the PyTorch framework (torch and torch_tpu); calling it from
any other module raises a RuntimeError that points to the preferred
alternative, if any. With `strict=False`, it emits a one-time warning per
process instead. TorchTPU's own tests can set
`_internal_apis_allowed_for_testing = True` to get the warning instead of the
error.
"""

from collections.abc import Callable, Collection, Mapping, MutableMapping
import dataclasses
import enum
import functools
import inspect
import sys
import textwrap
import types
from typing import Any, TypeVar

import torch
from torch_tpu._internal import warnings
from torch_tpu._internal.utils import tt_warnings

_T = TypeVar("_T")

TT_API_STAGE = "__tt_api_stage__"
TT_API_STAGE_REASON = "__tt_api_stage_reason__"
TT_API_DEPRECATED_VERSION = "__tt_api_deprecated_version__"
TT_API_PREFER = "__tt_api_prefer__"
TT_API_STAGES_MAP = "__tt_api_stages__"
_FRAMEWORK_PACKAGES: tuple[str, ...] = ("torch", "torch_tpu")


def parse_version(version: str) -> tuple[int, ...]:
  """Parses leading numeric components from a version string into a tuple."""
  components = []
  for part in version.split("."):
    digits = ""
    for ch in part:
      if not ch.isdigit():
        break
      digits += ch
    if not digits:
      break
    components.append(int(digits))
  return tuple(components)


@functools.lru_cache(maxsize=1)
def get_torch_version() -> tuple[int, ...]:
  """Returns PyTorch runtime version parsed into an integer tuple."""
  return parse_version(torch.__version__)


def _is_framework_caller_frame(frame: Any) -> bool:
  """Checks if a stack frame belongs to torch or torch_tpu framework packages."""
  if frame is None:
    return False
  mod = frame.f_globals.get("__name__") or ""
  if not isinstance(mod, str):
    return False
  # Do not treat tests as framework callers so warnings can be tested and verified.
  if mod.startswith("torch_tpu.tests.") or mod == "torch_tpu.tests":
    return False
  return (
      mod in _FRAMEWORK_PACKAGES
      or mod.startswith("torch.")
      or mod.startswith("torch_tpu.")
  )


# TorchTPU's own tests that verify internal APIs used by PyTorch (e.g.
# `torch.tpu.get_rng_state`) may set this to True. Strict internal APIs then
# emit the one-time `strict=False` warning instead of raising when called from
# outside the framework. It's read on every call.
_internal_apis_allowed_for_testing: bool = False


class Stage(enum.StrEnum):
  """Lifecycle stages for TorchTPU APIs."""

  INTERNAL = "Internal"
  STABLE = "Stable"
  EXPERIMENTAL = "Experimental"
  DEPRECATED = "Deprecated"

  @property
  def warning_category(
      self,
  ) -> warnings.WarningCategory | None:
    """The TorchTPU warning category for this stage."""
    if self == Stage.INTERNAL:
      return warnings.INTERNAL_API
    if self == Stage.EXPERIMENTAL:
      return warnings.EXPERIMENTAL_API
    if self == Stage.DEPRECATED:
      return warnings.DEPRECATED_API
    return None

  def format_warning_message(
      self, name: str, reason: str, version: str | None = None
  ) -> str:
    """Formats the warning message for this stage."""
    if self == Stage.INTERNAL:
      msg = (
          f"{name} is internal to TorchTPU and may change or be removed without"
          " notice."
      )
      return f"{msg} {reason}" if reason else msg
    if self == Stage.EXPERIMENTAL:
      return f"{name} is experimental and subject to change: {reason}"
    if self == Stage.DEPRECATED:
      return (
          f"{name} is deprecated as of TorchTPU {version} and will be"
          f" removed in a future release: {reason}"
      )
    return ""


@dataclasses.dataclass(frozen=True)
class ApiStageInfo:
  """Stage metadata for dynamic module/class attributes.

  Attributes:
    stage: The API readiness Stage (INTERNAL, STABLE, EXPERIMENTAL, DEPRECATED).
    reason: Human-readable rationale for the lifecycle stage.
    value: Optional runtime implementation value or object returned by
      resolve_module_attribute.
    version: Deprecation version string (e.g. "2.13"), used if stage is
      DEPRECATED.
  """

  stage: Stage
  reason: str
  value: Any = None
  version: str | None = None


def _safe_setattr(target: Any, name: str, value: Any) -> None:
  """Safely sets an attribute on target, swallowing AttributeError and TypeError.

  Args:
    target: The target object to modify.
    name: The attribute name to set.
    value: The attribute value to assign.
  """
  try:
    setattr(target, name, value)
  except (AttributeError, TypeError):
    pass


def _attach_stage_metadata(
    target: Any,
    stage: str,
    reason: str,
    version: str | None = None,
    prefer: str | None = None,
) -> None:
  """Attaches stage metadata attributes to a target.

  If the target has a `__func__` attribute (e.g. a bound method), the
  metadata attributes are also attached to the underlying function object.

  Args:
    target: The target object to modify.
    stage: The lifecycle stage of the target.
    reason: Explanation for the stage.
    version: The version string when the target was deprecated (e.g. "2.13").
      Only used for deprecated targets.
    prefer: The preferred alternative to the target, if any. Only used for
      internal targets.
  """
  targets = [target]
  # If target is a method (e.g. bound classmethod), also attach metadata to the
  # underlying function object so it is discoverable when inspecting __func__.
  if hasattr(target, "__func__"):
    targets.append(target.__func__)
  for t in targets:
    _safe_setattr(t, TT_API_STAGE, stage)
    _safe_setattr(t, TT_API_STAGE_REASON, reason)
    if version:
      _safe_setattr(t, TT_API_DEPRECATED_VERSION, version)
    if prefer:
      _safe_setattr(t, TT_API_PREFER, prefer)


def _get_caller_frame(
    skip_codes: Collection[types.CodeType] = (),
) -> tuple[Any, int]:
  """Unwinds internal annotation frames to return caller frame and stacklevel.

  Args:
    skip_codes: Additional code objects (such as a `torch._dynamo.disable`
      wrapper frame) to unwind past when locating the caller.
  """
  try:
    frame = sys._getframe(2)
    stacklevel = 2
    while frame is not None and (
        frame.f_globals.get("__name__") == __name__
        or frame.f_code in skip_codes
    ):
      frame = frame.f_back
      stacklevel += 1
    return frame, stacklevel
  except (AttributeError, ValueError):
    return None, 2


def _create_warning_wrapper(
    fn_to_wrap: Callable[..., Any],
    display_target: Any,
    stage: Stage,
    reason: str,
    version: str | None = None,
    strict: bool = False,
) -> Callable[..., Any]:
  """Wraps a callable to emit a one-time warning per process before execution.

  Warnings are suppressed when called from torch or torch_tpu internal framework
  code, preserving the one-time warning for subsequent external user calls.

  Args:
    fn_to_wrap: The callable to wrap.
    display_target: The target object to display in the warning message.
    stage: The lifecycle stage of the target.
    reason: Explanation for the stage.
    version: The version string when the target was deprecated (e.g. "2.13").
      Only used for deprecated targets.
    strict: Whether to raise a RuntimeError on every call from outside the
      framework instead of warning once, unless
      `_internal_apis_allowed_for_testing` is True. Only used for internal
      targets.

  Returns:
    The wrapped callable.
  """
  _warned = False
  # If `fn_to_wrap` was decorated with recursive `@torch._dynamo.disable`
  # (e.g. stacked beneath an API lifecycle decorator), unwrap the original
  # callable and re-apply `torch._dynamo.disable` on the outer wrapper.
  # Otherwise Dynamo's eval_frame hook tries to compile `wrapper` itself before
  # reaching `fn_to_wrap`, which crashes if the caller is inside `no_dispatch()`
  # (e.g. PyTorch's `freeze_rng_state`).
  is_dynamo_disabled = (
      getattr(fn_to_wrap, "_torchdynamo_disable", False)
      and getattr(fn_to_wrap, "_torchdynamo_wrapper_id", None) == id(fn_to_wrap)
      and getattr(fn_to_wrap, "_torchdynamo_disable_recursive", True)
  )
  dynamo_disable_msg = getattr(fn_to_wrap, "_torchdynamo_disable_msg", None)
  target_fn = (
      getattr(fn_to_wrap, "_torchdynamo_orig_callable", fn_to_wrap)
      if is_dynamo_disabled
      else fn_to_wrap
  )
  skip_codes: tuple[types.CodeType, ...] = ()

  @functools.wraps(target_fn)  # type: ignore[arg-type]
  def wrapper(*args: Any, **kwargs: Any) -> Any:
    nonlocal _warned
    raises = strict and not _internal_apis_allowed_for_testing
    # TorchDynamo cannot trace `sys._getframe()`, so skip the caller check while
    # compiling to let callers inside `torch.compile` regions trace through
    # without graph breaks. The warning is emitted on the first eager call
    # instead. Checked first, so that Dynamo sets no guard on `_warned`.
    # TODO(wan): Raise for outside callers under torch.compile when strict is
    # True. Dynamo can't trace `sys._getframe()`, so this needs a trace-time
    # caller check.
    if not torch.compiler.is_compiling() and (raises or not _warned):
      caller_frame, stacklevel = _get_caller_frame(skip_codes=skip_codes)
      if not _is_framework_caller_frame(caller_frame):
        name = getattr(display_target, "__name__", str(display_target))
        if raises:
          msg = (
              f"{name} is internal to TorchTPU and can only be called by the"
              " PyTorch framework (torch and torch_tpu)."
          )
          raise RuntimeError(f"{msg} {reason}" if reason else msg)
        msg = stage.format_warning_message(name, reason, version)
        cat = stage.warning_category
        if cat is not None:
          _warned = tt_warnings.warn(msg, category=cat, stacklevel=stacklevel)
    return target_fn(*args, **kwargs)

  if is_dynamo_disabled:
    disabled_wrapper = torch._dynamo.disable(
        wrapper,
        reason=dynamo_disable_msg,
    )
    skip_codes = (disabled_wrapper.__code__,)
    return disabled_wrapper

  return wrapper


def _wrap_class_getattribute_for_stages(target: type[Any]) -> None:
  """Wraps target.__getattribute__ to emit one-time warnings for staged fields."""
  stages_map = target.__dict__.get(TT_API_STAGES_MAP, {})
  unwarned = {
      name: info
      for name, info in stages_map.items()
      if info.stage.warning_category is not None
  }
  if not unwarned:
    return

  orig_getattribute = target.__dict__.get("__getattribute__")

  def __getattribute__(self: Any, name: str) -> Any:
    if orig_getattribute is not None:
      value = orig_getattribute(self, name)
    else:
      value = super(target, self).__getattribute__(name)  # pyrefly: ignore[invalid-argument]
    if (
        (info := unwarned.get(name))
        and (cat := info.stage.warning_category)
        and not torch.compiler.is_compiling()
    ):
      caller_frame, stacklevel = _get_caller_frame()
      if not _is_framework_caller_frame(caller_frame):
        msg = info.stage.format_warning_message(name, info.reason, info.version)
        if tt_warnings.warn(msg, category=cat, stacklevel=stacklevel):
          unwarned.pop(name, None)
          if not unwarned:
            if orig_getattribute is not None:
              target.__getattribute__ = orig_getattribute  # type: ignore[method-assign]
            else:
              delattr(target, "__getattribute__")
    return value

  target.__getattribute__ = __getattribute__  # type: ignore[method-assign]


def _annotate_target(
    target: _T,
    stage: Stage,
    reason: str,
    version: str | None = None,
    prefer: str | None = None,
    strict: bool = False,
) -> _T:
  """Attaches stage metadata and warning wrapper to a target function or class.

  Behavior by target type:
  1. Functions / Callables: Returns a wrapper function that emits a one-time
     warning per process before execution, and attaches stage metadata to the
     wrapper.
  2. Non-Enum Classes: Wraps the class `__init__` method to emit a one-time
     warning per process on instantiation. Class members (methods/properties)
     are not automatically decorated, allowing individual members to be
     explicitly annotated with their own stages if desired. If the class
     defines `__tt_api_stages__`, wraps the class `__getattribute__` method to
     emit a one-time warning per process when an annotated attribute is accessed
     on an instance.
  3. Enum Classes: Attaches stage metadata to the Enum class itself. Enum
     members automatically inherit stage metadata via standard Python class
     attribute lookup rules.

  Args:
    target: The function, method, or class to annotate.
    stage: The lifecycle stage of the target.
    reason: Explanation for the stage. Required to be non-empty for experimental
      and deprecated stages.
    version: The version string when the target was deprecated (e.g. "2.13").
      Only used for deprecated targets.
    prefer: The preferred alternative to the target, if any. Only used for
      internal targets.
    strict: Whether calls from outside the framework raise a RuntimeError
      instead of warning once. Only used for internal targets.

  Returns:
    The annotated target.
  """
  # Always attach stage metadata to the target itself
  _attach_stage_metadata(target, stage.value, reason, version, prefer)

  # 1. Handle Class
  if isinstance(target, type):
    # Attach warning wrapper to the `__init__` method. Enum classes are skipped:
    # their members are created with the class, so the wrapper would never warn,
    # and TorchDynamo cannot trace it when constructing members (`Enum(value)`).
    if stage.warning_category is not None and not issubclass(target, enum.Enum):
      target.__init__ = _create_warning_wrapper(
          target.__init__, target, stage, reason, version, strict
      )
    _wrap_class_getattribute_for_stages(target)
    return target

  # 2. Handle Function / Callable
  if stage.warning_category is not None:
    wrapper = _create_warning_wrapper(
        target, target, stage, reason, version, strict  # type: ignore[arg-type]
    )
    # Attach stage metadata to the wrapper as well, so external reflection and
    # scanner tools inspecting the returned wrapper can access the attributes.
    _attach_stage_metadata(wrapper, stage.value, reason, version, prefer)
    return wrapper  # type: ignore[return-value]

  return target


def experimental(reason: str) -> Callable[[_T], _T]:
  """Marks a TorchTPU Python API (function or class) as experimental.

  Experimental APIs are exposed under public namespaces (e.g. torch.tpu.*) for
  early trial, but their signature and behavior are subject to change.

  Calling an experimental function or instantiating an experimental class will
  trigger a one-time UserWarning per process.

  Args:
    reason: Non-empty explanation for why the API is experimental.

  Returns:
    The decorated function or class with experimental stage metadata attached.
  """
  if not isinstance(reason, str) or not reason.strip():
    raise ValueError("@experimental requires a non-empty reason string.")

  return lambda target: _annotate_target(
      target, stage=Stage.EXPERIMENTAL, reason=reason
  )


def stable(reason: str = "") -> Callable[[_T], _T]:
  """Marks a TorchTPU Python API (function or class) as stable.

  Stable APIs are production-ready and backward compatibility is guaranteed. No
  runtime warnings are triggered.

  Args:
    reason: Optional description or justification for stable status.

  Returns:
    The decorated function or class with stable stage metadata attached.
  """

  return lambda target: _annotate_target(
      target, stage=Stage.STABLE, reason=reason
  )


def deprecated(version: str, reason: str) -> Callable[[_T], _T]:
  """Marks a TorchTPU Python API (function or class) as deprecated.

  Deprecated APIs will be removed in a future release. Calling a deprecated API
  or instantiating a deprecated class will trigger a one-time DeprecationWarning
  per process, pointing users to the replacement API or migration guide.

  Args:
    version: The version string when the API was deprecated (e.g. "2.13").
    reason: Guidance on replacement APIs and planned removal timeline.

  Returns:
    The decorated function or class with deprecated stage metadata attached.
  """
  if not isinstance(version, str) or not version.strip():
    raise ValueError(
        "@deprecated requires a non-empty version string (e.g. version='2.13')."
    )
  if not isinstance(reason, str) or not reason.strip():
    raise ValueError("@deprecated requires a non-empty reason string.")

  return lambda target: _annotate_target(
      target, stage=Stage.DEPRECATED, reason=reason, version=version
  )


def internal_or_experimental(
    *,
    internal_when: bool,
    experimental_msg: str,
    prefer: str | None = None,
    strict: bool = True,
) -> Callable[[_T], _T]:
  """Marks a TorchTPU Python API (function or class) as internal or experimental.

  This is for an experimental API that becomes internal once a replacement is
  available, e.g. a `torch.tpu` API whose `torch.accelerator` equivalent exists
  in the running PyTorch version.

  When `internal_when` is False, this is equivalent to
  `@experimental(experimental_msg)`, regardless of `strict`.

  When `internal_when` is True, the API is internal: an implementation detail
  meant to be used only by the PyTorch framework (the torch and torch_tpu
  packages), even if it's exposed under a public namespace (e.g. torch.tpu.*)
  for PyTorch to find it. It's treated like an API with a `_` prefix in its
  path, e.g. it isn't listed as a public API. Calling an internal function or
  instantiating an internal class from any other module (e.g. user code):
  - raises a RuntimeError on every such call if `strict` is True, or
  - triggers a one-time warning per process if `strict` is False.
  The error or warning names `prefer` if it's given. TorchTPU's own tests can
  set `_internal_apis_allowed_for_testing = True` to get the warning instead of
  the error.

  The caller isn't checked while the call is traced by `torch.compile`, as
  TorchDynamo can't trace the caller lookup; such calls neither raise nor warn.
  Calls decorated with `@torch._dynamo.disable` graph-break and execute eagerly
  instead, so their caller is still checked.

  Args:
    internal_when: Whether the API is internal.
    experimental_msg: Non-empty explanation for why the API is experimental.
    prefer: Optional dotted path to the preferred alternative to use while the
      API is internal, e.g. "torch.accelerator.synchronize".
    strict: Whether calling the API from outside the framework raises a
      RuntimeError (True) or only warns once (False) when it's internal.

  Returns:
    The decorated function or class with internal or experimental stage
    metadata attached.
  """
  if not isinstance(experimental_msg, str) or not experimental_msg.strip():
    raise ValueError(
        "@internal_or_experimental requires a non-empty experimental_msg"
        " string."
    )
  if prefer is not None and (not isinstance(prefer, str) or not prefer.strip()):
    raise ValueError(
        "@internal_or_experimental 'prefer' must be a non-empty string when"
        " provided."
    )
  if not isinstance(strict, bool):
    raise TypeError(
        f"@internal_or_experimental 'strict' must be a bool, got {strict!r}."
    )
  if not internal_when:
    return experimental(experimental_msg)
  reason = f"Use {prefer} instead." if prefer else ""
  return lambda target: _annotate_target(
      target, stage=Stage.INTERNAL, reason=reason, prefer=prefer, strict=strict
  )


def forbid_in_torch_compile(reason: str) -> Callable[[_T], _T]:
  """Forbids a TorchTPU API (function or class) inside `torch.compile` regions.

  TorchDynamo raises
    AssertionError: Attempt to trace forbidden callable ...
  as soon as it traces a call to the decorated API, instead of silently
  breaking the graph and running the surrounding frame eagerly.

  Since `torch._dynamo.forbid_in_graph` does not allow customizing the error
  message, append the reason to the API's docstring so that users can tell the
  restriction is intentional.

  Apply it as the outermost decorator, so that both the forbidden flag and the
  docstring note land on the object that users call.

  Example:
    @forbid_in_torch_compile(
        "A compiled graph cannot select how to dispatch eager ops."
    )
    @contextlib.contextmanager
    def set_eager_mode(mode: EagerMode):
      ...

  Args:
    reason: Non-empty explanation for why the API is incompatible with
      `torch.compile`. It must read as a clause following "because".

  Returns:
    A decorator that marks the target as forbidden in `torch.compile` regions
    and returns the target itself.
  """
  if not isinstance(reason, str) or not reason.strip():
    raise ValueError(
        "@forbid_in_torch_compile requires a non-empty reason string."
    )

  reason = reason[0].lower() + reason[1:]

  def decorator(target: _T) -> _T:
    body = textwrap.fill(
        f"Unsupported inside `torch.compile` regions because {reason}",
        width=80,
        initial_indent="  ",
        subsequent_indent="  ",
        break_long_words=False,
        break_on_hyphens=False,
    )
    note = f".. note::\n{body}"
    # Normalize the indentation of the original docstring so that the appended
    # section lines up with it in `help()`.
    doc = inspect.cleandoc(getattr(target, "__doc__", None) or "")
    _safe_setattr(target, "__doc__", f"{doc}\n\n{note}".lstrip())

    return torch._dynamo.forbid_in_graph(target)

  return decorator


def _resolve_module_attribute(
    stages_map: Mapping[str, ApiStageInfo],
    name: str,
    module_name: str,
    tt_api_globals: MutableMapping[str, Any] | type | None,
) -> Any:
  """Resolves a dynamic module attribute from a stages map and emits warnings if applicable.

  Optionally caches the resolved value into `tt_api_globals` (a module
  `globals()` dict or a class object) when no warning is required or after a
  warning has been emitted to an external caller, so subsequent accesses hit
  the dict/class directly with zero warning overhead while internal accesses
  do not prematurely suppress warnings for future external callers.

  Args:
    stages_map: Dictionary mapping attribute names to ApiStageInfo objects.
    name: The name of the attribute to resolve.
    module_name: The display name of the module for error/warning messages.
    tt_api_globals: Optional `globals()` dictionary or class (`type`) on which
      to cache the resolved value.

  Raises:
    AttributeError: If name is not registered in stages_map.

  Returns:
    The attribute value stored in stages_map for the given name.
  """
  if name not in stages_map:
    raise AttributeError(f"module '{module_name}' has no attribute '{name}'")

  info = stages_map[name]
  cat = info.stage.warning_category
  warned = False
  # TorchDynamo cannot trace `sys._getframe()`, so skip the caller lookup while
  # compiling. The value then stays uncached so that the next eager access still
  # warns.
  if cat is not None and not torch.compiler.is_compiling():
    # `_resolve_module_attribute` is called from a module's or metaclass's
    # `__getattr__` (frame 1). When the attribute is accessed through a virtual
    # public module wrapper (e.g. `torch.tpu.X` or `from torch.tpu import X`),
    # `public_api` and `_frozen_importlib` frames sit between that `__getattr__`
    # and the external caller. Walk past those frames starting at frame 2 to
    # locate the real caller frame for `_is_framework_caller_frame`, and
    # increment `stacklevel` for each `public_api` frame (`warnings.warn`
    # already skips `_frozen_importlib` frames automatically).
    stacklevel = 3
    try:
      frame = sys._getframe(2)
      while (
          frame is not None
          and isinstance(mod := frame.f_globals.get("__name__"), str)
          and mod.startswith((
              "torch_tpu._internal.public_api",
              "_frozen_importlib",
          ))
      ):
        if not mod.startswith("_frozen_importlib"):
          stacklevel += 1
        frame = frame.f_back
      caller_frame = frame
    except (AttributeError, ValueError):
      caller_frame = None

    if not _is_framework_caller_frame(caller_frame):
      msg = info.stage.format_warning_message(
          f"'{name}'", info.reason, info.version
      )
      warned = tt_warnings.warn(msg, category=cat, stacklevel=stacklevel)

  # Dynamically attach stage metadata to map-registered objects upon resolution.
  if info.value is not None:
    _attach_stage_metadata(
        info.value, info.stage.value, info.reason, info.version
    )

  # Only cache into tt_api_globals when no warning is required (cat is None) or
  # after the warning has been emitted to an external caller, so internal calls do
  # not prematurely cache and suppress warnings for subsequent user calls.
  if tt_api_globals is not None and (cat is None or warned):
    if isinstance(tt_api_globals, type):
      type.__setattr__(tt_api_globals, name, info.value)
    else:
      tt_api_globals[name] = info.value

  return info.value
