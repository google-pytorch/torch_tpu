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

"""Low-level direct graph capture and compilation primitives for TorchTPU."""

from collections.abc import Callable, Sequence
import concurrent.futures
import contextlib
import dataclasses
import functools
import re
import threading
import types
from typing import ClassVar, Concatenate, ParamSpec, Self, TYPE_CHECKING, TypeAlias, TypeVar

import torch
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal import execution_mode
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.device import _device_ops_backend
from torch_tpu._internal.utils import annotations

if TYPE_CHECKING:

  class CompiledExecutable:
    """Handle to a compiled TPU executable."""

    @property
    def uses_rng(self) -> bool:
      ...

    @property
    def rebind_inputs(self) -> Sequence[tuple[int, int]]:
      ...

    @property
    def input_layouts(
        self,
    ) -> Sequence[tuple[Sequence[int], Sequence[Sequence[int]], int] | None]:
      ...

    @property
    def subslice_origin(self) -> Sequence[int] | None:
      ...

    @property
    def fingerprint(self) -> str:
      ...

    def serialize(self) -> bytes:
      ...

    @staticmethod
    def deserialize(
        data: bytes,
        *,
        uses_rng: bool = False,
        subslice_origin: Sequence[int] | None = None,
        rebind_inputs: Sequence[tuple[int, int]] | None = None,
    ) -> "CompiledExecutable":
      ...

    def __call__(
        self, inputs: Sequence[torch.Tensor]
    ) -> Sequence[torch.Tensor]:
      ...

else:
  CompiledExecutable = tpu_torch_compile.CompiledExecutable
_PyLayout: TypeAlias = tuple[list[int], list[list[int]], int]

_FORBID_IN_TORCH_COMPILE_REASON = (
    "Direct TPU compilation traces and compiles a standalone graph."
)
_VALID_SYMBOL_REGEX = re.compile(r"[^a-zA-Z0-9_]")


_P = ParamSpec("_P")
_R = TypeVar("_R")


class _TraceContextState(threading.local):
  """Per-thread innermost active `TraceContext` state."""

  active: "TraceContext | None" = None


_TRACE_CONTEXT_STATE = _TraceContextState()
# Executor for awaiting C++ async compile futures.
_ASYNC_WAIT_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=8,
    thread_name_prefix="tpu_trace_context_wait",
)


def shutdown_async_wait_executor() -> None:
  """Drains and shuts down `_ASYNC_WAIT_EXECUTOR` before runtime teardown."""
  _ASYNC_WAIT_EXECUTOR.shutdown(wait=True)


def _sanitize_module_name(name: str | None) -> str | None:
  """Replaces invalid MLIR symbol chars with `_`; empty/None returns None."""
  return _VALID_SYMBOL_REGEX.sub("_", name) if name else None


def _require_sequence(value: object, expected: str) -> None:
  """Raises `TypeError` unless `value` is a non-string `Sequence`."""
  # `torch.Tensor`, sets, dicts, and strings are all iterable, so `list(value)`
  # would slice dim 0 or iterate in arbitrary/character order.
  if not isinstance(value, Sequence) or isinstance(
      value, (str, bytes, bytearray)
  ):
    raise tt_errors.tt_error(
        TypeError,
        f"expected {expected}, got {type(value).__name__}",
    )


def _as_tensor_list(tensors: Sequence[torch.Tensor]) -> list[torch.Tensor]:
  """Copies `tensors` into a list, rejecting bare tensors and non-sequences."""
  _require_sequence(tensors, "a sequence of torch.Tensor")
  return list(tensors)


def _validate_donated_inputs(
    donated_inputs: Sequence[int] | None,
    num_user_inputs: int,
) -> list[int]:
  """Validates `donated_inputs` indices against `num_user_inputs`."""
  if donated_inputs is None:
    return []
  _require_sequence(donated_inputs, "`donated_inputs` to be a sequence of int")
  donated_list = list(donated_inputs)
  for item in donated_list:
    if isinstance(item, bool) or not isinstance(item, int):
      raise tt_errors.tt_error(
          TypeError,
          "expected donated_inputs entry to be an int, got"
          f" {type(item).__name__}",
      )
    if item < 0 or item >= num_user_inputs:
      raise tt_errors.tt_error(
          IndexError,
          f"donated_inputs index {item} is out of range for "
          f"{num_user_inputs} inputs",
      )
  if len(set(donated_list)) != len(donated_list):
    raise tt_errors.tt_error(
        ValueError,
        f"`donated_inputs` contains duplicate indices: {donated_list}",
    )
  return donated_list


def _validate_rebind_inputs(
    rebind_inputs: Sequence[tuple[int, int]] | None,
    num_user_inputs: int,
    num_user_outputs: int,
) -> list[tuple[int, int]]:
  """Validates `rebind_inputs` `(input_idx, output_idx)` pairs."""
  if rebind_inputs is None:
    return []
  _require_sequence(
      rebind_inputs,
      "`rebind_inputs` to be a sequence of (input_idx, output_idx) pairs",
  )
  rebind_list: list[tuple[int, int]] = []
  seen_inputs: set[int] = set()
  for entry in rebind_inputs:
    _require_sequence(
        entry,
        "each rebind_inputs entry to be a 2-element (input_idx, output_idx)"
        " sequence",
    )
    if len(entry) != 2:
      raise tt_errors.tt_error(
          ValueError,
          "expected each rebind_inputs entry to have 2 elements "
          f"(input_idx, output_idx), got {len(entry)}",
      )
    input_idx, output_idx = entry
    for idx, limit, role in (
        (input_idx, num_user_inputs, "input"),
        (output_idx, num_user_outputs, "output"),
    ):
      if isinstance(idx, bool) or not isinstance(idx, int):
        raise tt_errors.tt_error(
            TypeError,
            f"expected rebind_inputs {role} index to be an int, got"
            f" {type(idx).__name__}",
        )
      if idx < 0 or idx >= limit:
        raise tt_errors.tt_error(
            IndexError,
            f"rebind_inputs {role} index {idx} is out of range for"
            f" {limit} {role}s",
        )
    if input_idx in seen_inputs:
      raise tt_errors.tt_error(
          ValueError,
          f"`rebind_inputs` contains duplicate input index {input_idx}",
      )
    seen_inputs.add(input_idx)
    rebind_list.append((input_idx, output_idx))
  return rebind_list


@annotations.forbid_in_torch_compile(_FORBID_IN_TORCH_COMPILE_REASON)
def _check_not_in_torch_compile() -> None:
  """Triggers TorchDynamo forbid_in_graph on `__enter__`.

  TorchDynamo inlines special methods (`__enter__`) on existing
  `UserDefinedObjectVariable` instances without checking `trace_rules` on the
  method itself, so calling this top-level function ensures graph capture is
  always rejected.
  """


def _require_active(
    fn: Callable[Concatenate["TraceContext", _P], _R],
) -> Callable[Concatenate["TraceContext", _P], _R]:
  """Ensures a `TraceContext` method runs inside its active block."""

  @functools.wraps(fn)
  def wrapper(self: "TraceContext", *args: _P.args, **kwargs: _P.kwargs) -> _R:
    if _TRACE_CONTEXT_STATE.active is not self:
      raise tt_errors.tt_error(
          RuntimeError,
          "must be called when this context is the innermost active "
          "`with torch.tpu.compiler.trace_context() as ctx:` block on the "
          "current thread",
          api_name=f"torch.tpu.compiler.trace_context.{fn.__name__}",
      )
    return fn(self, *args, **kwargs)

  return wrapper


# TODO(b/595239307): Remove this fallback once minimum OSS PyTorch is >= 2.16.
class _GlobalCompileFlagSession:
  """Refcounted compile session for PyTorch <= 2.15's global flag.

  PyTorch <= 2.15 returns the process-global `torch.compiler._is_compiling_flag`
  from `is_compiling()`. `torch.export` (and, from 2.13, `torch.compile` via
  `_compile_session_context()`) saves and restores it without a lock, so
  sessions overlapping across threads can clear it early or leave it stuck
  `True` (pytorch/pytorch#202042). Refcounting makes concurrent `trace_context`
  blocks act as one session: the first entry saves and sets the flag and the
  last exit restores it. It cannot coordinate with PyTorch's own writers, and
  every thread sees `True` while any block is active.
  """

  __slots__ = ()
  _lock: ClassVar[threading.Lock] = threading.Lock()
  _depth: ClassVar[int] = 0
  _prev: ClassVar[bool] = False

  def __enter__(self) -> None:
    cls = type(self)
    with cls._lock:
      if cls._depth == 0:
        cls._prev = torch.compiler._is_compiling_flag  # pylint: disable=protected-access  # pyrefly: ignore[missing-attribute]
        torch.compiler._is_compiling_flag = True  # pylint: disable=protected-access  # pyrefly: ignore[missing-attribute]
      cls._depth += 1

  def __exit__(self, *exc_info: object) -> None:
    del exc_info
    cls = type(self)
    with cls._lock:
      cls._depth -= 1
      if cls._depth == 0:
        torch.compiler._is_compiling_flag = cls._prev  # pylint: disable=protected-access  # pyrefly: ignore[missing-attribute]


# PyTorch >= 2.16 stores the flag in thread-local storage
# (pytorch/pytorch#202198) and removes `torch.compiler._is_compiling_flag`.
_compile_session_context: Callable[
    [], contextlib.AbstractContextManager[None]
] = (
    torch.compiler._compile_session_context  # pylint: disable=protected-access
    if not hasattr(torch.compiler, "_is_compiling_flag")
    else _GlobalCompileFlagSession
)


@dataclasses.dataclass(frozen=True)
class _CompileArgs:
  result_tensors: list[torch.Tensor]
  argument_tensors: list[torch.Tensor]
  argument_layouts: list[_PyLayout | None]
  donated_inputs: list[int]
  rebind_inputs: list[tuple[int, int]]
  module_name: str | None
  rng_output_tensor: torch.Tensor | None

  @property
  def uses_rng_active(self) -> bool:
    return self.rng_output_tensor is not None


@annotations.forbid_in_torch_compile(_FORBID_IN_TORCH_COMPILE_REASON)
@annotations.experimental("Low-level symbolic TPU graph capture context.")
class TraceContext:
  """Context manager for thread-safe symbolic TPU graph capture and compilation.

  Enters `torch.no_grad()`, switches TorchTPU into symbolic capture mode, sets
  `torch.compiler.is_compiling()` to `True` (on PyTorch < 2.16,
  `is_compiling()` is process-wide while any `trace_context` block is active, so
  avoid running `trace_context` concurrently with `torch.compile` or
  `torch.export` on another thread), and optionally installs an export-mode
  device RNG generator for the current TPU device. Contexts can be nested on the
  same thread; each context captures its own graph from its own
  `prepare_inputs()` placeholders and restores any enclosing context's state on
  exit. Each thread should create its own `trace_context()` instance; do not
  share a single instance concurrently across threads. Entering yields this
  `TraceContext`, whose `prepare_inputs()`, `export_mlir_text()`,
  `used_input_indices()`, `compile()`, and `compile_async()` methods must be
  called while this context is the innermost active context on the current
  thread. When `uses_rng=True`, at most one RNG-using graph may be compiled per
  block; deterministic graphs in the same block do not inherit RNG state.
  """

  def __init__(self, *, uses_rng: bool = False) -> None:
    """Initializes a `trace_context`.

    Args:
      uses_rng: If `True`, intercepts default TPU RNG generator operations on
        the active device (`torch.accelerator.current_device_index()`) at trace
        time so RNG state is threaded as an implicit input and output. At call
        time, executing the returned `CompiledExecutable` reads and updates the
        default TPU generator for the calling thread's current TPU device
        (`torch.accelerator.current_device_index()`).
    """
    self._uses_rng: bool = uses_rng
    self._rng_state: tuple[torch.Generator, torch.Tensor] | None = None
    self._committed_rng_output: torch.Tensor | None = None
    self._rng_compiled: bool = False
    # C++ registry of placeholders returned by `prepare_inputs()` in the active
    # block (buffer identity, view layout, and recorded device layout). Used by
    # `validate_trace_io()` to enforce context isolation, reject derived views
    # and in-place mutations, and pass recorded layouts to compilation. Cleared
    # on exit so strong `DeviceBufferRef` handles are released immediately.
    self._prepared_inputs: tpu_torch_compile.PreparedInputs | None = None
    self._stack: contextlib.ExitStack | None = None

  def _reset_state(self, prev_active: "TraceContext | None" = None) -> None:
    _TRACE_CONTEXT_STATE.active = prev_active
    self._prepared_inputs = None
    self._rng_state = None
    self._committed_rng_output = None
    self._rng_compiled = False

  def __enter__(self) -> Self:
    _check_not_in_torch_compile()
    stack = contextlib.ExitStack()
    try:
      if self._stack is not None:
        raise tt_errors.tt_error(
            RuntimeError,
            "cannot enter the same `torch.tpu.compiler.trace_context` instance "
            "while already active",
            api_name="torch.tpu.compiler.trace_context",
        )
      prev_active = _TRACE_CONTEXT_STATE.active
      # Isolate export-mode RNG overrides on this thread: reading
      # `torch.tpu.default_generators` inside a tracing block can lazily install
      # placeholder overrides, and enclosing tracing sessions must be restored.
      stack.enter_context(tpu_torch_compile.ExportModeGeneratorScope())
      stack.callback(self._reset_state, prev_active)
      stack.enter_context(_compile_session_context())
      stack.enter_context(torch.no_grad())
      stack.enter_context(
          execution_mode.set_eager_mode(
              execution_mode.EagerMode._INTERNAL_COMPILE_FX_GRAPH  # pylint: disable=protected-access
          )
      )
      if self._uses_rng:
        device_index = torch.accelerator.current_device_index()
        export_gen = _device_ops_backend.make_export_mode_placeholder_generator(
            device_index
        )
        tpu_torch_compile.set_export_mode_default_device_generator(
            export_gen, device_index
        )
        self._rng_state = (
            export_gen,
            tpu_torch_compile.get_device_state_tensor(export_gen),
        )
      self._prepared_inputs = tpu_torch_compile.PreparedInputs()
      _TRACE_CONTEXT_STATE.active = self
      self._stack = stack
      return self
    except BaseException:
      stack.close()
      raise

  def __exit__(
      self,
      exc_type: type[BaseException] | None,
      exc_val: BaseException | None,
      exc_tb: types.TracebackType | None,
  ) -> bool:
    if self._stack is None:
      return False
    if _TRACE_CONTEXT_STATE.active is not self:
      raise tt_errors.tt_error(
          RuntimeError,
          "cannot exit an enclosing `torch.tpu.compiler.trace_context` before "
          "inner nested contexts have exited",
          api_name="torch.tpu.compiler.trace_context",
      )
    stack = self._stack
    self._stack = None
    return bool(stack.__exit__(exc_type, exc_val, exc_tb))

  @annotations.forbid_in_torch_compile(_FORBID_IN_TORCH_COMPILE_REASON)
  @annotations.experimental(
      "Low-level symbolic TPU input preparation inside a trace context."
  )
  @_require_active
  def prepare_inputs(
      self,
      inputs: Sequence[torch.Tensor],
      *,
      record_layouts: bool = True,
  ) -> Sequence[torch.Tensor]:
    """Creates symbolic TPU tensors matching `inputs` for graph capture.

    Args:
      inputs: Concrete TPU tensors whose shapes, dtypes, and strides are
        mirrored as symbolic placeholders.
      record_layouts: When `True`, waits for any already-materializing inputs to
        finish so their physical on-device layouts can be queried and used as
        the compiled executable's expected input layouts (unmaterialized
        deferred inputs use default layouts); set `False` to skip that wait and
        compile for default layouts.

    Returns:
      Symbolic TPU placeholder tensors corresponding positionally to `inputs`.
    """
    input_list = _as_tensor_list(inputs)
    return tpu_torch_compile.prepare_inputs(
        input_list, self._prepared_inputs, record_layouts=record_layouts
    )

  def _append_rng_tensors(
      self,
      outputs: list[torch.Tensor],
      inputs: list[torch.Tensor],
      *,
      is_compile: bool,
  ) -> torch.Tensor | None:
    """Appends implicit RNG state tensors when RNG is reachable from outputs.

    Returns:
      The post-trace RNG state output tensor when RNG is active and reachable
      from `outputs`, or `None` when `uses_rng` is `False` or RNG is not
      reachable from `outputs`.
    """
    if self._rng_state is None:
      return None
    export_gen, rng_input_tensor = self._rng_state
    if not tpu_torch_compile.uses_placeholder(outputs, rng_input_tensor):
      return None
    rng_output_tensor = tpu_torch_compile.get_device_state_tensor(export_gen)
    if (
        self._committed_rng_output is not None
        and rng_output_tensor is not self._committed_rng_output
        and rng_output_tensor.data_ptr()
        != self._committed_rng_output.data_ptr()
    ):
      raise tt_errors.tt_error(
          RuntimeError,
          "cannot compile or export an RNG-using graph after additional RNG "
          "operations were traced in the same `trace_context(uses_rng=True)` "
          "block; open a new `trace_context(uses_rng=True)` block for each "
          "independent RNG computation",
          api_name="torch.tpu.compiler.trace_context",
      )
    if is_compile and self._rng_compiled:
      raise tt_errors.tt_error(
          RuntimeError,
          "cannot compile more than one RNG-using graph in the same "
          "`trace_context(uses_rng=True)` block; open a new "
          "`trace_context(uses_rng=True)` block for each RNG compilation",
          api_name="torch.tpu.compiler.trace_context",
      )
    inputs.append(rng_input_tensor)
    outputs.append(rng_output_tensor)
    return rng_output_tensor

  def _commit_rng_state(
      self, rng_output_tensor: torch.Tensor | None, *, is_compile: bool
  ) -> None:
    """Records RNG state commitment after lowering or compilation succeeds."""
    if rng_output_tensor is not None:
      self._committed_rng_output = rng_output_tensor
      if is_compile:
        self._rng_compiled = True

  def _prepare_compile_args(
      self,
      outputs: Sequence[torch.Tensor],
      inputs: Sequence[torch.Tensor],
      donated_inputs: Sequence[int] | None,
      rebind_inputs: Sequence[tuple[int, int]] | None,
      module_name: str | None,
      *,
      is_compile: bool,
  ) -> _CompileArgs:
    """Validates and normalizes arguments for lowering and compilation."""
    actual_outputs = _as_tensor_list(outputs)
    actual_inputs = _as_tensor_list(inputs)
    resolved_layouts = tpu_torch_compile.validate_trace_io(
        actual_outputs,
        actual_inputs,
        self._prepared_inputs,
    )
    validated_donated = _validate_donated_inputs(
        donated_inputs, len(actual_inputs)
    )
    validated_rebind = _validate_rebind_inputs(
        rebind_inputs, len(actual_inputs), len(actual_outputs)
    )
    rng_output_tensor = self._append_rng_tensors(
        actual_outputs, actual_inputs, is_compile=is_compile
    )
    if rng_output_tensor is not None and resolved_layouts:
      resolved_layouts.append(None)
    return _CompileArgs(
        result_tensors=actual_outputs,
        argument_tensors=actual_inputs,
        argument_layouts=resolved_layouts,
        donated_inputs=validated_donated,
        rebind_inputs=validated_rebind,
        module_name=_sanitize_module_name(module_name),
        rng_output_tensor=rng_output_tensor,
    )

  @annotations.forbid_in_torch_compile(_FORBID_IN_TORCH_COMPILE_REASON)
  @annotations.experimental(
      "Low-level StableHLO MLIR text export from traced TPU tensors."
  )
  @_require_active
  def export_mlir_text(
      self,
      outputs: Sequence[torch.Tensor],
      inputs: Sequence[torch.Tensor],
      *,
      donated_inputs: Sequence[int] | None = None,
      module_name: str | None = None,
      debug_info: bool = False,
  ) -> str:
    """Lowers traced outputs and inputs to human-readable StableHLO MLIR text.

    Applies the same layout, donation, and module-name annotations as
    `compile()`. When traced inside `trace_context(uses_rng=True)` and
    `outputs` depend on the default TPU RNG state, an additional trailing
    `tensor<2xui64>` RNG state argument and return value are included in the
    lowered MLIR.

    Args:
      outputs: Traced TPU output tensors.
      inputs: Unmutated symbolic input tensors from `ctx.prepare_inputs()`.
        Duplicate or aliased input buffers are not supported.
      donated_inputs: Optional 0-based `inputs` indices eligible for donation.
        Pass `None` to donate no inputs.
      module_name: Optional MLIR module name for profiling and compiler dumps.
        Pass `None` to use the default generated module name.
      debug_info: If `True`, includes source location debug info in the returned
        MLIR text.

    Returns:
      Human-readable StableHLO MLIR text (`str`).
    """
    args = self._prepare_compile_args(
        outputs,
        inputs,
        donated_inputs,
        rebind_inputs=None,
        module_name=module_name,
        is_compile=False,
    )
    mlir_module = tpu_torch_compile.build_mlir(
        result_tensors=args.result_tensors,
        argument_tensors=args.argument_tensors,
        argument_layouts=args.argument_layouts,
        donated_inputs=args.donated_inputs,
        module_name=args.module_name,
    )
    self._commit_rng_state(args.rng_output_tensor, is_compile=False)
    return tpu_torch_compile.serialize_mlir_text(
        mlir_module, enable_debug_info=debug_info
    )

  @annotations.forbid_in_torch_compile(_FORBID_IN_TORCH_COMPILE_REASON)
  @annotations.experimental(
      "Low-level liveness query for traced TPU graph inputs."
  )
  @_require_active
  def used_input_indices(
      self,
      outputs: Sequence[torch.Tensor],
      inputs: Sequence[torch.Tensor],
  ) -> tuple[int, ...]:
    """Returns sorted 0-based indices of `inputs` reachable from `outputs`.

    Traverses the deferred computation graph without lowering to MLIR or
    compiling. `inputs` may be a subset (e.g. only model weights) or a
    superset of the graph's inputs: graph inputs omitted from `inputs` are
    ignored.

    Args:
      outputs: Traced TPU output tensors.
      inputs: Unmutated symbolic input tensors from `ctx.prepare_inputs()`.

    Returns:
      Sorted tuple of 0-based indices into `inputs` referenced by the deferred
      graph rooted at `outputs`.
    """
    actual_outputs = _as_tensor_list(outputs)
    actual_inputs = _as_tensor_list(inputs)
    return tuple(
        tpu_torch_compile.find_used_input_indices(
            actual_outputs, actual_inputs, self._prepared_inputs
        )
    )

  @annotations.forbid_in_torch_compile(_FORBID_IN_TORCH_COMPILE_REASON)
  @annotations.experimental("Low-level synchronous TPU graph compilation.")
  @_require_active
  def compile(  # pylint: disable=redefined-builtin
      self,
      outputs: Sequence[torch.Tensor],
      inputs: Sequence[torch.Tensor],
      *,
      donated_inputs: Sequence[int] | None = None,
      rebind_inputs: Sequence[tuple[int, int]] | None = None,
      module_name: str | None = None,
  ) -> CompiledExecutable:
    """Lowers and synchronously compiles a traced TPU graph.

    Args:
      outputs: Traced TPU output tensors.
      inputs: Unmutated symbolic input tensors from `ctx.prepare_inputs()`.
      donated_inputs: Optional 0-based `inputs` indices eligible for donation.
        Pass `None` to donate no inputs.
      rebind_inputs: Optional sequence of `(input_idx, output_idx)` pairs whose
        compiled outputs are rebound directly onto runtime `inputs[input_idx]`
        in place and omitted from returned outputs. Each rebound input must be a
        contiguous, non-empty, full-storage TPU base tensor (not a `conj`/`neg`
        view or packed sub-byte dtype) matching the static output's shape and
        dtype. Pairing with `donated_inputs` allows XLA to reuse the physical
        HBM in place while avoiding Python-side copies or wrapper allocations.
        Pass `None` to rebind no inputs.
      module_name: Optional MLIR module name for profiling and compiler dumps.
        Pass `None` to use the default generated module name.

    Returns:
      A `CompiledExecutable` executing the compiled graph on runtime TPU
      tensors.
    """
    args = self._prepare_compile_args(
        outputs,
        inputs,
        donated_inputs,
        rebind_inputs,
        module_name,
        is_compile=True,
    )
    compile_result = tpu_torch_compile.traverse_and_compile(
        result_tensors=args.result_tensors,
        argument_tensors=args.argument_tensors,
        argument_layouts=args.argument_layouts,
        donated_inputs=args.donated_inputs,
        module_name=args.module_name,
    )
    executable = tpu_torch_compile.make_compiled_executable(
        compile_result.executable,
        uses_rng=args.uses_rng_active,
        rebind_inputs=args.rebind_inputs,
    )
    self._commit_rng_state(args.rng_output_tensor, is_compile=True)
    return executable

  @annotations.forbid_in_torch_compile(_FORBID_IN_TORCH_COMPILE_REASON)
  @annotations.experimental("Low-level asynchronous TPU graph compilation.")
  @_require_active
  def compile_async(
      self,
      outputs: Sequence[torch.Tensor],
      inputs: Sequence[torch.Tensor],
      *,
      donated_inputs: Sequence[int] | None = None,
      rebind_inputs: Sequence[tuple[int, int]] | None = None,
      module_name: str | None = None,
  ) -> concurrent.futures.Future[CompiledExecutable]:
    """Lowers a traced TPU graph and compiles it asynchronously.

    Accepts the same arguments as `compile()`. Resolve the returned `Future` and
    attach callbacks after exiting the `trace_context` block.

    Returns:
      A `concurrent.futures.Future` resolving to a `CompiledExecutable` once
      compilation completes.
    """
    args = self._prepare_compile_args(
        outputs,
        inputs,
        donated_inputs,
        rebind_inputs,
        module_name,
        is_compile=True,
    )
    async_result = tpu_torch_compile.async_traverse_and_compile(
        result_tensors=args.result_tensors,
        argument_tensors=args.argument_tensors,
        argument_layouts=args.argument_layouts,
        donated_inputs=args.donated_inputs,
        module_name=args.module_name,
    )
    self._commit_rng_state(args.rng_output_tensor, is_compile=True)

    # Capture only plain metadata so the closure does not retain traced tensors.
    uses_rng_active = args.uses_rng_active
    validated_rebind = args.rebind_inputs

    def _build_executable() -> CompiledExecutable:
      return tpu_torch_compile.make_compiled_executable(
          async_result.get(),
          uses_rng=uses_rng_active,
          rebind_inputs=validated_rebind,
      )

    if async_result.is_ready():
      future: concurrent.futures.Future[CompiledExecutable] = (
          concurrent.futures.Future()
      )
      try:
        future.set_result(_build_executable())
      # Surface compilation failures through the Future like ThreadPoolExecutor.
      except Exception as exc:  # pylint: disable=broad-exception-caught
        future.set_exception(exc)
      return future

    return _ASYNC_WAIT_EXECUTOR.submit(_build_executable)


trace_context = TraceContext

__all__ = [
    "CompiledExecutable",
    "trace_context",
]
