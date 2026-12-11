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

"""Utilities for testing error messages."""

from collections.abc import Callable, Sequence
import contextlib
import dataclasses
import enum
import functools
from multiprocessing import connection as mp_connection
import os
import re
import sys
import tempfile
import traceback
from typing import Any
import unittest

from absl import flags
from absl.testing import absltest
import torch
from torch.distributed.elastic.multiprocessing import errors
import torch.multiprocessing as mp
from torch_tpu._internal import testing as tt_testing
from torch_tpu._internal.distributed import multiprocessing
from tests import oss_utils
from tests import seed_test_utils

ChildFailedError = errors.ChildFailedError


TEST_MODE = flags.DEFINE_string(
    name="test_mode",
    required=True,
    default=None,
    help=(
        "Mode of the test. Valid options are 'tpu' (verify the error messages"
        " on TPU), 'gpu' (verify the error messages on GPU), and 'cov' (measure"
        " the error message coverage on TPU). Note that the 'cov' mode does NOT"
        " verify the correctness of the error messages (it only collects and"
        " prints the coverage stats). A cov-mode test only fails when the"
        " tested code fails to raise an exception or raises an exception of an"
        " unexpected type. Therefore running the test in the 'tpu' mode  is"
        " still necessary."
    ),
)


@functools.lru_cache(maxsize=1)
def device():
  """Returns the device to use for testing the error messages."""

  if TEST_MODE.value in ("tpu", "cov"):
    return torch.device("tpu")
  if TEST_MODE.value == "gpu":
    return torch.device("cuda")
  raise ValueError(f"Unsupported test mode: {TEST_MODE.value}")


def set_up_module() -> None:
  """Called by absltest after flags are parsed and before tests are run."""


@functools.lru_cache(maxsize=1)
def is_on_tpu() -> bool:
  """Returns True if the test is running on TPU."""
  return TEST_MODE.value in ("tpu", "cov")


@functools.lru_cache(maxsize=1)
def is_on_gpu() -> bool:
  """Returns True if the test is running on GPU."""
  return device().type == "cuda"


# Matches a source location in the format of "file:line: ...".
_SOURCE_LOC_RE = re.compile(r"([/\w\.]+:\d+):.*")

# Matches a line in the format of "Exception raised from ... at file:line ...".
_EXCEPTION_RAISED_RE = re.compile(
    r"Exception raised from .* at ([/\w\.]+:\d+).*"
)

# Matches a Python error origin note attached via `BaseException.add_note()`
# when `TORCH_TPU_INTERNAL_COLLECT_PY_ERROR_COV=1`.
_PY_ERROR_ORIGIN_RE = re.compile(
    r"TorchTPU python error origin:\s*([/\w\.]+:\d+)"
)

_PY_REPO_PATH_MARKERS = (
    "third_party/py/torch_tpu/",
    "src/torch_tpu/",
    "torch_tpu/",
)


def _canonicalize_py_filename(filename: str) -> str | None:
  """Canonicalizes a Python source filename to a torch_tpu-relative path.

  Args:
    filename: Source filename from a Python traceback frame.

  Returns:
    The canonical repository-relative path if `filename` refers to a shipped
    TorchTPU library `.py` file, or `None` otherwise (e.g. for test files,
    internal `google/` files, or non-TorchTPU modules).
  """
  normalized = filename.replace("\\", "/")
  for marker in _PY_REPO_PATH_MARKERS:
    idx = normalized.rfind(marker)
    if idx != -1:
      rel = normalized[idx + len(marker) :]
      if rel.startswith("oss/torch_tpu/"):
        rel = rel.removeprefix("oss/torch_tpu/")
      if (
          rel.endswith(".py")
          and not rel.startswith(("tests/", "google/"))
          and not rel.endswith("_test.py")
      ):
        return rel
  return None


def _record_python_error_locs(exc: BaseException) -> None:
  """Prints `Covered <file>:<line>` for Python/C++ origins of `exc`."""
  visited: set[int] = set()
  stack: list[BaseException] = [exc]
  while stack:
    cur = stack.pop()
    if id(cur) in visited:
      continue
    visited.add(id(cur))

    _parse_error(str(cur))

    locs = getattr(cur, "__tt_error_locs__", None)
    if locs:
      for loc in locs:
        print(f"\nCovered {loc}")
    elif cur.__traceback__ is not None:
      # Fallback for legacy or `# RAW_RAISE_OK` Python raises: record the
      # innermost TorchTPU library frame from the traceback.
      innermost: str | None = None
      tb = cur.__traceback__
      while tb is not None:
        canonical = _canonicalize_py_filename(tb.tb_frame.f_code.co_filename)
        if canonical is not None:
          innermost = f"{canonical}:{tb.tb_lineno}"
        tb = tb.tb_next
      if innermost is not None:
        print(f"\nCovered {innermost}")

    if cur.__cause__ is not None:
      stack.append(cur.__cause__)
    if cur.__context__ is not None:
      stack.append(cur.__context__)
    if isinstance(cur, BaseExceptionGroup):
      stack.extend(cur.exceptions)


# Whether to allow `gpu=...` in `assert_raises_message()`.
# If False, passing `gpu` will raise an error. This prevents accidental
# misuse of the function in a TPU-only error test.
_allow_gpu_parameter = True


def _parse_error(msg: str):
  """Parses the message and prints the error macro locations it covers."""
  # An error message looks like:
  #
  #   empty(): product of dimension sizes ...
  #
  #   C++ error trace (starting from the origin):
  #   third_party/py/torch_tpu/csrc/common/error_utils.cc:53: SafeMultiply()
  #   third_party/py/torch_tpu/csrc/common/error_utils.cc:101:
  #   ValidateTensorByteSize()
  #   third_party/py/torch_tpu/device_buffer.cc:361: CreateEmpty()
  #   third_party/py/torch_tpu/ops/nullary_aten_kernels.cc:90: MakeEmptyBuffer()
  #
  #   Exception raised from operator() at
  #   third_party/py/torch_tpu/ops/nullary_aten_kernels.cc:155
  #   (most recent call first):
  #   ...
  #
  # We need to extract the source locations from the C++ error trace and the
  # "Exception raised from ..." line.
  in_cpp_backtrace = False
  for line in msg.splitlines():
    py_match = _PY_ERROR_ORIGIN_RE.search(line)
    if py_match:
      print(f"\nCovered {py_match.group(1)}")
      continue
    if line.startswith("Traceback (most recent call last):"):
      in_cpp_backtrace = False
      continue
    if in_cpp_backtrace:
      continue
    m = _SOURCE_LOC_RE.match(line)
    if m:
      print(f"\nCovered {m.group(1)}")
    else:
      m = _EXCEPTION_RAISED_RE.match(line)
      if m:
        print(f"\nCovered {m.group(1)}")
        in_cpp_backtrace = True


class _MatchType(enum.Enum):
  """The type of match to perform on the error message."""

  EXACT = "exact"  # Verify that the message is exactly equal to the expected.
  SUFFIX = "suffix"  # Verify that the message ends with the expected message.


def _check_error_message(
    msg: str,
    expected_msg: str | re.Pattern[str],
    device_type: str,
    match_type: _MatchType = _MatchType.EXACT,
):
  """Checks that the error message matches the expected message.

  Args:
    msg: The error message to check.
    expected_msg: The expected error message. Can be either a string or a
      regular expression (the result of re.compile()). Prefer using a string. A
      regular expression should only be used when the error message contains
      unstable information such as a source line number, which should be
      extremely rare as we strive at not leaking implementation details in the
      error messages.
    device_type: The device the error message is for (either "tpu" or "gpu").
    match_type: The type of match to perform on the error message.
  """

  if match_type == _MatchType.SUFFIX:
    assert isinstance(
        expected_msg, str
    ), "The expected message must be a string for suffix match."
    assert msg.endswith(expected_msg), (
        f"Expected the {device_type} message to end with:\n{expected_msg}\nbut"
        f" got:\n{msg}"
    )
    return

  if isinstance(expected_msg, str):
    assert (
        expected_msg == msg
    ), f"Expected the {device_type} message:\n{expected_msg}\nbut got:\n{msg}"
  else:  # `expected_msg` is a regex.
    # We don't use assertRegex as it does a substring match, while we want
    # a full match.
    assert expected_msg.fullmatch(msg), (
        f"Expected the {device_type} message to match:\n{expected_msg}\nbut"
        f" got:\n{msg}"
    )


def _append_error_test_failure_protocol(assert_fn):
  """Appends the test failure protocol to the error raised by `assert_fn`.

  Whenever `assert_fn` fails (either because of an error mismatch, or the fact
  that no errors were raised), this function makes sure to append the errors
  test protocol to the error message.

  As an example, the following note is appended:

  ```
  AssertionError: Expected the tpu message to match:
  ...
  but got:
  ...

  ----------------------------------------------------------------------

  NOTE: This test might fail depending on which PyTorch version is being used.

  ...

  ----------------------------------------------------------------------
  Ran X test in X.XXXs
  ```

  Args:
    assert_fn: either one of `assert_raises_message` or
      `assert_subprocess_raises_message`.

  Returns:
    A context manager that internally uses the assertion function, appending
    the
    note if any exception is raised.
  """

  @contextlib.contextmanager
  @functools.wraps(assert_fn)
  def wrapper(*args, **kwargs):
    try:
      with assert_fn(*args, **kwargs):
        yield
    except Exception as e:
      raise type(e)(f"""{e}

----------------------------------------------------------------------

NOTE: This test might fail depending on which PyTorch version is being used.

If you are updating PyTorch to a new version in Google's internal build and
your change triggers this failure, you don't have to fix it. The TorchTPU team
can fix it later.

Otherwise, please fix the failure.""")

  return wrapper


# Raised by `assert_raises_message()` when the code block under test completes
# without raising any exception.
#
# The parent process in `ErrorTestBase.run()` relies on this exception's
# `error_prefix()` to distinguish between:
#
# 1) A test that failed because the tested op did not raise any error at all
#    (in which case the error message starts with this exception's prefix).
# 2) A test that raised an arbitrary error on GPU (which is permitted when
#    decorated with @gpu_crashes_or_raises).
class NoExceptionRaisedError(AssertionError):
  """Assertion error raised when the code under test does not raise any exception."""

  @classmethod
  def error_prefix(cls) -> str:
    return f"{cls.__module__}.{cls.__qualname__}: "


@_append_error_test_failure_protocol
@contextlib.contextmanager
def assert_raises_message(
    exception_type: type[Exception],
    *,
    tpu: str | re.Pattern[str],
    gpu: str | re.Pattern[str] | None = None,
):
  """Asserts that a specific exception and message is raised.

  The expected error message can be either a string or a regular expression
  (the result of re.compile()). Prefer using a string. A regular expression
  should only be used when the error message contains unstable information
  such as a source line number, which should be extremely rare as we strive
  at not leaking implementation details in the error messages.

  Args:
    exception_type: The expected exception type.
    tpu: The expected error message on TPU.
    gpu: The expected error message on GPU (defaults to `tpu` if omitted).
  """

  # Check that exception_type is a class derived from BaseException.
  assert issubclass(exception_type, BaseException), (
      "exception_type must be a class derived from BaseException. "
      "It cannot be anything else, including a tuple."
  )

  if not _allow_gpu_parameter and gpu is not None:
    raise AssertionError("gpu=... is not allowed in TPU-only error tests.")

  if gpu is None:
    gpu = tpu

  try:
    yield
  except exception_type as e:
    msg = str(e)
    if TEST_MODE.value == "cov":
      _record_python_error_locs(e)
    elif TEST_MODE.value == "gpu":
      _check_error_message(msg, gpu, "gpu")
    else:
      _check_error_message(msg, tpu, "tpu")
  except BaseException as e:
    raise AssertionError(
        f"Expected {exception_type.__name__} but got {type(e).__name__}: {e}"
    ) from e
  else:
    raise NoExceptionRaisedError(
        f"expected {exception_type.__name__} to be raised, but no exception was"
        " raised."
    )


@_append_error_test_failure_protocol
@contextlib.contextmanager
def assert_subprocess_raises_message(exception_type, expected_msg: str):
  """Asserts that a specific exception and message is raised by a subprocess.

  Args:
    exception_type: The expected exception type.
    expected_msg: The expected error message.
  """
  try:
    yield
  # When a subprocess raises an exception of type FooError, the parent process
  # translates it to a ProcessRaisedException with a message like:
  #
  #   -- Process 0 terminated with the following error:
  #   Traceback (most recent call last):
  #     ...
  #   FooError: <exception message>
  #
  # Therefore we verify that the parent process message ends with
  #   FooError: <expected message>
  except (mp.ProcessRaisedException, ChildFailedError) as e:
    msg = str(e)
    # ChildFailedError includes a large report. Extract the traceback part for
    # matching.
    if isinstance(e, ChildFailedError):
      # Find the first observed failure traceback.
      match = re.search(r"traceback : (.*?)(?:\n\s*==+|$)", msg, re.DOTALL)
      if match:
        msg = match.group(1).strip()

    if TEST_MODE.value == "cov":
      _parse_error(msg)
      return

    # Both mp.spawn and torchrun include Tracebacks. We want to find the
    # final line which should be "ExceptionType: Expected Message"
    # Or for RuntimeError specifically, it often just ends with the message.

    # Let's extract the last non-empty line of the traceback.
    lines = [l.strip() for l in msg.strip().splitlines() if l.strip()]
    if not lines:
      raise AssertionError(f"Empty error message from subprocess: {msg}") from e

    # Check if the last line matches "ExceptionType: Expected Message"
    # OR if we are using ChildFailedError, it might be in a different format.

    # Try to find a line matching the pattern: "ErrorName: message"
    # We look from the bottom up.
    found_match = False
    expected_full = f"{exception_type.__name__}: {expected_msg}"

    for line in reversed(lines):
      if line == expected_full or line == expected_msg:
        found_match = True
        break
      if (
          line.startswith(exception_type.__name__ + ":")
          and expected_msg in line
      ):
        found_match = True
        break

    if not found_match:
      raise AssertionError(
          f"Could not find expected message '{expected_full}' in subprocess"
          f" output:\n{msg}"
      ) from e
  # Allow test skips (e.g., from distributed_utils.dist_run) to propagate
  # instead of being converted into AssertionError by the BaseException catch.
  except unittest.SkipTest:
    raise
  except BaseException as e:
    raise AssertionError(
        "Expected ProcessRaisedException or ChildFailedError but got"
        f" {type(e).__name__}: {e}"
    ) from e
  else:
    raise NoExceptionRaisedError(
        "expected ProcessRaisedException or ChildFailedError to be raised, but"
        " no exception was raised."
    )


# Attribute name to store the @why_tpu_only reason in the test method.
_WHY_TPU_ONLY_ATTR = "_why_tpu_only"

# Explanation for why we need the @why_tpu_only decorator on a test method
# in TpuOnlyErrorTestBase.
_EXPLAIN_WHY_TPU_ONLY = (
    "TpuOnlyErrorTestBase is for verifying errors that occur on TPU but not on"
    " GPU, which usually mean a bug in TPU code. If the code under test fails"
    " on GPU too, the test case should be moved to errors_test.py instead to"
    " verify that the code fails on both TPU and GPU."
)


def why_tpu_only(reason: str):
  """Decorates a TPU-only error test method with why it only applies to TPU."""
  if not reason or not isinstance(reason, str) or not reason.strip():
    raise ValueError(
        "why_tpu_only requires a non-empty explanation of why this test case"
        f" only applies to TPU: {_EXPLAIN_WHY_TPU_ONLY}"
    )

  def decorator(func):
    func._why_tpu_only = reason  # pylint: disable=protected-access
    return func

  return decorator


def _get_test_method_attribute(
    test_case: seed_test_utils.RepeatableTest,
    attr_name: str,
) -> Any | None:
  """Retrieves a custom attribute from the active test method.

  When test methods are wrapped by decorators or parameterized test runners
  (e.g. absl.testing.parameterized), the generated test methods (e.g.
  test_foo_0) do not directly inherit custom attributes from the underlying
  function. This function inspects the method and unwraps any standard Python
  __wrapped__ chains to locate the requested attribute.

  Args:
    test_case: The active test case instance.
    attr_name: The attribute name to look up.

  Returns:
    The attribute value if present on the test method or its wrapped chain,
    or None otherwise.
  """
  method = getattr(
      test_case, test_case._testMethodName  # pylint: disable=protected-access
  )
  reason = getattr(method, attr_name, None)
  if reason is None:
    # Traverse standard Python __wrapped__ chains (set by functools.wraps) to
    # find the underlying decorated function. This avoids relying on private
    # test runner internals (like _test_params_reprs) or fragile test name
    # prefix matching.
    curr = method
    while hasattr(curr, "__wrapped__"):
      curr = curr.__wrapped__
      r = getattr(curr, attr_name, None)
      if r is not None:
        reason = r
        # Set the attribute in the original method for fast future lookups.
        setattr(method, attr_name, r)
        break
  return reason


def _get_why_tpu_only_reason(
    test_case: seed_test_utils.RepeatableTest,
) -> str | None:
  """Retrieves the @why_tpu_only reason for the active test method."""
  return _get_test_method_attribute(test_case, _WHY_TPU_ONLY_ATTR)


# Attribute name to store the @gpu_crashes_or_raises info in the test method.
_GPU_CRASHES_OR_RAISES_ATTR = "_gpu_crashes_or_raises_reason"


def gpu_crashes_or_raises(reason: str):
  """Decorates a test method expected to deterministically crash or raise on GPU.

  DO NOT use this decorator for tests that are guaranteed to raise a specific
  error message (assert the exact message via `gpu=...` instead). Also DO NOT
  use it for host out-of-bounds or uninitialized-memory reads, which invoke
  undefined behavior that can silently succeed and flake on GPU; place those in
  `tpu_errors_test.py` with `@et.why_tpu_only` instead.

  This should only be used for tests that deterministically fail on GPU (e.g.,
  integer division by zero / SIGFPE, null-pointer dereference, or an internal
  assertion / unstructured error).

  When running in GPU mode (`--test_mode=gpu`), tests decorated with
  `@gpu_crashes_or_raises` expect the isolated child process to either
  terminate abruptly (non-zero exit code) or raise an exception.

  If the process crashes or raises an error, the test succeeds.
  If the process completes normally without raising an error, the test fails.

  When running in TPU mode (`--test_mode=tpu` or `--test_mode=cov`), this
  decorator has no effect and the test runs normally.

  Args:
    reason: Explanation of why the op is expected to crash or raise on GPU.

  Returns:
    The decorated function.
  """
  if not isinstance(reason, str) or not reason.strip():
    raise ValueError(
        "gpu_crashes_or_raises(): the reason why this test case crashes on"
        " GPU must be specified."
    )

  def decorator(func):
    setattr(func, _GPU_CRASHES_OR_RAISES_ATTR, reason)
    return func

  return decorator


def _get_gpu_crashes_or_raises_reason(
    test_case: seed_test_utils.RepeatableTest,
) -> str | None:
  """Retrieves the @gpu_crashes_or_raises reason for the active test method."""
  return _get_test_method_attribute(test_case, _GPU_CRASHES_OR_RAISES_ATTR)


def _has_gpu_crashes_or_raises_reason(
    test_case: seed_test_utils.RepeatableTest,
) -> bool:
  """Checks if the active test method has a @gpu_crashes_or_raises attribute."""
  return _get_gpu_crashes_or_raises_reason(test_case) is not None


def _is_no_exception_raised_error(detail: str) -> bool:
  """Checks if the subprocess failure was caused by `NoExceptionRaisedError`.

  On failures or errors, `detail` should be the traceback string of the raised
  error. With that in mind, this function tries to find if there's any line that
  starts with `NoExceptionRaisedError.error_prefix()`, which is equivalent to:

  ```
  torch_tpu.tests.error_testing.NoExceptionRaisedError:
  ```
  """
  prefix = NoExceptionRaisedError.error_prefix()
  return any(line.strip().startswith(prefix) for line in detail.splitlines())


_OUTCOME_SUCCESS = "success"
_OUTCOME_SKIPPED = "skipped"
_OUTCOME_FAILURE = "failure"
_OUTCOME_ERROR = "error"


def _subprocess_test_worker(
    cls: type[absltest.TestCase],  # ABSLTEST_OK=Reference to absltest.TestCase
    method_name: str,
    conn: mp_connection.Connection,
    output_file: str,
    argv: Sequence[str],
) -> None:
  """Executes a single TestCase method in an isolated child process.

  Must be called in a child process.

  Args:
    cls: The test case class.
    method_name: The name of the test method to run.
    conn: The connection to send the result to.
    output_file: The file path for binding the child process stdout and stderr.
    argv: Command-line arguments from the parent process for absl flag parsing.
  """
  # Make stdout (1) and stderr (2) point to `output_file`, so that we can
  # retrieve both stdout and stderr if this child process ends up crashing.
  with open(output_file, "w") as f:
    os.dup2(f.fileno(), 1)
    os.dup2(f.fileno(), 2)

  try:
    if not flags.FLAGS.is_parsed():
      flags.FLAGS(list(argv), known_only=True)
    instance = cls(method_name)
    res = unittest.TestResult()  # UNITTEST_OK=TestResult object for subprocess
    absltest.TestCase.run(  # ABSLTEST_OK=Subprocess runner execution
        instance, res
    )
    if res.failures:
      conn.send((_OUTCOME_FAILURE, res.failures[0][1]))
    elif res.errors:
      conn.send((_OUTCOME_ERROR, res.errors[0][1]))
    elif res.skipped:
      conn.send((_OUTCOME_SKIPPED, res.skipped[0][1]))
    else:
      conn.send((_OUTCOME_SUCCESS, None))
  except Exception:  # pylint: disable=broad-exception-caught
    conn.send((_OUTCOME_ERROR, traceback.format_exc()))
  finally:
    conn.close()


@dataclasses.dataclass(frozen=True)
class _SubprocessData:
  """Represents the data of a subprocess test run."""

  exitcode: int

  # The piped subprocess stdout and stderr.
  out: str

  # A tuple composed by one of `_OUTCOME_*` and the stringified traceback.
  payload: tuple[str, Any] | None

  @property
  def outcome(self) -> str | None:
    return self.payload[0] if self.payload else None

  @property
  def detail(self) -> Any | None:
    return self.payload[1] if self.payload else None

  def __str__(self) -> str:
    out_str = (
        "No Output."
        if not self.out
        else f"BEGIN Output:\n{self.out}\nEND Output.\n"
    )

    return (
        "Subprocess Data\n"
        "===============\n"
        f"Exit Code: {self.exitcode}\n"
        f"Payload Outcome: {self.outcome}\n"
        f"{out_str}"
    )


def _record_subprocess_failure(
    test: seed_test_utils.RepeatableTest,
    result: unittest.TestResult,  # UNITTEST_OK=TestResult type annotation.
    error_message: str,
    data: _SubprocessData | None = None,
) -> None:
  """Records a test failure with the given error message."""
  error_message = f"GPU subprocess failed: {error_message}."
  if data is not None:
    error_message += f"\n\n{data}"

  try:
    raise AssertionError(error_message)
  except AssertionError:
    result.addFailure(test, sys.exc_info())


def _record_subprocess_error(
    test: seed_test_utils.RepeatableTest,
    result: unittest.TestResult,  # UNITTEST_OK=TestResult type annotation.
    error_message: str,
    data: _SubprocessData | None = None,
) -> None:
  """Records a test error with the given error message."""
  error_message = f"GPU subprocess raised an unexpected error: {error_message}."
  if data is not None:
    error_message += f"\n\n{data}"

  try:
    raise RuntimeError(error_message)
  except RuntimeError:
    result.addError(test, sys.exc_info())


def _populate_result_on_outcome(
    test: seed_test_utils.RepeatableTest,
    result: unittest.TestResult,  # UNITTEST_OK=TestResult type annotation.
    data: _SubprocessData,
) -> None:
  """Populates the TestResult based on the subprocess outcome payload.

  Subprocess outcomes are processed as follows:
  - Success: Recorded as a test success. Even for tests expected to crash or
    raise, reaching this outcome indicates the expected error was matched.
  - Skipped: Forwarded to TestResult as skipped with the provided reason.
  - Failure: If the test was decorated with @gpu_crashes_or_raises and did
    raise an exception (i.e. did not fail due to an unraised exception), it is
    recorded as a success. Otherwise, recorded as a test failure.
  - Error: Recorded as a test error with the execution traceback.

  Args:
    test: The TestCase instance being executed.
    result: The TestResult object to populate with test outcome data.
    data: The collected subprocess run data containing exit code and payload.
  """
  assert data.payload is not None

  outcome, detail = data.payload

  gpu_crashes_or_raises_reason = _get_gpu_crashes_or_raises_reason(test)
  expected_test_to_crash_or_raise = gpu_crashes_or_raises_reason is not None

  # Reset `data`, so that it's omitted from the test error message on tests not
  # decorated with @gpu_crashes_or_raises.
  #
  # The reason being that dumping that information only makes sense if the test
  # crashed (checked in the caller) or we actually expected the test to crash or
  # raise (i.e. decorated).
  data_if_expected_crash = data if expected_test_to_crash_or_raise else None

  if outcome == _OUTCOME_SUCCESS:
    # Record this test as "success", even if it was decorated with
    # `@gpu_crashes_or_raises()`. That's because this decorator is supposed
    # to be used only on error tests. Having this outcome, it means that an
    # error was successfully raised and matched.
    result.addSuccess(test)
    return

  if outcome == _OUTCOME_SKIPPED:
    result.addSkip(test, detail)
    return

  if outcome == _OUTCOME_FAILURE:
    # Any other failure that's not `NoExceptionRaisedError` counts as success,
    # as long as the test was decorated with `@gpu_crashes_or_raises()`.
    if expected_test_to_crash_or_raise and not _is_no_exception_raised_error(
        detail
    ):
      result.addSuccess(test)
      return

    # Otherwise, this is an actual failure that should be reported. So, we
    # should forward the failure detail, adding the necessary context.

    # Case 1/2: the test was expected to crash or raise, but it didn't raise
    # anything.
    if expected_test_to_crash_or_raise:
      message = (
          "expected the test to crash or raise an error inside the"
          " `et.assert_*raises_message()` context manager, but the test ran to"
          " completion without errors.\nReason:"
          f" {gpu_crashes_or_raises_reason}\n\n{detail}"
      )
    else:
      # Case 2/2: the test was not expected to crash or raise.
      message = detail

    _record_subprocess_failure(test, result, message, data_if_expected_crash)
    return

  if outcome == _OUTCOME_ERROR:
    # In this context, an error outcome simply means that the test raised an
    # error unexpectedly, i.e. outside our `assert_*raises_message` context
    # manager.
    #
    # Therefore, we should just forward the error.
    message = (
        "the test raised an unexpected error outside the"
        f" `et.assert_*raises_message()` context manager.\n{detail}"
    )
    _record_subprocess_error(test, result, message, data=data_if_expected_crash)
    return

  bad_outcome_error = f"unexpected outcome: {outcome}.\n{detail}"
  # In this exceptional case, also append the `data` to the error message.
  _record_subprocess_error(test, result, bad_outcome_error, data)


def _subprocess_start_method() -> str:
  """Returns the multiprocessing start method for isolated error-test workers."""
  # In OSS, standard `forkserver` inherits CUDA initialization state in child
  # processes and fails with "Cannot re-initialize CUDA in forked subprocess",
  # while `spawn` works cleanly because OSS runs in a regular Python venv with
  # a valid `sys.executable`.
  return "spawn" if oss_utils.is_oss() else "forkserver"


def _run_in_subprocess(
    cls: type[absltest.TestCase],  # ABSLTEST_OK=TestCase type annotation.
    method_name: str,
) -> _SubprocessData:
  """Runs the test method in an isolated subprocess, returning (exitcode, payload)."""

  # Rationale for choosing `multiprocessing` over `subprocess` or
  # standard `mp`:
  # 1. Standard `fork` is banned in Google3 (go/python-tips/018) because
  #    multithreaded C++ runtimes (Borg logging, gRPC, CUDA) deadlock or
  #    SIGSEGV when forked.
  # 2. Standard `spawn` (and `resource_tracker` threads launched by
  #    `Queue`) fails in self-contained Bazel `.par` zip binaries where
  #    `sys.executable` evaluates to None.
  # 3. Standard `subprocess.run` lacks object pickling / IPC exception
  #    transport needed to execute single parameterized `TestCase` class
  #    methods mid-flight.
  ctx = multiprocessing.get_context(_subprocess_start_method())

  # Pipe for sending the payload: (outcome, detail) pair.
  payload_receiver_conn, payload_sender_conn = ctx.Pipe(duplex=False)

  # Temporary file for capturing the sub-process stdout and stderr.
  with tempfile.NamedTemporaryFile() as child_output_file:
    # Create a subprocess to run the test method.
    p = ctx.Process(
        target=_subprocess_test_worker,
        args=(
            cls,
            method_name,
            payload_sender_conn,
            child_output_file.name,
            sys.argv,
        ),
    )

    p.start()
    # Close the parent's payload connection for sending, since that will be done
    # by the child process.
    payload_sender_conn.close()
    p.join()

    # Reads the actual child output.
    child_output_file.seek(0)
    child_output = child_output_file.read().decode("utf-8", errors="replace")

  # Retrieve the sent payload, if any.
  if p.exitcode == 0 and payload_receiver_conn.poll():
    payload = payload_receiver_conn.recv()
  else:
    payload = None

  payload_receiver_conn.close()
  return _SubprocessData(p.exitcode, child_output, payload)


class ErrorTestBase(seed_test_utils.RepeatableTest):
  """Base class for error tests."""

  def assertRaisesRegex(self, *args, **kwargs):
    """Bans the default assertRaisesRegex() in favor of assert_raises_message()."""

    self.fail(
        "You must use et.assert_raises_message() instead of assertRaisesRegex()"
        " to check the error on GPU and TPU. Using the same API guarantees "
        "consistency."
    )

  def setUp(self):
    super().setUp()
    # Error tests sometimes force op dispatch failures. We reset the forced
    # op dispatch failures in setUp() and tearDown() to avoid influencing
    # other tests.
    tt_testing.set_op_dispatch_failure("", "")
    tt_testing.reset_eager_state()

  def tearDown(self):
    # Error tests sometimes force op dispatch failures. We reset the forced
    # op dispatch failures in setUp() and tearDown() to avoid influencing
    # other tests.
    tt_testing.set_op_dispatch_failure("", "")
    super().tearDown()

  @contextlib.contextmanager
  def _testcase_run_context(self, result):
    """Context manager wrapping test execution with TestResult lifecycle hooks.

    Adapted from the lifecycle management of `TestCase.run()` for keeping track
    of the `TestResult` internal state.

    Args:
      result: Optional existing TestResult object. If `None`, a new instance
        will be created.

    Yields:
      An instantiated TestResult object.
    """
    if result is None:
      result = self.defaultTestResult()
      start_test_run = getattr(result, "startTestRun", None)
      stop_test_run = getattr(result, "stopTestRun", None)
      if start_test_run is not None:
        start_test_run()
    else:
      stop_test_run = None

    result.startTest(self)

    try:
      # Actually spawn a new sub-process and handle its outcome.
      yield result

    finally:
      result.stopTest(self)
      if stop_test_run is not None:
        stop_test_run()

  def run(self, result=None):
    """Executes the test case, isolating GPU tests inside clean subprocesses.

    Args:
      result: The TestResult object to populate with test outcome data.

    Returns:
      The populated TestResult object.

    IPC Protocol:
      The parent process spawns an isolated child process running
      `_subprocess_test_worker` and communicates via a one-way pipe (`Pipe`).
      Before exiting, the child process transmits a single 2-tuple payload
      `(outcome, detail)` over the pipe:
      - (_OUTCOME_SUCCESS, None): Test passed.
      - (_OUTCOME_SKIPPED, reason_str): Test skipped.
      - (_OUTCOME_FAILURE, traceback_str): Test failed an assertion.
      - (_OUTCOME_ERROR, traceback_str): Test raised an unexpected exception.

      If the child process terminates abruptly (e.g., CUDA device-side assert
      or SIGSEGV) without transmitting a payload, the parent detects the
      non-zero exit code and verifies whether it matches an expected
      `@gpu_crashes_or_raises` expectation, or records a test failure.
    """
    if TEST_MODE.value != "gpu":
      return super().run(result)

    # Short-circuit static class/method skips (e.g. `@unittest.skipIf`,
    # `@test_utils.skip_if_torch_lt`) so skipped GPU error tests don't spawn a
    # subprocess only to immediately report a skip.
    test_method = getattr(self, self._testMethodName, None)
    if getattr(type(self), "__unittest_skip__", False) or getattr(
        test_method, "__unittest_skip__", False
    ):
      return super().run(result)

    with self._testcase_run_context(result) as r:
      # Instead of conditionally instantiating `result` here, we pass it to the
      # `_testcase_run_context()` context manager because if it's `None`,
      # we need to set up the testing environment, too.
      #
      # The yielded `r` is guaranteed to be an instance of `TestResult`.
      result = r

      # Run the test method in an isolated subprocess to capture its output and
      # execution outcome.
      data = _run_in_subprocess(self.__class__, self._testMethodName)
      test_crashed = data.exitcode != 0

      # Process the collected subprocess data to populate the TestResult.
      # We evaluate the observed execution against test expectations across two
      # cases:
      #   Case 1: The test crashed.
      #   Case 2: The test did not crash and returned an outcome payload.

      # Case 1: test crashed.
      if test_crashed:
        if _has_gpu_crashes_or_raises_reason(self):
          result.addSuccess(self)
        else:
          unexpected_crash_error = "subprocess crashed"
          _record_subprocess_error(self, result, unexpected_crash_error, data)
        return result

      # Assumption: if the test didn't crash, its payload should not be None.
      if data.payload is None:
        no_payload_error = (
            "assumption failed: no payload was received, even though the"
            " process did not crash"
        )
        _record_subprocess_error(self, result, no_payload_error, data)
        return result

      # Case 2: test did not crash and returned an outcome payload.
      _populate_result_on_outcome(self, result, data)
      return result


class TpuOnlyErrorTestBaseNoCheckingWhy(ErrorTestBase):
  """Base class for error tests that are only relevant for TPU.

  This class does not enforce the @why_tpu_only decorator on test methods.
  """

  def setUp(self):
    super().setUp()

    if TEST_MODE.value == "gpu":
      self.fail(
          "This test is only relevant for TPU. Please run it with only"
          " --test_mode=tpu or --test_mode=cov."
      )

    # Disable GPU error testing for TPU-only error tests.
    global _allow_gpu_parameter
    self.old_allow_gpu_parameter = _allow_gpu_parameter
    _allow_gpu_parameter = False

  def tearDown(self):
    # Restore the original value of _allow_gpu_parameter.
    global _allow_gpu_parameter
    _allow_gpu_parameter = self.old_allow_gpu_parameter

    super().tearDown()


class TpuOnlyErrorTestBase(TpuOnlyErrorTestBaseNoCheckingWhy):
  """Base class for error tests that are only relevant for TPU.

  This class enforces that each test method has a @why_tpu_only decorator.
  """

  def setUp(self):
    super().setUp()

    if _get_gpu_crashes_or_raises_reason(self) is not None:
      self.fail(
          "Tests decorated with @gpu_crashes_or_raises should be placed in"
          " errors_test.py."
      )

    # Enforce that the test method has a @why_tpu_only decorator.
    if _get_why_tpu_only_reason(self) is None:
      self.fail(
          'This test method must be decorated with @why_tpu_only("reason")'
          f" to explain why it only applies to TPU: {_EXPLAIN_WHY_TPU_ONLY}"
      )


class TpuOnlyDistributedErrorTestBase(
    TpuOnlyErrorTestBaseNoCheckingWhy,
    seed_test_utils.MultiProcessRepeatableTest,
):
  """Base class for distributed error tests that are only relevant for TPU.

  This class does not enforce the @why_tpu_only decorator on test methods.
  """


def get_scaled_mm_v2_default_inputs():
  """Returns default input tensors for torch._scaled_mm_v2 error tests."""
  m, n, k = 16, 16, 16
  dtype = torch.float8_e4m3fn
  dev = device()
  self_fp8 = torch.randn(m, k, dtype=torch.float32).to(dtype).to(dev)
  mat2_fp8 = torch.randn(k, n, dtype=torch.float32).to(dtype).to(dev)
  scale_a = [torch.tensor([1.5], dtype=torch.float32, device=dev)]
  scale_b = [torch.tensor([2.0], dtype=torch.float32, device=dev)]
  recipe_a = [0]
  recipe_b = [0]
  swizzle_a = [0]
  swizzle_b = [0]
  return (
      self_fp8,
      mat2_fp8,
      scale_a,
      recipe_a,
      swizzle_a,
      scale_b,
      recipe_b,
      swizzle_b,
  )


def get_scaled_grouped_mm_v2_rowwise_rowwise_inputs() -> dict[str, Any]:
  """Returns valid _scaled_grouped_mm_v2 arguments for GPU rowwise_rowwise.

  Replicates the GPU `rowwise_rowwise` recipe for 2D x 3D grouped matmul:
  `float8_e4m3fn` operands, `float32` per-row / per-group-column scales
  (`scale_a` [M], `scale_b` [G, N]), and `NO_SWIZZLE` (repr: 0).

  Input tensors 'a' and 'b' use float8_e4m3fn, since GPU _scaled_grouped_mm_v2
  kernels do not support float32 operands. Entries are ordered to match the
  positional signature of `torch.ops.aten._scaled_grouped_mm_v2` so callers
  can unpack `*inputs.values()`.
  """
  dtype = torch.float8_e4m3fn

  rowwise_recipe = 1
  no_swizzle = 0

  a = torch.randn(16, 16, device=device()).to(dtype)
  b = torch.randn(2, 16, 16, device=device()).to(dtype)

  return dict(
      a=a,
      b=b.transpose(-2, -1),
      scale_a=[torch.ones(16, device=device())],
      recipe_a=[rowwise_recipe],
      swizzle_a=[no_swizzle],
      scale_b=[torch.ones(2, 16, device=device())],
      recipe_b=[rowwise_recipe],
      swizzle_b=[no_swizzle],
      offs=torch.tensor([8, 16], dtype=torch.int32, device=device()),
      bias=None,
      out_dtype=None,
      contraction_dim=[],
      use_fast_accum=False,
  )


def skip_if(predicate: Callable[[], bool], reason: str):
  """Decorator to skip a test if a condition is true.

  Drop-in replacement for `unittest` implementation `skipIf()`. It takes a
  boolean predicate instead of a boolean condition. This allows us to use
  conditions on absl flags, which are only loaded after `absltest.main()` is
  called.

  Args:
    predicate: a callable that should return `True` if this test should be
      skipped, and `False` otherwise.
    reason: the reason this test is being skipped.
  """

  def decorator(func):

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
      if predicate():
        self.skipTest(reason)
      else:
        return func(self, *args, **kwargs)

    return wrapper

  return decorator


def skip_if_oss_gpu_device_capability_below(
    min_major: int, min_minor: int = 0
) -> Callable[[Any], Any]:
  """Skips a test in OSS on CUDA GPUs with device capability below (min_major, min_minor).

  This is a no-op in internal builds and on non-GPU backends (such as TPU).
  """
  return skip_if(
      lambda: oss_utils.is_oss()
      and is_on_gpu()
      and torch.cuda.get_device_capability() < (min_major, min_minor),
      f"Requires CUDA device capability >= {min_major}.{min_minor}.",
  )
