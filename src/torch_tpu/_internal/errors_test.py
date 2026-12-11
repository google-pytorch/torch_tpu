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

"""Unit tests for torch_tpu._internal.errors."""

import contextlib
import os
import tempfile
import textwrap
import traceback
from typing import Any

from absl.testing import absltest
import torch
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal.distributed import multiprocessing


def _trigger_invalid_format_error(stderr_path: str) -> None:
  """Subprocess target that triggers a fatal error format check violation."""
  with open(stderr_path, "wb") as f:
    os.dup2(f.fileno(), 2)
  tt_errors.tt_error(ValueError, "Bad message, got 1.")


class ErrorsTest(absltest.TestCase):  # ABSLTEST_OK=pure unit test

  def test_to_string_formats_common_types(self):
    self.assertEqual(tt_errors.to_string(torch.float32), "float32")
    self.assertEqual(tt_errors.to_string(torch.bfloat16), "bfloat16")
    self.assertEqual(tt_errors.to_string(torch.Size([2, 3])), "[2, 3]")
    self.assertEqual(tt_errors.to_string(int), "int")
    self.assertEqual(tt_errors.to_string("abc"), "'abc'")
    self.assertEqual(tt_errors.to_string("a'b"), '"a\'b"')
    self.assertEqual(tt_errors.to_string(42), "42")

  def test_error_prepends_caller_name_and_stamps_origin(self):
    def sample_func():
      raise tt_errors.tt_error(ValueError, "expected x to be >= 0, got -1")

    with self.assertRaises(
        ValueError
    ) as ctx:  # ASSERT_RAISES_OK=unit test for errors.py
      sample_func()

    self.assertEqual(
        str(ctx.exception),
        """ErrorsTest.test_error_prepends_caller_name_and_stamps_origin(): expected x to be >= 0, got -1""",
    )
    locs = getattr(ctx.exception, tt_errors.ERROR_LOCS_ATTR)
    self.assertLen(locs, 1)
    self.assertTrue(locs[0].startswith("_internal/errors_test.py:"))

  def test_explicit_api_name_override_and_scope(self):
    with self.assertRaises(
        TypeError
    ) as ctx:  # ASSERT_RAISES_OK=unit test for errors.py
      raise tt_errors.tt_error(
          TypeError,
          "expected session_id to be a str, got int",
          api_name="TpuProfilerConfig",
      )
    self.assertEqual(
        str(ctx.exception),
        "TpuProfilerConfig(): expected session_id to be a str, got int",
    )

    with tt_errors.api_scope("distributed.all_reduce"):
      with self.assertRaises(
          RuntimeError
      ) as ctx:  # ASSERT_RAISES_OK=unit test for errors.py
        raise tt_errors.tt_error(
            RuntimeError, "expected a single tensor, got 2"
        )
    self.assertEqual(
        str(ctx.exception),
        "distributed.all_reduce(): expected a single tensor, got 2",
    )

  def test_api_name_decorator_preserves_identity(self):
    ns: dict[str, Any] = {
        "__name__": "torch_tpu._internal.fake_config",
        "tt_errors": tt_errors,
    }
    exec(  # pylint: disable=exec-used
        textwrap.dedent("""\
            class DummyConfig:
              def __init__(self):
                raise tt_errors.tt_error(ValueError, "expected x to be >= 0, got -1")
            """),
        ns,
    )
    dummy_cls = ns["DummyConfig"]
    decorated = tt_errors.api_name("CustomConfig")(dummy_cls)
    self.assertIs(decorated, dummy_cls)
    with self.assertRaises(
        ValueError
    ) as ctx:  # ASSERT_RAISES_OK=unit test for errors.py
      decorated()
    self.assertEqual(
        str(ctx.exception),
        "CustomConfig(): expected x to be >= 0, got -1",
    )

  def test_resolves_outermost_library_frame_and_skips_plumbing(self):
    lib_ns: dict[str, Any] = {
        "__name__": "torch_tpu._internal.fake_api",
        "tt_errors": tt_errors,
        "contextlib": contextlib,
    }
    plumbing_ns: dict[str, Any] = {
        "__name__": "torch_tpu._internal.utils.annotations",
    }
    exec(  # pylint: disable=exec-used
        textwrap.dedent("""\
            def _inner_helper():
              raise tt_errors.tt_error(ValueError, "expected x to be >= 0, got -1")

            def outer_api():
              return _inner_helper()

            @contextlib.contextmanager
            def _internal_ctx():
              raise tt_errors.tt_error(ValueError, "expected x to be >= 0, got -1")
              yield

            def outer_api_with_ctx():
              with _internal_ctx():
                pass
            """),
        lib_ns,
    )
    plumbing_ns["target"] = lib_ns["outer_api"]
    exec(  # pylint: disable=exec-used
        textwrap.dedent("""\
            def wrapper():
              return target()
            """),
        plumbing_ns,
    )
    with self.assertRaises(
        ValueError
    ) as ctx:  # ASSERT_RAISES_OK=unit test for errors.py
      plumbing_ns["wrapper"]()
    self.assertEqual(
        str(ctx.exception),
        """outer_api(): expected x to be >= 0, got -1""",
    )
    with self.assertRaises(
        ValueError
    ) as ctx:  # ASSERT_RAISES_OK=unit test for errors.py
      lib_ns["outer_api_with_ctx"]()
    self.assertEqual(
        str(ctx.exception),
        """outer_api_with_ctx(): expected x to be >= 0, got -1""",
    )

  def test_is_test_module_matches_test_and_helper_modules(self):
    self.assertTrue(
        tt_errors._is_test_module(  # pylint: disable=protected-access
            "torch_tpu._internal.utils.test_utils"
        )
    )
    self.assertTrue(
        tt_errors._is_test_module(  # pylint: disable=protected-access
            "torch_tpu._internal.utils.test_fixtures"
        )
    )
    self.assertTrue(
        tt_errors._is_test_module(  # pylint: disable=protected-access
            "torch_tpu._internal.ops.scaled_mm.kernels.scaled_mm_test_utils"
        )
    )
    self.assertTrue(
        tt_errors._is_test_module(  # pylint: disable=protected-access
            "torch_tpu._internal.testing"
        )
    )
    self.assertFalse(
        tt_errors._is_test_module(  # pylint: disable=protected-access
            "torch_tpu._internal.profiler.profiler_config"
        )
    )

  def test_torch_compile_preserves_api_name_and_is_compiling_branch(self):
    @tt_errors.api_name("compiled_op")
    def compiled_fn(x: torch.Tensor, fail: bool) -> torch.Tensor:
      if fail:
        try:
          raise tt_errors.tt_error(
              ValueError,
              "expected fail to be False, got True",
              api_name="compiled_op",
          )
        except ValueError as exc:
          if (
              str(exc)
              != """compiled_op(): expected fail to be False, got True"""
          ):
            raise AssertionError(str(exc)) from exc
          return x * 0
      return x + 1

    compiled = torch.compile(compiled_fn, backend="eager", fullgraph=True)
    out = compiled(torch.tensor([1.0, 2.0]), False)
    self.assertTrue(torch.equal(out, torch.tensor([2.0, 3.0])))
    zero = compiled(torch.tensor([1.0, 2.0]), True)
    self.assertTrue(torch.equal(zero, torch.tensor([0.0, 0.0])))

  def test_is_user_message_skips_format_check(self):
    with self.assertRaises(
        RuntimeError
    ) as ctx:  # ASSERT_RAISES_OK=unit test for errors.py
      raise tt_errors.tt_error(
          RuntimeError,
          "Arbitrary User Message.",
          is_user_message=True,
          api_name="custom_assert",
      )
    self.assertEqual(
        str(ctx.exception), "custom_assert(): Arbitrary User Message."
    )

  def test_kwargs_forwarded_to_exception_type(self):
    with self.assertRaises(
        ImportError
    ) as ctx:  # ASSERT_RAISES_OK=unit test for errors.py
      raise tt_errors.tt_error(
          ImportError,
          "module not available",
          api_name="load",
          name="missing_mod",
      )
    self.assertEqual(ctx.exception.name, "missing_mod")

  def test_collect_cov_env_attaches_note_without_changing_str(self):
    old = os.environ.get(tt_errors.COLLECT_PY_ERROR_COV_ENV_VAR)
    os.environ[tt_errors.COLLECT_PY_ERROR_COV_ENV_VAR] = "1"
    try:
      with self.assertRaises(
          ValueError
      ) as ctx:  # ASSERT_RAISES_OK=unit test for errors.py
        raise tt_errors.tt_error(
            ValueError,
            "expected x to be > 0, got 0",
            api_name="foo",
        )
    finally:
      if old is None:
        os.environ.pop(tt_errors.COLLECT_PY_ERROR_COV_ENV_VAR, None)
      else:
        os.environ[tt_errors.COLLECT_PY_ERROR_COV_ENV_VAR] = old

    self.assertEqual(str(ctx.exception), "foo(): expected x to be > 0, got 0")
    formatted_tb = "".join(traceback.format_exception(ctx.exception))
    self.assertIn(tt_errors.PY_ERROR_ORIGIN_NOTE_PREFIX, formatted_tb)

  def test_internal_check(self):
    tt_errors.internal_check(True, "should not raise")
    with self.assertRaises(
        AssertionError
    ) as ctx:  # ASSERT_RAISES_OK=unit test for errors.py
      tt_errors.internal_check(False, "Unexpected state")
    self.assertEqual(
        str(ctx.exception), "Unexpected state. This is a TorchTPU bug."
    )

  def test_invalid_message_aborts_when_format_checking_enabled(self):
    ctx = multiprocessing.get_context("forkserver")
    with tempfile.NamedTemporaryFile() as stderr_file:
      proc = ctx.Process(
          target=_trigger_invalid_format_error,
          args=(stderr_file.name,),
      )
      proc.start()
      proc.join()
      stderr_file.seek(0)
      stderr = stderr_file.read().decode("utf-8", errors="replace")
    self.assertIsNotNone(proc.exitcode)
    self.assertNotEqual(proc.exitcode, 0)
    self.assertIn("Bad error message format", stderr)
    self.assertIn("expected ..., got ...", stderr)


if __name__ == "__main__":
  multiprocessing.handle_test_main(absltest.main)
