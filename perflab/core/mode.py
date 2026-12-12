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

"""Pure-data benchmark execution mode definitions.

Kept free of `torch`, `jax`, and `xprof_adapter` imports so core contracts load
without initializing accelerator runtimes.
"""

from collections.abc import Sequence, Set
import enum

from perflab.core import target as target_lib


class Framework(enum.Enum):
  """Execution framework (torch vs. torchax).

  This is not a runtime command-line flag. It is decided by which test binary
  runs and passed in as that binary's module-level constant. It appears only in
  the test execution matrix.
  """

  TORCH = "torch"
  TORCHAX = "torchax"


class RunMode(enum.Enum):
  """The mode to run the benchmark in.

  Make sure that no entry is a prefix of the other. Run mode name is appended
  to test names, and MLCompass runs tests based on a prefix match, it can lead
  to duplicate entries. For e.g., test_model_eager will match both
  test_model_eager and test_model_eager_optimized. Hence, we use
  eager_default and eager_optimized.
  """

  EAGER_DEFAULT = (  # Run the model in eager mode with DeferNever.
      "eager_default"
  )
  EAGER_OPTIMIZED = (  # Run the model in eager mode with DeferAndFuse.
      "eager_optimized"
  )
  # Run the model in eager mode with DeferNeverAndLaunchBlocking.
  EAGER_DEFER_NEVER_AND_LAUNCH_BLOCKING = (
      "eager_defer_never_and_launch_blocking"
  )
  COMPILED = "compiled"  # Run the model with torch.compile.


def is_torch_compile(run_mode: RunMode) -> bool:
  """Returns whether the given run mode uses torch.compile."""
  return run_mode == RunMode.COMPILED


def modes_for(
    framework: Framework | str,
    device_kind: target_lib.DeviceKind | str,
) -> Sequence[RunMode]:
  """Execution modes for the given framework and device kind.

  |          | torch                                            | torchax  |
  |----------|--------------------------------------------------|----------|
  | tpu      | eager_default, eager_optimized, compiled         | compiled |
  | cuda     | eager_default, compiled                          |    N/A   |
  | cpu      | eager_default                                    |    N/A   |

  The debug mode eager_defer_never_and_launch_blocking never runs by default.

  Args:
    framework: The execution framework (Framework enum or string representation
      such as "torch" or "torchax").
    device_kind: The hardware device kind (DeviceKind enum or string
      representation such as "tpu", "cuda", or "cpu").

  Returns:
    A list of supported RunMode instances for this framework and device kind.

  Raises:
    ValueError: If an unknown framework or device kind string is provided.
  """
  framework = Framework(framework)
  device_kind = target_lib.DeviceKind(device_kind)

  if framework is Framework.TORCHAX:
    if device_kind is not target_lib.DeviceKind.TPU:
      raise ValueError("torchax only runs on TPU")  # RAW_RAISE_OK=benchmark
    return [RunMode.COMPILED]
  if device_kind is target_lib.DeviceKind.TPU:
    return [
        RunMode.EAGER_DEFAULT,
        RunMode.EAGER_OPTIMIZED,
        RunMode.COMPILED,
    ]
  if device_kind is target_lib.DeviceKind.CPU:
    return [RunMode.EAGER_DEFAULT]
  return [
      RunMode.EAGER_DEFAULT,
      RunMode.COMPILED,
  ]


# The run modes that only TPUs and GPUs run. CPU targets, including the
# FakeTensorMode CPU smoke test, run only `eager_default` (`modes_for`).
_ACCELERATOR_ONLY_RUN_MODES = frozenset({
    RunMode.EAGER_OPTIMIZED.value,
    RunMode.COMPILED.value,
})


def smoke_skipped_run_modes(
    skipped_run_modes: Set[str], *, fake_tensor_mode: bool
) -> frozenset[str]:
  """Returns the run modes that a benchmark skips in this run.

  The FakeTensorMode CPU smoke test only builds a benchmark and takes a step,
  in `eager_default`. So under `--fake_tensor_mode`, a benchmark that skips
  `eager_default` but runs on accelerators in another mode does not skip
  `eager_default`, and the smoke test checks it too.

  Args:
    skipped_run_modes: The run modes that the benchmark skips on accelerators.
    fake_tensor_mode: Whether this run is the FakeTensorMode CPU smoke test.
  """
  skipped = frozenset(skipped_run_modes)
  if fake_tensor_mode and _ACCELERATOR_ONLY_RUN_MODES - skipped:
    return skipped - {RunMode.EAGER_DEFAULT.value}
  return skipped
