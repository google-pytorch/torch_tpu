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

"""Dynamic registration of benchmarks against static model list."""

from collections.abc import Mapping
import functools
import itertools
from typing import Any

from perflab import context as context_lib
from perflab import descriptors
from perflab import flags as flags_lib
from perflab import mode as mode_lib
from perflab import registry as registry_lib
from perflab import workload as workload_lib
from perflab.gen_utils import gen_utils

# Generated benchmarks that the FakeTensorMode CPU smoke test
# (`--fake_tensor_mode`) cannot run, with the reason. Every other generated
# benchmark whose model config is in-tree runs in the smoke test, so that a
# change to the shared model loading (e.g. `tests/module_registry.py`) that
# breaks a generated benchmark fails in presubmit instead of in the nightly
# benchmark runs.
_FAKE_TENSOR_MODE_UNSUPPORTED: Mapping[str, str] = {}

# Generated benchmarks whose model forward branches or indexes on values
# computed from floating-point model weights (non-constant FakeTensors):
# * `lahja_sa_ahmad_v1_forward_gen` (`VitsModel`): sizes its output time axis
#   with `torch.arange(predicted_lengths.max(), ...)` from `duration_predictor`.
# * `lightglue_superpoint_forward_gen` (`LightGlueForKeypointMatching`):
#   extracts keypoint coordinates with `torch.nonzero(scores[0] > threshold)`,
#   prunes keypoints with boolean masks, and checks `torch.any(early_stopped)`.
# * `zoedepth_nyu_kitti_forward_gen` (`ZoeDepthForDepthEstimation`): selects a
#   metric depth head via `names[torch.argmax(domain_vote, dim=-1).item()]`.
# The FakeTensorMode CPU smoke test enables placeholder outputs for non-constant
# scalar reads (`_local_scalar_dense`), `nonzero`, and boolean mask indexing
# only for these benchmarks, so other benchmarks still fail loudly on unexpected
# data-dependent control flow.
_FAKE_TENSOR_MODE_DATA_DEPENDENT: frozenset[str] = frozenset({
    # go/keep-sorted start
    "lahja_sa_ahmad_v1_forward_gen",
    "lightglue_superpoint_forward_gen",
    "zoedepth_nyu_kitti_forward_gen",
    # go/keep-sorted end
})

_PRESUBMIT_REASON = (
    "Generated benchmark; too many to run on accelerators in presubmit scope."
)


@functools.cache
def has_in_tree_config(model_id: str) -> bool:
  """Returns whether `module_registry` reads the config of `model_id` in-tree.

  The FakeTensorMode CPU smoke test has no network access, so it builds only
  the models whose configs `module_registry` reads from the in-tree resources
  instead of GCS.

  Args:
    model_id: The HuggingFace model ID of a `gen_utils/models.csv` entry.
  """
  # Imported here rather than at module scope: importing module_registry is
  # likely to probe the CUDA driver, which poisons fork() for CUDA, and only
  # the FakeTensorMode CPU smoke test needs it here.
  from tests import module_registry  # pylint: disable=g-import-not-at-top

  return (
      module_registry.TransformersProvider.in_tree_config(model_id) is not None
  )


def fake_tensor_smoke_skip_reason(model_id: str, name: str) -> str | None:
  """Returns why the FakeTensorMode smoke test skips a generated benchmark.

  Args:
    model_id: The HuggingFace model ID of the benchmark's model.
    name: The name of the generated benchmark.

  Returns:
    The reason, or None if the smoke test runs the benchmark.
  """
  if not has_in_tree_config(model_id):
    return f"the config of {model_id} is not in-tree"
  return _FAKE_TENSOR_MODE_UNSUPPORTED.get(name)


def _make_factory(
    model_id: str,
    is_training: bool,
    model_load_fn: gen_utils.ModelLoadFn,
    allow_data_dependent_outputs: bool = False,
):
  """Creates a benchmark factory for a given model."""

  def factory(ctx: context_lib.Context) -> descriptors.ModelInputs:
    if allow_data_dependent_outputs:
      mode_lib.allow_data_dependent_fake_outputs()
    model, inputs = model_load_fn(ctx, model_id, is_training)
    return descriptors.ModelInputs(model=model, kwargs=inputs)

  return factory


def _step_from_extra_config(
    is_training: bool, step_kwargs: Mapping[str, Any]
) -> descriptors.StepKind:
  """Translates `gen_utils` step_kwargs into a typed step descriptor."""
  if not is_training:
    if step_kwargs:
      raise ValueError(  # RAW_RAISE_OK=benchmark
          "Forward generated benchmark does not accept step_kwargs:"
          f" {step_kwargs!r}"
      )
    return descriptors.Forward()
  allowed = {"compute_loss", "accum_steps", "use_single_trace"}
  unknown = set(step_kwargs) - allowed
  if unknown:
    raise ValueError(  # RAW_RAISE_OK=benchmark
        f"Unsupported generated benchmark step_kwargs: {sorted(unknown)!r}"
    )
  return descriptors.Training(
      loss=step_kwargs.get("compute_loss"),
      accum_steps=step_kwargs.get(
          "accum_steps", descriptors.DEFAULT_ACCUM_STEPS
      ),
      single_trace=step_kwargs.get("use_single_trace", True),
  )


def _iter_gen_benchmark_specs():
  """Yields all combinations of models and training flags for benchmarking."""
  return itertools.product(gen_utils.iter_models_csv(), (False, True))


def _register_gen_benchmarks():
  """Registers generated benchmarks in the global registry.

  Every generated benchmark is registered regardless of the run scope, with
  `PresubmitPolicy.CPU_SMOKE_ONLY`. Under `--fake_tensor_mode`, in any run
  scope, only the benchmarks that the FakeTensorMode CPU smoke can build are
  registered (see `fake_tensor_smoke_skip_reason`).
  """
  _, fake_tensor_mode = flags_lib.collection_flag_values()
  for model_gen_spec, is_training in _iter_gen_benchmark_specs():
    name = model_gen_spec.benchmark_name(is_training=is_training, suffix="gen")
    if fake_tensor_mode and fake_tensor_smoke_skip_reason(
        model_gen_spec.model_id, name
    ):
      continue
    extra_config = model_gen_spec.get_extra_config(is_training, suffix="gen")
    skipped_run_modes = mode_lib.smoke_skipped_run_modes(
        extra_config.skipped_run_modes, fake_tensor_mode=fake_tensor_mode
    )
    step = _step_from_extra_config(is_training, extra_config.step_kwargs)
    model_load_fn = extra_config.model_load_fn

    registry_lib.add_benchmark(
        factory=_make_factory(
            model_gen_spec.model_id,
            is_training,
            model_load_fn,
            allow_data_dependent_outputs=(
                name in _FAKE_TENSOR_MODE_DATA_DEPENDENT
            ),
        ),
        step=step,
        name=name,
        skipped_run_modes=skipped_run_modes,
        presubmit=registry_lib.PresubmitPolicy.CPU_SMOKE_ONLY,
        presubmit_reason=_PRESUBMIT_REASON,
        # Batch only: the input generator decides the sequence length of each
        # model (see `load_model.default_load_model`).
        workload=registry_lib.scoped_workload(
            full=workload_lib.Workload(extra_config.full_scope_batch_size),
            presubmit=workload_lib.Workload(1),
        ),
    )


_register_gen_benchmarks()
