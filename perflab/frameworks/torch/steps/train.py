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

from collections.abc import Mapping
import functools
from typing import Any
from absl import logging
import torch
from perflab.core import descriptors
from perflab.core import target as target_lib
from perflab.frameworks.torch import loss as loss_lib
from perflab.frameworks.torch.steps import common
from perflab.frameworks.torch.steps import single_trace_trainer_adapter
from perflab.frameworks.torch.steps import standard_train


def _build_torch_optimizer(
    model: torch.nn.Module, optimizer: descriptors.AdamW | None
) -> torch.optim.Optimizer | None:
  """Builds the PyTorch optimizer for `optimizer`, or None if gradient-only."""
  if optimizer is None:
    return None
  if not isinstance(optimizer, descriptors.AdamW):
    raise TypeError(  # RAW_RAISE_OK=benchmark
        f"Unsupported optimizer descriptor: {type(optimizer).__name__}"
        " (expected AdamW or None)"
    )
  return torch.optim.AdamW(
      model.parameters(),
      lr=optimizer.lr,
      betas=optimizer.betas,
      eps=optimizer.eps,
      weight_decay=optimizer.weight_decay,
      capturable=True,
      fused=True,
  )


def _build_single_trace_optimizer(
    optimizer: descriptors.AdamW | None, *, use_bfloat16_moments: bool
) -> single_trace_trainer_adapter.Optimizer | None:
  """Builds the SingleTraceTrainer optimizer for `optimizer`, or None."""
  if optimizer is None:
    return None
  if not isinstance(optimizer, descriptors.AdamW):
    raise TypeError(  # RAW_RAISE_OK=benchmark
        f"Unsupported optimizer descriptor: {type(optimizer).__name__}"
        " (expected AdamW or None)"
    )
  return single_trace_trainer_adapter.ReferenceAdamW(
      lr=optimizer.lr,
      weight_decay=optimizer.weight_decay,
      beta1=optimizer.betas[0],
      beta2=optimizer.betas[1],
      eps=optimizer.eps,
      use_bfloat16_moments=use_bfloat16_moments,
  )


class SingleTraceTrainingStepper(common.BaseStepper):
  """Training stepper using SingleTraceTrainer under the hood."""

  def __init__(
      self,
      optimizer: descriptors.AdamW | None = descriptors.AdamW(),
      loss: descriptors.LossFn | None = None,
      accum_steps: int = descriptors.DEFAULT_ACCUM_STEPS,
  ):
    super().__init__()
    if accum_steps != 1:
      raise ValueError(  # RAW_RAISE_OK=benchmark
          "SingleTraceTrainingStepper only supports accum_steps=1, got"
          f" {accum_steps}"
      )
    self._optimizer = optimizer
    self._loss = loss
    self._accum_steps = accum_steps
    self._input_args = ()
    self._input_kwargs: Mapping[str, Any] = {}
    self._trainer = None
    self._step_fn = None

  def init_with_benchmark_args(self, inputs: descriptors.ModelInputs) -> None:
    super().init_with_benchmark_args(inputs)
    assert self._model is not None
    self._input_args = inputs.args
    self._input_kwargs = inputs.kwargs
    self._step_fn = None
    params = list(self._model.parameters())
    use_bfloat16_moments = bool(params) and all(
        p.dtype == torch.bfloat16 for p in params
    )
    if self._input_args and self._input_kwargs:
      loss_fn = loss_lib.real_loss if self._loss is None else self._loss

      def compute_loss_fn(m, a, _kw):
        return loss_fn(m, a[0], a[1])

    else:
      compute_loss_fn = self._loss
    self._trainer = single_trace_trainer_adapter.SingleTraceTrainerAdapter(
        model=self._model,
        optimizer=_build_single_trace_optimizer(
            self._optimizer, use_bfloat16_moments=use_bfloat16_moments
        ),
        # Keep the built-in loss when `loss` is None unless both positional and
        # keyword inputs are packed together. Both pick the same loss when
        # `real_loss` succeeds, and the built-in loss falls back to averaging
        # `logits` or the first output tensor where `real_loss` raises.
        compute_loss_fn=compute_loss_fn,
    )

  def compile(self, compile_config, target, compile_fn=None):
    # SingleTraceTrainerAdapter always compiles using StaticCompiler with input donation.
    del compile_config, target, compile_fn

  @staticmethod
  def _step_function(step_fn, inputs):
    return step_fn(inputs)

  def get_params(self) -> Mapping[str, torch.Tensor]:
    """Returns the current model parameters from the trainer."""
    if self._trainer is not None:
      return self._trainer.params
    if self._model is not None:
      return dict(self._model.named_parameters())
    return {}

  @property
  def is_materialized(self) -> bool:
    return self._step_fn is not None

  def materialize(self) -> None:
    assert self._trainer is not None
    if self._step_fn is None:
      if self._input_args and self._input_kwargs:
        inputs = (self._input_args, self._input_kwargs)
      elif self._input_kwargs:
        inputs = self._input_kwargs
      else:
        inputs = self._input_args
      step_fn = self._trainer.make_compiled_train_step(example_inputs=inputs)
      self._step_fn = functools.partial(self._step_function, step_fn, inputs)

  def run(self) -> Any:
    if self._step_fn is None:
      self.materialize()
    assert self._step_fn is not None
    return self._step_fn()


class TrainingStepper:
  """Composite training stepper dispatching to SingleTraceTrainer when compiled."""

  def __init__(
      self,
      optimizer: descriptors.AdamW | None = descriptors.AdamW(),
      loss: descriptors.LossFn | None = None,
      accum_steps: int = descriptors.DEFAULT_ACCUM_STEPS,
      single_trace: bool = True,
  ):
    self._optimizer = optimizer
    self._loss = loss
    self._accum_steps = accum_steps
    self._use_single_trace = single_trace and accum_steps == 1
    self._inputs: descriptors.ModelInputs | None = None
    self._compile_args = ()
    self._standard_stepper = standard_train.StandardTrainingStepper(
        accum_steps=accum_steps,
        compute_loss=loss_lib.real_loss if loss is None else loss,
    )
    self._single_trace_stepper: SingleTraceTrainingStepper | None = None

  def init_with_benchmark_args(self, inputs: descriptors.ModelInputs) -> None:
    self._inputs = inputs
    self._single_trace_stepper = None
    torch_optimizer = _build_torch_optimizer(inputs.model, self._optimizer)
    self._standard_stepper.init_with_benchmark_args(inputs, torch_optimizer)

  def compile(self, compile_config, target, compile_fn) -> None:
    self._compile_args = (compile_config, target, compile_fn)
    # SingleTraceTrainer compiles through the torch_tpu StaticCompiler, so it
    # only applies to TPU targets. Other devices keep the standard stepper.
    if (
        self._use_single_trace
        and target.device_kind == target_lib.DeviceKind.TPU
    ):
      try:
        assert self._inputs is not None
        single_trace_stepper = SingleTraceTrainingStepper(
            optimizer=self._optimizer,
            loss=self._loss,
            accum_steps=self._accum_steps,
        )
        single_trace_stepper.init_with_benchmark_args(self._inputs)
        single_trace_stepper.compile(compile_config, target, compile_fn)
        self._single_trace_stepper = single_trace_stepper
      except Exception as e:  # pylint: disable=broad-except
        self._fall_back_to_standard(e)
    else:
      self._standard_stepper.compile(compile_config, target, compile_fn)

  @property
  def supports_pipelining(self) -> bool:
    return self._active_stepper.supports_pipelining

  @property
  def _active_stepper(
      self,
  ) -> standard_train.StandardTrainingStepper | SingleTraceTrainingStepper:
    return self._single_trace_stepper or self._standard_stepper

  @property
  def _trainer(
      self,
  ) -> single_trace_trainer_adapter.SingleTraceTrainerAdapter | None:
    if self._single_trace_stepper is not None:
      return self._single_trace_stepper._trainer
    return None

  def get_params(self) -> Mapping[str, torch.Tensor]:
    """Returns the current model parameters from the active stepper."""
    return self._active_stepper.get_params()

  def prepare(self) -> None:
    self._active_stepper.prepare()

  def reset(self) -> None:
    self._active_stepper.reset()

  def _fall_back_to_standard(self, reason: BaseException) -> None:
    """Disables single-tracing for this benchmark and compiles the normal path."""
    logging.warning(
        "SingleTraceTrainer could not trace this model, falling back to the"
        " standard compiled stepper. Numbers for this benchmark are NOT"
        " single-trace. Reason: %s: %s",
        type(reason).__name__,
        reason,
    )
    self._single_trace_stepper = None
    self._standard_stepper.compile(*self._compile_args)

  def materialize(self) -> None:
    if self._single_trace_stepper is None:
      self._standard_stepper.materialize()
      return
    try:
      self._single_trace_stepper.materialize()
    except Exception as e:  # pylint: disable=broad-except
      self._fall_back_to_standard(e)
      self._standard_stepper.materialize()

  def run(self) -> Any:
    if (
        self._single_trace_stepper is not None
        and not self._single_trace_stepper.is_materialized
    ):
      self.materialize()
    return self._active_stepper.run()


def training(
    optimizer: descriptors.AdamW | None = descriptors.AdamW(),
    loss: descriptors.LossFn | None = None,
    accum_steps: int = descriptors.DEFAULT_ACCUM_STEPS,
    single_trace: bool = True,
) -> TrainingStepper:
  """Forward+backward over accum_steps micro-batches, then one optimizer step.

  If `optimizer` is `None`, the step is gradient-only: it calls
  `model.zero_grad(set_to_none=True)`, runs forward+backward, and takes no
  optimizer step, so the params stay unchanged and `param.grad` holds the
  gradients of the last step. The single-trace path builds
  `SingleTraceTrainer(optimizer=None)`, which computes the gradients in the
  compiled step and writes them to `param.grad`.

  Args:
    optimizer: Math-only optimizer descriptor, or `None` for gradient-only.
    loss: Optional callable computing a scalar loss from `(model, args,
      kwargs)`. `None` uses `real_loss` on the standard path and preserves the
      built-in `SingleTraceTrainer` fallback when only positional or keyword
      inputs are present.
    accum_steps: The number of micro-batches to accumulate gradients over before
      taking an optimizer step.
    single_trace: Whether to request `SingleTraceTrainer` for compiled TPU runs.

  Returns:
    A composite TrainingStepper instance.
  """
  if accum_steps < 1:
    raise ValueError(  # RAW_RAISE_OK=benchmark
        f"accum_steps must be >= 1, got {accum_steps}"
    )
  return TrainingStepper(
      optimizer=optimizer,
      loss=loss,
      accum_steps=accum_steps,
      single_trace=single_trace,
  )


def single_trace_training(
    optimizer: descriptors.AdamW | None = descriptors.AdamW(),
    loss: descriptors.LossFn | None = None,
    accum_steps: int = descriptors.DEFAULT_ACCUM_STEPS,
) -> SingleTraceTrainingStepper:
  """Forward+backward over accum_steps micro-batches, then one optimizer step.

  If `optimizer` is `None`, the step is gradient-only:
  `SingleTraceTrainer(optimizer=None)` computes the gradients in the compiled
  step and writes them to `param.grad`, and the params stay unchanged.

  Args:
    optimizer: Math-only optimizer descriptor, or `None` for gradient-only.
    loss: Optional callable computing a scalar loss from `(model, args,
      kwargs)`.
    accum_steps: The number of micro-batches to accumulate gradients over before
      taking an optimizer step.
  """
  if accum_steps < 1:
    raise ValueError(  # RAW_RAISE_OK=benchmark
        f"accum_steps must be >= 1, got {accum_steps}"
    )
  return SingleTraceTrainingStepper(
      optimizer=optimizer,
      loss=loss,
      accum_steps=accum_steps,
  )
