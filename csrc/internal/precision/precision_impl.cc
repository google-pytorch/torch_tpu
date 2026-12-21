/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "csrc/common/pybind_error_utils.h"
#include "csrc/ops/precision_context.h"  // IWYU pragma: keep
#include "pybind11/native_enum.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace torch_tpu {

using Precision = mlir::stablehlo::Precision;
mlir::stablehlo::Precision PyUnsafeGetPrecision();

TT_PYBIND11_MODULE(precision_impl, m) {
  // Use `native_enum` (rather than `enum_`) to expose `Precision` as a standard
  // Python `enum.IntEnum`, which TorchDynamo handles natively, unlike opaque
  // pybind11 enum objects. Its type caster still converts members to and from
  // the C++ enum at the bindings below.
  pybind11::native_enum<Precision>(
      // TODO(b/593055793): Pass GetPyBindHandle(m) directly.
      pybind11::reinterpret_borrow<pybind11::object>(GetPyBindHandle(m)),
      "Precision", "enum.IntEnum")
      .value("DEFAULT",
             Precision::DEFAULT)  // EXPLICIT_PRECISION_OK=root usage
      .value("HIGH",
             Precision::HIGH)  // EXPLICIT_PRECISION_OK=root usage
      .value("HIGHEST",
             Precision::HIGHEST)  // EXPLICIT_PRECISION_OK=root usage
      .export_values()
      .finalize();

  m.def("_get_precision", &PyUnsafeGetPrecision,
        "Internal get for context manager");
  m.def(
      "_get_precision_guard_key", &PyGetPrecisionGuardKey,
      "Internal guard key encoding precision and whether a context is active");
  m.def("_push_precision", &PyPushPrecision,
        "Internal push for context manager");
  m.def("_pop_precision", &PyPopPrecision, "Internal pop for context manager");
  m.def("_set_global_precision", &PySetGlobalPrecision,
        "Set global float32 matmul precision");
  m.def("_get_global_precision", &PyGetGlobalPrecision,
        "Get global float32 matmul precision");
}

}  // namespace torch_tpu
