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

#include "csrc/common/error_utils.h"
#include "csrc/common/pybind_error_utils.h"
#include "pybind11/pybind11.h"

namespace torch_tpu {

// Exposes the C++ error message format checker from common/error_utils.h to
// Python so that Python-raised errors share the same format rules as C++.
TT_PYBIND11_MODULE(errors_impl, m) {
  m.def("maybe_check_error_message_format_or_die",
        &MaybeCheckErrorMessageFormatOrDie, pybind11::arg("message"),
        pybind11::arg("file"), pybind11::arg("line"), pybind11::arg("function"),
        "Validates an error message against TorchTPU guidelines and aborts "
        "if format checks are enabled and violations are found.");
}

}  // namespace torch_tpu
