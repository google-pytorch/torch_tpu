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

"""Unit tests for golden_sanitizer exception message path normalization."""

from absl.testing import absltest
from tests import golden_sanitizer
from tests import seed_test_utils


class GoldenSanitizerTest(seed_test_utils.RepeatableTest):

  def test_sanitize_exception_message_normalizes_paths_and_preserves_text(self):
    raw_message = "\n".join([
        "backend='inductor' raised:",
        "NotImplementedError: Could not run 'aten::fake_op'.",
        'File "/workspace/env/deps/torch_tpu/tests/op_testing.py", line 10',
        'File "/workspace/env/deps/torch/_dynamo/external_utils.py", line 78',
        (
            "CPU: registered at out/opt/bin/deps/torch/aten/src/ATen/"
            "RegisterCPU_0.cpp:12 [kernel]"
        ),
        (
            "ADInplaceOrView: registered at out/opt/gen/deps/torch/torch/csrc/"
            "autograd/generated/VariableType_0.cpp:34"
        ),
        (
            "Default: registered at /dev/null:0 and registered at"
            " /env/other/lib.cpp:7"
        ),
        (
            "Default: registered at /dev/null:0., registered at /dev/null:0;,"
            ' and File "/dev/null"'
        ),
        'File "/dev/null.txt", line 1',
        "Short: /tmp/k.ptx and a/b/c.py",
        "Short reg: registered at /tmp/op.cpp:7 and registered at a/b/op.cpp:8",
        'File "/home/dev/torch/ws/torch_tpu/_internal/compile/meta.py", line 5',
        'File "/home/dev/torch_tpu/ws/torch/nn/functional.py", line 8',
        (
            'File "/work/torch_tpu/tests/gen.runfiles/deps/torch/nn/'
            'functional.py", line 2'
        ),
        (
            'File "/work/torch_tpu/tests/gen.runfiles/deps/sympy/core/'
            'expr.py", line 4'
        ),
        'File "/home/dev/torch_tpu/env/site-packages/numpy/numeric.py", line 7',
        'File "/home/dev/torch_tpu/.venv/include/python3.12/Python.h", line 9',
        (
            'File "/home/dev/torch_tpu/tests/_ops_test.venv/include/'
            'Python.h", line 3'
        ),
        'File "/home/dev/torch_tpu/env/dist-packages/scipy/linalg.py", line 11',
        (
            'File "/home/runner/work/torch_tpu/torch_tpu/bazel-out/k8-opt/bin/'
            'dep/foo.cc", line 12'
        ),
        'File "/work/torch_tpu/ws/third_party/py/sympy/expr.py", line 13',
        'File "/env/lib/python3.12/site-packages/sympy/core/expr.py", line 42',
        "Also /env/my_torch/sub/helper.cpp:90 and /env/foo.cache/sub/data.txt",
        (
            "Cmd: /work/abc/bin/ptxas -I/work/abc/deps/torch/include/"
            " -L/work/abc/deps/lib /tmp/ind/k.ptx -o /tmp/ind/k.o"
        ),
        (
            "Bare: out/opt/bin/deps/torch/aten/Op.cpp and"
            " out/opt/bin/deps/torch_tpu/tests/ops.py"
        ),
        (
            "NVCC: /work/abc/deps/torch/include/ATen/Tensor.h(42): error: bad"
            " and /work/abc/deps/torch/include/ATen/Tensor.h(42, 10):"
            " warning: x"
        ),
        (
            "Slashes: /tmp//inductor_user/ab/k.py,"
            " /work/123//deps/torch/aten/Op.cpp:42, and"
            " /work/123//deps/torch//aten/Op.cpp:42"
        ),
        "Sentence in /work/env/sub/libfoo.so.1.2.",
        (
            "See https://pytorch.org/docs/stable/torch/library.html,"
            " https://example.com:8080/a/b/c,"
            " https://pytorch.org/docs/index.html?path=/a/b/c, and"
            " gs://bucket/a/b/c.gz"
        ),
        (
            "Exprs: torch.float32/torch.complex64, a/b.cpu(), 1/torch.cos(x),"
            " a/b/c/d.func(), a/b/c/d.func(1), and a/b/c/d+e()"
        ),
        (
            "Prose: stride 1/2 for float32/bfloat16 (CPU/GPU/TPU, N/A,"
            " pytorch.org/docs/index.html)"
        ),
    ])
    expected_message = "\n".join([
        "backend='inductor' raised:",
        "NotImplementedError: Could not run 'aten::fake_op'.",
        'File "torch_tpu/tests/op_testing.py", line 10',
        'File "torch/_dynamo/external_utils.py", line 78',
        "CPU: registered at torch/aten/src/ATen/RegisterCPU_0.cpp:12 [kernel]",
        (
            "ADInplaceOrView: registered at"
            " torch/csrc/autograd/generated/VariableType_0.cpp:34"
        ),
        "Default: registered at /dev/null:0 and registered at lib.cpp:7",
        (
            "Default: registered at /dev/null:0., registered at /dev/null:0;,"
            ' and File "/dev/null"'
        ),
        'File "null.txt", line 1',
        "Short: /tmp/k.ptx and a/b/c.py",
        "Short reg: registered at op.cpp:7 and registered at op.cpp:8",
        'File "torch_tpu/_internal/compile/meta.py", line 5',
        'File "torch/nn/functional.py", line 8',
        'File "torch/nn/functional.py", line 2',
        'File "expr.py", line 4',
        'File "numeric.py", line 7',
        'File "Python.h", line 9',
        'File "Python.h", line 3',
        'File "linalg.py", line 11',
        'File "foo.cc", line 12',
        'File "expr.py", line 13',
        'File "expr.py", line 42',
        "Also helper.cpp:90 and data.txt",
        "Cmd: ptxas -Itorch/include/ -Llib k.ptx -o k.o",
        "Bare: torch/aten/Op.cpp and torch_tpu/tests/ops.py",
        (
            "NVCC: torch/include/ATen/Tensor.h(42): error: bad and"
            " torch/include/ATen/Tensor.h(42, 10): warning: x"
        ),
        "Slashes: k.py, torch/aten/Op.cpp:42, and torch/aten/Op.cpp:42",
        "Sentence in libfoo.so.1.2.",
        (
            "See https://pytorch.org/docs/stable/torch/library.html,"
            " https://example.com:8080/a/b/c,"
            " https://pytorch.org/docs/index.html?path=/a/b/c, and"
            " gs://bucket/a/b/c.gz"
        ),
        (
            "Exprs: torch.float32/torch.complex64, a/b.cpu(), 1/torch.cos(x),"
            " a/b/c/d.func(), a/b/c/d.func(1), and a/b/c/d+e()"
        ),
        (
            "Prose: stride 1/2 for float32/bfloat16 (CPU/GPU/TPU, N/A,"
            " pytorch.org/docs/index.html)"
        ),
    ])
    sanitized = golden_sanitizer.sanitize_exception_message(raw_message)
    self.assertEqual(sanitized, expected_message)
    self.assertEqual(
        golden_sanitizer.sanitize_exception_message(sanitized), sanitized
    )


if __name__ == "__main__":
  absltest.main()
