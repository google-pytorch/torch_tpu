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

"""Tests the errors of ops on a stream pinned to SparseCore."""

import re

from absl.testing import absltest
import torch
from tests import error_testing as et
from tests import oss_utils


class SparseCoreStreamErrorsTest(et.TpuOnlyErrorTestBase):

  @et.why_tpu_only('Streams pinned to SparseCore only exist on TPU.')
  @oss_utils.skip_in_oss(
      'OSS libtpu version not high enough to support pinning'
  )
  def test_op_without_sparse_core_lowering_raises_and_stream_recovers(self):
    sparse_stream = torch.tpu.Stream(pinned='sparse')
    x = torch.arange(16, dtype=torch.float32).to(et.device())

    with torch.tpu.stream(sparse_stream):
      with et.assert_raises_message(
          NotImplementedError,
          # The compiler names the instruction, whose id is not stable.
          tpu=re.compile(
              r'failed to compile MLIR module -- the XLA compiler failed with:'
              r' Attempting to lower unimplemented hlo .*',
              re.DOTALL,
          ),
      ):
        x.cumsum(0).to('cpu')
      # The stream keeps working after the rejected op.
      y = (x + 1).to('cpu')

    self.assertEqual(y.tolist(), [float(i + 1) for i in range(16)])


if __name__ == '__main__':
  absltest.main()
