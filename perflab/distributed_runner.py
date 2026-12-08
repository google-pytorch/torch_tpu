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

"""Deprecated forwarding shim; invoke `perflab/run.py` directly."""

from collections.abc import Sequence
import sys

from perflab import run

_DEFAULTS = (
    "--suite=distributed_models",
    "--framework=torch",
    "--executor=distributed",
)


def main(argv: Sequence[str] | None = None) -> None:
  run.main(run.inject_defaults(sys.argv if argv is None else argv, _DEFAULTS))


if __name__ == "__main__":
  main()
