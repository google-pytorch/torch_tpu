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

"""CPU tests verifying GIL release in _profiler_backend C++ bindings."""

from collections.abc import Callable
import os
import shutil
import tempfile
import threading
import time

from absl.testing import absltest
import portpicker
import torch  # pylint: disable=unused-import  # ruff: ignore[unused-import]
from torch_tpu._internal.profiler import _profiler_backend as profiler_backend
from tests import seed_test_utils


def _ignore_runtime_error(fn: Callable[[], object]) -> None:
  """Runs cleanup fn while ignoring RuntimeError for inactive state."""
  try:
    fn()
  except RuntimeError:
    pass


def _get_threading_profile() -> Callable[..., object] | None:
  """Returns the active threading profile hook across Python 3.11+."""
  getprofile = getattr(threading, 'getprofile', None)
  if getprofile is not None:
    return getprofile()
  # Python 3.11 does not expose threading.getprofile().
  return getattr(threading, '_profile_hook', None)


class ProfilerBackendGilTest(seed_test_utils.RepeatableTest):
  """Tests GIL release in _profiler_backend."""

  def setUp(self):
    super().setUp()
    self.tmpdir = tempfile.mkdtemp()
    self._reset_backend_state('unused.pb')

  def tearDown(self):
    self._reset_backend_state('cleanup.pb')
    shutil.rmtree(self.tmpdir, ignore_errors=True)
    super().tearDown()

  def _reset_backend_state(self, trace_filename: str) -> None:
    _ignore_runtime_error(profiler_backend.stop_profiler_server)
    _ignore_runtime_error(
        lambda: profiler_backend.stop_trace(
            os.path.join(self.tmpdir, trace_filename)
        )
    )

  def _start_trace(self, *, python_tracer_level: int = 0) -> None:
    profiler_backend.start_trace(
        self.tmpdir,
        {
            'host_tracer_level': 0,
            'device_tracer_level': 0,
            'python_tracer_level': python_tracer_level,
        },
    )

  def _make_fifo_reader(
      self,
      fifo_path: str,
      *,
      received: list[bytes],
      errors: list[Exception],
      ready_event: threading.Event | None = None,
      start_gate: threading.Event | None = None,
  ) -> threading.Thread:
    def read_fifo() -> None:
      try:
        if start_gate is not None and not start_gate.wait(timeout=5.0):
          return
        if ready_event is not None:
          ready_event.set()
        time.sleep(0.2)
        with open(fifo_path, 'rb') as fifo:
          received.append(fifo.read())
      # Forward any worker-thread exception to the main test thread.
      except Exception as exc:  # pylint: disable=broad-exception-caught
        errors.append(exc)

    return threading.Thread(target=read_fifo, daemon=True)

  def test_stop_trace_releases_gil(self):
    """Verifies stop_trace() releases the GIL so Python threads can run."""
    fifo_path = os.path.join(self.tmpdir, 'stop_gil.fifo')
    os.mkfifo(fifo_path)
    self._start_trace(python_tracer_level=1)

    reader_ready = threading.Event()
    received: list[bytes] = []
    reader_errors: list[Exception] = []
    reader = self._make_fifo_reader(
        fifo_path,
        received=received,
        errors=reader_errors,
        ready_event=reader_ready,
    )
    reader.start()
    self.assertTrue(reader_ready.wait(timeout=5.0))

    profiler_backend.stop_trace(fifo_path)
    reader.join(timeout=10.0)
    self.assertFalse(reader.is_alive())
    self.assertEmpty(reader_errors)
    self.assertLen(received, 1)

  def test_start_trace_releases_gil_before_locking_mutex(self):
    """Verifies start_trace() releases the GIL before locking mutex_."""
    fifo_path = os.path.join(self.tmpdir, 'start_gil.fifo')
    os.mkfifo(fifo_path)
    self._start_trace(python_tracer_level=1)
    self.assertIsNotNone(_get_threading_profile())

    stopper_started = threading.Event()
    reader_go = threading.Event()
    stopper_errors: list[Exception] = []
    reader_errors: list[Exception] = []
    received: list[bytes] = []

    def run_stop() -> None:
      try:
        stopper_started.set()
        profiler_backend.stop_trace(fifo_path)
      # Forward any worker-thread exception to the main test thread.
      except Exception as exc:  # pylint: disable=broad-exception-caught
        stopper_errors.append(exc)

    stopper = threading.Thread(target=run_stop, daemon=True)
    reader = self._make_fifo_reader(
        fifo_path,
        received=received,
        errors=reader_errors,
        start_gate=reader_go,
    )
    stopper.start()
    reader.start()
    self.assertTrue(stopper_started.wait(timeout=5.0))
    # stop_trace() clears the threading profile hook after locking mutex_ and
    # before NewWritableFile() blocks on the FIFO, so polling until it clears
    # guarantees the stopper thread holds mutex_ before _start_trace() runs.
    deadline = time.monotonic() + 5.0
    profile_cleared = _get_threading_profile() is None
    while not profile_cleared and time.monotonic() < deadline:
      time.sleep(0.01)
      profile_cleared = _get_threading_profile() is None
    self.assertTrue(
        profile_cleared,
        'Timed out waiting for stop_trace() to clear the threading profile'
        ' hook.',
    )

    reader_go.set()
    self._start_trace(python_tracer_level=0)

    stopper.join(timeout=10.0)
    reader.join(timeout=10.0)
    self.assertFalse(stopper.is_alive())
    self.assertFalse(reader.is_alive())
    self.assertEmpty(stopper_errors)
    self.assertEmpty(reader_errors)
    self.assertLen(received, 1)

    profiler_backend.stop_trace(os.path.join(self.tmpdir, 'follow_up.pb'))

  def test_server_start_stop_and_error_across_gil_guard(self):
    """Verifies server start/stop and errors work with GIL release guards."""
    port = portpicker.pick_unused_port()
    profiler_backend.start_profiler_server(port)
    try:
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=GIL guard error path.
          RuntimeError, 'server has already been started'
      ):
        profiler_backend.start_profiler_server(port)
    finally:
      profiler_backend.stop_profiler_server()


if __name__ == '__main__':
  absltest.main()
