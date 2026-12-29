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

"""Distributed handshake protocol implementation using ZMQ."""

import abc
import atexit
from collections.abc import Iterator, Mapping, Sequence
import contextlib
import dataclasses
import json
import queue
import socket
import struct
import threading
import time
from typing import Final, cast

from absl import logging
import portpicker
import torch.distributed as dist
from torch_tpu._internal import env
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.distributed import handshake_consensus
from torch_tpu._internal.distributed import handshake_messages
from torch_tpu._internal.distributed import process_group_utils
import zmq
from zmq import error

ZMQError = error.ZMQError

_COORDINATOR_RANK = 0  # Default coordinator rank, can be overridden.
# Unassigned IANA user port below Linux ephemeral ports (32768-60999),
# Kubernetes NodePorts (30000-32767), SGLang server/NCCL ports (30000+,
# 22000-29999), and torch.distributed MASTER_PORT (29500), and above Ray worker
# ports (10002-19999).
_DEFAULT_HANDSHAKE_PORT: Final[int] = 21423
# Maximum bytes drained per wakeup read. socket.recv() returns immediately with
# whatever bytes are buffered, so a page-sized read coalesces stacked 1-byte
# wakeups in one call (same pattern as CPython's asyncio/selector_events.py).
_WAKEUP_DRAIN_BYTES: Final[int] = 4096


def _get_handshake_timeout_s() -> int:
  """Returns the handshake socket timeout in seconds.

  The timeout specifies the maximum duration (in seconds) for send and
  receive operations on the handshake sockets.

  The timeout can be overridden using the
  `TORCH_TPU_INTERNAL_HANDSHAKE_TIMEOUT_S` environment variable. Defaults to 60
  seconds.

  Returns:
    The timeout in seconds.

  Raises:
    ValueError: If `TORCH_TPU_INTERNAL_HANDSHAKE_TIMEOUT_S` is negative.
  """
  timeout_s = env.get_int_env_once(
      "TORCH_TPU_INTERNAL_HANDSHAKE_TIMEOUT_S", default_value=60
  )
  if timeout_s < 0:
    raise ValueError(
        "TORCH_TPU_INTERNAL_HANDSHAKE_TIMEOUT_S must be non-negative, got"
        f" {timeout_s}."
    )
  return timeout_s


ProcessGroupId = process_group_utils.ProcessGroupId
ProcessGroupCollectiveCount = handshake_messages.ProcessGroupCollectiveCount
RankCollectiveCounts = handshake_messages.RankCollectiveCounts
HandshakeMessage = handshake_messages.HandshakeMessage
InitHandshakeRequest = handshake_messages.InitHandshakeRequest
CollectiveHandshakeRequest = handshake_messages.CollectiveHandshakeRequest
CollectiveHandshakeResponse = handshake_messages.CollectiveHandshakeResponse


def should_handshake(
    pg_to_num_collectives: Mapping[ProcessGroupId, int],
) -> bool:
  """Returns whether the graph contains a collective on any process group."""
  return any(count > 0 for count in pg_to_num_collectives.values())


def _get_validated_port(is_coordinator: bool) -> int:
  """Returns and validates the port for the Handshake server.

  Returns:
    The selected port for the Handshake server.

  Raises:
    RuntimeError: If the selected port is not available for usage.
    ValueError: If the port number is not valid.
  """
  port = env.get_int_env_once(
      "TORCH_TPU_INTERNAL_HANDSHAKE_PORT", default_value=_DEFAULT_HANDSHAKE_PORT
  )
  _validate_port_number(port)
  if is_coordinator and not portpicker.is_port_free(port):
    raise RuntimeError(
        f"handshake port {port} is not available for usage. You can set the"
        " 'TORCH_TPU_INTERNAL_HANDSHAKE_PORT' environment variable to use a"
        " different port."
    )
  return port


@dataclasses.dataclass
class _HandshakeEnvelope:
  """A decoded message and the routing ID for its reply."""

  client_id: bytes
  message: HandshakeMessage


class _HandshakeBackend(abc.ABC):
  """Abstract base class for Handshake communication backends.

  Example usage:
    # Coordinator rank:
    server = _HandshakeServer(current_rank=0, port=12345, world_size=2)
    server.send(request)
    response = server.recv()
    server.close()

    # Worker rank:
    client = _HandshakeClient(port=12345, current_rank=1)
    client.send(request)
    response = client.recv()
    client.close()
  """

  @abc.abstractmethod
  def send(self, message: HandshakeMessage) -> None:
    """Sends a message to the backend."""

  @abc.abstractmethod
  def recv(self) -> CollectiveHandshakeResponse:
    """Receives consensus result from the backend.

    Returns:
      The consensus CollectiveHandshakeResponse.
    """


def _validate_port_number(port: int) -> None:
  """Validates that the port number is in the valid 16 bit range.

  Args:
    port: The port number to validate.

  Raises:
    ValueError: If the port number is not in the valid 16 bit range.
  """
  try:
    struct.pack("!H", port)
  except struct.error as e:
    raise ValueError(
        f"port number {port} is not a valid 16 bit unsigned integer."
    ) from e


@contextlib.contextmanager
def _log_zmq_duration_if_exception(
    op_name: str, timeout_s: float | None
) -> Iterator[None]:
  """Logs the duration of a ZMQ operation if it raises a ZMQError."""
  start_time = time.monotonic()
  try:
    yield
  except ZMQError:
    elapsed_s = time.monotonic() - start_time
    logging.exception(
        "%s failed after %.3fs (timeout_s=%s)",
        op_name,
        elapsed_s,
        timeout_s,
    )
    raise


class _ZMQServer:
  """Handles PyZMQ ROUTER socket network communication for _HandshakeServer.

  Example usage:
    # Coordinator server:
    server = _ZMQServer(port=12345)
    envelopes = server.recv_requests_batch()
    # Process envelopes...
    for env in envelopes:
      server.send_reply(
          env.client_id, CollectiveHandshakeResponse(success=True)
      )

    # Client:
    client = _ZMQClient(port=12345, routing_id=b"rank-1")
    client.send(request)
    response = client.recv()  # CollectiveHandshakeResponse(success=True)
    client.close()
    server.close()

  Attributes:
    _port: The TCP port number the server binds to.
    _context: The zmq.Context managing socket lifecycle.
    _socket: The PyZMQ ROUTER socket listening for incoming client requests and
      sending replies.
  """

  def __init__(
      self,
      port: int,
      send_timeout_s: int | None = None,
      recv_timeout_s: int | None = None,
  ) -> None:
    """Initializes _ZMQServer and binds the ROUTER socket.

    Args:
      port: TCP port number to bind to.
      send_timeout_s: Optional maximum duration in seconds for send operations.
        If None, the send timeout is not set on the socket (PyZMQ default is no
        timeout).
      recv_timeout_s: Optional maximum duration in seconds for receive
        operations. If None, the receive timeout is not set on the socket (PyZMQ
        default is no timeout).

    Raises:
      ValueError: If `port` is invalid or if `send_timeout_s` /
        `recv_timeout_s` is negative.
    """
    _validate_port_number(port)
    self._port = port
    self._send_timeout_s = send_timeout_s
    self._recv_timeout_s = recv_timeout_s
    # Ignore missing-attribute because pyzmq exports Context dynamically.
    self._context = zmq.Context()  # pyrefly: ignore[missing-attribute]
    self._socket = self._context.socket(zmq.ROUTER)
    # If a new client connects to the server with the same routing ID we route
    # our responses to the new client.
    self._socket.setsockopt(zmq.ROUTER_HANDOVER, 1)
    if send_timeout_s is not None:
      if send_timeout_s < 0:
        raise ValueError(
            f"send_timeout_s must be non-negative, got {send_timeout_s}."
        )
      self._socket.setsockopt(zmq.SNDTIMEO, send_timeout_s * 1000)
    if recv_timeout_s is not None:
      if recv_timeout_s < 0:
        raise ValueError(
            f"recv_timeout_s must be non-negative, got {recv_timeout_s}."
        )
      self._socket.setsockopt(zmq.RCVTIMEO, recv_timeout_s * 1000)
    self._socket.setsockopt(zmq.IPV6, 1)
    self._socket.bind(f"tcp://*:{self._port}")

  # Ignore missing-attribute because pyzmq exports Socket dynamically.
  @property
  def socket(self) -> zmq.Socket:  # pyrefly: ignore[missing-attribute]
    """The underlying ZMQ socket."""
    return self._socket

  def _decode_frames(
      self, frames: Sequence[bytes]
  ) -> _HandshakeEnvelope | None:
    """Validates and decodes a 2-frame [client_id, payload] ZMQ message."""
    if len(frames) != 2:
      logging.warning(
          "ZMQServer expected 2 frames [client_id, payload], got %d frames."
          " Frames: [%s]",
          len(frames),
          frames,
      )
      return None
    client_id = frames[0]
    try:
      message = handshake_messages.decode_message(frames[1])
    except (
        UnicodeDecodeError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
    ) as e:
      logging.warning(
          "ZMQServer dropping malformed request from client %r: %r",
          client_id,
          e,
      )
      return None
    return _HandshakeEnvelope(client_id, message)

  def recv_requests_batch(self) -> Sequence[_HandshakeEnvelope]:
    """Waits for one request, then drains any additional ready messages.

    Returns:
      The decoded messages and their routing IDs.
    """
    with _log_zmq_duration_if_exception(
        "ZMQServer.recv_requests_batch", self._recv_timeout_s
    ):
      raw_messages = [self._socket.recv_multipart()]
      # Drain any additional complete messages already buffered in the ZMQ
      # socket. This is a common drain pattern in zmq.
      while True:
        try:
          raw_messages.append(self._socket.recv_multipart(flags=zmq.NOBLOCK))
        except error.Again:
          break

    envelopes: list[_HandshakeEnvelope] = []
    for frames in raw_messages:
      envelope = self._decode_frames(frames)
      if envelope is not None:
        envelopes.append(envelope)
    return envelopes

  def send_reply(
      self, client_id: bytes, response: CollectiveHandshakeResponse
  ) -> None:
    """Sends a PyZMQ multipart reply [client_id, serialized_response] to a client rank."""
    with _log_zmq_duration_if_exception(
        "ZMQServer.send_reply", self._send_timeout_s
    ):
      self._socket.send_multipart([client_id, response.to_bytes()])

  def close(self) -> None:
    """Closes the server socket and terminates the ZMQ context.

    Calling `close` multiple times is idempotent and safe (subsequent calls are
    no-ops). Calling network operations (`recv_requests_batch`, `send_reply`)
    after `close` will raise a `zmq.ZMQError` because the underlying socket is
    closed.
    """
    if not self._socket.closed:
      # We linger until all replies have been sent out to avoid clients not
      # receiving responses.
      self._socket.close()
    if not self._context.closed:
      self._context.term()


class _PollableQueue:
  """Thread-safe queue whose arrivals and wakeups can be polled with ZMQ."""

  def __init__(self) -> None:
    self._queue: queue.SimpleQueue[_HandshakeEnvelope] = queue.SimpleQueue()
    self._receiver, self._sender = socket.socketpair()

  def fileno(self) -> int:
    """Returns the file descriptor that becomes readable on wakeup."""
    return self._receiver.fileno()

  def wake(self) -> None:
    """Wakes a blocked poller without adding a request."""
    self._sender.send(b"\0")

  def put(self, item: _HandshakeEnvelope) -> None:
    """Enqueues an item and wakes a blocked poller."""
    self._queue.put(item)
    self.wake()

  def drain(self) -> Iterator[_HandshakeEnvelope]:
    """Clears pending wakeups and yields all queued items."""
    # Clear pending wakeups before reading the queue so any item arriving
    # after the queue empties wakes the next poll.
    self._receiver.recv(_WAKEUP_DRAIN_BYTES)
    while not self._queue.empty():
      yield self._queue.get()

  def close(self) -> None:
    """Closes the underlying wakeup sockets."""
    self._sender.close()
    self._receiver.close()


class _HandshakeServer(_HandshakeBackend):
  """Singleton server backend for Handshake coordinator rank using _ZMQServer socket handler.

  Attributes:
    _instance: The singleton instance of _HandshakeServer per process, or None
      if not instantiated.
    _instance_lock: A threading lock ensuring thread-safe singleton
      initialization and reset.
    _zmq_server: The _ZMQServer instance handling PyZMQ socket communication
      with worker clients.
    _world_size: Total number of ranks participating in the distributed job.
    _current_rank: The current rank of the process running this server.
    _local_requests: Pollable queue for coordinator requests and loop wakeups.
    _local_consensus_queue: A queue holding consensus responses for the local
      rank.
    _loop_thread: Background thread running the consensus loop. Only this thread
      uses the ZMQ server until it exits.
    _loop_error: Exception that stopped the consensus loop, or None.
    _closed: Whether the server has been closed.
    _initialized: Whether the server instance has been initialized.
  """

  _instance: "_HandshakeServer | None" = None
  _instance_lock = threading.Lock()

  _zmq_server: _ZMQServer
  _local_requests: _PollableQueue
  _local_consensus_queue: queue.Queue[CollectiveHandshakeResponse]
  _world_size: int
  _current_rank: int
  _loop_thread: threading.Thread
  _loop_error: Exception | None
  _closed: bool
  _initialized: bool

  def __new__(
      cls,
      current_rank: int,
      port: int,
      world_size: int,
  ) -> "_HandshakeServer":
    """Creates or returns the process-wide singleton _HandshakeServer instance.

    We use __new__ instead of __init__ to implement the singleton pattern.
    __new__ intercepts instance allocation under _instance_lock to ensure only
    a single instance is allocated and initialized per process across multiple
    calls.

    Timeouts:
    The server will not timeout on recv so that we allow idle waiting for
    incoming requests.
    The server will timeout on send after _get_handshake_timeout_s() to ensure
    that send operations do not block indefinitely if a client drops.

    Args:
      current_rank: The rank of the current process (must be the coordinator
        rank).
      port: TCP port number to bind the ZMQ server socket to.
      world_size: Total number of ranks participating in the distributed job.

    Returns:
      The singleton _HandshakeServer instance.
    """
    with cls._instance_lock:
      if cls._instance is None:
        inst = super().__new__(cls)
        inst._zmq_server = _ZMQServer(
            port=port,
            send_timeout_s=_get_handshake_timeout_s(),
        )
        inst._local_requests = _PollableQueue()
        # For the coordinator rank, we don't want to send the message over the
        # network, instead we put the response directly into the queue for it to
        # be consumed by the _HandshakeServer.recv() method.
        inst._local_consensus_queue = queue.Queue()
        inst._world_size = world_size
        inst._current_rank = current_rank
        inst._closed = False
        inst._loop_error = None
        inst._loop_thread = threading.Thread(
            target=inst._run_consensus_loop,
            name="HandshakeServerLoop",
            daemon=True,
        )
        inst._loop_thread.start()
        inst._initialized = True
        cls._instance = inst
      return cast("_HandshakeServer", cls._instance)

  def _check_loop_error(self) -> None:
    """Raises if the background loop failed.

    Raises:
      RuntimeError: If the background loop failed with an exception.
    """
    if self._loop_error is not None:
      raise tt_errors.tt_error(
          RuntimeError, "handshake server loop failed"
      ) from self._loop_error

  def send(self, message: HandshakeMessage) -> None:
    """Routes the coordinator message without a network round trip."""
    self._check_loop_error()
    self._local_requests.put(_HandshakeEnvelope(client_id=b"", message=message))

  def recv(self) -> CollectiveHandshakeResponse:
    """Awaits consensus result from the background consensus loop.

    Blocks until a response is available or timeout expires.

    Returns:
      The CollectiveHandshakeResponse from the local response queue.

    Raises:
      RuntimeError: If the background loop failed.
      queue.Empty: If no response arrives before the timeout.
    """
    self._check_loop_error()
    try:
      return self._local_consensus_queue.get(timeout=_get_handshake_timeout_s())
    except Exception:  # pylint: disable=broad-except
      self._check_loop_error()
      raise

  def _reply_to_rank(
      self, rank: int, client_id: bytes, response: CollectiveHandshakeResponse
  ) -> None:
    """Sends reply to rank (via _local_consensus_queue if coordinator, else _ZMQServer)."""
    if rank == self._current_rank:
      self._local_consensus_queue.put(response)
    else:
      self._zmq_server.send_reply(client_id, response)

  def _handle_init(self, routes: set[bytes]) -> None:
    """Tells every rank that the handshake is initialized."""
    response = CollectiveHandshakeResponse(success=True)
    for route in routes:
      # The coordinator has an empty route because it does not use the socket.
      if route:
        self._zmq_server.send_reply(route, response)
    # Reply to peers before the coordinator wakes up and competes for the GIL.
    self._local_consensus_queue.put(response)

  def _handle_collective(
      self,
      envelope: _HandshakeEnvelope,
      message: CollectiveHandshakeRequest,
      consensus: handshake_consensus.CollectiveHandshakeConsensus,
      client_ids: dict[int, bytes],
  ) -> None:
    """Submits the request and routes each decision to its rank."""
    # In debug mode the request caches a nonempty, sorted list of ranks.
    if (
        handshake_messages.is_torch_tpu_debug_mode()
        and message.participating_ranks[-1] >= self._world_size
    ):
      logging.warning(
          "Dropping handshake request with invalid ranks from client %r",
          envelope.client_id,
      )
      return
    try:
      responses = consensus.submit(message)
    except ValueError as e:
      logging.warning(
          "_HandshakeServer dropping request from client %r: %r",
          envelope.client_id,
          e,
      )
      return

    # A submission can resolve earlier requests. Keep each route until its
    # decision arrives. A duplicate request must not replace a pending route.
    client_ids[message.rank] = envelope.client_id
    # Send peer replies from this submit before the coordinator wakes and
    # competes for the GIL. Other groups can still have pending requests.
    for rank, response in responses.items():
      if rank != self._current_rank:
        self._reply_to_rank(rank, client_ids.pop(rank), response)
    if self._current_rank in responses:
      self._reply_to_rank(
          self._current_rank,
          client_ids.pop(self._current_rank),
          responses[self._current_rank],
      )

  def _incoming_messages(self) -> Iterator[_HandshakeEnvelope]:
    """Yields coordinator and remote requests until the server is closed."""
    # Ignore missing-attribute because pyzmq exports Poller dynamically.
    poller = zmq.Poller()  # pyrefly: ignore[missing-attribute]
    wakeup_fd = self._local_requests.fileno()
    poller.register(self._zmq_server.socket, zmq.POLLIN)
    poller.register(wakeup_fd, zmq.POLLIN)
    while not self._closed:
      ready = dict(poller.poll())
      if wakeup_fd in ready:
        yield from self._local_requests.drain()
      if self._zmq_server.socket in ready:
        yield from self._zmq_server.recv_requests_batch()

  def _consensus_loop(self) -> None:
    """Passes each message to its handler in order."""
    consensus = handshake_consensus.CollectiveHandshakeConsensus()
    client_ids: dict[int, bytes] = {}
    init_routes: set[bytes] = set()
    for envelope in self._incoming_messages():
      message = envelope.message
      if isinstance(message, InitHandshakeRequest):
        init_routes.add(envelope.client_id)
        if len(init_routes) == self._world_size:
          self._handle_init(init_routes)
          init_routes.clear()
      elif isinstance(message, CollectiveHandshakeRequest):
        self._handle_collective(envelope, message, consensus, client_ids)
      else:
        raise tt_errors.tt_error(
            TypeError,
            f"unsupported handshake message type {type(message).__name__}",
        )

  def _run_consensus_loop(self) -> None:
    """Runs the consensus loop and records any failure for callers."""
    try:
      self._consensus_loop()
    # Catch all exceptions at the thread boundary so callers can re-raise them.
    except Exception as e:  # pylint: disable=broad-except
      self._loop_error = e

  def close(self) -> None:
    """Stops the background loop and closes the server sockets.

    Calling `close` multiple times is idempotent and safe (subsequent calls are
    no-ops).
    """
    if self._closed:
      return
    self._closed = True

    # ZMQ sockets are not thread-safe, so the loop has to end before they close.
    self._local_requests.wake()
    self._loop_thread.join()
    self._local_requests.close()
    self._zmq_server.close()

    self._initialized = False

  @classmethod
  def _reset_instance(cls) -> None:
    """Resets singleton instance for testing purposes."""
    with cls._instance_lock:
      inst = cls._instance
      if inst is not None:
        try:
          inst.close()
        except Exception as e:  # pylint: disable=broad-except
          logging.debug("Error resetting _HandshakeServer instance: %s", e)
        cls._instance = None


class _ZMQClient:
  """Handles PyZMQ DEALER socket network communication for _HandshakeClient.

  Attributes:
    _port: TCP port number of the coordinator handshake server.
    _master_addr: Hostname or IP address of the server to connect to. (defaults
      to `MASTER_ADDR` environment variable or 'localhost').
    _context: The zmq.Context managing socket lifecycle.
    _socket: The PyZMQ DEALER socket connected to the coordinator server.
  """

  def __init__(
      self,
      *,
      port: int,
      routing_id: bytes,
      send_timeout_s: int | None = None,
      recv_timeout_s: int | None = None,
      master_addr: str | None = None,
  ) -> None:
    """Initializes _ZMQClient and connects the DEALER socket.

    Args:
      port: TCP port number of the coordinator server.
      routing_id: Explicit routing identity for the DEALER socket, which
        persists across reconnects when paired with ROUTER_HANDOVER.
      send_timeout_s: Optional maximum duration in seconds for send operations.
        If None, the send timeout is not set on the socket (PyZMQ default is no
        timeout).
      recv_timeout_s: Optional maximum duration in seconds for receive
        operations. If None, the receive timeout is not set on the socket (PyZMQ
        default is no timeout).
      master_addr: Optional coordinator server address or hostname. If None,
        defaults to the `MASTER_ADDR` environment variable or 'localhost'.

    Raises:
      ValueError: If `port` is invalid or if `send_timeout_s` /
        `recv_timeout_s` is negative.
    """
    _validate_port_number(port)
    self._port = port
    self._send_timeout_s = send_timeout_s
    self._recv_timeout_s = recv_timeout_s
    self._master_addr = (
        master_addr
        if master_addr is not None
        else env.get_str_env_once("MASTER_ADDR", default_value="localhost")
    )

    self._context = zmq.Context()  # pyrefly: ignore[missing-attribute]
    self._socket = self._context.socket(zmq.DEALER)
    self._socket.setsockopt(zmq.ROUTING_ID, routing_id)
    if send_timeout_s is not None:
      if send_timeout_s < 0:
        raise ValueError(
            f"send_timeout_s must be non-negative, got {send_timeout_s}."
        )
      self._socket.setsockopt(zmq.SNDTIMEO, send_timeout_s * 1000)
    if recv_timeout_s is not None:
      if recv_timeout_s < 0:
        raise ValueError(
            f"recv_timeout_s must be non-negative, got {recv_timeout_s}."
        )
      self._socket.setsockopt(zmq.RCVTIMEO, recv_timeout_s * 1000)

    self._socket.setsockopt(zmq.IPV6, 1)
    # If address is IPv6 and it isn't already in brackets, add them.
    # Reference: https://datatracker.ietf.org/doc/html/rfc2732
    master_addr = (
        f"[{self._master_addr.strip().strip('[]')}]"
        if ":" in self._master_addr
        else self._master_addr
    )
    self._socket.connect(f"tcp://{master_addr}:{self._port}")

  def send(self, message: HandshakeMessage) -> None:
    """Sends a serialized message to the server."""
    with _log_zmq_duration_if_exception("ZMQClient.send", self._send_timeout_s):
      self._socket.send(message.to_bytes())

  def recv(self) -> CollectiveHandshakeResponse:
    """Receives response synchronously from the server via PyZMQ socket."""
    with _log_zmq_duration_if_exception("ZMQClient.recv", self._recv_timeout_s):
      payload = self._socket.recv()
    return CollectiveHandshakeResponse.from_bytes(payload)

  def close(self) -> None:
    """Closes the client socket and terminates the ZMQ context.

    Calling `close` multiple times is idempotent and safe (subsequent calls are
    no-ops). Calling network operations (`send`, `recv`) after `close` will
    raise
    a `zmq.ZMQError` because the underlying socket is closed.
    """
    if not self._socket.closed:
      self._socket.close(linger=0)
    if not self._context.closed:
      self._context.term()


class _HandshakeClient(_HandshakeBackend):
  """Singleton client backend for Handshake worker ranks using _ZMQClient socket handler.

  Attributes:
    _instance: _HandshakeClient instance.
    _instance_lock: A threading lock ensuring thread-safe access and
      initialization of the singleton instance.
    _zmq_client: The _ZMQClient handling PyZMQ socket communication with the
      coordinator server on that port.
    _closed: Whether this client instance has been closed.
    _initialized: Whether this client instance has been initialized.
  """

  _instance: "_HandshakeClient | None" = None
  _instance_lock = threading.Lock()

  _zmq_client: _ZMQClient
  _closed: bool
  _initialized: bool

  def __new__(
      cls,
      port: int,
      current_rank: int,
  ) -> "_HandshakeClient":
    """Creates or returns the singleton _HandshakeClient instance.

    Timeouts:
    The client will timeout on send and recv after
    _get_handshake_timeout_s() to ensure that synchronous network calls to the
    coordinator server will time out and raise ZMQError (Again) instead of
    blocking indefinitely if the coordinator is unreachable.

    Args:
      port: TCP port number of the coordinator handshake server.
      current_rank: Worker rank, used to set a deterministic routing identity
        across reconnects.

    Returns:
      The singleton _HandshakeClient instance for the specified port.
    """
    with cls._instance_lock:
      if cls._instance is None:
        inst = super().__new__(cls)
        timeout_s = _get_handshake_timeout_s()
        routing_id = f"rank-{current_rank}".encode()
        inst._zmq_client = _ZMQClient(
            port=port,
            routing_id=routing_id,
            send_timeout_s=timeout_s,
            recv_timeout_s=timeout_s,
        )
        inst._closed = False
        inst._initialized = True
        cls._instance = inst
      return cls._instance

  def send(self, message: HandshakeMessage) -> None:
    """Sends the message synchronously to the server."""
    self._zmq_client.send(message)

  def recv(self) -> CollectiveHandshakeResponse:
    """Receives response synchronously from the server via PyZMQ socket.

    Returns:
      The CollectiveHandshakeResponse from the coordinator server.
    """
    return self._zmq_client.recv()

  def close(self) -> None:
    """Closes client sockets and marks instance uninitialized.

    Calling `close` multiple times is idempotent and safe (subsequent calls are
    no-ops).
    """
    if getattr(self, "_closed", False):
      return
    self._closed = True
    if hasattr(self, "_zmq_client"):
      self._zmq_client.close()
    self._initialized = False

  @classmethod
  def _reset_instance(cls) -> None:
    """Resets singleton instance for testing purposes."""
    with cls._instance_lock:
      inst = cls._instance
      if inst is not None:
        try:
          inst.close()
        except Exception as e:  # pylint: disable=broad-except
          logging.debug("Error resetting _HandshakeClient instance: %s", e)
        cls._instance = None


class Handshake:
  """Handshake protocol across distributed ranks using ZMQ backend.

  A single entry point for HandshakeServer / HandshakeClient.
  This class coordinates the creation of the correct backend instance based on
  the rank of the current process and the coordinator rank.
  This class allows user code to not have to distinct between the two roles.

  Attributes:
    _port_cache: Dictionary mapping coordinator ranks to handshake ports.
    _port_cache_lock: A threading lock ensuring thread-safe access to the port
      cache.
  """

  _port_cache: dict[int, int] = {}
  _port_cache_lock = threading.Lock()

  def __init__(
      self,
      current_rank: int | None = None,
      coordinator_rank: int = _COORDINATOR_RANK,
      *,
      world_size: int | None = None,
  ) -> None:
    """Connects this rank to the handshake server.

    Args:
      current_rank: Global rank. Defaults to `dist.get_rank()`.
      coordinator_rank: Rank that runs the server.
      world_size: Number of ranks. Defaults to `dist.get_world_size()`.
    """
    if current_rank is None:
      current_rank = dist.get_rank()
    if world_size is None:
      world_size = dist.get_world_size()

    self._current_rank = current_rank
    self._coordinator_rank = coordinator_rank

    with self._port_cache_lock:
      if coordinator_rank in self._port_cache:
        port = self._port_cache[coordinator_rank]
      else:
        port = _get_validated_port(current_rank == coordinator_rank)
        self._port_cache[coordinator_rank] = port

    if self._current_rank == self._coordinator_rank:
      self._backend: _HandshakeBackend = _HandshakeServer(
          current_rank=coordinator_rank, port=port, world_size=world_size
      )
    else:
      self._backend = _HandshakeClient(
          port=port, current_rank=self._current_rank
      )

  @classmethod
  def initialize_handshake(cls, rank: int, world_size: int) -> None:
    """Initializes the handshake across the whole world.

    The default process group is not initialized yet, so the caller must pass
    the rank and the world size.

    Args:
      rank: Global rank of this process.
      world_size: Number of ranks in the default process group.
    """
    if (
        tpu_torch_compile.get_handshake_stage_env_var_once()
        == tpu_torch_compile.HandshakeStage.OFF
    ):
      return

    hs = cls(current_rank=rank, world_size=world_size)
    hs._backend.send(InitHandshakeRequest())
    tt_errors.internal_check(
        hs._backend.recv().success, "handshake startup failed"
    )

  @classmethod
  def _reset_instances(cls) -> None:
    """Resets singleton instances and port cache for testing purposes."""
    with cls._port_cache_lock:
      cls._port_cache.clear()
    _HandshakeServer._reset_instance()  # pylint: disable=protected-access
    _HandshakeClient._reset_instance()  # pylint: disable=protected-access

  def submit(self, msg: CollectiveHandshakeRequest) -> bool:
    """Submits a CollectiveHandshakeRequest to the handshake protocol.

    Args:
      msg: CollectiveHandshakeRequest object to submit for consensus.

    Returns:
      True if consensus accepts the graph for fusion.

    Raises:
      TypeError: If `msg` is not a `CollectiveHandshakeRequest`.
      ValueError: If `_current_rank` is not in `msg.participating_ranks`.
    """
    if not isinstance(msg, CollectiveHandshakeRequest):
      raise TypeError(
          "Expected msg to be CollectiveHandshakeRequest, got"
          f" {type(msg).__name__}."
      )

    if self._current_rank not in msg.participating_ranks:
      raise ValueError(
          f"Current rank {self._current_rank} is not in participating ranks"
          f" {msg.participating_ranks}."
      )

    self._backend.send(msg)
    response = self._backend.recv()
    return response.success

  def close(self) -> None:
    """Closes the underlying backend connection."""
    if hasattr(self, "_backend") and self._backend is not None:
      if hasattr(self._backend, "close"):
        self._backend.close()


# Ensure server/client instances are cleanly closed on process exit.
atexit.register(Handshake._reset_instances)  # pylint: disable=protected-access
