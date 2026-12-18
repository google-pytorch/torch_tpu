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

"""Tests for distributed handshake protocol using PyZMQ and asyncio."""

import asyncio
from collections.abc import Callable
import dataclasses
import os
import re
import select
import threading
import time
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import portpicker
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.testing._internal.distributed import fake_pg
from torch_tpu._internal import env
from torch_tpu._internal.distributed import handshake
from torch_tpu._internal.distributed import handshake_messages
from torch_tpu._internal.distributed import multiprocessing
from tests import seed_test_utils
from tests.distributed import distributed_utils
import zmq
import zmq.utils.monitor

_LoopRunner = handshake._LoopRunner

_CollectiveHandshakeConsensus = handshake._CollectiveHandshakeConsensus
_CollectiveHandshakeRequestZMQEnvelope = (
    handshake._CollectiveHandshakeRequestZMQEnvelope
)
_ZMQClient = handshake._ZMQClient
_ZMQServer = handshake._ZMQServer
_HandshakeClient = handshake._HandshakeClient
_HandshakeServer = handshake._HandshakeServer
Handshake = handshake.Handshake
CollectiveHandshakeRequest = handshake.CollectiveHandshakeRequest
CollectiveHandshakeResponse = handshake.CollectiveHandshakeResponse
ProcessGroupId = handshake.ProcessGroupId
ProcessGroupCollectiveCount = handshake.ProcessGroupCollectiveCount
_get_handshake_timeout_s = handshake._get_handshake_timeout_s
RankCollectiveCounts = handshake.RankCollectiveCounts
should_handshake = handshake.should_handshake


def _make_request(
    rank: int,
    participating_ranks: list[int] | None = None,
    fingerprint: str = "fp",
    num_collectives_in_graph: int = 2,
    collective_count_before: int = 0,
) -> CollectiveHandshakeRequest:
  if participating_ranks is None:
    participating_ranks = [rank]
  pg_counts = RankCollectiveCounts({
      ProcessGroupId(participating_ranks): ProcessGroupCollectiveCount(
          collective_count_before=collective_count_before,
          num_collectives_in_graph=num_collectives_in_graph,
      )
  })
  return CollectiveHandshakeRequest(
      pg_collective_counts=pg_counts,
      executable_unique_identifier=fingerprint,
      rank=rank,
  )


class ProcessGroupCollectiveCountTest(seed_test_utils.RepeatableTest):
  """Unit tests for ProcessGroupCollectiveCount."""

  def test_valid_counts(self) -> None:
    count = ProcessGroupCollectiveCount(
        collective_count_before=0,
        num_collectives_in_graph=2,
    )
    self.assertEqual(count.collective_count_before, 0)
    self.assertEqual(count.num_collectives_in_graph, 2)

  def test_collective_count_after(self) -> None:
    count = ProcessGroupCollectiveCount(
        collective_count_before=3,
        num_collectives_in_graph=2,
    )
    self.assertEqual(count.collective_count_after, 5)

    count.increment_num_collectives_in_graph(4)
    self.assertEqual(count.collective_count_after, 9)

  def test_increment_num_collectives_in_graph(self) -> None:
    count = ProcessGroupCollectiveCount(
        collective_count_before=0,
        num_collectives_in_graph=2,
    )
    count.increment_num_collectives_in_graph(3)
    self.assertEqual(count.collective_count_before, 2)
    self.assertEqual(count.num_collectives_in_graph, 3)

    count.increment_num_collectives_in_graph(0)
    self.assertEqual(count.collective_count_before, 5)
    self.assertEqual(count.num_collectives_in_graph, 0)

  def test_repr(self) -> None:
    count = ProcessGroupCollectiveCount(
        collective_count_before=1,
        num_collectives_in_graph=2,
    )
    self.assertEqual(
        repr(count),
        "ProcessGroupCollectiveCount("
        "collective_count_before=1, num_collectives_in_graph=2)",
    )
    count.increment_num_collectives_in_graph(0)
    self.assertEqual(
        repr(count),
        "ProcessGroupCollectiveCount("
        "collective_count_before=3, num_collectives_in_graph=0)",
    )


class RankCollectiveCountsTest(seed_test_utils.RepeatableTest):
  """Unit tests for RankCollectiveCounts."""

  def test_increment_pg_collective_counts_new_and_existing(self) -> None:
    counts = RankCollectiveCounts()
    pg1 = ProcessGroupId([0, 1])
    pg2 = ProcessGroupId([0, 1, 2])

    # Initial insertion of multiple process groups
    counts.increment_pg_collective_counts({pg1: 2, pg2: 3})
    self.assertEqual(counts[pg1].collective_count_before, 0)
    self.assertEqual(counts[pg1].num_collectives_in_graph, 2)
    self.assertEqual(counts[pg2].collective_count_before, 0)
    self.assertEqual(counts[pg2].num_collectives_in_graph, 3)
    self.assertIn(pg1, counts)
    self.assertIn(pg2, counts)
    self.assertLen(counts, 2)

    # Next region only includes pg1: pg2 should be incremented with 0
    counts.increment_pg_collective_counts({pg1: 4})
    self.assertEqual(counts[pg1].collective_count_before, 2)
    self.assertEqual(counts[pg1].num_collectives_in_graph, 4)
    self.assertEqual(counts[pg2].collective_count_before, 3)
    self.assertEqual(counts[pg2].num_collectives_in_graph, 0)

    # Next region only includes pg2: pg1 should be incremented with 0
    counts.increment_pg_collective_counts({pg2: 1})
    self.assertEqual(counts[pg1].collective_count_before, 6)
    self.assertEqual(counts[pg1].num_collectives_in_graph, 0)
    self.assertEqual(counts[pg2].collective_count_before, 3)
    self.assertEqual(counts[pg2].num_collectives_in_graph, 1)

  def test_init_with_dict(self) -> None:
    pg1 = ProcessGroupId([0, 1])
    pg2 = ProcessGroupId([0, 1, 2])
    count1 = ProcessGroupCollectiveCount(
        collective_count_before=0, num_collectives_in_graph=1
    )
    count2 = ProcessGroupCollectiveCount(
        collective_count_before=2, num_collectives_in_graph=3
    )
    counts = RankCollectiveCounts({
        pg1: count1,
        pg2: count2,
    })
    self.assertIs(counts[pg1], count1)
    self.assertIs(counts[pg2], count2)

  def test_items_keys_values(self) -> None:
    pg1 = ProcessGroupId([0, 1])
    pg2 = ProcessGroupId([0, 1, 2])
    counts = RankCollectiveCounts()
    counts.increment_pg_collective_counts({pg1: 1, pg2: 3})

    self.assertEqual(list(counts.keys()), [pg1, pg2])
    self.assertEqual(
        [c.num_collectives_in_graph for c in counts.values()], [1, 3]
    )
    self.assertEqual(
        [(k, v.num_collectives_in_graph) for k, v in counts.items()],
        [(pg1, 1), (pg2, 3)],
    )

  def test_to_json_and_from_json(self) -> None:
    pg1 = ProcessGroupId([0, 1])
    pg2 = ProcessGroupId([0, 1, 2])
    counts = RankCollectiveCounts()
    counts.increment_pg_collective_counts({pg1: 2, pg2: 1})

    json_data = counts.to_json()
    self.assertEqual(
        json_data,
        [
            {
                "process_group": [0, 1],
                "collective_count_before": 0,
                "num_collectives_in_graph": 2,
            },
            {
                "process_group": [0, 1, 2],
                "collective_count_before": 0,
                "num_collectives_in_graph": 1,
            },
        ],
    )

    deserialized = RankCollectiveCounts.from_json(json_data)
    self.assertLen(deserialized, 2)
    self.assertEqual(deserialized[pg1].collective_count_before, 0)
    self.assertEqual(deserialized[pg1].num_collectives_in_graph, 2)
    self.assertEqual(deserialized[pg2].collective_count_before, 0)
    self.assertEqual(deserialized[pg2].num_collectives_in_graph, 1)

  def test_from_json_with_json_string(self) -> None:
    json_str = (
        '[{"process_group": [0, 1], "collective_count_before": 2,'
        ' "num_collectives_in_graph": 4}]'
    )
    deserialized = RankCollectiveCounts.from_json(json_str)
    self.assertLen(deserialized, 1)
    pg = ProcessGroupId([0, 1])
    self.assertEqual(deserialized[pg].collective_count_before, 2)
    self.assertEqual(deserialized[pg].num_collectives_in_graph, 4)

  def test_eq(self) -> None:
    counts1 = RankCollectiveCounts({
        ProcessGroupId([0, 1]): ProcessGroupCollectiveCount(
            collective_count_before=0, num_collectives_in_graph=2
        ),
    })
    counts2 = RankCollectiveCounts({
        ProcessGroupId([0, 1]): ProcessGroupCollectiveCount(
            collective_count_before=0, num_collectives_in_graph=2
        ),
    })
    self.assertEqual(counts1, counts2)

    # Different before count
    counts3 = RankCollectiveCounts({
        ProcessGroupId([0, 1]): ProcessGroupCollectiveCount(
            collective_count_before=1, num_collectives_in_graph=2
        ),
    })
    self.assertNotEqual(counts1, counts3)

    # Different in graph count
    counts4 = RankCollectiveCounts({
        ProcessGroupId([0, 1]): ProcessGroupCollectiveCount(
            collective_count_before=0, num_collectives_in_graph=3
        ),
    })
    self.assertNotEqual(counts1, counts4)

    # Different process group key
    counts5 = RankCollectiveCounts({
        ProcessGroupId([0, 2]): ProcessGroupCollectiveCount(
            collective_count_before=0, num_collectives_in_graph=2
        ),
    })
    self.assertNotEqual(counts1, counts5)

  def test_snapshot_is_independent_snapshot(self) -> None:
    pg1 = ProcessGroupId([0, 1])
    pg2 = ProcessGroupId([0, 1, 2])
    counts = RankCollectiveCounts()
    counts.increment_pg_collective_counts({pg1: 2})

    copied = counts.snapshot()
    self.assertEqual(copied, counts)
    self.assertIsNot(copied, counts)
    self.assertIsNot(copied[pg1], counts[pg1])

    counts.increment_pg_collective_counts({pg1: 3, pg2: 1})
    self.assertEqual(copied[pg1].collective_count_before, 0)
    self.assertEqual(copied[pg1].num_collectives_in_graph, 2)
    self.assertNotIn(pg2, copied)

  def test_collective_count_valid(self) -> None:
    pg = ProcessGroupId([0, 1, 2, 3])
    counts = RankCollectiveCounts({
        pg: ProcessGroupCollectiveCount(
            collective_count_before=3, num_collectives_in_graph=2
        ),
    })
    self.assertEqual(counts.collective_count(pg), 5)

  def test_collective_count_multiple_and_non_global_pgs(self) -> None:
    pg1 = ProcessGroupId([0, 1])
    pg2 = ProcessGroupId([0, 1, 2, 3])
    counts = RankCollectiveCounts({
        pg1: ProcessGroupCollectiveCount(
            collective_count_before=1, num_collectives_in_graph=4
        ),
        pg2: ProcessGroupCollectiveCount(
            collective_count_before=2, num_collectives_in_graph=1
        ),
    })
    self.assertEqual(counts.collective_count(pg1), 5)
    self.assertEqual(counts.collective_count(pg2), 3)

  def test_repr(self) -> None:
    self.assertEqual(
        repr(RankCollectiveCounts()),
        "RankCollectiveCounts(pg_to_count={})",
    )
    counts = RankCollectiveCounts({
        ProcessGroupId(range(4), world_size=4): ProcessGroupCollectiveCount(
            collective_count_before=1, num_collectives_in_graph=2
        ),
        ProcessGroupId([0, 2]): ProcessGroupCollectiveCount(
            collective_count_before=0, num_collectives_in_graph=3
        ),
    })
    self.assertEqual(
        repr(counts),
        "RankCollectiveCounts(pg_to_count={"
        "ProcessGroupId(ranks=range(0, 4), world_size=4): "
        "ProcessGroupCollectiveCount("
        "collective_count_before=1, num_collectives_in_graph=2), "
        "ProcessGroupId(ranks=(0, 2)): "
        "ProcessGroupCollectiveCount("
        "collective_count_before=0, num_collectives_in_graph=3)})",
    )


class ShouldHandshakeTest(seed_test_utils.RepeatableTest):
  """Unit tests for should_handshake function."""

  def setUp(self) -> None:
    super().setUp()
    self.world_size = 4
    self.enter_context(
        mock.patch.object(dist, "get_world_size", return_value=self.world_size)
    )

  def test_empty_dict(self) -> None:
    self.assertFalse(should_handshake({}))

  def test_global_process_group_returns_true(self) -> None:
    global_pg = ProcessGroupId(range(4), self.world_size)
    self.assertTrue(should_handshake({global_pg: 1}))
    self.assertTrue(should_handshake({global_pg: 3}))

  def test_sub_process_group_returns_false(self) -> None:
    sub_pg = ProcessGroupId((0,), self.world_size)
    self.assertFalse(should_handshake({sub_pg: 1}))

  def test_multiple_process_groups_returns_false(self) -> None:
    global_pg = ProcessGroupId(range(4), self.world_size)
    sub_pg = ProcessGroupId((0,), self.world_size)
    self.assertFalse(should_handshake({global_pg: 1, sub_pg: 1}))


class CollectiveHandshakeRequestTest(seed_test_utils.RepeatableTest):
  """Unit tests for CollectiveHandshakeRequest class and serialization."""

  def test_to_bytes_and_from_bytes(self) -> None:
    pg_counts = RankCollectiveCounts()
    pg_counts.increment_pg_collective_counts({
        ProcessGroupId([0, 1, 2, 3]): 2,
        ProcessGroupId([0, 1]): 3,
    })

    request = CollectiveHandshakeRequest(
        pg_collective_counts=pg_counts,
        executable_unique_identifier="fp_12345",
        rank=0,
    )
    serialized = request.to_bytes()
    self.assertIsInstance(serialized, bytes)

    deserialized = CollectiveHandshakeRequest.from_bytes(serialized)
    self.assertEqual(
        deserialized.executable_unique_identifier,
        "fp_12345",
    )
    self.assertEqual(deserialized.participating_ranks, [0, 1, 2, 3])
    self.assertEqual(deserialized.rank, 0)
    pg_0123 = ProcessGroupId([0, 1, 2, 3])
    pg_01 = ProcessGroupId([0, 1])
    self.assertEqual(
        deserialized.pg_collective_counts[pg_0123].collective_count_before,
        0,
    )
    self.assertEqual(
        deserialized.pg_collective_counts[pg_0123].num_collectives_in_graph,
        2,
    )
    self.assertEqual(
        deserialized.pg_collective_counts[pg_01].collective_count_before,
        0,
    )
    self.assertEqual(
        deserialized.pg_collective_counts[pg_01].num_collectives_in_graph,
        3,
    )

  def test_participating_ranks_derived_as_cached_property(self) -> None:
    pg_counts = RankCollectiveCounts()
    pg_counts.increment_pg_collective_counts({
        ProcessGroupId([0, 2]): 1,
        ProcessGroupId([1, 2]): 2,
    })

    request = CollectiveHandshakeRequest(
        pg_collective_counts=pg_counts,
        executable_unique_identifier="fp",
        rank=1,
    )
    self.assertEqual(request.participating_ranks, [0, 1, 2])

  def test_to_bytes_size_does_not_grow_with_world_size(self) -> None:
    def serialized_len(world_size: int) -> int:
      pg_counts = RankCollectiveCounts()
      pg_counts.increment_pg_collective_counts(
          {ProcessGroupId(range(world_size)): 1}
      )
      return len(
          CollectiveHandshakeRequest(
              pg_collective_counts=pg_counts,
              executable_unique_identifier="fp",
              rank=0,
          ).to_bytes()
      )

    # Only the number of digits in the range bound may differ.
    self.assertLess(serialized_len(10000) - serialized_len(10), 4)

  def test_to_bytes_strided_size_does_not_grow_with_world_size(self) -> None:
    def serialized_len(world_size: int) -> int:
      pg_counts = RankCollectiveCounts()
      pg_counts.increment_pg_collective_counts(
          {ProcessGroupId(range(0, world_size, 8)): 1}
      )
      return len(
          CollectiveHandshakeRequest(
              pg_collective_counts=pg_counts,
              executable_unique_identifier="fp",
              rank=0,
          ).to_bytes()
      )

    # Only the number of digits in the range bound may differ.
    self.assertLess(serialized_len(8192) - serialized_len(64), 4)

  def test_to_bytes_and_from_bytes_non_contiguous_process_group(self) -> None:
    pg = ProcessGroupId([0, 2, 5])
    pg_counts = RankCollectiveCounts()
    pg_counts.increment_pg_collective_counts({pg: 4})
    request = CollectiveHandshakeRequest(
        pg_collective_counts=pg_counts,
        executable_unique_identifier="fp",
        rank=5,
    )

    deserialized = CollectiveHandshakeRequest.from_bytes(request.to_bytes())

    self.assertEqual(deserialized.participating_ranks, [0, 2, 5])
    self.assertEqual(deserialized.pg_collective_counts, pg_counts)

  def test_to_bytes_and_from_bytes_process_group_unused_by_the_graph(
      self,
  ) -> None:
    earlier_pg = ProcessGroupId([0, 1])
    pg = ProcessGroupId([0, 2])
    pg_counts = RankCollectiveCounts()
    # The first graph only uses `earlier_pg`, the second one only `pg`.
    pg_counts.increment_pg_collective_counts({earlier_pg: 3})
    pg_counts.increment_pg_collective_counts({pg: 1})
    request = CollectiveHandshakeRequest(
        pg_collective_counts=pg_counts,
        executable_unique_identifier="fp",
        rank=0,
    )

    deserialized = CollectiveHandshakeRequest.from_bytes(request.to_bytes())

    self.assertEqual(deserialized.pg_collective_counts, pg_counts)
    self.assertEqual(
        deserialized.pg_collective_counts[earlier_pg],
        ProcessGroupCollectiveCount(
            collective_count_before=3, num_collectives_in_graph=0
        ),
    )
    self.assertEqual(deserialized.participating_ranks, [0, 2])

  def test_from_bytes_shares_process_group_instances(self) -> None:
    pg_counts = RankCollectiveCounts()
    pg_counts.increment_pg_collective_counts({ProcessGroupId(range(16)): 1})
    data = CollectiveHandshakeRequest(
        pg_collective_counts=pg_counts,
        executable_unique_identifier="fp",
        rank=3,
    ).to_bytes()

    first = CollectiveHandshakeRequest.from_bytes(data)
    second = CollectiveHandshakeRequest.from_bytes(data)

    (first_pg,) = first.pg_collective_counts.keys()
    (second_pg,) = second.pg_collective_counts.keys()
    self.assertIs(first_pg, second_pg)
    self.assertEqual(first.pg_collective_counts, second.pg_collective_counts)

  def test_validation_skipped_outside_debug_mode(self) -> None:
    pg_counts = RankCollectiveCounts()
    pg_counts.increment_pg_collective_counts({ProcessGroupId([0, 1]): 1})
    with mock.patch.object(
        handshake_messages, "is_torch_tpu_debug_mode", return_value=False
    ):
      request = CollectiveHandshakeRequest(
          pg_collective_counts=pg_counts,
          executable_unique_identifier="fp",
          rank=2,
      )
    self.assertEqual(request.rank, 2)

  def test_participating_ranks_exclude_groups_without_collectives(
      self,
  ) -> None:
    pg_with = ProcessGroupId([0, 1])
    pg_without = ProcessGroupId([2, 3])
    pg_counts = RankCollectiveCounts()
    pg_counts.increment_pg_collective_counts({pg_with: 1, pg_without: 2})
    # pg_without has no collectives in the next graph.
    pg_counts.increment_pg_collective_counts({pg_with: 1})
    self.assertEqual(pg_counts[pg_without].num_collectives_in_graph, 0)

    request = CollectiveHandshakeRequest(
        pg_collective_counts=pg_counts,
        executable_unique_identifier="fp",
        rank=0,
    )

    self.assertEqual(request.participating_ranks, [0, 1])

  def test_repr(self) -> None:
    pg_counts = RankCollectiveCounts({
        ProcessGroupId(
            range(4096), world_size=4096
        ): ProcessGroupCollectiveCount(
            collective_count_before=2, num_collectives_in_graph=1
        ),
    })
    with mock.patch.object(
        handshake_messages, "is_torch_tpu_debug_mode", return_value=False
    ):
      request = CollectiveHandshakeRequest(
          pg_collective_counts=pg_counts,
          executable_unique_identifier="fp_abc",
          rank=3,
      )
    self.assertEqual(
        repr(request),
        "CollectiveHandshakeRequest("
        "pg_collective_counts=RankCollectiveCounts(pg_to_count={"
        "ProcessGroupId(ranks=range(0, 4096), world_size=4096): "
        "ProcessGroupCollectiveCount("
        "collective_count_before=2, num_collectives_in_graph=1)}), "
        "executable_unique_identifier='fp_abc', rank=3)",
    )
    self.assertNotIn("participating_ranks", request.__dict__)


class CollectiveHandshakeResponseTest(seed_test_utils.RepeatableTest):
  """Unit tests for CollectiveHandshakeResponse class and serialization."""

  def test_valid_response(self) -> None:
    resp_true = CollectiveHandshakeResponse(success=True)
    self.assertTrue(resp_true.success)
    resp_false = CollectiveHandshakeResponse(success=False)
    self.assertFalse(resp_false.success)

  @parameterized.named_parameters(
      dict(
          testcase_name="success",
          success=True,
          expected="CollectiveHandshakeResponse(success=True)",
      ),
      dict(
          testcase_name="failure",
          success=False,
          expected="CollectiveHandshakeResponse(success=False)",
      ),
  )
  def test_repr(self, success: bool, expected: str) -> None:
    self.assertEqual(
        repr(CollectiveHandshakeResponse(success=success)), expected
    )

  def test_to_bytes_and_from_bytes(self) -> None:
    resp = CollectiveHandshakeResponse(success=True)
    serialized = resp.to_bytes()
    self.assertEqual(serialized, b"\x01")
    deserialized = CollectiveHandshakeResponse.from_bytes(serialized)
    self.assertTrue(deserialized.success)

    resp_f = CollectiveHandshakeResponse(success=False)
    serialized_f = resp_f.to_bytes()
    self.assertEqual(serialized_f, b"\x00")
    deserialized_f = CollectiveHandshakeResponse.from_bytes(serialized_f)
    self.assertFalse(deserialized_f.success)

  @parameterized.named_parameters(
      dict(
          testcase_name="empty",
          data=b"",
          expected_prefix="b''",
          expected_len=0,
      ),
      dict(
          testcase_name="invalid_byte",
          data=b"\x02",
          expected_prefix=r"b'\x02'",
          expected_len=1,
      ),
      dict(
          testcase_name="long_payload",
          data=b"x" * 20,
          expected_prefix="b'xxxxxxxxxxxxxxxx'",
          expected_len=20,
      ),
  )
  def test_from_bytes_invalid_payloads(
      self,
      data: bytes,
      expected_prefix: str,
      expected_len: int,
  ) -> None:
    expected = (
        f"Invalid CollectiveHandshakeResponse bytes: {expected_prefix}"
        f" (length {expected_len}); expected"
        r" b'\x01' or b'\x00'. This is a TorchTPU bug."
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Internal check.
        AssertionError,
        f"^{re.escape(expected)}$",
    ):
      CollectiveHandshakeResponse.from_bytes(data)

  def test_response_is_immutable(self) -> None:
    resp = CollectiveHandshakeResponse(success=True)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=Dataclass immutability.
        dataclasses.FrozenInstanceError,
        "cannot assign to field 'success'",
    ):
      setattr(resp, "success", False)


class GetHandshakeTimeoutMsTest(seed_test_utils.RepeatableTest):
  """Unit tests for _get_handshake_timeout_s environment variable parser."""

  def test_default_timeout(self) -> None:
    # Returning the caller-supplied default stands in for an unset variable.
    with mock.patch.object(
        env,
        "get_int_env_once",
        side_effect=lambda name, default_value: default_value,
    ):
      self.assertEqual(_get_handshake_timeout_s(), 60)

  def test_custom_valid_timeout(self) -> None:
    with mock.patch.object(env, "get_int_env_once", return_value=5):
      self.assertEqual(_get_handshake_timeout_s(), 5)


class CollectiveHandshakeConsensusTest(seed_test_utils.RepeatableTest):
  """Unit tests for _CollectiveHandshakeConsensus request queuing and gathering."""

  def test_put_and_get_first_request(self) -> None:
    async def _test() -> None:
      consensus = _CollectiveHandshakeConsensus(num_queues=4)
      msg = _make_request(rank=2)
      envelope = _CollectiveHandshakeRequestZMQEnvelope(
          client_id=b"client_2", request=msg
      )
      await consensus.put_request(2, envelope)
      result = await consensus.get_first_request()
      self.assertEqual(result, envelope)

    asyncio.run(_test())

  def test_get_from_ranks(self) -> None:
    async def _test() -> None:
      consensus = _CollectiveHandshakeConsensus(num_queues=4)
      msg1 = _make_request(rank=1, fingerprint="fp1")
      msg3 = _make_request(rank=3, fingerprint="fp3")
      env1 = _CollectiveHandshakeRequestZMQEnvelope(
          client_id=b"c1", request=msg1
      )
      env3 = _CollectiveHandshakeRequestZMQEnvelope(
          client_id=b"c3", request=msg3
      )

      await consensus.put_request(1, env1)
      await consensus.put_request(3, env3)

      results = await consensus.get_from_ranks([1, 3])
      self.assertEqual(results, [env1, env3])

    asyncio.run(_test())

  def test_get_from_ranks_order(self) -> None:
    async def _test() -> None:
      consensus = _CollectiveHandshakeConsensus(num_queues=4)
      env0 = _CollectiveHandshakeRequestZMQEnvelope(
          client_id=b"c0", request=_make_request(rank=0)
      )
      env1 = _CollectiveHandshakeRequestZMQEnvelope(
          client_id=b"c1", request=_make_request(rank=1)
      )
      env2 = _CollectiveHandshakeRequestZMQEnvelope(
          client_id=b"c2", request=_make_request(rank=2)
      )
      env3 = _CollectiveHandshakeRequestZMQEnvelope(
          client_id=b"c3", request=_make_request(rank=3)
      )
      await consensus.put_request(0, env0)
      await consensus.put_request(1, env1)
      await consensus.put_request(2, env2)
      await consensus.put_request(3, env3)

      results = await consensus.get_from_ranks([3, 1, 0])
      self.assertEqual(results, [env3, env1, env0])

    asyncio.run(_test())

  def test_get_from_ranks_empty(self) -> None:
    async def _test() -> None:
      consensus = _CollectiveHandshakeConsensus(num_queues=4)
      results = await consensus.get_from_ranks([])
      self.assertEqual(results, [])

    asyncio.run(_test())

  def test_concurrent_put_and_get(self) -> None:
    async def _test() -> None:
      consensus = _CollectiveHandshakeConsensus(num_queues=4)
      msg = _make_request(rank=1, fingerprint="fp_delayed")
      env = _CollectiveHandshakeRequestZMQEnvelope(
          client_id=b"c_delayed", request=msg
      )

      async def _delayed_put() -> None:
        await asyncio.sleep(0.01)
        await consensus.put_request(1, env)

      task = asyncio.create_task(_delayed_put())
      result = await consensus.get_first_request()
      self.assertEqual(result, env)
      await task

    asyncio.run(_test())


class GetValidatedHandshakePortTest(seed_test_utils.RepeatableTest):
  """Unit tests for _get_validated_port."""

  @parameterized.parameters(
      True,  # is_coordinator
      False,  # not is_coordinator
  )
  def test_get_validated_port_default(self, is_coordinator: bool) -> None:
    """Tests that default handshake port is returned."""
    with mock.patch.object(portpicker, "is_port_free", return_value=True):
      port = handshake._get_validated_port(is_coordinator)
      self.assertEqual(port, 21423)

  @parameterized.parameters(
      True,  # is_coordinator
      False,  # not is_coordinator
  )
  def test_get_validated_port_env_var(self, is_coordinator: bool) -> None:
    """Tests that TORCH_TPU_INTERNAL_HANDSHAKE_PORT env var is respected."""
    with mock.patch.object(
        env,
        "get_int_env_once",
        return_value=12345,
    ):
      with mock.patch.object(portpicker, "is_port_free", return_value=True):
        port = handshake._get_validated_port(is_coordinator)
        self.assertEqual(port, 12345)


def _msg_eq(
    msg1: CollectiveHandshakeRequest, msg2: CollectiveHandshakeRequest
) -> bool:
  return (
      msg1.executable_unique_identifier == msg2.executable_unique_identifier
      and msg1.participating_ranks == msg2.participating_ranks
      and msg1.rank == msg2.rank
      and list(msg1.pg_collective_counts.keys())
      == list(msg2.pg_collective_counts.keys())
  )


class ZMQServerClientTest(seed_test_utils.RepeatableTest):
  """Unit tests for _ZMQServer and _ZMQClient communication."""

  def test_zmq_server_client_custom_timeouts(self) -> None:
    port = portpicker.pick_unused_port()
    server = _ZMQServer(port=port, send_timeout_s=5, recv_timeout_s=10)
    client = _ZMQClient(
        port=port, routing_id=b"rank-1", send_timeout_s=2, recv_timeout_s=3
    )
    try:
      self.assertEqual(server._socket.getsockopt(zmq.SNDTIMEO), 5000)
      self.assertEqual(server._socket.getsockopt(zmq.RCVTIMEO), 10000)
      self.assertEqual(client._socket.getsockopt(zmq.SNDTIMEO), 2000)
      self.assertEqual(client._socket.getsockopt(zmq.RCVTIMEO), 3000)
    finally:
      client.close()
      server.close()

  def test_zmq_envelope(self) -> None:
    msg = _make_request(rank=0)
    env = _CollectiveHandshakeRequestZMQEnvelope(client_id=b"c0", request=msg)
    self.assertEqual(env.client_id, b"c0")
    self.assertEqual(env.request, msg)

  def test_zmq_server_client_send_recv(self) -> None:
    port = portpicker.pick_unused_port()
    server = _ZMQServer(port=port)
    client = _ZMQClient(port=port, routing_id=b"rank-1")

    msg = _make_request(
        rank=1, participating_ranks=[0, 1], fingerprint="fp_comm"
    )

    async def _server_flow() -> None:
      envelopes = await server.recv_requests_batch()
      self.assertLen(envelopes, 1)
      envelope = envelopes[0]
      self.assertTrue(_msg_eq(envelope.request, msg))
      await server.send_reply(
          envelope.client_id, CollectiveHandshakeResponse(success=True)
      )

    async def _run() -> None:
      server_task = asyncio.create_task(_server_flow())
      # Send message from client
      client.send(msg)
      await server_task
      # Recv reply on client
      reply = client.recv()
      self.assertTrue(reply.success)

    try:
      asyncio.run(_run())
    finally:
      client.close()
      server.close()

  def test_zmq_server_client_batch_send_recv(self) -> None:
    """Tests batched recv of multiple clients through the server."""
    port = portpicker.pick_unused_port()
    server = _ZMQServer(port=port)
    clients = [
        _ZMQClient(port=port, routing_id=f"rank-{r}".encode())
        for r in range(1, 4)
    ]
    msgs = [
        _make_request(
            rank=r, participating_ranks=[0, 1, 2, 3], fingerprint="fp_batch"
        )
        for r in range(1, 4)
    ]

    async def _run() -> None:
      for client, msg in zip(clients, msgs):
        client.send(msg)

      # Messages may arrive across multiple drains depending on connection
      # timing, so keep draining until all 3 have been received.
      received = []
      while len(received) < len(clients):
        received.extend(await server.recv_requests_batch())
      self.assertCountEqual([env.request.rank for env in received], [1, 2, 3])
      for envelope in received:
        await server.send_reply(
            envelope.client_id,
            CollectiveHandshakeResponse(success=True),
        )
      for client in clients:
        self.assertTrue(client.recv().success)

    try:
      asyncio.run(_run())
    finally:
      for client in clients:
        client.close()
      server.close()

  def test_zmq_server_client_reconnect_before_reply(self) -> None:
    port = portpicker.pick_unused_port()
    server = _ZMQServer(port=port)
    client = _ZMQClient(port=port, recv_timeout_s=1, routing_id=b"rank-1")

    msg = _make_request(
        rank=1, participating_ranks=[0, 1], fingerprint="fp_comm"
    )

    async def _run() -> None:
      nonlocal client
      client.send(msg)
      envelopes = await server.recv_requests_batch()
      self.assertLen(envelopes, 1)
      envelope = envelopes[0]
      self.assertEqual(envelope.client_id, b"rank-1")

      # Simulate client connection drop and recreation before server replies.
      client.close()

      # Monitor server socket to make sure the client reconnected before replying.
      monitor = server._socket.get_monitor_socket(zmq.EVENT_HANDSHAKE_SUCCEEDED)
      client = _ZMQClient(port=port, recv_timeout_s=1, routing_id=b"rank-1")

      # Wait until the client reconnects.
      while True:
        evt = await zmq.utils.monitor.recv_monitor_message(monitor)
        if evt["event"] == zmq.EVENT_HANDSHAKE_SUCCEEDED:
          break

      server._socket.disable_monitor()
      monitor.close()

      await server.send_reply(
          envelope.client_id, CollectiveHandshakeResponse(success=True)
      )
      reply = client.recv()
      self.assertTrue(reply.success)

    try:
      asyncio.run(_run())
    finally:
      client.close()
      server.close()

  def test_send_reply_does_not_swallow_concurrent_recv_wakeup(
      self,
  ) -> None:
    """Tests that send_reply does not lose a pending recv_multipart wakeup."""
    port = portpicker.pick_unused_port()
    server = _ZMQServer(port=port)
    client = _ZMQClient(port=port, routing_id=b"rank-1")
    msg = _make_request(rank=1, participating_ranks=[0, 1])

    async def _run() -> None:
      # Establish the ZMQ connection with an initial request.
      client.send(msg)
      envelopes = await server.recv_requests_batch()
      self.assertLen(envelopes, 1)

      # Park a new `recv_requests_batch()` call on `await recv_multipart()`.
      recv_task = asyncio.create_task(server.recv_requests_batch())
      await asyncio.sleep(0)

      # A new message arrives from a client and signals the edge-triggered
      # ZMQ_FD before the asyncio loop polls it, while `send_reply`
      # runs synchronously on the event-loop thread.
      client.send(msg)
      readable, _, _ = select.select([server._socket._fd], [], [], 2.0)
      self.assertNotEmpty(readable)

      await server.send_reply(
          b"rank-1", CollectiveHandshakeResponse(success=True)
      )
      self.assertTrue(client.recv().success)

      # `recv_task` must still wake up and return the buffered message.
      envelopes = await asyncio.wait_for(recv_task, timeout=1.0)
      self.assertLen(envelopes, 1)
      self.assertEqual(envelopes[0].request.rank, 1)

    try:
      asyncio.run(_run())
    finally:
      client.close()
      server.close()


class LoopRunnerTest(seed_test_utils.RepeatableTest):
  """Unit tests for _LoopRunner."""

  def test_loop_runner_shutdown_cancels_pending_tasks_and_closes_loop(
      self,
  ) -> None:
    """Tests that _LoopRunner.close cancels pending tasks, joins the thread, and closes the loop."""
    runner = _LoopRunner(thread_name="TestLoopRunnerShutdown")
    task_started = threading.Event()
    task_cancelled = False

    async def long_running_task() -> None:
      nonlocal task_cancelled
      task_started.set()
      try:
        await asyncio.sleep(60)
      except asyncio.CancelledError:
        task_cancelled = True
        raise

    runner.run_coroutine_async(long_running_task())
    self.assertTrue(task_started.wait(timeout=2.0))

    runner.close()
    self.assertTrue(task_cancelled)
    self.assertTrue(runner._loop.is_closed())
    self.assertFalse(runner._thread.is_alive())


class HandshakeServerClientBackendTest(seed_test_utils.RepeatableTest):
  """Unit tests for _HandshakeServer and _HandshakeClient."""

  def setUp(self) -> None:
    super().setUp()
    _HandshakeServer._reset_instance()
    _HandshakeClient._reset_instance()

  def tearDown(self) -> None:
    super().tearDown()
    _HandshakeServer._reset_instance()
    _HandshakeClient._reset_instance()

  def test_handshake_server_singleton(self) -> None:
    """Tests that _HandshakeServer acts as a singleton per process."""
    port = portpicker.pick_unused_port()
    server1 = _HandshakeServer(current_rank=0, port=port, world_size=1)
    server2 = _HandshakeServer(current_rank=0, port=port, world_size=1)
    self.assertIs(server1, server2)

  def test_handshake_server_close_cancels_loop_tasks_and_shuts_down_loop(
      self,
  ) -> None:
    """Tests that _HandshakeServer.close cleanly cancels loop tasks and shuts down loop."""
    port = portpicker.pick_unused_port()
    server = _HandshakeServer(current_rank=0, port=port, world_size=1)
    loop_tasks = server._get_loop_tasks()
    loop_runner = server._loop_runner

    self.assertNotEmpty(loop_tasks)
    for task in loop_tasks:
      self.assertFalse(task.done())
    self.assertTrue(loop_runner._thread.is_alive())
    self.assertFalse(loop_runner._loop.is_closed())

    server.close()

    for task in loop_tasks:
      self.assertTrue(task.done())
      self.assertTrue(task.cancelled())
    self.assertTrue(loop_runner._loop.is_closed())
    self.assertFalse(loop_runner._thread.is_alive())
    self.assertTrue(server._zmq_server._socket.closed)
    self.assertTrue(server._zmq_server._context.closed)
    self.assertTrue(server._closed)
    self.assertFalse(server._initialized)

  def test_zmq_ipv6_sockopt(self) -> None:
    """Tests that _ZMQServer and _ZMQClient enable zmq.IPV6 on their sockets."""
    port = portpicker.pick_unused_port()
    server = _ZMQServer(port=port)
    self.assertEqual(server._socket.getsockopt(zmq.IPV6), 1)
    client = _ZMQClient(port=port, routing_id=b"rank-1")
    self.assertEqual(client._socket.getsockopt(zmq.IPV6), 1)
    client.close()
    server.close()

  @parameterized.parameters("::1", "[::1]", "127.0.0.1", "localhost")
  def test_zmq_communication_address_formats(self, master_addr: str) -> None:
    """Tests communication between _ZMQServer and _ZMQClient with various address formats including IPv6."""
    port = portpicker.pick_unused_port()
    server = _ZMQServer(port=port)
    client = _ZMQClient(
        port=port, routing_id=b"rank-1", master_addr=master_addr
    )

    req = _make_request(rank=1, participating_ranks=[0, 1])
    client.send(req)

    async def server_roundtrip() -> None:
      envelopes = await server.recv_requests_batch()
      self.assertLen(envelopes, 1)
      envelope = envelopes[0]
      self.assertEqual(envelope.request.rank, 1)
      await server.send_reply(
          envelope.client_id, CollectiveHandshakeResponse(success=True)
      )

    loop = asyncio.new_event_loop()
    try:
      loop.run_until_complete(server_roundtrip())
      resp = client.recv()
      self.assertTrue(resp.success)
    finally:
      client.close()
      server.close()
      loop.close()

  def test_handshake_server_replies_to_remote_ranks_before_coordinator(
      self,
  ) -> None:
    """Tests _HandshakeServer replies to remote ranks before coordinator."""
    port = portpicker.pick_unused_port()
    server = _HandshakeServer(current_rank=0, port=port, world_size=3)
    client1 = _ZMQClient(port=port, routing_id=b"rank-1")
    client2 = _ZMQClient(port=port, routing_id=b"rank-2")

    replied_ranks: list[int] = []
    original_reply_to_rank = server._reply_to_rank

    async def record_reply_to_rank(
        rank: int, client_id: bytes, response: CollectiveHandshakeResponse
    ) -> None:
      replied_ranks.append(rank)
      await original_reply_to_rank(rank, client_id, response)

    try:
      with mock.patch.object(
          server, "_reply_to_rank", side_effect=record_reply_to_rank
      ):
        participating_ranks = [0, 1, 2]
        # Coordinator rank submits first so self._current_rank is the first key
        # in received_msgs.
        server.send(
            _make_request(rank=0, participating_ranks=participating_ranks)
        )
        client1.send(
            _make_request(rank=1, participating_ranks=participating_ranks)
        )
        client2.send(
            _make_request(rank=2, participating_ranks=participating_ranks)
        )

        self.assertTrue(server.recv().success)
        self.assertTrue(client1.recv().success)
        self.assertTrue(client2.recv().success)

      self.assertEqual(replied_ranks, [1, 2, 0])
    finally:
      client1.close()
      client2.close()
      server.close()


def test_wrapper(
    target_fn: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
  """Wrapper for distributed test worker functions.

  Initializes the PyTorch process group before invoking target_fn and tears it
  down afterwards.

  Args:
    target_fn: Target worker function to invoke.
    *args: Positional arguments for `target_fn`.
    **kwargs: Keyword arguments for `target_fn`.

  Returns:
    Result of calling `target_fn(*args, **kwargs)`.
  """
  dist.init_process_group(
      backend="fake",
      store=fake_pg.FakeStore(),
      rank=int(os.environ.get("RANK", "0")),
      world_size=int(os.environ.get("WORLD_SIZE", "1")),
  )
  try:
    return target_fn(*args, **kwargs)
  finally:
    if dist.is_initialized():
      dist.destroy_process_group()


def _run_handshake_request_matching(coordinator_rank: int) -> None:
  """Worker function to test matching CollectiveHandshakeRequest across ranks."""
  rank = int(os.environ["RANK"])
  world_size = int(os.environ["WORLD_SIZE"])
  Handshake._reset_instances()

  hs = Handshake(coordinator_rank=coordinator_rank)
  msg = _make_request(
      rank=rank,
      participating_ranks=list(range(world_size)),
      fingerprint="matching_fingerprint_123",
      num_collectives_in_graph=2,
      collective_count_before=0,
  )
  res = hs.submit(msg)
  assert res, f"Rank {rank} expected True, got {res}"


def _run_handshake_request_mismatching(coordinator_rank: int) -> None:
  """Worker function to test mismatching CollectiveHandshakeRequest fingerprints across ranks."""
  rank = int(os.environ["RANK"])
  world_size = int(os.environ["WORLD_SIZE"])
  Handshake._reset_instances()

  hs = Handshake(coordinator_rank=coordinator_rank)
  # Rank 0 has a different fingerprint than other ranks
  fingerprint = "fp_coordinator" if rank == 0 else f"fp_worker_{rank}"
  msg = _make_request(
      rank=rank,
      participating_ranks=list(range(world_size)),
      fingerprint=fingerprint,
      num_collectives_in_graph=2,
      collective_count_before=0,
  )
  res = hs.submit(msg)
  assert not res, f"Rank {rank} expected False for mismatch, got {res}"


def _run_multiple_consecutive_submissions(coordinator_rank: int) -> None:
  """Worker function to test multiple consecutive step submissions."""
  rank = int(os.environ["RANK"])
  world_size = int(os.environ["WORLD_SIZE"])
  Handshake._reset_instances()

  hs = Handshake(coordinator_rank=coordinator_rank)

  for step in range(5):
    # Step where all ranks match
    msg_match = _make_request(
        rank=rank,
        participating_ranks=list(range(world_size)),
        fingerprint=f"step_{step}_match",
        num_collectives_in_graph=2,
        collective_count_before=step * 2,
    )
    assert hs.submit(msg_match)

    # Step where ranks mismatch
    msg_mismatch = _make_request(
        rank=rank,
        participating_ranks=list(range(world_size)),
        fingerprint=f"step_{step}_rank_{rank}",
        num_collectives_in_graph=1,
        collective_count_before=(step + 1) * 2,
    )
    assert not hs.submit(msg_mismatch)


def _run_handshake_with_initialized_process_group(
    coordinator_rank: int,
) -> None:
  """Worker function to test Handshake port exchange over process group."""
  Handshake._reset_instances()
  hs = Handshake(coordinator_rank=coordinator_rank)
  msg = _make_request(
      rank=int(os.environ["RANK"]),
      participating_ranks=list(range(int(os.environ["WORLD_SIZE"]))),
      fingerprint="pg_fingerprint_test",
      num_collectives_in_graph=2,
      collective_count_before=0,
  )
  res = hs.submit(msg)
  assert res, f"Rank {os.environ['RANK']} expected True, got {res}"


def _run_subset_handshake_without_coordinator(coordinator_rank: int) -> None:
  """Worker function testing subset handshake raises RuntimeError."""
  rank = int(os.environ["RANK"])
  Handshake._reset_instances()

  hs = Handshake(coordinator_rank=coordinator_rank)
  # Ranks 1, 2, 3 participate (subset of world_size 4), coordinator rank 0 does
  # not call submit().
  if rank != coordinator_rank:
    msg = _make_request(
        rank=rank,
        participating_ranks=[1, 2, 3],
        fingerprint="subset_fingerprint_456",
        num_collectives_in_graph=2,
        collective_count_before=0,
    )
    try:
      hs.submit(msg)
      assert (
          False
      ), f"Rank {rank} expected RuntimeError for subgroup communication"
    except RuntimeError as e:
      assert "do not support subgroup communication" in str(e)
  else:
    time.sleep(2)


def _run_mismatched_frame_count() -> None:
  """Worker function testing mismatched frame count between rank 0 and 1-7."""
  rank = int(os.environ["RANK"])
  world_size = int(os.environ["WORLD_SIZE"])
  Handshake._reset_instances()

  hs = Handshake(coordinator_rank=0)
  participating_ranks = list(range(world_size))

  if rank == 0:
    # Rank 0 sends 2 handshakes:
    # 1st handshake: fingerprint_A, before=0, num_collectives=1
    msg1 = _make_request(
        rank=0,
        participating_ranks=participating_ranks,
        fingerprint="fingerprint_A",
        num_collectives_in_graph=1,
        collective_count_before=0,
    )
    res1 = hs.submit(msg1)
    assert not res1, f"Rank 0 expected False for 1st submit, got {res1}"
    # 2nd handshake: fingerprint_B, before=1, num_collectives=1
    msg2 = _make_request(
        rank=0,
        participating_ranks=participating_ranks,
        fingerprint="fingerprint_B",
        num_collectives_in_graph=1,
        collective_count_before=1,
    )
    res2 = hs.submit(msg2)
    assert not res2, f"Rank 0 expected False for 2nd submit, got {res2}"
  else:
    # Ranks 1-7 send 1 handshake: fingerprint_C, before=0, num_collectives=2
    msg = _make_request(
        rank=rank,
        participating_ranks=participating_ranks,
        fingerprint="fingerprint_C",
        num_collectives_in_graph=2,
        collective_count_before=0,
    )
    res = hs.submit(msg)
    assert not res, f"Rank {rank} expected False, got {res}"


def _run_mismatched_multi_frame_count_exhaustion() -> None:
  """Worker function testing multi-frame exhaustion before matching step."""
  rank = int(os.environ["RANK"])
  world_size = int(os.environ["WORLD_SIZE"])
  Handshake._reset_instances()

  hs = Handshake(coordinator_rank=0)
  participating_ranks = list(range(world_size))

  if rank == 0:
    # Rank 0 sends 3 handshakes with 1 collective each (after=1, after=2,
    # after=3).
    msg1 = _make_request(
        rank=0,
        participating_ranks=participating_ranks,
        fingerprint="fp_rank0_1",
        num_collectives_in_graph=1,
        collective_count_before=0,
    )
    assert not hs.submit(msg1)

    msg2 = _make_request(
        rank=0,
        participating_ranks=participating_ranks,
        fingerprint="fp_rank0_2",
        num_collectives_in_graph=1,
        collective_count_before=1,
    )
    assert not hs.submit(msg2)

    msg3 = _make_request(
        rank=0,
        participating_ranks=participating_ranks,
        fingerprint="fp_rank0_3",
        num_collectives_in_graph=1,
        collective_count_before=2,
    )
    assert not hs.submit(msg3)
  else:
    # Ranks 1-7 send 1 handshake with 3 collectives (after=3)
    msg = _make_request(
        rank=rank,
        participating_ranks=participating_ranks,
        fingerprint="fp_other",
        num_collectives_in_graph=3,
        collective_count_before=0,
    )
    assert not hs.submit(msg)

  # Next step: all ranks submit matching messages
  msg_match = _make_request(
      rank=rank,
      participating_ranks=participating_ranks,
      fingerprint="matching_after_multi_exhaust",
      num_collectives_in_graph=2,
      collective_count_before=3,
  )
  assert hs.submit(msg_match)


def _run_target_count_increases_during_exhaustion() -> None:
  """Worker function testing target count increases during exhaustion."""
  rank = int(os.environ["RANK"])
  world_size = int(os.environ["WORLD_SIZE"])
  Handshake._reset_instances()

  hs = Handshake(coordinator_rank=0)
  participating_ranks = list(range(world_size))

  if rank == 0:
    # Rank 0 starts with 1 collective (after=1), then in exhaust round 1 runs
    # ahead with after=5 (num_collectives_in_graph=4)
    msg1 = _make_request(
        rank=0,
        participating_ranks=participating_ranks,
        fingerprint="fp_rank0_1",
        num_collectives_in_graph=1,
        collective_count_before=0,
    )
    assert not hs.submit(msg1)

    msg2 = _make_request(
        rank=0,
        participating_ranks=participating_ranks,
        fingerprint="fp_rank0_2",
        num_collectives_in_graph=4,
        collective_count_before=1,
    )
    assert not hs.submit(msg2)
  else:
    # Ranks 1-3 start with 2 collectives (after=2).
    # Initially target_count=2, so only rank 0 is in ranks_to_exhaust.
    # When rank 0 sends after=5 in exhaust round 1, ranks 1-3 must be added to
    # ranks_to_exhaust in round 2 (num_collectives_in_graph=3).
    msg1 = _make_request(
        rank=rank,
        participating_ranks=participating_ranks,
        fingerprint=f"fp_rank_{rank}_1",
        num_collectives_in_graph=2,
        collective_count_before=0,
    )
    assert not hs.submit(msg1)

    msg2 = _make_request(
        rank=rank,
        participating_ranks=participating_ranks,
        fingerprint=f"fp_rank_{rank}_2",
        num_collectives_in_graph=3,
        collective_count_before=2,
    )
    assert not hs.submit(msg2)

  # Step 2: Next matching step where all ranks match.
  msg_match = _make_request(
      rank=rank,
      participating_ranks=participating_ranks,
      fingerprint="matching_step2",
      num_collectives_in_graph=2,
      collective_count_before=5,
  )
  assert hs.submit(msg_match)


class HandshakeTest(seed_test_utils.RepeatableTest):
  """Unit tests for distributed Handshake protocol on CPU."""

  def setUp(self) -> None:
    super().setUp()
    Handshake._reset_instances()

  def tearDown(self) -> None:
    super().tearDown()
    Handshake._reset_instances()

  def test_handshake_port_cache(self) -> None:
    """Tests that Handshake caches port selection per coordinator rank."""
    port = portpicker.pick_unused_port()
    with mock.patch.object(dist, "get_world_size", return_value=1):
      with mock.patch.object(
          env,
          "get_int_env_once",
          return_value=port,
      ):
        _ = Handshake(current_rank=0, coordinator_rank=0)
        self.assertEqual(
            Handshake._port_cache[0],
            port,
        )

  @parameterized.parameters(0, 1)
  def test_handshake_request_matching(self, coordinator_rank: int) -> None:
    with mock.patch.dict(
        os.environ,
        {
            # We patch the port with an unused one to ensure the test doesn't
            # fail due to a port conflict with another test.
            "TORCH_TPU_INTERNAL_HANDSHAKE_PORT": str(
                portpicker.pick_unused_port()
            ),
        },
    ):
      distributed_utils.dist_run(
          4, test_wrapper, _run_handshake_request_matching, coordinator_rank
      )

  @parameterized.parameters(0, 1)
  def test_handshake_request_mismatching(self, coordinator_rank: int) -> None:
    with mock.patch.dict(
        os.environ,
        {
            # We patch the port with an unused one to ensure the test doesn't
            # fail due to a port conflict with another test.
            "TORCH_TPU_INTERNAL_HANDSHAKE_PORT": str(
                portpicker.pick_unused_port()
            ),
        },
    ):
      distributed_utils.dist_run(
          4, test_wrapper, _run_handshake_request_mismatching, coordinator_rank
      )

  def test_multiple_consecutive_submissions(self) -> None:
    with mock.patch.dict(
        os.environ,
        {
            # We patch the port with an unused one to ensure the test doesn't
            # fail due to a port conflict with another test.
            "TORCH_TPU_INTERNAL_HANDSHAKE_PORT": str(
                portpicker.pick_unused_port()
            ),
        },
    ):
      distributed_utils.dist_run(
          3, test_wrapper, _run_multiple_consecutive_submissions, 0
      )

  def test_handshake_with_initialized_process_group(self) -> None:
    with mock.patch.dict(
        os.environ,
        {
            # We patch the port with an unused one to ensure the test doesn't
            # fail due to a port conflict with another test.
            "TORCH_TPU_INTERNAL_HANDSHAKE_PORT": str(
                portpicker.pick_unused_port()
            ),
        },
    ):
      distributed_utils.dist_run(
          3, test_wrapper, _run_handshake_with_initialized_process_group, 0
      )

  def test_subset_handshake_without_coordinator(self) -> None:
    with mock.patch.dict(
        os.environ,
        {
            # We patch the port with an unused one to ensure the test doesn't
            # fail due to a port conflict with another test.
            "TORCH_TPU_INTERNAL_HANDSHAKE_PORT": str(
                portpicker.pick_unused_port()
            ),
        },
    ):
      distributed_utils.dist_run(
          4, test_wrapper, _run_subset_handshake_without_coordinator, 0
      )

  def test_mismatched_frame_count(self) -> None:
    """Tests that mismatched frame count across ranks is exhausted cleanly without deadlocking."""
    with mock.patch.dict(
        os.environ,
        {
            # We patch the port with an unused one to ensure the test doesn't
            # fail due to a port conflict with another test.
            "TORCH_TPU_INTERNAL_HANDSHAKE_PORT": str(
                portpicker.pick_unused_port()
            ),
        },
    ):
      distributed_utils.dist_run(8, test_wrapper, _run_mismatched_frame_count)

  def test_mismatched_multi_frame_count_exhaustion(self) -> None:
    """Tests that multi-frame count mismatch across ranks is exhausted cleanly before a subsequent matching step."""
    with mock.patch.dict(
        os.environ,
        {
            # We patch the port with an unused one to ensure the test doesn't
            # fail due to a port conflict with another test.
            "TORCH_TPU_INTERNAL_HANDSHAKE_PORT": str(
                portpicker.pick_unused_port()
            ),
        },
    ):
      distributed_utils.dist_run(
          8, test_wrapper, _run_mismatched_multi_frame_count_exhaustion
      )

  def test_target_count_increases_during_exhaustion(self) -> None:
    """Tests that when target_count increases during an exhaust round, lagging ranks are exhausted to the higher target count."""
    with mock.patch.dict(
        os.environ,
        {
            # We patch the port with an unused one to ensure the test doesn't
            # fail due to a port conflict with another test.
            "TORCH_TPU_INTERNAL_HANDSHAKE_PORT": str(
                portpicker.pick_unused_port()
            ),
        },
    ):
      distributed_utils.dist_run(
          4, test_wrapper, _run_target_count_increases_during_exhaustion
      )


if __name__ == "__main__":
  mp.set_start_method("spawn")
  multiprocessing.handle_test_main(absltest.main)
