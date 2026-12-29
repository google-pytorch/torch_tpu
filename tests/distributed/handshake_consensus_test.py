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

"""Tests for the consensus rules of the collective handshake."""

from collections.abc import Collection, Mapping, Sequence
from unittest import mock

from absl.testing import absltest
from torch_tpu._internal.distributed import handshake_consensus
from torch_tpu._internal.distributed import handshake_messages
from torch_tpu._internal.distributed import process_group_utils
from tests import seed_test_utils

CollectiveHandshakeConsensus = handshake_consensus.CollectiveHandshakeConsensus
CollectiveHandshakeRequest = handshake_messages.CollectiveHandshakeRequest
CollectiveHandshakeResponse = handshake_messages.CollectiveHandshakeResponse
ProcessGroupCollectiveCount = handshake_messages.ProcessGroupCollectiveCount
RankCollectiveCounts = handshake_messages.RankCollectiveCounts
ProcessGroupId = process_group_utils.ProcessGroupId

# pylint: disable=protected-access
_Claim = handshake_consensus._ExpectedHandshakeClaim
_PendingClusterPart = handshake_consensus._PendingClusterPart
_PendingRequests = handshake_consensus._PendingRequests
_ProcessGroupState = handshake_consensus._ProcessGroupState
_ProcessGroupClaim = handshake_consensus._ProcessGroupClaim
_RejectedClusterPart = handshake_consensus._RejectedClusterPart
_RejectionHistory = handshake_consensus._RejectionHistory
_RequestWithProcessGroupClaims = (
    handshake_consensus._RequestWithProcessGroupClaims
)
_deadlock_rule_applies_to = handshake_consensus._deadlock_rule_applies_to
_mismatch_rule_applies = handshake_consensus._mismatch_rule_applies
# pylint: enable=protected-access


def _request(
    rank: int, claims: Mapping[ProcessGroupId, _Claim]
) -> CollectiveHandshakeRequest:
  """Returns the request of `rank` that makes `claims`.

  Args:
    rank: The rank sending the request.
    claims: The claim of the request on every process group it claims. All
      claims have the fingerprint of the request.
  """
  (fingerprint,) = {claim.fingerprint for claim in claims.values()}
  counts = {
      process_group: ProcessGroupCollectiveCount(
          collective_count_before=claim.start,
          num_collectives_in_graph=claim.end - claim.start,
      )
      for process_group, claim in claims.items()
  }
  return CollectiveHandshakeRequest(
      pg_collective_counts=RankCollectiveCounts(counts),
      executable_unique_identifier=fingerprint,
      rank=rank,
  )


def _handshake_successes(
    responses: Mapping[int, CollectiveHandshakeResponse],
) -> Mapping[int, bool]:
  """Returns whether each response is a success, by rank."""
  return {rank: response.success for rank, response in responses.items()}


class _ConsensusTestCase(seed_test_utils.RepeatableTest):
  """Base class of the tests that submit the requests of valid programs.

  The tests draw their program with one column per rank. A box is a compiled
  graph, with its fingerprint on top and its collectives inside. A rank runs
  its graphs from top to bottom. `0_1[2]` is collective 2 of the process group
  of ranks 0 and 1, which the tests call `group_0_1`.
  """

  def setUp(self) -> None:
    super().setUp()
    # Programs are valid, so every request has to continue the previous one of
    # its rank. Debug mode makes the consensus check that.
    self.enter_context(
        mock.patch.object(
            handshake_messages,
            "is_torch_tpu_debug_mode",
            autospec=True,
            return_value=True,
        )
    )
    self.consensus = CollectiveHandshakeConsensus()

  def submit(
      self, rank: int, claims: Mapping[ProcessGroupId, _Claim]
  ) -> Mapping[int, bool]:
    """Submits the request of `rank` that makes `claims`.

    Args:
      rank: The rank sending the request.
      claims: The claim of the request on every process group it claims.

    Returns:
      Whether each response is a success, by rank.
    """
    return _handshake_successes(self.consensus.submit(_request(rank, claims)))


class FusedProgramsTest(_ConsensusTestCase):
  """Programs whose requests must all be accepted."""

  def test_process_group_without_collectives_in_the_graph_is_not_claimed(
      self,
  ) -> None:
    def request(rank: int) -> CollectiveHandshakeRequest:
      # The request also lists a process group that its rank used in earlier
      # graphs, with no collectives in this graph.
      counts = RankCollectiveCounts({
          ProcessGroupId([0, 1]): ProcessGroupCollectiveCount(
              collective_count_before=0, num_collectives_in_graph=1
          ),
          ProcessGroupId([0, 1, 2]): ProcessGroupCollectiveCount(
              collective_count_before=3, num_collectives_in_graph=0
          ),
      })
      return CollectiveHandshakeRequest(
          pg_collective_counts=counts,
          executable_unique_identifier="a",
          rank=rank,
      )

    self.assertEmpty(self.consensus.submit(request(0)))
    # The requests do not wait for rank 2.
    self.assertEqual(
        _handshake_successes(self.consensus.submit(request(1))),
        {0: True, 1: True},
    )

  def test_spmd_program_on_the_global_group(self) -> None:
    group_0_1_2_3 = ProcessGroupId([0, 1, 2, 3])
    # Every rank runs three graphs, with two, one and two collectives.
    for claim in (_Claim(0, 2, "a"), _Claim(2, 3, "b"), _Claim(3, 5, "c")):
      self.assertEmpty(self.submit(0, {group_0_1_2_3: claim}))
      self.assertEmpty(self.submit(1, {group_0_1_2_3: claim}))
      self.assertEmpty(self.submit(2, {group_0_1_2_3: claim}))
      self.assertEqual(
          self.submit(3, {group_0_1_2_3: claim}),
          {0: True, 1: True, 2: True, 3: True},
      )

  def test_last_rank_to_submit_triggers_the_responses(self) -> None:
    group_0_1_2 = ProcessGroupId([0, 1, 2])
    everyone = {0: True, 1: True, 2: True}

    first = _Claim(0, 1, "a")
    self.assertEmpty(self.submit(2, {group_0_1_2: first}))
    self.assertEmpty(self.submit(0, {group_0_1_2: first}))
    self.assertEqual(self.submit(1, {group_0_1_2: first}), everyone)

    second = _Claim(1, 3, "b")
    self.assertEmpty(self.submit(1, {group_0_1_2: second}))
    self.assertEmpty(self.submit(2, {group_0_1_2: second}))
    self.assertEqual(self.submit(0, {group_0_1_2: second}), everyone)

  def test_spmd_program_with_tensor_and_data_parallel_groups(self) -> None:
    # Every graph runs an all-reduce on the tensor parallel group of its rank,
    # `group_0_1` or `group_2_3`, and one on the data parallel group of its
    # rank, `group_0_2` or `group_1_3`.
    #
    #    rank 0      rank 1      rank 2      rank 3
    #  +"a"-----+  +"a"-----+  +"a"-----+  +"a"-----+
    #  | 0_1[0] |  | 0_1[0] |  | 2_3[0] |  | 2_3[0] |
    #  | 0_2[0] |  | 1_3[0] |  | 0_2[0] |  | 1_3[0] |
    #  +--------+  +--------+  +--------+  +--------+
    #  +"a"-----+  +"a"-----+  +"a"-----+  +"a"-----+
    #  | 0_1[1] |  | 0_1[1] |  | 2_3[1] |  | 2_3[1] |
    #  | 0_2[1] |  | 1_3[1] |  | 0_2[1] |  | 1_3[1] |
    #  +--------+  +--------+  +--------+  +--------+
    #  +"a"-----+  +"a"-----+  +"a"-----+  +"a"-----+
    #  | 0_1[2] |  | 0_1[2] |  | 2_3[2] |  | 2_3[2] |
    #  | 0_2[2] |  | 1_3[2] |  | 0_2[2] |  | 1_3[2] |
    #  +--------+  +--------+  +--------+  +--------+
    group_0_1 = ProcessGroupId([0, 1])
    group_2_3 = ProcessGroupId([2, 3])
    group_0_2 = ProcessGroupId([0, 2])
    group_1_3 = ProcessGroupId([1, 3])

    for step in range(3):
      claim = _Claim(step, step + 1, "a")
      self.assertEmpty(self.submit(0, {group_0_1: claim, group_0_2: claim}))
      self.assertEmpty(self.submit(1, {group_0_1: claim, group_1_3: claim}))
      self.assertEmpty(self.submit(2, {group_2_3: claim, group_0_2: claim}))
      self.assertEqual(
          self.submit(3, {group_2_3: claim, group_1_3: claim}),
          {0: True, 1: True, 2: True, 3: True},
      )

  def test_spmd_program_with_groups_changing_between_graphs(self) -> None:
    # Graphs on the tensor parallel groups, `group_0_1` and `group_2_3`,
    # alternate with graphs on the data parallel groups, `group_0_2` and
    # `group_1_3`.
    #
    #    rank 0      rank 1      rank 2      rank 3
    #  +"a"-----+  +"a"-----+  +"a"-----+  +"a"-----+
    #  | 0_1[0] |  | 0_1[0] |  | 2_3[0] |  | 2_3[0] |
    #  +--------+  +--------+  +--------+  +--------+
    #  +"a"-----+  +"a"-----+  +"a"-----+  +"a"-----+
    #  | 0_2[0] |  | 1_3[0] |  | 0_2[0] |  | 1_3[0] |
    #  +--------+  +--------+  +--------+  +--------+
    #  +"a"-----+  +"a"-----+  +"a"-----+  +"a"-----+
    #  | 0_1[1] |  | 0_1[1] |  | 2_3[1] |  | 2_3[1] |
    #  +--------+  +--------+  +--------+  +--------+
    #  +"a"-----+  +"a"-----+  +"a"-----+  +"a"-----+
    #  | 0_2[1] |  | 1_3[1] |  | 0_2[1] |  | 1_3[1] |
    #  +--------+  +--------+  +--------+  +--------+
    group_0_1 = ProcessGroupId([0, 1])
    group_2_3 = ProcessGroupId([2, 3])
    group_0_2 = ProcessGroupId([0, 2])
    group_1_3 = ProcessGroupId([1, 3])
    for step in range(2):
      claim = _Claim(step, step + 1, "a")
      self.assertEmpty(self.submit(0, {group_0_1: claim}))
      self.assertEqual(self.submit(1, {group_0_1: claim}), {0: True, 1: True})
      self.assertEmpty(self.submit(2, {group_2_3: claim}))
      self.assertEqual(self.submit(3, {group_2_3: claim}), {2: True, 3: True})

      self.assertEmpty(self.submit(0, {group_0_2: claim}))
      self.assertEmpty(self.submit(1, {group_1_3: claim}))
      self.assertEqual(self.submit(2, {group_0_2: claim}), {0: True, 2: True})
      self.assertEqual(self.submit(3, {group_1_3: claim}), {1: True, 3: True})

  def test_spmd_program_with_the_global_group_and_subgroups(self) -> None:
    #      rank 0          rank 1          rank 2          rank 3
    #  +"a"---------+  +"a"---------+  +"a"---------+  +"a"---------+
    #  | 0_1_2_3[0] |  | 0_1_2_3[0] |  | 0_1_2_3[0] |  | 0_1_2_3[0] |
    #  | 0_1[0]     |  | 0_1[0]     |  | 2_3[0]     |  | 2_3[0]     |
    #  +------------+  +------------+  +------------+  +------------+
    #  +"a"---------+  +"a"---------+  +"a"---------+  +"a"---------+
    #  | 0_1_2_3[1] |  | 0_1_2_3[1] |  | 0_1_2_3[1] |  | 0_1_2_3[1] |
    #  | 0_1[1]     |  | 0_1[1]     |  | 2_3[1]     |  | 2_3[1]     |
    #  +------------+  +------------+  +------------+  +------------+
    group_0_1_2_3 = ProcessGroupId([0, 1, 2, 3])
    group_0_1 = ProcessGroupId([0, 1])
    group_2_3 = ProcessGroupId([2, 3])

    for step in range(2):
      claim = _Claim(step, step + 1, "a")
      self.assertEmpty(self.submit(0, {group_0_1_2_3: claim, group_0_1: claim}))
      self.assertEmpty(self.submit(1, {group_0_1_2_3: claim, group_0_1: claim}))
      self.assertEmpty(self.submit(2, {group_0_1_2_3: claim, group_2_3: claim}))
      self.assertEqual(
          self.submit(3, {group_0_1_2_3: claim, group_2_3: claim}),
          {0: True, 1: True, 2: True, 3: True},
      )

  def test_disjoint_sets_of_ranks_are_answered_independently(self) -> None:
    # Ranks 0-1 and ranks 2-3 run unrelated programs with different graph
    # boundaries and fingerprints.
    #
    #    rank 0      rank 1      rank 2      rank 3
    #  +"left"--+  +"left"--+  +"right"-+  +"right"-+
    #  | 0_1[0] |  | 0_1[0] |  | 2_3[0] |  | 2_3[0] |
    #  +--------+  +--------+  | 2_3[1] |  | 2_3[1] |
    #  +"left"--+  +"left"--+  | 2_3[2] |  | 2_3[2] |
    #  | 0_1[1] |  | 0_1[1] |  +--------+  +--------+
    #  +--------+  +--------+
    group_0_1 = ProcessGroupId([0, 1])
    group_2_3 = ProcessGroupId([2, 3])
    right_claim = _Claim(0, 3, "right")
    self.assertEmpty(self.submit(2, {group_2_3: right_claim}))

    # Ranks 0-1 get their responses while rank 3 has not submitted anything.
    first_claim = _Claim(0, 1, "left")
    self.assertEmpty(self.submit(0, {group_0_1: first_claim}))
    self.assertEqual(
        self.submit(1, {group_0_1: first_claim}), {0: True, 1: True}
    )
    second_claim = _Claim(1, 2, "left")
    self.assertEmpty(self.submit(0, {group_0_1: second_claim}))
    self.assertEqual(
        self.submit(1, {group_0_1: second_claim}), {0: True, 1: True}
    )

    self.assertEqual(
        self.submit(3, {group_2_3: right_claim}), {2: True, 3: True}
    )

  def test_rank_busy_with_another_group_is_waited_for(self) -> None:
    # Rank 0 waits for rank 1, which first runs a graph with rank 2. Waiting
    # is not a cycle.
    #
    #    rank 0      rank 1      rank 2
    #  +"a"-----+  +"a"-----+  +"a"-----+
    #  | 0_1[0] |  | 1_2[0] |  | 1_2[0] |
    #  +--------+  +--------+  +--------+
    #              +"a"-----+
    #              | 0_1[0] |
    #              +--------+
    group_1_2 = ProcessGroupId([1, 2])
    group_0_1 = ProcessGroupId([0, 1])
    claim = _Claim(0, 1, "a")

    self.assertEmpty(self.submit(0, {group_0_1: claim}))
    self.assertEmpty(self.submit(1, {group_1_2: claim}))
    self.assertEqual(self.submit(2, {group_1_2: claim}), {1: True, 2: True})
    self.assertEqual(self.submit(1, {group_0_1: claim}), {0: True, 1: True})


class RejectedProgramsTest(_ConsensusTestCase):
  """Programs with requests that must be rejected."""

  def test_different_fingerprints(self) -> None:
    group_0_1_2 = ProcessGroupId([0, 1, 2])
    self.assertEmpty(self.submit(0, {group_0_1_2: _Claim(0, 1, "a")}))
    self.assertEmpty(self.submit(1, {group_0_1_2: _Claim(0, 1, "a")}))
    self.assertEqual(
        self.submit(2, {group_0_1_2: _Claim(0, 1, "b")}),
        {0: False, 1: False, 2: False},
    )

  def test_mismatch_on_one_of_the_process_groups_of_a_graph(self) -> None:
    # The graph of rank 0 matches rank 1 on `group_0_1` and mismatches rank 2
    # on `group_0_2`.
    #
    #    rank 0      rank 1      rank 2
    #  +"a"-----+  +"a"-----+  +"b"-----+
    #  | 0_1[0] |  | 0_1[0] |  | 0_2[0] |
    #  | 0_2[0] |  +--------+  +--------+
    #  +--------+
    group_0_1 = ProcessGroupId([0, 1])
    group_0_2 = ProcessGroupId([0, 2])
    claim = _Claim(0, 1, "a")
    self.assertEmpty(self.submit(0, {group_0_1: claim, group_0_2: claim}))
    self.assertEmpty(self.submit(1, {group_0_1: claim}))
    self.assertEqual(
        self.submit(2, {group_0_2: _Claim(0, 1, "b")}),
        {0: False, 1: False, 2: False},
    )

  def test_mismatch_is_answered_without_waiting_for_all_ranks(self) -> None:
    group_0_1_2 = ProcessGroupId([0, 1, 2])
    self.assertEmpty(self.submit(0, {group_0_1_2: _Claim(0, 1, "a")}))
    self.assertEqual(
        self.submit(1, {group_0_1_2: _Claim(0, 1, "b")}), {0: False, 1: False}
    )
    self.assertEqual(
        self.submit(2, {group_0_1_2: _Claim(0, 1, "a")}), {2: False}
    )

  def test_rejected_requests_are_forgotten_once_all_ranks_have_a_response(
      self,
  ) -> None:
    group_0_1 = ProcessGroupId([0, 1])
    self.assertEmpty(self.submit(0, {group_0_1: _Claim(0, 1, "a")}))
    self.assertEqual(
        self.submit(1, {group_0_1: _Claim(0, 1, "b")}), {0: False, 1: False}
    )

    # The rejections can no longer keep a rank from being settled. The history
    # must not keep them, or it would grow with every rejected request.
    # pylint: disable=protected-access
    self.assertEmpty(self.consensus._rejections._rejected_parts)
    # pylint: enable=protected-access

  def test_graph_split_on_one_rank_then_matching_graphs(self) -> None:
    group_0_1_2 = ProcessGroupId([0, 1, 2])
    # Rank 0 has a graph break between the first two collectives, which ranks 1
    # and 2 run in one graph.
    self.assertEmpty(self.submit(0, {group_0_1_2: _Claim(0, 1, "a")}))
    self.assertEqual(
        self.submit(1, {group_0_1_2: _Claim(0, 2, "a")}), {0: False, 1: False}
    )
    self.assertEqual(
        self.submit(2, {group_0_1_2: _Claim(0, 2, "a")}), {2: False}
    )
    self.assertEqual(
        self.submit(0, {group_0_1_2: _Claim(1, 2, "a")}), {0: False}
    )

    # All ranks run the third collective in a graph of its own.
    self.assertEmpty(self.submit(1, {group_0_1_2: _Claim(2, 3, "a")}))
    self.assertEmpty(self.submit(2, {group_0_1_2: _Claim(2, 3, "a")}))
    self.assertEqual(
        self.submit(0, {group_0_1_2: _Claim(2, 3, "a")}),
        {0: True, 1: True, 2: True},
    )

  def test_earlier_rejection_keeps_later_pending_claim_on_same_group(
      self,
  ) -> None:
    group_0_1_2 = ProcessGroupId([0, 1, 2])
    self.assertEmpty(self.submit(0, {group_0_1_2: _Claim(0, 1, "a")}))
    self.assertEqual(
        self.submit(1, {group_0_1_2: _Claim(0, 2, "a")}), {0: False, 1: False}
    )
    self.assertEqual(
        self.submit(2, {group_0_1_2: _Claim(0, 2, "a")}), {2: False}
    )

    # Ranks 1 and 2 are already pending on collective 2 when rank 0 submits
    # collective 1 and gets rejected by R1.
    self.assertEmpty(self.submit(1, {group_0_1_2: _Claim(2, 3, "a")}))
    self.assertEmpty(self.submit(2, {group_0_1_2: _Claim(2, 3, "a")}))
    self.assertEqual(
        self.submit(0, {group_0_1_2: _Claim(1, 2, "a")}), {0: False}
    )
    self.assertEqual(
        self.submit(0, {group_0_1_2: _Claim(2, 3, "a")}),
        {0: True, 1: True, 2: True},
    )

  def test_mismatch_does_not_affect_a_later_graph_of_a_subgroup(self) -> None:
    #     rank 0        rank 1        rank 2
    #  +"a"-------+  +"b"-------+  +"a"-------+
    #  | 0_1_2[0] |  | 0_1_2[0] |  | 0_1_2[0] |
    #  +----------+  +----------+  +----------+
    #  +"a"-------+  +"a"-------+
    #  | 0_1[0]   |  | 0_1[0]   |
    #  +----------+  +----------+
    group_0_1_2 = ProcessGroupId([0, 1, 2])
    group_0_1 = ProcessGroupId([0, 1])
    self.assertEmpty(self.submit(0, {group_0_1_2: _Claim(0, 1, "a")}))
    self.assertEqual(
        self.submit(1, {group_0_1_2: _Claim(0, 1, "b")}), {0: False, 1: False}
    )

    # Ranks 0 and 1 submit their next graph while rank 2 has not submitted the
    # mismatching one yet. It is accepted once rank 2 has its response.
    self.assertEmpty(self.submit(0, {group_0_1: _Claim(0, 1, "a")}))
    self.assertEmpty(self.submit(1, {group_0_1: _Claim(0, 1, "a")}))
    self.assertEqual(
        self.submit(2, {group_0_1_2: _Claim(0, 1, "a")}),
        {0: True, 1: True, 2: False},
    )

  def test_fusion_that_would_deadlock_with_an_earlier_rejected_graph(
      self,
  ) -> None:
    # Every rank runs the graph `ring`. It has one collective on the pair of
    # the rank in `(0, 1), (2, 3), (4, 5)`, and then one on its pair in
    # `(1, 2), (3, 4), (0, 5)`. Before `ring`, ranks 0 and 1 run graphs that
    # mismatch on `0_1[0]`. The graph of rank 0 also has `0_3[0]`, which rank 3
    # runs after `ring`.
    #
    # Fusing the six `ring` graphs would deadlock. Rank 0 runs the collectives
    # of its rejected graph one by one and waits in `0_3[0]` for rank 3. Rank 3
    # waits in the fused executable for rank 0.
    #
    #    rank 0      rank 1      rank 2      rank 3      rank 4      rank 5
    #  +"pre_0"-+  +"pre_1"-+
    #  | 0_1[0] |  | 0_1[0] |
    #  | 0_3[0] |  +--------+
    #  +--------+
    #  +"ring"--+  +"ring"--+  +"ring"--+  +"ring"--+  +"ring"--+  +"ring"--+
    #  | 0_1[1] |  | 0_1[1] |  | 2_3[0] |  | 2_3[0] |  | 4_5[0] |  | 4_5[0] |
    #  | 0_5[0] |  | 1_2[0] |  | 1_2[0] |  | 3_4[0] |  | 3_4[0] |  | 0_5[0] |
    #  +--------+  +--------+  +--------+  +--------+  +--------+  +--------+
    #                                      +"across"+
    #                                      | 0_3[0] |
    #                                      +--------+
    group_0_1 = ProcessGroupId([0, 1])
    group_2_3 = ProcessGroupId([2, 3])
    group_4_5 = ProcessGroupId([4, 5])
    group_1_2 = ProcessGroupId([1, 2])
    group_3_4 = ProcessGroupId([3, 4])
    group_0_5 = ProcessGroupId([0, 5])
    group_0_3 = ProcessGroupId([0, 3])

    pre_0 = _Claim(0, 1, "pre_0")
    self.assertEmpty(self.submit(0, {group_0_1: pre_0, group_0_3: pre_0}))
    self.assertEqual(
        self.submit(1, {group_0_1: _Claim(0, 1, "pre_1")}),
        {0: False, 1: False},
    )

    ring = _Claim(0, 1, "ring")
    # `ring` has collective 1 of `group_0_1`.
    ring_on_group_0_1 = _Claim(1, 2, "ring")
    self.assertEmpty(
        self.submit(0, {group_0_1: ring_on_group_0_1, group_0_5: ring})
    )
    self.assertEmpty(
        self.submit(1, {group_0_1: ring_on_group_0_1, group_1_2: ring})
    )
    self.assertEmpty(self.submit(2, {group_2_3: ring, group_1_2: ring}))
    self.assertEmpty(self.submit(4, {group_4_5: ring, group_3_4: ring}))
    self.assertEmpty(self.submit(5, {group_4_5: ring, group_0_5: ring}))

    # All ranks now have a `ring` request, and the requests match. They are not
    # accepted, because rank 3 has no response for `0_3[0]` yet. It is a lagging
    # rank of ranks 0 and 1. The pending cluster part waits for rank 3 and so
    # for itself. Without R3, no request would get a response.
    self.assertEqual(
        self.submit(3, {group_2_3: ring, group_3_4: ring}),
        {0: False, 1: False, 2: False, 3: False, 4: False, 5: False},
    )

    self.assertEqual(
        self.submit(3, {group_0_3: _Claim(0, 1, "across")}), {3: False}
    )

  def test_mismatch_that_leaves_a_matching_graph_deadlocked(self) -> None:
    # Ranks 0 and 1 run the graph `k`. The graph `c2_c1` of rank 2 has the
    # collectives of the graphs `c2` of rank 1 and `c1` of rank 0.
    #
    #    rank 0      rank 1      rank 2
    #  +"k"-----+  +"c2"----+  +"c2_c1"-+
    #  | 0_1[0] |  | 1_2[0] |  | 1_2[0] |
    #  +--------+  +--------+  | 0_2[0] |
    #  +"c1"----+  +"k"-----+  +--------+
    #  | 0_2[0] |  | 0_1[0] |
    #  +--------+  +--------+
    group_0_1 = ProcessGroupId([0, 1])
    group_1_2 = ProcessGroupId([1, 2])
    group_0_2 = ProcessGroupId([0, 2])
    c2_c1 = _Claim(0, 1, "c2_c1")
    self.assertEmpty(self.submit(2, {group_1_2: c2_c1, group_0_2: c2_c1}))
    self.assertEmpty(self.submit(0, {group_0_1: _Claim(0, 1, "k")}))
    # R1 rejects `c2` and `c2_c1`, which mismatch on `1_2[0]`. Rank 0 has no
    # response for `0_2[0]` yet, so it is a lagging rank of ranks 1 and 2. The
    # `k` request of rank 0 waits for rank 1 and so for rank 0 itself. R3 has
    # to reject it in the same `submit`.
    self.assertEqual(
        self.submit(1, {group_1_2: _Claim(0, 1, "c2")}),
        {0: False, 1: False, 2: False},
    )

  def test_settled_ranks_waiting_for_each_other_in_a_cycle(self) -> None:
    # Rank 0 waits for rank 2, rank 2 waits for rank 1, and rank 1 waits for
    # rank 0. No rank was rejected before, so all ranks are settled and R3 takes
    # the settled path.
    #
    #    rank 0      rank 1      rank 2
    #  +"a"-----+  +"c"-----+  +"b"-----+
    #  | 0_2[0] |  | 0_1[0] |  | 1_2[0] |
    #  +--------+  +--------+  +--------+
    #  +"c"-----+  +"b"-----+  +"a"-----+
    #  | 0_1[0] |  | 1_2[0] |  | 0_2[0] |
    #  +--------+  +--------+  +--------+
    group_0_2 = ProcessGroupId([0, 2])
    group_1_2 = ProcessGroupId([1, 2])
    group_0_1 = ProcessGroupId([0, 1])
    claim_a = _Claim(0, 1, "a")
    claim_b = _Claim(0, 1, "b")
    claim_c = _Claim(0, 1, "c")

    self.assertEmpty(self.submit(0, {group_0_2: claim_a}))
    self.assertEmpty(self.submit(2, {group_1_2: claim_b}))
    # The request of rank 1 closes the cycle.
    self.assertEqual(
        self.submit(1, {group_0_1: claim_c}), {0: False, 1: False, 2: False}
    )

  def test_complete_non_latest_part_accepted_when_rank_settles_in_same_submit(
      self,
  ) -> None:
    # Rank 0 mismatches rank 1 on `group_0_1` while also claiming `group_0_2`,
    # so rank 2 is a lagging rank of rank 0.
    group_0_1 = ProcessGroupId([0, 1])
    group_0_2 = ProcessGroupId([0, 2])
    group_0_3 = ProcessGroupId([0, 3])
    group_4_5 = ProcessGroupId([4, 5])
    pre_0 = _Claim(0, 1, "pre_0")
    self.assertEmpty(self.submit(0, {group_0_1: pre_0, group_0_2: pre_0}))
    self.assertEqual(
        self.submit(1, {group_0_1: _Claim(0, 1, "pre_1")}),
        {0: False, 1: False},
    )

    # Ranks 0 and 3 form a complete pending part K on `group_0_3`, held back
    # only because rank 0 waits for rank 2 on `group_0_2`. Rank 4 starts a
    # separate incomplete pending part so K is not `latest_pending_part`.
    self.assertEmpty(self.submit(0, {group_0_3: _Claim(0, 1, "k")}))
    self.assertEmpty(self.submit(3, {group_0_3: _Claim(0, 1, "k")}))
    self.assertEmpty(self.submit(4, {group_4_5: _Claim(0, 1, "p")}))

    # Rank 2 gets rejected by R1 on `group_0_2`, settling rank 0 mid-submit.
    # R2 must still accept complete part K in this submit.
    self.assertEqual(
        self.submit(2, {group_0_2: _Claim(0, 1, "r")}),
        {0: True, 2: False, 3: True},
    )

  def test_multiple_complete_parts_wait_and_accept_separately(self) -> None:
    group_0_1 = ProcessGroupId([0, 1])
    group_0_2 = ProcessGroupId([0, 2])
    group_0_3 = ProcessGroupId([0, 3])
    group_4_5 = ProcessGroupId([4, 5])
    group_4_6 = ProcessGroupId([4, 6])
    group_4_7 = ProcessGroupId([4, 7])

    # Leave rank 0 unsettled (waiting for rank 2) and rank 4 unsettled (waiting
    # for rank 6).
    pre_0 = _Claim(0, 1, "pre_0")
    self.assertEmpty(self.submit(0, {group_0_1: pre_0, group_0_2: pre_0}))
    self.assertEqual(
        self.submit(1, {group_0_1: _Claim(0, 1, "pre_1")}),
        {0: False, 1: False},
    )
    pre_4 = _Claim(0, 1, "pre_4")
    self.assertEmpty(self.submit(4, {group_4_5: pre_4, group_4_6: pre_4}))
    self.assertEqual(
        self.submit(5, {group_4_5: _Claim(0, 1, "pre_5")}),
        {4: False, 5: False},
    )

    # Both complete parts wait at the same time in `_complete_pending_parts`.
    self.assertEmpty(self.submit(0, {group_0_3: _Claim(0, 1, "a")}))
    self.assertEmpty(self.submit(3, {group_0_3: _Claim(0, 1, "a")}))
    self.assertEmpty(self.submit(4, {group_4_7: _Claim(0, 1, "b")}))
    self.assertEmpty(self.submit(7, {group_4_7: _Claim(0, 1, "b")}))

    # Settling rank 0 accepts only the first complete part.
    self.assertEqual(
        self.submit(2, {group_0_2: _Claim(0, 1, "r2")}),
        {0: True, 2: False, 3: True},
    )
    # Settling rank 4 then accepts the second complete part.
    self.assertEqual(
        self.submit(6, {group_4_6: _Claim(0, 1, "r6")}),
        {4: True, 6: False, 7: True},
    )

  def test_pending_ranks_behind_stays_empty_for_unrelated_and_ahead_ranks(
      self,
  ) -> None:
    group_0_1_2 = ProcessGroupId([0, 1, 2])
    group_3_4 = ProcessGroupId([3, 4])
    group_2_5 = ProcessGroupId([2, 5])

    # Ranks 0 and 1 mismatch on `group_0_1_2`, leaving rank 2 behind.
    self.assertEmpty(self.submit(0, {group_0_1_2: _Claim(0, 1, "a")}))
    self.assertEqual(
        self.submit(1, {group_0_1_2: _Claim(0, 1, "b")}), {0: False, 1: False}
    )
    # Unrelated pending ranks and fast ranks in Round 2 are not behind.
    self.assertEmpty(self.submit(3, {group_3_4: _Claim(0, 1, "c")}))
    self.assertEmpty(self.submit(0, {group_0_1_2: _Claim(1, 2, "r2")}))
    self.assertEmpty(self.submit(1, {group_0_1_2: _Claim(1, 2, "r2")}))
    self.assertEmpty(
        self.consensus._pending_ranks_behind_on_some_group  # pylint: disable=protected-access
    )

    # Once behind rank 2 becomes pending on another group, it is tracked until
    # it leaves pending.
    self.assertEmpty(self.submit(2, {group_2_5: _Claim(0, 1, "d")}))
    self.assertCountEqual(
        self.consensus._pending_ranks_behind_on_some_group,  # pylint: disable=protected-access
        [2],
    )
    self.assertEqual(
        self.submit(5, {group_2_5: _Claim(0, 1, "d")}), {2: True, 5: True}
    )
    self.assertEmpty(
        self.consensus._pending_ranks_behind_on_some_group  # pylint: disable=protected-access
    )

  def test_later_rejection_marks_already_pending_member_behind(self) -> None:
    group_0_2 = ProcessGroupId([0, 2])
    group_0_1 = ProcessGroupId([0, 1])
    group_2_3 = ProcessGroupId([2, 3])

    # First rejection settles ranks 0 and 2 on `group_0_2` at 1.
    self.assertEmpty(self.submit(0, {group_0_2: _Claim(0, 1, "r1_a")}))
    self.assertEqual(
        self.submit(2, {group_0_2: _Claim(0, 1, "r1_b")}), {0: False, 2: False}
    )
    self.assertEmpty(self.submit(2, {group_2_3: _Claim(0, 1, "p2")}))
    self.assertEmpty(self.submit(1, {group_0_1: _Claim(0, 1, "p1")}))
    self.assertEmpty(
        self.consensus._pending_ranks_behind_on_some_group  # pylint: disable=protected-access
    )

    # Second rejection on `group_0_2` advances rank 0 past pending rank 2.
    self.assertEqual(
        self.submit(
            0,
            {
                group_0_1: _Claim(0, 1, "mismatch"),
                group_0_2: _Claim(1, 2, "mismatch"),
            },
        ),
        {0: False, 1: False},
    )
    self.assertCountEqual(
        self.consensus._pending_ranks_behind_on_some_group,  # pylint: disable=protected-access
        [2],
    )
    self.assertEqual(
        self.submit(3, {group_2_3: _Claim(0, 1, "p2")}), {2: True, 3: True}
    )
    self.assertEmpty(
        self.consensus._pending_ranks_behind_on_some_group  # pylint: disable=protected-access
    )


class ContractViolationsTest(seed_test_utils.RepeatableTest):
  """Requests that do not continue where the previous ones of the rank ended.

  Ranks must not send such requests. Outside of debug mode they are not
  detected; these tests pin that they are then never fused without agreement of
  all ranks and never leave a rank without a response.
  """

  def setUp(self) -> None:
    super().setUp()
    # In debug mode the consensus refuses these requests.
    self.enter_context(
        mock.patch.object(
            handshake_messages,
            "is_torch_tpu_debug_mode",
            autospec=True,
            return_value=False,
        )
    )
    self.consensus = CollectiveHandshakeConsensus()
    self.group_0_1 = ProcessGroupId([0, 1])

  def submit(self, rank: int, claim: _Claim) -> Mapping[int, bool]:
    """Submits a request of `rank` that makes `claim` on `self.group_0_1`."""
    request = _request(rank, {self.group_0_1: claim})
    return _handshake_successes(self.consensus.submit(request))

  def test_requests_restarting_before_answered_collectives_are_not_fused(
      self,
  ) -> None:
    self.submit(0, _Claim(0, 3, "a"))
    self.submit(1, _Claim(0, 3, "a"))

    # Both ranks have a response for collective 2 already.
    self.assertEqual(self.submit(0, _Claim(2, 4, "b")), {0: False})
    self.assertEqual(self.submit(1, _Claim(2, 4, "b")), {1: False})
    # Requests that continue from there are fused again.
    self.assertEmpty(self.submit(0, _Claim(4, 5, "c")))
    self.assertEqual(self.submit(1, _Claim(4, 5, "c")), {0: True, 1: True})

  def test_requests_skipping_collectives_are_fused_if_all_ranks_agree(
      self,
  ) -> None:
    self.assertEmpty(self.submit(0, _Claim(5, 7, "a")))
    self.assertEqual(self.submit(1, _Claim(5, 7, "a")), {0: True, 1: True})

  def test_rank_skipping_past_pending_requests_does_not_leave_them_waiting(
      self,
  ) -> None:
    self.assertEmpty(self.submit(0, _Claim(0, 2, "a")))
    # Rank 1 will never claim collectives 0 and 1.
    self.assertEqual(self.submit(1, _Claim(6, 7, "a")), {0: False, 1: False})

  def test_rank_is_not_settled_by_the_response_to_its_own_rejection(
      self,
  ) -> None:
    group_0_1 = ProcessGroupId([0, 1])
    group_0_2 = ProcessGroupId([0, 2])
    group_1_3 = ProcessGroupId([1, 3])

    def submit(
        rank: int, process_group: ProcessGroupId, claim: _Claim
    ) -> Mapping[int, bool]:
      request = _request(rank, {process_group: claim})
      return _handshake_successes(self.consensus.submit(request))

    # Ranks 0 and 1 are rejected on `group_0_1`, then ranks 0 and 2 on
    # `group_0_2` while rank 0 is not settled.
    submit(0, group_0_1, _Claim(0, 1, "a"))
    submit(1, group_0_1, _Claim(0, 2, "a"))
    submit(0, group_0_2, _Claim(0, 1, "a"))
    submit(2, group_0_2, _Claim(0, 1, "b"))
    # The response to this request gives rank 0 the response that it was missing
    # on `group_0_1`. Rank 0 was not settled when it was rejected, so the
    # rejected cluster part on `group_0_1` keeps the one on `group_0_2` as a
    # previous part.
    self.assertEqual(submit(0, group_0_1, _Claim(1, 3, "a")), {0: False})
    # Rank 2 breaks the contract. It claims collective 0 of `group_0_2` again,
    # and a collective that rank 0 has no response for.
    self.assertEqual(submit(2, group_0_2, _Claim(0, 2, "a")), {2: False})
    self.assertEqual(submit(1, group_0_1, _Claim(2, 3, "a")), {1: False})

    # Rank 1 is not settled while rank 0 has no response on `group_0_2`.
    self.assertEmpty(submit(1, group_1_3, _Claim(0, 1, "a")))
    self.assertEmpty(submit(3, group_1_3, _Claim(0, 1, "a")))
    self.assertEqual(
        submit(0, group_0_2, _Claim(1, 2, "a")), {0: False, 1: True, 3: True}
    )

  def test_mismatch_rejects_pending_part_before_deadlock_check(self) -> None:
    group_0_1 = ProcessGroupId([0, 1])
    group_0_2 = ProcessGroupId([0, 2])
    group_1_2_3 = ProcessGroupId([1, 2, 3])

    self.assertEmpty(
        self.consensus.submit(_request(2, {group_1_2_3: _Claim(0, 1, "b")}))
    )
    self.assertEmpty(
        self.consensus.submit(_request(0, {group_0_2: _Claim(1, 2, "a")}))
    )
    # Rank 1 skips collective 0 on `group_1_2_3`, so its claim mismatches rank
    # 2 without overlapping rank 2's interval. R1 must reject rank 2 before R3
    # runs, otherwise R3 sees a cycle through rank 0 -> rank 2 -> rank 1.
    responses = self.consensus.submit(
        _request(
            1,
            {
                group_0_1: _Claim(1, 3, "a"),
                group_1_2_3: _Claim(1, 3, "a"),
            },
        )
    )
    self.assertEqual(_handshake_successes(responses), {1: False, 2: False})

  def test_empty_request_of_unsettled_rank_waits_until_settled(self) -> None:
    group_0_1_2 = ProcessGroupId([0, 1, 2])
    self.assertEmpty(
        self.consensus.submit(_request(0, {group_0_1_2: _Claim(0, 1, "a")}))
    )
    self.assertEqual(
        _handshake_successes(
            self.consensus.submit(_request(1, {group_0_1_2: _Claim(0, 1, "b")}))
        ),
        {0: False, 1: False},
    )

    # Outside debug mode a request may claim no process groups. It must still
    # wait until rank 0 is settled.
    empty_request = CollectiveHandshakeRequest(
        pg_collective_counts=RankCollectiveCounts({}),
        executable_unique_identifier="empty",
        rank=0,
    )
    self.assertEmpty(self.consensus.submit(empty_request))
    self.assertEqual(
        _handshake_successes(
            self.consensus.submit(_request(2, {group_0_1_2: _Claim(0, 1, "a")}))
        ),
        {0: True, 2: False},
    )


class ProcessGroupStateTest(seed_test_utils.RepeatableTest):
  """Tests for the state of one process group."""

  def setUp(self) -> None:
    super().setUp()
    self.state = _ProcessGroupState(ProcessGroupId([0, 1, 2]))

  def test_number_of_decided_collectives(self) -> None:
    self.state.advance_rank(0, 3)
    self.state.advance_rank(1, 1)

    self.assertEqual(self.state.num_decided(0), 3)
    self.assertCountEqual(self.state.ranks_without_response_before(2), [1, 2])

  def test_no_claim_is_expected_after_clear_claim(self) -> None:
    self.state.set_claim(_Claim(0, 2, "a"), _PendingClusterPart([]))
    self.state.clear_claim()

    self.assertIsNone(self.state.pending_part)
    self.assertFalse(self.state.mismatch_rule_applies(_Claim(0, 1, "b")))

  def test_advancing_to_an_earlier_collective_changes_nothing(self) -> None:
    self.state.advance_rank(0, 3)
    self.state.advance_rank(0, 1)

    self.assertEqual(self.state.num_decided(0), 3)

  def test_mismatch_rule_applies_when_first_collective_is_decided(self) -> None:
    self.state.advance_rank(0, 2)

    self.assertTrue(self.state.mismatch_rule_applies(_Claim(1, 3, "a")))
    self.assertFalse(self.state.mismatch_rule_applies(_Claim(2, 3, "a")))

  def test_mismatch_rule_applies_to_claimants(self) -> None:
    self.assertFalse(self.state.mismatch_rule_applies_to_claimants())

    self.state.advance_rank(0, 1)
    self.state.set_claim(_Claim(1, 3, "a"), _PendingClusterPart([]))
    self.assertFalse(self.state.mismatch_rule_applies_to_claimants())

    self.state.advance_rank(0, 2)
    self.assertTrue(self.state.mismatch_rule_applies_to_claimants())

  def test_has_rank_without_response_before_tracks_minimum_across_levels(
      self,
  ) -> None:
    self.assertTrue(self.state.has_rank_without_response_before(1))
    self.assertFalse(self.state.has_rank_without_response_before(0))

    # Advance ranks to three distinct levels so the minimum steps through each.
    self.state.advance_rank(0, 3)
    self.state.advance_rank(1, 2)
    self.assertTrue(self.state.has_rank_without_response_before(1))

    self.state.advance_rank(2, 1)
    self.assertFalse(self.state.has_rank_without_response_before(1))
    self.assertEmpty(self.state.ranks_without_response_before(1))
    self.assertTrue(self.state.has_rank_without_response_before(2))

    # Equal or backward advances are no-ops and must not alter the minimum.
    self.state.advance_rank(2, 1)
    self.state.advance_rank(2, 0)
    self.assertFalse(self.state.has_rank_without_response_before(1))
    self.assertTrue(self.state.has_rank_without_response_before(2))

    # Advancing rank 2 past rank 1 makes rank 1 the new minimum (2).
    self.state.advance_rank(2, 4)
    self.assertFalse(self.state.has_rank_without_response_before(2))
    self.assertTrue(self.state.has_rank_without_response_before(3))

    # Advancing rank 1 past rank 0 makes rank 0 the new minimum (3).
    self.state.advance_rank(1, 5)
    self.assertFalse(self.state.has_rank_without_response_before(3))
    self.assertTrue(self.state.has_rank_without_response_before(4))

  def test_max_num_decided_tracks_highest_response(self) -> None:
    self.assertEqual(self.state.max_num_decided, 0)

    self.state.advance_rank(1, 2)
    self.assertEqual(self.state.max_num_decided, 2)

    self.state.advance_rank(0, 1)
    self.assertEqual(self.state.max_num_decided, 2)

    self.state.advance_rank(0, 4)
    self.assertEqual(self.state.max_num_decided, 4)

  def test_is_behind_tracks_gap_below_max_num_decided(self) -> None:
    self.assertFalse(self.state.is_behind(0))
    self.assertFalse(self.state.is_behind(1))

    self.state.advance_rank(1, 2)
    self.assertTrue(self.state.is_behind(0))
    self.assertFalse(self.state.is_behind(1))

    self.state.advance_rank(0, 2)
    self.assertFalse(self.state.is_behind(0))


class PendingRequestsTest(seed_test_utils.RepeatableTest):
  """Tests for the pending cluster parts that the pending requests form."""

  def setUp(self) -> None:
    super().setUp()
    self.pending = _PendingRequests()
    self.group_0_1 = _ProcessGroupState(ProcessGroupId([0, 1]))
    self.group_1_2 = _ProcessGroupState(ProcessGroupId([1, 2]))

  def add_request(
      self, rank: int, states: Sequence[_ProcessGroupState]
  ) -> _RequestWithProcessGroupClaims:
    """Adds a pending request of `rank` that claims collective 0 of `states`."""
    claim = _Claim(0, 1, "a")
    request = _RequestWithProcessGroupClaims(
        _request(rank, {state.process_group: claim for state in states}),
        [_ProcessGroupClaim(state, claim) for state in states],
    )
    self.pending.add_request_and_claimant(request)
    return request

  def test_requests_on_different_groups_are_in_different_pending_parts(
      self,
  ) -> None:
    request_0 = self.add_request(0, [self.group_0_1])
    request_2 = self.add_request(2, [self.group_1_2])

    pending_parts = self.pending.pending_parts()
    self.assertEqual(
        [pending_part.requests for pending_part in pending_parts],
        [[request_0], [request_2]],
    )

  def test_request_on_two_process_groups_joins_their_pending_parts(
      self,
  ) -> None:
    request_0 = self.add_request(0, [self.group_0_1])
    request_2 = self.add_request(2, [self.group_1_2])
    request_1 = self.add_request(1, [self.group_0_1, self.group_1_2])

    (pending_part,) = self.pending.pending_parts()
    self.assertCountEqual(
        pending_part.requests, [request_0, request_1, request_2]
    )
    self.assertEqual(
        self.pending.pending_part_of_rank,
        {0: pending_part, 1: pending_part, 2: pending_part},
    )
    self.assertEqual(pending_part.num_missing_claims, 0)
    self.assertTrue(pending_part.is_complete())

  def test_smaller_pending_part_moves_to_the_larger_one(self) -> None:
    group_0_1_2 = _ProcessGroupState(ProcessGroupId([0, 1, 2]))
    group_2_3 = _ProcessGroupState(ProcessGroupId([2, 3]))
    self.add_request(0, [group_0_1_2])
    self.add_request(1, [group_0_1_2])
    self.add_request(3, [group_2_3])
    larger_pending_part, _ = self.pending.pending_parts()

    # The request of rank 2 joins the pending cluster part of ranks 0 and 1 with
    # the one of rank 3.
    self.add_request(2, [group_0_1_2, group_2_3])

    (pending_part,) = self.pending.pending_parts()
    self.assertIs(pending_part, larger_pending_part)
    self.assertLen(pending_part.requests, 4)

  def test_pending_part_misses_the_claims_of_the_ranks_without_request(
      self,
  ) -> None:
    self.add_request(0, [self.group_0_1])
    self.add_request(1, [self.group_0_1, self.group_1_2])

    # Rank 2 has not claimed `group_1_2` yet.
    pending_part = self.pending.pending_part_of_rank[0]
    self.assertEqual(pending_part.num_missing_claims, 1)
    self.assertFalse(pending_part.is_complete())

  def test_joined_pending_part_keeps_the_missing_claims_of_both_parts(
      self,
  ) -> None:
    self.add_request(0, [self.group_0_1])
    # Rank 1 first claims `group_1_2`, which has no claimant, and then joins
    # the pending cluster part of rank 0.
    self.add_request(1, [self.group_1_2, self.group_0_1])

    pending_part = self.pending.pending_part_of_rank[0]
    self.assertEqual(pending_part.num_missing_claims, 1)
    self.assertFalse(pending_part.is_complete())

  def test_complete_pending_parts_tracks_complete_parts_until_removed(
      self,
  ) -> None:
    self.add_request(0, [self.group_0_1])
    self.assertEmpty(self.pending.complete_pending_parts)

    self.add_request(1, [self.group_0_1])
    complete_part = self.pending.pending_part_of_rank[0]
    self.assertCountEqual(self.pending.complete_pending_parts, [complete_part])

    self.pending.remove_pending_part(complete_part)
    self.assertEmpty(self.pending.complete_pending_parts)

  def test_has_pending_requests_tracks_nonempty_state(self) -> None:
    self.assertFalse(self.pending.has_pending_requests())

    self.add_request(0, [self.group_0_1])
    self.add_request(2, [self.group_1_2])
    self.assertTrue(self.pending.has_pending_requests())

    self.pending.remove_pending_part(self.pending.pending_part_of_rank[0])
    self.assertTrue(self.pending.has_pending_requests())

    self.pending.remove_pending_part(self.pending.pending_part_of_rank[2])
    self.assertFalse(self.pending.has_pending_requests())

  def test_deadlock_rule_skips_rejection_edges_unless_pending_rank_behind(
      self,
  ) -> None:
    # Rank 1 is rejected on `group_0_1` (leaving rank 0 lagging). Rank 0 pends
    # on `group_0_1_2`, waiting for rank 1, which waits for lagging rank 0.
    group_0_1_2 = _ProcessGroupState(ProcessGroupId([0, 1, 2]))
    history = _RejectionHistory()
    claim = _Claim(0, 1, "a")
    history.record_rejection(
        _RequestWithProcessGroupClaims(
            _request(1, {self.group_0_1.process_group: claim}),
            [_ProcessGroupClaim(self.group_0_1, claim)],
        )
    )
    self.group_0_1.advance_rank(1, 1)
    self.add_request(0, [group_0_1_2])

    self.assertEmpty(
        _deadlock_rule_applies_to(
            self.pending, history, has_pending_rank_behind=False
        )
    )
    self.assertCountEqual(
        _deadlock_rule_applies_to(
            self.pending, history, has_pending_rank_behind=True
        ),
        [self.pending.pending_part_of_rank[0]],
    )

  def test_removed_pending_part_leaves_no_request_and_no_claimant(self) -> None:
    self.add_request(0, [self.group_0_1])
    self.add_request(2, [self.group_1_2])
    pending_part_0, pending_part_2 = self.pending.pending_parts()

    self.pending.remove_pending_part(pending_part_0)

    self.assertFalse(self.pending.has_request_of(0))
    self.assertIsNone(self.group_0_1.pending_part)
    self.assertEqual(self.pending.pending_parts(), [pending_part_2])
    self.assertIs(self.group_1_2.pending_part, pending_part_2)

  def test_removing_joined_pending_part_clears_absorbed_groups(self) -> None:
    self.add_request(0, [self.group_0_1])
    self.add_request(2, [self.group_1_2])
    self.add_request(1, [self.group_0_1, self.group_1_2])
    (joined_part,) = self.pending.pending_parts()

    self.pending.remove_pending_part(joined_part)

    self.assertIsNone(self.group_0_1.pending_part)
    self.assertIsNone(self.group_1_2.pending_part)

  def test_find_or_create_pending_part_appends_to_existing_part(self) -> None:
    request_0 = self.add_request(0, [self.group_0_1])
    existing_part = self.pending.pending_part_of_rank[0]
    claim = _Claim(0, 1, "a")
    states = [self.group_1_2, self.group_0_1]
    request_1 = _RequestWithProcessGroupClaims(
        _request(1, {state.process_group: claim for state in states}),
        [_ProcessGroupClaim(state, claim) for state in states],
    )

    # pylint: disable-next=protected-access
    part = self.pending._find_or_create_pending_part(request_1)

    self.assertIs(part, existing_part)
    self.assertEqual(existing_part.requests, [request_0, request_1])
    self.assertIs(self.pending.pending_part_of_rank[1], existing_part)

  def deadlocked_parts(self) -> Collection[_PendingClusterPart]:
    """Returns pending parts flagged by R3 when no pending rank is behind."""
    return _deadlock_rule_applies_to(
        self.pending, _RejectionHistory(), has_pending_rank_behind=False
    )

  def test_settled_deadlock_when_join_closes_cycle(self) -> None:
    group_0_2 = _ProcessGroupState(ProcessGroupId([0, 2]))
    group_0_3 = _ProcessGroupState(ProcessGroupId([0, 3]))
    group_1_3 = _ProcessGroupState(ProcessGroupId([1, 3]))
    # Rank 3 waits for rank 0, and rank 1 waits for rank 3.
    self.add_request(3, [group_0_3])
    self.add_request(0, [group_0_2])
    self.add_request(1, [self.group_1_2, group_1_3])

    # Claim `group_1_2` first so ranks 1 and 2 form the larger part and absorb
    # rank 0's smaller part, which holds `group_0_3` in `waiting_states`.
    self.add_request(2, [self.group_1_2, group_0_2])

    self.assertCountEqual(
        self.deadlocked_parts(),
        [
            self.pending.pending_part_of_rank[0],
            self.pending.pending_part_of_rank[3],
        ],
    )

  def test_waiting_parts_ignores_removed_waiting_part(self) -> None:
    self.add_request(0, [self.group_0_1])
    self.add_request(1, [self.group_1_2])
    pending_part_1 = self.pending.pending_part_of_rank[1]

    self.pending.remove_pending_part(self.pending.pending_part_of_rank[0])

    self.assertEmpty(self.pending.waiting_parts(pending_part_1))
    self.assertEmpty(pending_part_1.waiting_states)

  def test_waiting_parts_tracks_reclaimed_group_after_stale_entry_is_dropped(
      self,
  ) -> None:
    self.add_request(0, [self.group_0_1])
    self.add_request(1, [self.group_1_2])
    part_1 = self.pending.pending_part_of_rank[1]
    self.pending.remove_pending_part(self.pending.pending_part_of_rank[0])
    # Trigger lazy pruning of the stale `group_0_1` entry.
    self.pending.waiting_parts(part_1)

    self.add_request(0, [self.group_0_1])

    self.assertEqual(
        self.pending.waiting_parts(part_1),
        {self.pending.pending_part_of_rank[0]},
    )

  def test_removing_pending_part_clears_latest_pending_part(self) -> None:
    self.add_request(0, [self.group_0_1])

    self.pending.remove_pending_part(self.pending.pending_part_of_rank[0])

    self.assertIsNone(self.pending.latest_pending_part)


class MismatchRuleTest(seed_test_utils.RepeatableTest):
  """Tests for the condition of R1 Mismatch."""

  def setUp(self) -> None:
    super().setUp()
    self.state = _ProcessGroupState(ProcessGroupId([0, 1, 2]))

  def applies(self, rank: int, claim: _Claim) -> bool:
    """Returns whether R1 applies to a request of `rank` with `claim`."""
    request = _request(rank, {self.state.process_group: claim})
    return _mismatch_rule_applies(
        _RequestWithProcessGroupClaims(
            request, [_ProcessGroupClaim(self.state, claim)]
        )
    )

  def test_applies_once_a_rank_has_a_response_for_the_first_collective(
      self,
  ) -> None:
    self.state.advance_rank(0, 2)

    self.assertTrue(self.applies(1, _Claim(1, 3, "a")))
    self.assertFalse(self.applies(1, _Claim(2, 3, "a")))

  def test_applies_if_a_pending_request_makes_another_claim(self) -> None:
    self.state.set_claim(_Claim(0, 2, "a"), _PendingClusterPart([]))

    self.assertFalse(self.applies(1, _Claim(0, 2, "a")))
    self.assertTrue(self.applies(1, _Claim(0, 1, "a")))
    self.assertTrue(self.applies(1, _Claim(1, 2, "a")))
    self.assertTrue(self.applies(1, _Claim(0, 2, "b")))

  def test_does_not_apply_once_no_request_is_pending(self) -> None:
    self.state.set_claim(_Claim(0, 2, "a"), _PendingClusterPart([]))
    self.state.clear_claim()

    self.assertFalse(self.applies(1, _Claim(0, 1, "b")))


class RulesOnPendingClusterPartsTest(seed_test_utils.RepeatableTest):
  """Tests that R1 and R3 remove the pending cluster parts that they reject.

  `submit` applies the rules in a loop, in which one rule can remove what the
  other rule rejects. So these tests apply one rule alone.
  """

  # pylint: disable=protected-access

  def setUp(self) -> None:
    super().setUp()
    self.consensus = CollectiveHandshakeConsensus()

  def test_mismatch_rule_removes_the_pending_cluster_part(self) -> None:
    group_0_1 = ProcessGroupId([0, 1])
    self.assertEmpty(
        self.consensus.submit(_request(0, {group_0_1: _Claim(0, 1, "a")}))
    )

    # Rank 1 gets a response for collective 0, so R1 now applies to the pending
    # request of rank 0.
    self.consensus._states[group_0_1].advance_rank(1, 1)
    rejected = self.consensus._with_process_group_claims(
        _request(1, {group_0_1: _Claim(0, 1, "b")})
    )
    responses = self.consensus._apply_mismatch_rule(rejected)

    self.assertEqual(_handshake_successes(responses), {0: False})
    self.assertFalse(self.consensus._pending.has_request_of(0))

  def test_mismatch_rule_skips_unrelated_pending_parts(self) -> None:
    group_0_1 = ProcessGroupId([0, 1])
    group_2_3 = ProcessGroupId([2, 3])
    self.assertEmpty(
        self.consensus.submit(_request(0, {group_0_1: _Claim(0, 1, "a")}))
    )
    self.assertEmpty(
        self.consensus.submit(_request(2, {group_2_3: _Claim(0, 1, "b")}))
    )

    # Advance both groups so `group_2_3` would also mismatch under a full scan.
    self.consensus._states[group_0_1].advance_rank(1, 1)
    self.consensus._states[group_2_3].advance_rank(3, 1)
    rejected = self.consensus._with_process_group_claims(
        _request(1, {group_0_1: _Claim(0, 1, "c")})
    )
    responses = self.consensus._apply_mismatch_rule(rejected)

    self.assertEqual(_handshake_successes(responses), {0: False})
    self.assertFalse(self.consensus._pending.has_request_of(0))
    self.assertTrue(self.consensus._pending.has_request_of(2))

  def test_mismatch_rule_rejects_part_once_when_matched_on_two_groups(
      self,
  ) -> None:
    group_0_1 = ProcessGroupId([0, 1])
    group_0_1_2 = ProcessGroupId([0, 1, 2])
    claim = _Claim(0, 1, "a")
    self.assertEmpty(
        self.consensus.submit(
            _request(0, {group_0_1: claim, group_0_1_2: claim})
        )
    )

    self.consensus._states[group_0_1].advance_rank(1, 1)
    self.consensus._states[group_0_1_2].advance_rank(1, 1)
    rejected_claim = _Claim(0, 1, "b")
    rejected = self.consensus._with_process_group_claims(
        _request(1, {group_0_1: rejected_claim, group_0_1_2: rejected_claim})
    )
    responses = self.consensus._apply_mismatch_rule(rejected)

    self.assertEqual(_handshake_successes(responses), {0: False})
    self.assertFalse(self.consensus._pending.has_request_of(0))

  def test_non_mismatch_arrival_skips_earlier_complete_part(self) -> None:
    group_0_1 = ProcessGroupId([0, 1])
    group_0_2 = ProcessGroupId([0, 2])
    group_0_3 = ProcessGroupId([0, 3])
    group_4_5 = ProcessGroupId([4, 5])
    pre_0 = _Claim(0, 1, "pre_0")
    self.assertEmpty(
        self.consensus.submit(_request(0, {group_0_1: pre_0, group_0_2: pre_0}))
    )
    self.assertEqual(
        _handshake_successes(
            self.consensus.submit(_request(1, {group_0_1: _Claim(0, 1, "b")}))
        ),
        {0: False, 1: False},
    )

    # Complete part on `group_0_3` waits for rank 2.
    self.assertEmpty(
        self.consensus.submit(_request(0, {group_0_3: _Claim(0, 1, "k")}))
    )
    self.assertEmpty(
        self.consensus.submit(_request(3, {group_0_3: _Claim(0, 1, "k")}))
    )

    # Settle rank 0 directly so `group_0_3` satisfies R2 if scanned.
    self.consensus._states[group_0_2].advance_rank(2, 1)
    # A non-mismatch arrival tests only its own `latest_pending_part` on the
    # first pass, so it skips the earlier complete part on `group_0_3`.
    self.assertEmpty(
        self.consensus.submit(_request(4, {group_4_5: _Claim(0, 1, "p")}))
    )
    self.assertEqual(
        _handshake_successes(
            self.consensus._apply_agreement_rule(
                self.consensus._pending.complete_pending_parts
            )
        ),
        {0: True, 3: True},
    )

  def test_mismatch_rule_continues_past_non_mismatching_group(self) -> None:
    group_0_1 = ProcessGroupId([0, 1])
    group_1_2 = ProcessGroupId([1, 2])
    self.assertEmpty(
        self.consensus.submit(_request(2, {group_1_2: _Claim(0, 1, "a")}))
    )

    # `group_0_1` has no pending part while `group_1_2` mismatches.
    self.consensus._states[group_1_2].advance_rank(1, 1)
    rejected_claim = _Claim(0, 1, "b")
    rejected = self.consensus._with_process_group_claims(
        _request(1, {group_0_1: rejected_claim, group_1_2: rejected_claim})
    )
    responses = self.consensus._apply_mismatch_rule(rejected)

    self.assertEqual(_handshake_successes(responses), {2: False})
    self.assertFalse(self.consensus._pending.has_request_of(2))

  def test_mismatch_rule_rejects_all_mismatched_pending_parts(self) -> None:
    group_0_1 = ProcessGroupId([0, 1])
    group_1_2 = ProcessGroupId([1, 2])
    self.assertEmpty(
        self.consensus.submit(_request(0, {group_0_1: _Claim(0, 1, "a")}))
    )
    self.assertEmpty(
        self.consensus.submit(_request(2, {group_1_2: _Claim(0, 1, "a")}))
    )

    self.consensus._states[group_0_1].advance_rank(1, 1)
    self.consensus._states[group_1_2].advance_rank(1, 1)
    rejected_claim = _Claim(0, 1, "b")
    rejected = self.consensus._with_process_group_claims(
        _request(1, {group_0_1: rejected_claim, group_1_2: rejected_claim})
    )
    responses = self.consensus._apply_mismatch_rule(rejected)

    self.assertEqual(_handshake_successes(responses), {0: False, 2: False})
    self.assertFalse(self.consensus._pending.has_request_of(0))
    self.assertFalse(self.consensus._pending.has_request_of(2))

  def test_deadlock_rule_removes_the_pending_cluster_parts(self) -> None:
    # Each rank waits for the next one: rank 0 for rank 2, rank 2 for rank 1,
    # and rank 1 for rank 0.
    requests = [
        _request(0, {ProcessGroupId([0, 2]): _Claim(0, 1, "a")}),
        _request(2, {ProcessGroupId([1, 2]): _Claim(0, 1, "b")}),
        _request(1, {ProcessGroupId([0, 1]): _Claim(0, 1, "c")}),
    ]
    for request in requests:
      self.consensus._pending.add_request_and_claimant(
          self.consensus._with_process_group_claims(request)
      )

    responses = self.consensus._apply_deadlock_rule()

    self.assertEqual(
        _handshake_successes(responses), {0: False, 1: False, 2: False}
    )
    self.assertEmpty(self.consensus._pending.pending_parts())

  # pylint: enable=protected-access


class RejectedClusterPartTest(seed_test_utils.RepeatableTest):
  """Tests for claims stored in one rejected cluster part."""

  def test_absorb_moves_and_merges_claims_and_clears_other(self) -> None:
    g01 = _ProcessGroupState(ProcessGroupId([0, 1]))
    g12 = _ProcessGroupState(ProcessGroupId([1, 2]))
    g23 = _ProcessGroupState(ProcessGroupId([2, 3]))
    target = _RejectedClusterPart()
    target.add_claim(g01, 0, 1)
    target.add_claim(g12, 0, 1)
    other = _RejectedClusterPart()
    other.add_claim(g01, 1, 3)
    other.add_claim(g23, 0, 2)

    target.absorb(other)

    self.assertEqual(target.num_claimed_process_groups, 3)
    self.assertEqual(other.num_claimed_process_groups, 0)
    self.assertCountEqual(target.ranks_without_response(), [0, 1, 2, 3])
    self.assertEmpty(other.ranks_without_response())
    # Verify adjacent `g01` intervals `[0, 1)` and `[1, 3)` merged into `[0, 3)`.
    g01.advance_rank(0, 2)
    g01.advance_rank(1, 3)
    g12.advance_rank(1, 1)
    g12.advance_rank(2, 1)
    g23.advance_rank(2, 2)
    g23.advance_rank(3, 2)
    self.assertCountEqual(target.ranks_without_response(), [0])

  def test_absorb_self_is_a_no_op(self) -> None:
    g01 = _ProcessGroupState(ProcessGroupId([0, 1]))
    part = _RejectedClusterPart()
    part.add_claim(g01, 0, 2)

    part.absorb(part)

    self.assertEqual(part.num_claimed_process_groups, 1)
    self.assertCountEqual(part.ranks_without_response(), [0, 1])

  def test_add_claim_with_smaller_end_keeps_open_max_end(self) -> None:
    g01 = _ProcessGroupState(ProcessGroupId([0, 1]))
    part = _RejectedClusterPart()
    part.add_claim(g01, 2, 4)
    part.add_claim(g01, 0, 1)

    g01.advance_rank(0, 1)
    g01.advance_rank(1, 1)
    # Ranks reached 1, but still lack collectives [2, 4).
    self.assertTrue(part.is_open())
    self.assertCountEqual(part.ranks_without_response(), [0, 1])

    g01.advance_rank(0, 4)
    g01.advance_rank(1, 4)
    self.assertFalse(part.is_open())


class RejectionHistoryTest(seed_test_utils.RepeatableTest):
  """Tests for which ranks are settled after rejections."""

  def request(
      self, rank: int, claims: Mapping[_ProcessGroupState, _Claim]
  ) -> _RequestWithProcessGroupClaims:
    """Returns a request of `rank`.

    Args:
      rank: The rank of the request.
      claims: The claim of the request on every process group it claims, by the
        state of the process group.
    """
    request = _request(
        rank, {state.process_group: claim for state, claim in claims.items()}
    )
    process_group_claims = [
        _ProcessGroupClaim(state, claim) for state, claim in claims.items()
    ]
    return _RequestWithProcessGroupClaims(request, process_group_claims)

  def reject(
      self,
      history: _RejectionHistory,
      state: _ProcessGroupState,
      rank: int,
      start: int,
      end: int,
  ) -> None:
    """Rejects a request of `rank` for collectives `[start, end)` of `state`."""
    claim = _Claim(start, end, "fingerprint")
    history.record_rejection(self.request(rank, {state: claim}))
    state.advance_rank(rank, end)

  def test_rank_is_settled_once_all_ranks_have_a_response(self) -> None:
    history = _RejectionHistory()
    state = _ProcessGroupState(ProcessGroupId([0, 1, 2]))
    self.assertTrue(history.is_settled(0))

    self.reject(history, state, rank=0, start=0, end=1)
    self.assertFalse(history.is_settled(0))
    self.assertCountEqual(history.lagging_ranks(0), [1, 2])
    self.assertTrue(history.is_settled(1))

    state.advance_rank(1, 1)
    self.assertCountEqual(history.lagging_ranks(0), [2])

    state.advance_rank(2, 1)
    self.assertTrue(history.is_settled(0))

  def test_is_behind_any_rejection_tracks_and_clears_when_settled(
      self,
  ) -> None:
    history = _RejectionHistory()
    state = _ProcessGroupState(ProcessGroupId([0, 1]))
    self.assertFalse(history.is_behind_any_rejection(1))
    self.assertFalse(history.is_behind_any_rejection(2))

    self.reject(history, state, rank=0, start=0, end=1)
    self.assertFalse(history.is_behind_any_rejection(0))
    self.assertTrue(history.is_behind_any_rejection(1))
    self.assertFalse(history.is_behind_any_rejection(2))

    self.reject(history, state, rank=1, start=0, end=1)
    self.assertFalse(history.is_behind_any_rejection(1))
    history.forget_rejected_parts_without_lagging_ranks()
    self.assertTrue(history.all_ranks_are_settled())
    self.assertEmpty(
        history._maybe_stale_rejected_groups_of_rank  # pylint: disable=protected-access
    )
    self.assertFalse(history.is_behind_any_rejection(1))

  def test_overlapping_rejections_form_one_rejected_part(self) -> None:
    history = _RejectionHistory()
    state = _ProcessGroupState(ProcessGroupId([0, 1]))

    self.reject(history, state, rank=0, start=0, end=1)
    self.reject(history, state, rank=1, start=0, end=2)

    # Rank 1 has a response for the collective of rank 0, but rank 0 has none
    # for the second collective of rank 1, which is in the same rejected
    # cluster part.
    self.assertCountEqual(history.lagging_ranks(0), [0])
    self.assertCountEqual(history.lagging_ranks(1), [0])

  def test_rank_rejected_before_it_is_settled_gets_a_previous_part(
      self,
  ) -> None:
    history = _RejectionHistory()
    first = _ProcessGroupState(ProcessGroupId([0, 1]))
    second = _ProcessGroupState(ProcessGroupId([0, 2]))

    self.reject(history, first, rank=0, start=0, end=1)
    self.reject(history, second, rank=0, start=0, end=1)
    self.assertCountEqual(history.lagging_ranks(0), [1, 2])

    # The rejected cluster part of the last rejection is closed, its previous
    # part is not.
    second.advance_rank(2, 1)
    self.assertCountEqual(history.lagging_ranks(0), [1])

    first.advance_rank(1, 1)
    self.assertTrue(history.is_settled(0))

  def test_forgetting_closed_rejected_parts_keeps_the_open_ones(self) -> None:
    history = _RejectionHistory()
    closed = _ProcessGroupState(ProcessGroupId([0, 1]))
    still_open = _ProcessGroupState(ProcessGroupId([2, 3]))
    self.reject(history, closed, rank=0, start=0, end=1)
    self.reject(history, still_open, rank=2, start=0, end=1)
    closed.advance_rank(1, 1)

    history.forget_rejected_parts_without_lagging_ranks()

    self.assertTrue(history.is_settled(0))
    self.assertCountEqual(history.lagging_ranks(2), [3])

  def test_merged_rejected_part_keeps_the_claims_of_both(self) -> None:
    history = _RejectionHistory()
    state = _ProcessGroupState(ProcessGroupId([0, 1, 2]))

    self.reject(history, state, rank=0, start=0, end=2)
    self.reject(history, state, rank=1, start=0, end=1)
    state.advance_rank(2, 1)

    # Every rank has a response for the collective of rank 1, but ranks 1 and 2
    # have none for the second collective of rank 0, which is in the same
    # rejected cluster part.
    self.assertCountEqual(history.lagging_ranks(1), [1, 2])

  def test_merged_rejected_part_keeps_the_previous_parts_of_both(
      self,
  ) -> None:
    history = _RejectionHistory()
    first = _ProcessGroupState(ProcessGroupId([0, 1]))
    second = _ProcessGroupState(ProcessGroupId([0, 2]))

    self.reject(history, first, rank=0, start=0, end=1)
    self.reject(history, second, rank=0, start=0, end=1)
    # Rank 2 joins the second rejected cluster part of rank 0, which has the
    # first one as a previous part.
    self.reject(history, second, rank=2, start=0, end=1)

    self.assertCountEqual(history.lagging_ranks(2), [1])

  def test_rejected_part_stays_a_previous_part_when_it_is_merged(self) -> None:
    history = _RejectionHistory()
    first = _ProcessGroupState(ProcessGroupId([0, 1]))
    second = _ProcessGroupState(ProcessGroupId([0, 2]))

    self.reject(history, first, rank=0, start=0, end=1)
    self.reject(history, second, rank=0, start=0, end=1)
    # Rank 1 adds a collective that rank 0 has no response for to the first
    # rejected cluster part, which is a previous part of the second one.
    self.reject(history, first, rank=1, start=0, end=2)
    second.advance_rank(2, 1)

    self.assertCountEqual(history.lagging_ranks(0), [0])

  def test_lagging_ranks_follow_the_chain_of_previous_parts(self) -> None:
    history = _RejectionHistory()
    states = [
        _ProcessGroupState(ProcessGroupId([0, other])) for other in (1, 2, 3)
    ]

    for state in states:
      self.reject(history, state, rank=0, start=0, end=1)
    states[1].advance_rank(2, 1)
    states[2].advance_rank(3, 1)

    self.assertCountEqual(history.lagging_ranks(0), [1])

  def test_forgetting_keeps_closed_rejected_parts_with_an_open_previous_part(
      self,
  ) -> None:
    history = _RejectionHistory()
    first = _ProcessGroupState(ProcessGroupId([0, 1]))
    second = _ProcessGroupState(ProcessGroupId([0, 2]))
    self.reject(history, first, rank=0, start=0, end=1)
    self.reject(history, second, rank=0, start=0, end=1)
    second.advance_rank(2, 1)

    history.forget_rejected_parts_without_lagging_ranks()

    self.assertCountEqual(history.lagging_ranks(0), [1])

  def test_rejection_overlapping_two_rejected_parts_merges_them(self) -> None:
    history = _RejectionHistory()
    first = _ProcessGroupState(ProcessGroupId([0, 2]))
    second = _ProcessGroupState(ProcessGroupId([1, 2]))
    self.reject(history, first, rank=0, start=0, end=2)
    self.reject(history, second, rank=1, start=0, end=1)

    # The request of rank 2 claims a collective of both rejected cluster parts.
    claim = _Claim(0, 1, "fingerprint")
    history.record_rejection(self.request(2, {first: claim, second: claim}))
    first.advance_rank(2, 1)
    second.advance_rank(2, 1)

    # Rank 2 has no response for the second collective of rank 0, which is now
    # in the rejected cluster part of rank 1 as well.
    self.assertCountEqual(history.lagging_ranks(0), [2])
    self.assertCountEqual(history.lagging_ranks(1), [2])

  def test_disjoint_intervals_in_same_part_do_not_overlap_gap(self) -> None:
    history = _RejectionHistory()
    state_a = _ProcessGroupState(ProcessGroupId([0, 1, 2]))
    state_b = _ProcessGroupState(ProcessGroupId([0, 1]))

    # Ranks 0 and 1 merge via `state_b`, leaving disjoint `state_a` intervals
    # `[0, 1)` and `[2, 3)` with an unclaimed gap `[1, 2)`.
    history.record_rejection(
        self.request(
            0, {state_a: _Claim(0, 1, "a"), state_b: _Claim(0, 1, "a")}
        )
    )
    state_a.advance_rank(0, 1)
    state_b.advance_rank(0, 1)
    history.record_rejection(
        self.request(
            1, {state_a: _Claim(2, 3, "b"), state_b: _Claim(0, 1, "b")}
        )
    )
    state_a.advance_rank(1, 3)
    state_b.advance_rank(1, 1)

    # Rank 2's claim `[1, 2)` falls in the gap and stays in its own part.
    self.reject(history, state_a, rank=2, start=1, end=2)
    self.assertCountEqual(history.lagging_ranks(2), [0])
    self.assertCountEqual(history.lagging_ranks(0), [0, 2])

    state_a.advance_rank(0, 2)
    self.assertTrue(history.is_settled(2))
    self.assertCountEqual(history.lagging_ranks(0), [0, 2])

  # pylint: disable=protected-access
  def test_overlapping_and_adjacent_claims_merge_into_one_interval(
      self,
  ) -> None:
    history = _RejectionHistory()
    state_a = _ProcessGroupState(ProcessGroupId([0, 1, 2]))
    state_b = _ProcessGroupState(ProcessGroupId([0, 1]))

    # Merge `[0, 1)` and `[2, 3)` into the same part via `state_b`.
    history.record_rejection(
        self.request(
            0, {state_a: _Claim(0, 1, "a"), state_b: _Claim(0, 1, "a")}
        )
    )
    state_a.advance_rank(0, 1)
    state_b.advance_rank(0, 1)
    history.record_rejection(
        self.request(
            1, {state_a: _Claim(2, 3, "b"), state_b: _Claim(0, 1, "b")}
        )
    )
    state_a.advance_rank(1, 3)
    state_b.advance_rank(1, 1)
    part = history._maybe_stale_last_rejected_part_per_rank[0]
    self.assertCountEqual(
        part._process_group_claim_intervals[state_a], [(0, 1), (2, 3)]
    )

    # A duplicate `[0, 1)` does not add a second entry, and `[0, 2)` overlaps
    # `[0, 1)` and touches `[2, 3)`, collapsing both into `[(0, 3)]`.
    self.reject(history, state_a, rank=2, start=0, end=1)
    self.reject(history, state_a, rank=2, start=0, end=2)
    part = history._maybe_stale_last_rejected_part_per_rank[0]
    self.assertEqual(part._process_group_claim_intervals[state_a], [(0, 3)])

  def test_forgetting_clears_rank_entries_only_when_all_parts_close(
      self,
  ) -> None:
    history = _RejectionHistory()
    first = _ProcessGroupState(ProcessGroupId([0, 1]))
    second = _ProcessGroupState(ProcessGroupId([0, 2]))
    self.reject(history, first, rank=0, start=0, end=1)
    self.reject(history, second, rank=0, start=0, end=1)

    # Closing `first` lets `forget` drop it while `second` stays open; rank 0's
    # lagging ranks shrink to `[2]` and the stale link to `first` is pruned.
    first.advance_rank(1, 1)
    history.forget_rejected_parts_without_lagging_ranks()
    self.assertLen(history._rejected_parts, 1)
    self.assertCountEqual(history.lagging_ranks(0), [2])
    self.assertNotIn(
        history._maybe_stale_last_rejected_part_per_rank[0],
        history._maybe_stale_previous_parts,
    )
    self.assertIn(0, history.maybe_unsettled_ranks())

    # Closing `second` empties `_rejected_parts` and clears rank entries.
    second.advance_rank(2, 1)
    history.forget_rejected_parts_without_lagging_ranks()
    self.assertTrue(history.all_ranks_are_settled())
    self.assertEmpty(history.maybe_unsettled_ranks())
    self.assertEmpty(history._maybe_stale_previous_parts)

  def test_closed_chain_for_one_rank_is_pruned_lazily_while_another_stays_open(
      self,
  ) -> None:
    history = _RejectionHistory()
    open_pg = _ProcessGroupState(ProcessGroupId([0, 1]))
    closed_first = _ProcessGroupState(ProcessGroupId([2, 3]))
    closed_second = _ProcessGroupState(ProcessGroupId([2, 4]))
    closed_other = _ProcessGroupState(ProcessGroupId([5, 6]))

    self.reject(history, open_pg, rank=0, start=0, end=1)
    self.reject(history, closed_first, rank=2, start=0, end=1)
    self.reject(history, closed_second, rank=2, start=0, end=1)
    self.reject(history, closed_other, rank=5, start=0, end=1)
    rank2_dropped_part = history._maybe_stale_last_rejected_part_per_rank[2]

    # Close rank 2's 2-part chain and rank 5's part while rank 0 stays open.
    closed_first.advance_rank(3, 1)
    closed_second.advance_rank(4, 1)
    closed_other.advance_rank(6, 1)
    history.forget_rejected_parts_without_lagging_ranks()

    self.assertLen(history._rejected_parts, 1)
    self.assertNotIn(rank2_dropped_part, history._maybe_stale_previous_parts)
    # `forget` does not eagerly scan rank entries while open parts remain.
    self.assertIn(2, history._maybe_stale_last_rejected_part_per_rank)
    self.assertIn(5, history._maybe_stale_last_rejected_part_per_rank)

    # A later rejection of rank 5 (with a stale entry) adds no previous part.
    reopened_5 = _ProcessGroupState(ProcessGroupId([5, 7]))
    self.reject(history, reopened_5, rank=5, start=0, end=1)
    self.assertNotIn(
        history._maybe_stale_last_rejected_part_per_rank[5],
        history._maybe_stale_previous_parts,
    )

    # `maybe_unsettled_ranks` lazily prunes stale rank 2 while keeping 0 and 5.
    self.assertCountEqual(history.maybe_unsettled_ranks(), [0, 5])
    self.assertNotIn(2, history._maybe_stale_last_rejected_part_per_rank)

    # A later rejection of rank 2 after pruning also adds no previous part.
    reopened_2 = _ProcessGroupState(ProcessGroupId([2, 7]))
    self.reject(history, reopened_2, rank=2, start=0, end=1)
    self.assertNotIn(
        history._maybe_stale_last_rejected_part_per_rank[2],
        history._maybe_stale_previous_parts,
    )

    # Closing `reopened_5` marks stale entries again and prunes rank 5 while
    # keeping ranks 0 and 2.
    reopened_5.advance_rank(7, 1)
    history.forget_rejected_parts_without_lagging_ranks()
    self.assertCountEqual(history.maybe_unsettled_ranks(), [0, 2])
    self.assertNotIn(5, history._maybe_stale_last_rejected_part_per_rank)

  def test_single_overlap_extends_in_place_and_keeps_both_previous_parts(
      self,
  ) -> None:
    history = _RejectionHistory()
    first_0 = _ProcessGroupState(ProcessGroupId([0, 1]))
    first_2 = _ProcessGroupState(ProcessGroupId([2, 3]))
    shared = _ProcessGroupState(ProcessGroupId([0, 2]))

    # Both ranks have their own open previous part before overlapping on
    # `shared`. Single overlap extends rank 0's part in place and keeps both.
    self.reject(history, first_0, rank=0, start=0, end=1)
    self.reject(history, shared, rank=0, start=0, end=1)
    shared_part = history._maybe_stale_last_rejected_part_per_rank[0]

    self.reject(history, first_2, rank=2, start=0, end=1)
    self.reject(history, shared, rank=2, start=0, end=1)

    self.assertIs(
        history._maybe_stale_last_rejected_part_per_rank[2], shared_part
    )
    self.assertCountEqual(history.lagging_ranks(0), [1, 3])
    self.assertCountEqual(history.lagging_ranks(2), [1, 3])

  def test_absorbing_moves_claims_and_removes_absorbed_part(self) -> None:
    history = _RejectionHistory()
    g01 = _ProcessGroupState(ProcessGroupId([0, 1]))
    g12 = _ProcessGroupState(ProcessGroupId([1, 2]))
    g23 = _ProcessGroupState(ProcessGroupId([2, 3]))

    # `g01` part has 1 group with `[0, 2)`.
    self.reject(history, g01, rank=0, start=0, end=2)
    # Rank 2's part has 2 groups (`g12`, `g23`), so it deterministically
    # absorbs `g01`'s part when rank 1 bridges `g01` and `g12`.
    claim = _Claim(0, 1, "m")
    history.record_rejection(self.request(2, {g12: claim, g23: claim}))
    g12.advance_rank(2, 1)
    g23.advance_rank(2, 1)
    g23.advance_rank(3, 1)
    target = history._maybe_stale_last_rejected_part_per_rank[2]

    history.record_rejection(self.request(1, {g01: claim, g12: claim}))
    g01.advance_rank(1, 1)
    g12.advance_rank(1, 1)

    # `target` must hold the absorbed `[0, 2)` claim on `g01` so rank 1 still
    # lags on collective 1, and the absorbed part must leave `_rejected_parts`.
    self.assertCountEqual(history.lagging_ranks(2), [1])
    self.assertEqual(history._rejected_parts, {target})

  # pylint: enable=protected-access

  def test_previous_part_is_followed_through_two_absorptions(self) -> None:
    history = _RejectionHistory()
    g01 = _ProcessGroupState(ProcessGroupId([0, 1]))
    g04 = _ProcessGroupState(ProcessGroupId([0, 4]))
    g125 = _ProcessGroupState(ProcessGroupId([1, 2, 5]))
    g56 = _ProcessGroupState(ProcessGroupId([5, 6]))
    g23 = _ProcessGroupState(ProcessGroupId([2, 3]))
    aux_g23 = [
        _ProcessGroupState(ProcessGroupId([3, peer])) for peer in (7, 8, 9)
    ]

    # Give the `g125` part 2 groups and the `g23` part 4 groups so absorptions
    # deterministically form a 2-hop chain: `g01` -> `g125` (3) -> `g23`.
    self.reject(history, g01, rank=0, start=0, end=1)
    # Rank 0 gets a second rejected part whose previous part is the `g01` part.
    self.reject(history, g04, rank=0, start=0, end=1)

    claim = _Claim(0, 1, "m")
    history.record_rejection(self.request(5, {g125: claim, g56: claim}))
    g125.advance_rank(5, 1)
    g56.advance_rank(5, 1)
    g56.advance_rank(6, 1)

    g23_claims = {g23: _Claim(0, 2, "m"), **{group: claim for group in aux_g23}}
    history.record_rejection(self.request(3, g23_claims))
    g23.advance_rank(3, 2)
    for peer, group in zip((7, 8, 9), aux_g23):
      group.advance_rank(3, 1)
      group.advance_rank(peer, 1)

    # Absorb the `g01` part into the `g125` part, then into the `g23` part.
    history.record_rejection(self.request(1, {g01: claim, g125: claim}))
    g01.advance_rank(1, 1)
    g125.advance_rank(1, 1)
    history.record_rejection(self.request(2, {g125: claim, g23: claim}))
    g125.advance_rank(2, 1)
    g23.advance_rank(2, 1)

    # Closing `g04` first leaves rank 0 unsettled because its previous part was
    # absorbed into the still-open `g23` part (rank 2 lacks collective 1).
    g04.advance_rank(4, 1)
    history.forget_rejected_parts_without_lagging_ranks()
    self.assertCountEqual(history.lagging_ranks(0), [2])
    self.assertCountEqual(history.lagging_ranks(1), [2])
    self.assertNotEmpty(history._absorbed_into)  # pylint: disable=protected-access

    g23.advance_rank(2, 2)
    history.forget_rejected_parts_without_lagging_ranks()
    self.assertTrue(history.all_ranks_are_settled())
    self.assertEmpty(history._absorbed_into)  # pylint: disable=protected-access
    for rank in range(10):
      self.assertTrue(history.is_settled(rank))

  def test_rank_pointing_to_absorbed_and_forgotten_part_is_settled(
      self,
  ) -> None:
    history = _RejectionHistory()
    g01 = _ProcessGroupState(ProcessGroupId([0, 1]))
    g12 = _ProcessGroupState(ProcessGroupId([1, 2]))
    g23 = _ProcessGroupState(ProcessGroupId([2, 3]))
    unrelated = _ProcessGroupState(ProcessGroupId([4, 5]))

    self.reject(history, g01, rank=0, start=0, end=1)
    claim = _Claim(0, 1, "m")
    history.record_rejection(self.request(2, {g12: claim, g23: claim}))
    g12.advance_rank(2, 1)
    g23.advance_rank(2, 1)
    g23.advance_rank(3, 1)
    # Absorb rank 0's 1-group part into rank 2's 2-group part.
    history.record_rejection(self.request(1, {g01: claim, g12: claim}))
    g01.advance_rank(1, 1)
    g12.advance_rank(1, 1)
    # Keep an unrelated part open so `forget` does not clear rank entries.
    self.reject(history, unrelated, rank=4, start=0, end=1)

    history.forget_rejected_parts_without_lagging_ranks()

    self.assertTrue(history.is_settled(0))
    self.assertEmpty(history.lagging_ranks(0))
    self.assertCountEqual(history.lagging_ranks(4), [5])

  def test_absorbing_two_parts_preserves_absorbed_previous_parts(self) -> None:
    history = _RejectionHistory()
    prereq = _ProcessGroupState(ProcessGroupId([0, 3]))
    prereq_2 = _ProcessGroupState(ProcessGroupId([2, 5]))
    g01 = _ProcessGroupState(ProcessGroupId([0, 1]))
    g12 = _ProcessGroupState(ProcessGroupId([1, 2]))
    g24 = _ProcessGroupState(ProcessGroupId([2, 4]))

    # Rank 0's `g01` part (1 group) has `prereq` (rank 3 lagging) as a previous
    # part.
    self.reject(history, prereq, rank=0, start=0, end=1)
    self.reject(history, g01, rank=0, start=0, end=1)
    absorbed = history._maybe_stale_last_rejected_part_per_rank[0]  # pylint: disable=protected-access
    # Rank 2's part has 2 groups (`g12`, `g24`) and its own previous part
    # `prereq_2` (rank 5 lagging), so it absorbs `g01`'s part.
    self.reject(history, prereq_2, rank=2, start=0, end=1)
    claim_r2 = _Claim(0, 1, "m2")
    history.record_rejection(self.request(2, {g12: claim_r2, g24: claim_r2}))
    g12.advance_rank(2, 1)
    g24.advance_rank(2, 1)
    g24.advance_rank(4, 1)

    # Rank 1 overlaps both parts: the 2-group part absorbs `g01`'s part,
    # pops its previous-parts entry, and keeps both `prereq` and `prereq_2`.
    claim_r1 = _Claim(0, 1, "m1")
    history.record_rejection(self.request(1, {g01: claim_r1, g12: claim_r1}))
    g01.advance_rank(1, 1)
    g12.advance_rank(1, 1)

    self.assertCountEqual(history.lagging_ranks(2), [3, 5])
    self.assertCountEqual(history.lagging_ranks(1), [3, 5])
    self.assertCountEqual(history.lagging_ranks(0), [3, 5])
    self.assertNotIn(absorbed, history._maybe_stale_previous_parts)  # pylint: disable=protected-access

    prereq.advance_rank(3, 1)
    prereq_2.advance_rank(5, 1)
    history.forget_rejected_parts_without_lagging_ranks()
    self.assertTrue(history.all_ranks_are_settled())


class NodesOnCyclesTest(seed_test_utils.RepeatableTest):
  """Tests for the cycle detection used by the consensus."""

  def nodes_on_cycles(
      self, successors: Mapping[int, Sequence[int]]
  ) -> Sequence[int]:
    # pylint: disable-next=protected-access
    return sorted(handshake_consensus._nodes_on_cycles(successors))

  def test_graph_without_cycles(self) -> None:
    self.assertEmpty(self.nodes_on_cycles({0: [1, 2], 1: [2], 2: []}))

  def test_self_loop(self) -> None:
    self.assertEqual(self.nodes_on_cycles({0: [0], 1: [0]}), [0])

  def test_cycle_of_three_nodes(self) -> None:
    successors = {0: [1], 1: [2], 2: [0], 3: [0]}
    self.assertEqual(self.nodes_on_cycles(successors), [0, 1, 2])

  def test_two_cycles_that_share_a_node(self) -> None:
    # The cycles 0 -> 1 -> 2 -> 0 and 1 -> 3 -> 4 -> 1 share node 1. Node 5 is
    # only reached from a cycle, and node 6 only reaches a cycle.
    successors = {0: [1], 1: [2, 3], 2: [0], 3: [4], 4: [1, 5], 5: [], 6: [0]}
    self.assertEqual(self.nodes_on_cycles(successors), [0, 1, 2, 3, 4])

  def test_nodes_reaching_or_reached_from_a_cycle_are_not_on_it(self) -> None:
    successors = {0: [1], 1: [2], 2: [1, 3], 3: []}
    self.assertEqual(self.nodes_on_cycles(successors), [1, 2])

  def test_two_cycles_joined_by_a_path(self) -> None:
    successors = {0: [1], 1: [0, 2], 2: [3], 3: [4], 4: [3]}
    self.assertEqual(self.nodes_on_cycles(successors), [0, 1, 3, 4])


if __name__ == "__main__":
  absltest.main()
