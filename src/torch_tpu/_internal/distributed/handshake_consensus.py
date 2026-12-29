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

"""Consensus rules of the collective handshake for arbitrary process groups.

Two requests *overlap* if both claim a common collective of the same process
group. `_ExpectedHandshakeClaim` defines what a request claims.

A *cluster* is a set of requests connected by overlaps. If all requests keep the
contract of `CollectiveHandshakeConsensus.submit`, the requests of a cluster all
get the same response. The consensus never holds a whole cluster. It tracks a
cluster through its parts, which are the pending cluster parts
(`_PendingClusterPart`) and the rejected cluster parts (`_RejectedClusterPart`).

A cluster *precedes* another cluster if some rank submits a request of the
first cluster before a request of the second one. A cluster that contains two
requests of one rank precedes itself, which happens when ranks cut the same
collectives into graphs differently.
"""

import collections
from collections.abc import Collection, Hashable, Iterator, Mapping, Sequence
import dataclasses
from typing import NamedTuple, TypeVar

from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal.distributed import handshake_messages
from torch_tpu._internal.distributed import process_group_utils

CollectiveHandshakeRequest = handshake_messages.CollectiveHandshakeRequest
CollectiveHandshakeResponse = handshake_messages.CollectiveHandshakeResponse
ProcessGroupId = process_group_utils.ProcessGroupId

_ACCEPTED_RESPONSE = CollectiveHandshakeResponse(success=True)
_REJECTED_RESPONSE = CollectiveHandshakeResponse(success=False)

_NodeT = TypeVar("_NodeT", bound=Hashable)


class _ExpectedHandshakeClaim(NamedTuple):
  """The claim of a request on one process group.

  A request *claims* the collectives `[start, end)` of every process group
  that its graph has collectives of.

  Attributes:
    start: First claimed collective of the process group.
    end: One past the last claimed collective of the process group.
    fingerprint: The executable fingerprint of the request.
  """

  start: int
  end: int
  fingerprint: str


class _ProcessGroupState:
  """Per-rank progress of the handshake on one process group.

  A collective of the process group is *decided* for a rank if a request of
  the rank that claims the collective has a response.

  A rank is a *claimant* of the process group if it has a pending request
  (see `_PendingRequests`) that claims collectives of the process group.

  Attributes:
    process_group: The process group.
    _pending_part: Pending cluster part currently claiming this process group,
      or None if no pending request claims it.
    _num_decided: Number of decided collectives of each rank, by rank.
    _max_num_decided: Largest value in `_num_decided`.
    _min_num_decided: Smallest value in `_num_decided`.
    _num_ranks_at_min: Number of ranks whose decided count equals
      `_min_num_decided`.
    _expected_claim: The claim that all claimants make. None without claimants.
  """

  def __init__(self, process_group: ProcessGroupId) -> None:
    self.process_group = process_group
    self._pending_part: "_PendingClusterPart | None" = None
    self._num_decided = dict.fromkeys(process_group.ranks, 0)
    self._max_num_decided = 0
    self._min_num_decided = 0
    self._num_ranks_at_min = len(process_group)
    self._expected_claim: _ExpectedHandshakeClaim | None = None

  @property
  def pending_part(self) -> "_PendingClusterPart | None":
    """Pending cluster part currently claiming this group, or None."""
    return self._pending_part

  @property
  def max_num_decided(self) -> int:
    """The largest number of decided collectives among the ranks."""
    return self._max_num_decided

  def num_decided(self, rank: int) -> int:
    """Returns the number of collectives `rank` has a response for."""
    return self._num_decided[rank]

  def is_behind(self, rank: int) -> bool:
    """Returns whether `rank` is behind another member of the process group.

    A rank is *behind* when at least one peer has already received a response
    for a later collective on this process group.
    """
    return self._num_decided[rank] < self._max_num_decided

  def advance_rank(self, rank: int, end: int) -> None:
    """Records that `rank` has a response for the collectives before `end`."""
    # By contract, every request of a rank continues where its previous
    # request on the process group ended, so `end` is never before the current
    # value. The guard is defensive: it keeps a request that breaks the
    # contract from moving the rank back.
    decided = self._num_decided[rank]
    if end <= decided:
      return
    self._num_decided[rank] = end
    if end > self._max_num_decided:
      self._max_num_decided = end
    if decided == self._min_num_decided:
      self._num_ranks_at_min -= 1
      if not self._num_ranks_at_min:
        values = list(self._num_decided.values())
        self._min_num_decided = min(values)
        self._num_ranks_at_min = values.count(self._min_num_decided)

  def has_rank_without_response_before(self, end: int) -> bool:
    """Returns whether any rank lacks a response before `end`."""
    return self._min_num_decided < end

  def ranks_without_response_before(self, end: int) -> Collection[int]:
    """Returns the ranks without a response for a collective before `end`."""
    if not self.has_rank_without_response_before(end):
      return ()
    return [
        rank for rank, decided in self._num_decided.items() if decided < end
    ]

  def mismatch_rule_applies(self, claim: _ExpectedHandshakeClaim) -> bool:
    """Returns whether a condition of R1 Mismatch holds for `claim`.

    R1 Mismatch is defined in `_mismatch_rule_applies`.

    Args:
      claim: The claim of a request on the process group. The request may be
        pending or not.
    """
    if claim.start < self._max_num_decided:
      # Another rank already has a response for the first claimed collective.
      return True
    # The pending request of another rank claims collectives of the process
    # group, but not exactly the same ones or not with the same fingerprint.
    expected = self._expected_claim
    return expected is not None and expected != claim

  def mismatch_rule_applies_to_claimants(self) -> bool:
    """Returns whether the third R1 condition holds for the claimants.

    The claimants already share `_expected_claim`, so R1 can newly apply to
    them only if another rank has decided the first claimed collective.
    """
    claim = self._expected_claim
    return claim is not None and claim.start < self._max_num_decided

  def set_claim(
      self,
      claim: _ExpectedHandshakeClaim,
      pending_part: "_PendingClusterPart",
  ) -> None:
    """Records the active claim on this process group and its owning part.

    Args:
      claim: The claim of the first pending request on the process group.
      pending_part: The pending cluster part taking ownership of this group.

    Raises:
      ValueError: If R1 Mismatch applies to `claim`. Such a request must not
        become pending.
    """
    if self.mismatch_rule_applies(claim):
      raise ValueError(
          f"cannot claim {claim} of {self.process_group!r}"
          " because R1 Mismatch applies."
      )
    self._expected_claim = claim
    self._pending_part = pending_part

  def reassign_pending_part(self, pending_part: "_PendingClusterPart") -> None:
    """Updates the owning part when the previous owner is absorbed.

    Called only by `_PendingClusterPart.absorb` to preserve the two-way
    contract `state in part.claimed_states <=> state.pending_part is part`.

    Args:
      pending_part: The absorbing pending cluster part.
    """
    self._pending_part = pending_part

  def clear_claim(self) -> None:
    """Records that no request claiming this process group is pending."""
    self._expected_claim = None
    self._pending_part = None


class _ProcessGroupClaim(NamedTuple):
  """The claim of a request on one process group, with the state of the group.

  Attributes:
    state: The state of the claimed process group.
    claim: The claim.
  """

  state: _ProcessGroupState
  claim: _ExpectedHandshakeClaim


@dataclasses.dataclass(eq=False, slots=True)
class _RequestWithProcessGroupClaims:
  """A request together with its claims.

  Made once per `submit`, so that the claims of a request and the states of
  the process groups it claims are not looked up again for every rule.

  Attributes:
    request: The request as it was submitted.
    process_group_claims: The claim of the request on every process group it
      claims.
  """

  request: CollectiveHandshakeRequest
  process_group_claims: Sequence[_ProcessGroupClaim]

  @property
  def rank(self) -> int:
    """The rank that submitted the request."""
    return self.request.rank

  def advance_rank(self) -> None:
    """Records that the rank has a response for the claimed collectives."""
    for process_group_claim in self.process_group_claims:
      process_group_claim.state.advance_rank(
          self.rank, process_group_claim.claim.end
      )


# `eq=False` makes pending cluster parts compare and hash by identity. R3 uses
# them as dictionary keys and as set members.
@dataclasses.dataclass(eq=False, slots=True)
class _PendingClusterPart:
  """A part of a cluster whose requests are pending.

  A *pending cluster part* is a set of pending requests that are connected by
  overlaps with other pending requests. It is a part of a cluster (see the
  module docstring) and not the whole cluster, because other requests of the
  cluster may already have a response or may not have been submitted yet.

  Attributes:
    requests: The requests of the pending cluster part.
    claimed_states: The distinct process group states claimed by `requests`.
    num_missing_claims: How many claims the pending cluster part still needs
      before it is complete.
    waiting_states: Process groups waiting for a rank of this part (stale
      entries without claimants are dropped lazily).
  """

  requests: list[_RequestWithProcessGroupClaims]
  claimed_states: list[_ProcessGroupState] = dataclasses.field(
      default_factory=list
  )
  num_missing_claims: int = 0
  waiting_states: set[_ProcessGroupState] = dataclasses.field(
      default_factory=set
  )

  @property
  def ranks(self) -> Sequence[int]:
    """The ranks of the requests."""
    return [request.rank for request in self.requests]

  def is_complete(self) -> bool:
    """Returns whether no rank still has to claim one of its process groups."""
    return not self.num_missing_claims

  def add_claimed_state(
      self, state: _ProcessGroupState, claim: _ExpectedHandshakeClaim
  ) -> None:
    """Links `state` to this part as its first pending claim."""
    state.set_claim(claim, self)
    self.claimed_states.append(state)

  def absorb(self, other: "_PendingClusterPart") -> None:
    """Adds the requests and tracking state of `other` to this part."""
    self.requests.extend(other.requests)
    # Keep the two-way link consistent: every state in `claimed_states` must
    # point back to the absorbing part.
    for state in other.claimed_states:
      state.reassign_pending_part(self)
    self.claimed_states.extend(other.claimed_states)
    self.num_missing_claims += other.num_missing_claims
    self.waiting_states |= other.waiting_states


class _PendingRequests:
  """The requests without a response, as pending cluster parts.

  A request is *pending* if it has been submitted and has no response yet.

  A rank has at most one pending request. While its request is pending, the
  rank is a claimant of the process groups that the request claims.

  Attributes:
    _pending_part_of_rank: The pending cluster part of every rank with a pending
      request.
    _states_waiting_for_rank: For every rank, the process groups claimed by
      other ranks and not claimed by it.
    _latest_pending_part: Pending cluster part of the latest pending request.
      None after a pending cluster part is removed.
    _complete_pending_parts: Pending cluster parts with no missing claims.
  """

  def __init__(self) -> None:
    """Initializes the instance."""
    self._pending_part_of_rank: dict[int, _PendingClusterPart] = {}
    self._states_waiting_for_rank: dict[int, set[_ProcessGroupState]] = (
        collections.defaultdict(set)
    )
    self._latest_pending_part: _PendingClusterPart | None = None
    self._complete_pending_parts: set[_PendingClusterPart] = set()

  @property
  def complete_pending_parts(self) -> Collection[_PendingClusterPart]:
    """The pending cluster parts with no missing claims."""
    return self._complete_pending_parts

  @property
  def latest_pending_part(self) -> _PendingClusterPart | None:
    """The latest added pending part, or None initially or after a removal."""
    return self._latest_pending_part

  @property
  def pending_part_of_rank(self) -> Mapping[int, _PendingClusterPart]:
    """The pending cluster part of every rank with a pending request."""
    return self._pending_part_of_rank

  def has_request_of(self, rank: int) -> bool:
    """Returns whether `rank` has a pending request."""
    return rank in self._pending_part_of_rank

  def has_pending_requests(self) -> bool:
    """Returns whether any rank has a pending request."""
    return bool(self._pending_part_of_rank)

  def add_request_and_claimant(
      self, request: _RequestWithProcessGroupClaims
  ) -> None:
    """Makes `request` pending and its rank a claimant of what it claims.

    Args:
      request: A request that R1 Mismatch does not apply to.
    """
    pending_part = self._find_or_create_pending_part(request)
    states_waiting_for_request_rank = self._states_waiting_for_rank[
        request.rank
    ]
    for process_group_claim in request.process_group_claims:
      state = process_group_claim.state
      # `request` overlaps any pending claims on `state`, which all belong to
      # `state.pending_part`.
      existing_part = state.pending_part
      if existing_part is None:
        self._claim_new_group(pending_part, process_group_claim, request.rank)
      elif existing_part is not pending_part:
        pending_part = self._join(pending_part, existing_part)
      # Otherwise `state` already belongs to `pending_part`, so `request` is
      # already in its part and no merge is needed.
      states_waiting_for_request_rank.discard(state)
      # The rank of `request` made its claim.
      pending_part.num_missing_claims -= 1
    pending_part.waiting_states |= states_waiting_for_request_rank
    self._latest_pending_part = pending_part
    if pending_part.is_complete():
      self._complete_pending_parts.add(pending_part)

  def _find_or_create_pending_part(
      self, request: _RequestWithProcessGroupClaims
  ) -> _PendingClusterPart:
    """Attaches `request` to an existing part it overlaps, or creates one.

    Args:
      request: A pending request being added.

    Returns:
      The pending cluster part that now contains `request`.
    """
    for process_group_claim in request.process_group_claims:
      existing_part = process_group_claim.state.pending_part
      if existing_part is not None:
        existing_part.requests.append(request)
        self._pending_part_of_rank[request.rank] = existing_part
        return existing_part
    pending_part = _PendingClusterPart([request])
    self._pending_part_of_rank[request.rank] = pending_part
    return pending_part

  def _claim_new_group(
      self,
      pending_part: _PendingClusterPart,
      process_group_claim: _ProcessGroupClaim,
      claiming_rank: int,
  ) -> None:
    """Records the first pending claim on a group and registers member waits.

    Args:
      pending_part: The pending cluster part taking ownership of the group.
      process_group_claim: The unclaimed process group and its expected claim.
      claiming_rank: The rank making this first claim.
    """
    state = process_group_claim.state
    pending_part.add_claimed_state(state, process_group_claim.claim)
    # The process group gets its first claimant. The pending cluster part now
    # needs a claim from every rank of the process group.
    pending_part.num_missing_claims += len(state.process_group)
    # Because this group just got its first claimant, every other member now
    # waits to claim it.
    for rank in state.process_group.ranks:
      if rank == claiming_rank:
        continue
      self._states_waiting_for_rank[rank].add(state)
      awaited_part = self._pending_part_of_rank.get(rank)
      if awaited_part is not None:
        # `state` now waits for `rank`, which is pending in `awaited_part`.
        awaited_part.waiting_states.add(state)

  def _join(
      self, first: _PendingClusterPart, second: _PendingClusterPart
  ) -> _PendingClusterPart:
    """Joins two pending cluster parts and returns the joined one.

    The requests of the smaller pending cluster part move to the larger one.
    """
    # A complete part has no missing claims, so all its member ranks are already
    # pending. `_join` never merges one, so `_complete_pending_parts` needs no
    # update here.
    if first is second:
      return first
    moved, into = first, second
    if len(moved.requests) > len(into.requests):
      moved, into = into, moved
    for request in moved.requests:
      self._pending_part_of_rank[request.rank] = into
    into.absorb(moved)
    return into

  def remove_pending_part(self, pending_part: _PendingClusterPart) -> None:
    """Undoes `add_request_and_claimant` for all requests of `pending_part`."""
    self._latest_pending_part = None
    self._complete_pending_parts.discard(pending_part)
    is_pending_part_incomplete = not pending_part.is_complete()
    for request in pending_part.requests:
      del self._pending_part_of_rank[request.rank]
    for state in pending_part.claimed_states:
      state.clear_claim()
      # Complete parts have no entries left in `_states_waiting_for_rank`
      # because every member already discarded them when claiming.
      if is_pending_part_incomplete:
        for rank in state.process_group.ranks:
          self._states_waiting_for_rank[rank].discard(state)

  def pending_parts(self) -> Sequence[_PendingClusterPart]:
    """Returns the pending cluster parts."""
    return list(dict.fromkeys(self._pending_part_of_rank.values()))

  def waiting_parts(
      self, pending_part: _PendingClusterPart
  ) -> set[_PendingClusterPart]:
    """Returns pending parts whose claimed group waits for `pending_part`.

    Resolves each state in `pending_part.waiting_states` to its owning pending
    cluster part and lazily drops stale states that no longer have claimants.
    """
    if not pending_part.waiting_states:
      return set()
    waiting: set[_PendingClusterPart] = set()
    stale: list[_ProcessGroupState] = []
    for state in pending_part.waiting_states:
      part = state.pending_part
      if part is None:
        stale.append(state)
        continue
      waiting.add(part)
    if stale:
      pending_part.waiting_states.difference_update(stale)
    return waiting

  def waiting_parts_of_rank(self, rank: int) -> set[_PendingClusterPart]:
    """Returns pending parts whose claimed group waits for `rank`."""
    waiting_parts: set[_PendingClusterPart] = set()
    for state in self._states_waiting_for_rank.get(rank, ()):
      if state.pending_part is not None:
        waiting_parts.add(state.pending_part)
    return waiting_parts


class _RejectedClusterPart:
  """A part of a cluster whose requests are rejected.

  A *rejected cluster part* is a set of rejected requests connected by overlaps.
  It is a part of a cluster (see the module docstring) and not the whole
  cluster, because other requests of the cluster may not have been submitted
  yet. The class keeps the claims of the rejected requests, not the requests.

  A rejected cluster part is *open* if some rank of a process group claimed in
  it has no response for one of the claimed collectives.

  A rejected cluster part is *closed* if it is not open.
  """

  def __init__(self) -> None:
    # Disjoint list of `[start, end)` intervals per process group.
    self._process_group_claim_intervals: dict[
        _ProcessGroupState, list[tuple[int, int]]
    ] = {}
    # Upper end of claimed collectives per process group that may still have
    # ranks without a response. Closed entries are pruned lazily in `is_open`.
    self._open_process_group_max_ends: dict[_ProcessGroupState, int] = {}

  @property
  def num_claimed_process_groups(self) -> int:
    """The number of process groups claimed by this part."""
    return len(self._process_group_claim_intervals)

  def add_claim(self, state: _ProcessGroupState, start: int, end: int) -> None:
    """Adds the collectives `[start, end)` of the process group of `state`.

    Overlapping and adjacent integer intervals are merged because every claim
    has `start < end`, so overlap with `[a, b)` or `[b, c)` is identical to
    overlap with `[a, c)`.
    """
    disjoint: list[tuple[int, int]] = []
    for other_start, other_end in self._process_group_claim_intervals.get(
        state, ()
    ):
      if other_end < start or end < other_start:
        disjoint.append((other_start, other_end))
      else:
        start, end = min(start, other_start), max(end, other_end)
    disjoint.append((start, end))
    self._process_group_claim_intervals[state] = disjoint
    if state.has_rank_without_response_before(end):
      open_end = self._open_process_group_max_ends.get(state)
      if open_end is None or end > open_end:
        self._open_process_group_max_ends[state] = end

  def is_open(self) -> bool:
    """Returns whether any rank lacks a response for a claimed collective."""
    while self._open_process_group_max_ends:
      state, end = self._open_process_group_max_ends.popitem()
      if state.has_rank_without_response_before(end):
        self._open_process_group_max_ends[state] = end
        return True
    return False

  def overlaps(
      self, process_group_claims: Collection[_ProcessGroupClaim]
  ) -> bool:
    """Returns whether one of `process_group_claims` overlaps this part."""
    for process_group_claim in process_group_claims:
      claim = process_group_claim.claim
      for start, end in self._process_group_claim_intervals.get(
          process_group_claim.state, ()
      ):
        if claim.start < end and start < claim.end:
          return True
    return False

  def ranks_without_response(self) -> Collection[int]:
    """Returns the ranks that keep the rejected cluster part open."""
    ranks: set[int] = set()
    for state, end in self._open_process_group_max_ends.items():
      ranks.update(state.ranks_without_response_before(end))
    return ranks

  def absorb(self, other: "_RejectedClusterPart") -> None:
    """Moves the claims of `other` into this part."""
    if other is self:
      return
    for state, intervals in other._process_group_claim_intervals.items():
      for start, end in intervals:
        self.add_claim(state, start, end)
    other._process_group_claim_intervals.clear()
    other._open_process_group_max_ends.clear()


class _RejectionHistory:
  """The rejected cluster parts that can keep a rank from being settled.

  A *previous part* of a rejected cluster part is the rejected cluster part of
  the previous rejected request of one of its ranks, if that rank was not
  settled when it was rejected again.

  The *chain of previous parts* of a rejected cluster part consists of its
  previous parts, their previous parts, and so on.

  The *lagging ranks* of a rank are the ranks that keep one of these rejected
  cluster parts open:
  * the rejected cluster part of its last rejected request
  * the rejected cluster parts in the chain of previous parts of that rejected
    cluster part

  A rank is *settled* if it has no lagging ranks.
  """

  def __init__(self) -> None:
    """Initializes the instance."""
    # The active (unabsorbed, unforgotten) rejected cluster parts.
    self._rejected_parts: set[_RejectedClusterPart] = set()
    # Union-find parent map (`absorbed -> absorbing`) used to resolve stale
    # references lazily instead of scanning all ranks and previous parts on
    # every absorption. Keys here are no longer in `_rejected_parts`. Following
    # these links finds the part that now owns an absorbed part's claims.
    self._absorbed_into: dict[_RejectedClusterPart, _RejectedClusterPart] = {}
    # Last rejected cluster part per rank. Updated lazily to avoid O(W) scans on
    # every absorption or forget.
    self._maybe_stale_last_rejected_part_per_rank: dict[
        int, _RejectedClusterPart
    ] = {}
    # Previous parts of each active rejected cluster part. Updated lazily to
    # avoid scanning all parts on every absorption or forget.
    self._maybe_stale_previous_parts: dict[
        _RejectedClusterPart, set[_RejectedClusterPart]
    ] = {}
    # Process groups where a rejection left at least one member behind, keyed by
    # member rank. May include groups whose members later caught up until all
    # rejected parts close.
    self._maybe_stale_rejected_groups_of_rank: dict[
        int, set[_ProcessGroupState]
    ] = collections.defaultdict(set)

  def record_rejection(self, request: _RequestWithProcessGroupClaims) -> None:
    """Records that `request` was rejected.

    Must be called before `advance_rank` of `request`, so that whether the
    rank is settled is decided without the response to `request`.
    """
    rank = request.rank
    last_part = self._last_rejected_part(rank)
    # Keep the rank's prior rejected part as a predecessor if still unsettled.
    previous_part = None
    if last_part is not None and not self.is_settled(rank):
      previous_part = last_part
    overlapped = [
        other
        for other in self._rejected_parts
        if other.overlaps(request.process_group_claims)
    ]
    if overlapped:
      rejected_part = self._absorb_overlapped(overlapped)
    else:
      rejected_part = _RejectedClusterPart()
      self._rejected_parts.add(rejected_part)
    for state, claim in request.process_group_claims:
      rejected_part.add_claim(state, claim.start, claim.end)
      # Record groups where `claim.end` increases `max_num_decided`, because
      # other members are now behind on them.
      if (
          claim.end <= state.max_num_decided
          or state in self._maybe_stale_rejected_groups_of_rank[rank]
      ):
        continue
      for member in state.process_group.ranks:
        self._maybe_stale_rejected_groups_of_rank[member].add(state)
    if previous_part is not None:
      self._maybe_stale_previous_parts.setdefault(rejected_part, set()).add(
          previous_part
      )
    self._maybe_stale_last_rejected_part_per_rank[rank] = rejected_part

  def _absorb_overlapped(
      self, overlapped: Sequence[_RejectedClusterPart]
  ) -> _RejectedClusterPart:
    """Absorbs `overlapped` parts into one part and returns it."""
    if len(overlapped) == 1:
      return overlapped[0]
    # Absorb smaller parts into the one with the most process groups to minimize
    # interval copying.
    target = max(overlapped, key=lambda part: part.num_claimed_process_groups)
    for other in overlapped:
      if other is not target:
        target.absorb(other)
        if other_prev := self._maybe_stale_previous_parts.pop(other, None):
          self._maybe_stale_previous_parts.setdefault(target, set()).update(
              other_prev
          )
        self._absorbed_into[other] = target
        self._rejected_parts.remove(other)
    return target

  def is_settled(self, rank: int) -> bool:
    """Returns whether `rank` is settled."""
    rejected_part = self._last_rejected_part(rank)
    return rejected_part is None or not self._has_lagging_ranks(rejected_part)

  def is_behind_any_rejection(self, rank: int) -> bool:
    """Returns whether `rank` is behind on any group with an open rejection."""
    states = self._maybe_stale_rejected_groups_of_rank.get(rank)
    if not states:
      return False
    return any(state.is_behind(rank) for state in states)

  def all_ranks_are_settled(self) -> bool:
    """Returns True only if every rank is settled."""
    # Note that a rejected cluster part without lagging ranks is kept until the
    # next call of `forget_rejected_parts_without_lagging_ranks`.
    return not self._rejected_parts

  def maybe_unsettled_ranks(self) -> Collection[int]:
    """Returns ranks that may still have lagging ranks."""
    stale = [
        rank
        for rank in self._maybe_stale_last_rejected_part_per_rank
        if self._last_rejected_part(rank) is None
    ]
    for rank in stale:
      del self._maybe_stale_last_rejected_part_per_rank[rank]
    return self._maybe_stale_last_rejected_part_per_rank.keys()

  def lagging_ranks(self, rank: int) -> Collection[int]:
    """Returns the ranks that keep `rank` from being settled."""
    rejected_part = self._last_rejected_part(rank)
    if rejected_part is None:
      return set()
    return self._lagging_ranks_of_rejected_part(rejected_part)

  def forget_rejected_parts_without_lagging_ranks(self) -> None:
    """Forgets the rejected cluster parts that keep no rank from being settled.

    These are the closed rejected cluster parts whose chain of previous parts is
    closed as well. A closed rejected cluster part stays closed for requests
    that keep the contract of `CollectiveHandshakeConsensus.submit`.
    """
    if not self._rejected_parts:
      return
    # TODO: b/553328238 - This is still quadratic in the number of kept rejected
    # cluster parts when a long chain of closed parts sits behind one open part.
    kept: set[_RejectedClusterPart] = set()
    for rejected_part in self._rejected_parts:
      if self._has_lagging_ranks(rejected_part):
        kept.add(rejected_part)
      else:
        self._maybe_stale_previous_parts.pop(rejected_part, None)
    self._rejected_parts = kept
    # Stale rank and union-find entries are cleared once all rejected parts
    # close. Stale rank entries are also pruned lazily on
    # `maybe_unsettled_ranks`.
    if not self._rejected_parts:
      self._maybe_stale_last_rejected_part_per_rank.clear()
      self._absorbed_into.clear()
      self._maybe_stale_rejected_groups_of_rank.clear()

  def _find_active_part(
      self, part: _RejectedClusterPart
  ) -> _RejectedClusterPart | None:
    """Returns the active root owning `part`'s claims, or `None` if forgotten."""
    while (parent := self._absorbed_into.get(part)) is not None:
      part = parent
    return part if part in self._rejected_parts else None

  def _has_lagging_ranks(self, rejected_part: _RejectedClusterPart) -> bool:
    """Returns whether `rejected_part` or a part of its chain is open."""
    tt_errors.internal_check(
        rejected_part in self._rejected_parts,
        "Unexpected inactive rejected cluster part during collective handshake."
        " Please file a bug at"
        " https://github.com/google-pytorch/torch_tpu/issues",
    )
    return any(
        member.is_open() for member in self._rejected_parts_chain(rejected_part)
    )

  def _last_rejected_part(self, rank: int) -> _RejectedClusterPart | None:
    """Returns `rank`'s resolved part if in `_rejected_parts`, else `None`."""
    entry = self._maybe_stale_last_rejected_part_per_rank.get(rank)
    return None if entry is None else self._find_active_part(entry)

  def _update_previous_parts(
      self, part: _RejectedClusterPart
  ) -> Collection[_RejectedClusterPart]:
    """Updates `part`'s previous parts to active, unabsorbed parts."""
    previous_parts = self._maybe_stale_previous_parts.get(part)
    if not previous_parts:
      return ()
    stale: list[_RejectedClusterPart] = []
    replacements: list[_RejectedClusterPart] = []
    for previous_part in previous_parts:
      active = self._find_active_part(previous_part)
      if active is previous_part and active is not part:
        continue
      stale.append(previous_part)
      # Drop forgotten parts (`active is None`) and self-references created
      # when `part` absorbs one of its own previous parts.
      if active is not None and active is not part:
        replacements.append(active)
    if stale:
      previous_parts.difference_update(stale)
      previous_parts.update(replacements)
      if not previous_parts:
        del self._maybe_stale_previous_parts[part]
    return previous_parts

  def _rejected_parts_chain(
      self, rejected_part: _RejectedClusterPart
  ) -> Iterator[_RejectedClusterPart]:
    """Yields `rejected_part` and its active previous parts."""
    visited: set[_RejectedClusterPart] = set()
    stack = [rejected_part]
    while stack:
      member = stack.pop()
      if member in visited:
        continue
      visited.add(member)
      yield member
      # A forgotten part and its chain are closed for good, so they are dropped.
      stack.extend(self._update_previous_parts(member))

  def _lagging_ranks_of_rejected_part(
      self, rejected_part: _RejectedClusterPart
  ) -> Collection[int]:
    """Returns the ranks that keep `rejected_part` or its chain open.

    Args:
      rejected_part: A rejected cluster part. Its chain is its chain of previous
        parts.
    """
    lagging_ranks: set[int] = set()
    for member in self._rejected_parts_chain(rejected_part):
      lagging_ranks.update(member.ranks_without_response())
    return lagging_ranks


def _nodes_on_cycles(
    successors: Mapping[_NodeT, Collection[_NodeT]],
) -> Collection[_NodeT]:
  """Returns the nodes that reach themselves.

  Args:
    successors: The successors of every node of the graph. Every successor must
      be a key.

  Returns:
    The nodes that are on a cycle, self-loops included.
  """
  on_cycles = []
  for node in successors:
    reached: set[_NodeT] = set()
    stack = list(successors[node])
    while stack:
      successor = stack.pop()
      if successor not in reached:
        reached.add(successor)
        stack.extend(successors[successor])
    if node in reached:
      on_cycles.append(node)
  return on_cycles


def _mismatch_rule_applies(request: _RequestWithProcessGroupClaims) -> bool:
  """Returns whether R1 Mismatch applies to `request`.

  R1 Mismatch: reject a request if one of these holds for a process group it
  claims:
  * the pending request of another rank claims different collectives of that
    process group
  * the pending request of another rank claims collectives of that process
    group with a different fingerprint
  * another rank already has a response for the first collective that the
    request claims on that process group

  The request can then no longer match the requests of the other ranks.

  Args:
    request: A request, pending or not.
  """
  for process_group_claim in request.process_group_claims:
    if process_group_claim.state.mismatch_rule_applies(
        process_group_claim.claim
    ):
      return True
  return False


def _agreement_rule_applies(
    pending_part: _PendingClusterPart, rejections: _RejectionHistory
) -> bool:
  """Returns whether R2 Agreement applies to `pending_part`.

  R2 Agreement: accept the requests of a pending cluster part K if both of
  these hold:
  * for any request R in K, any process group PG that R claims, and any rank r
    of PG, rank r has a request in K that claims PG (the requests in K that
    claim PG claim the same collectives of PG with the same fingerprint, or R1
    would have rejected them)
  * every rank of K is settled, as defined in `_RejectionHistory`

  Args:
    pending_part: A pending cluster part.
    rejections: The history of the rejected requests.
  """
  return pending_part.is_complete() and all(
      rejections.is_settled(rank) for rank in pending_part.ranks
  )


def _awaited_pending_parts_via_lagging_ranks(
    rank: int,
    pending_part_of_rank: Mapping[int, _PendingClusterPart],
    rejections: _RejectionHistory,
) -> set[_PendingClusterPart]:
  """Returns pending parts awaited from `rank` via R3 points 2 and 3.

  Direct missing-claim waits (R3 point 1) are tracked in `waiting_states`. We
  compute R3 points 2 and 3 here.
  """
  awaited_pending_parts: set[_PendingClusterPart] = set()
  visited: set[int] = {rank} if rank not in pending_part_of_rank else set()
  stack = list(rejections.lagging_ranks(rank))
  while stack:
    lagging = stack.pop()
    if lagging in visited:
      continue
    visited.add(lagging)
    if lagging in pending_part_of_rank:
      # R3 point 2 (or endpoint reached via R3 point 3).
      awaited_pending_parts.add(pending_part_of_rank[lagging])
    else:
      # R3 point 3: follow lagging ranks of a non-pending rank.
      stack.extend(rejections.lagging_ranks(lagging))
  return awaited_pending_parts


def _missing_claim_wait_predecessors(
    pending: _PendingRequests,
) -> Mapping[_PendingClusterPart, Collection[_PendingClusterPart]]:
  """Returns reversed wait-for edges reachable from `latest_pending_part`.

  When no pending rank is behind on any process group, waits between pending
  cluster parts come only from missing claims (R3 point 1).

  Returns `{}` if there is no cycle.
  """
  # No pending cluster part was deadlocked when the previous `submit` returned,
  # so any cycle now must include `latest_pending_part`.
  latest = pending.latest_pending_part
  if latest is None or not latest.waiting_states:
    return {}
  predecessors: dict[_PendingClusterPart, set[_PendingClusterPart]] = {}
  stack = [latest]
  latest_reached = False
  while stack:
    part = stack.pop()
    if part in predecessors:
      continue
    waiting = pending.waiting_parts(part)
    predecessors[part] = waiting
    for other in waiting:
      if other is latest:
        latest_reached = True
      elif other not in predecessors:
        stack.append(other)
  if not latest_reached:
    return {}
  return predecessors


def _full_wait_predecessors(
    pending: _PendingRequests,
    rejections: _RejectionHistory,
) -> Mapping[_PendingClusterPart, Collection[_PendingClusterPart]]:
  """Returns the full reversed wait-for graph including lagging-rank edges."""
  pending_part_of_rank = pending.pending_part_of_rank
  # Direct missing-claim wait edges from R3 point 1.
  predecessors = {
      part: pending.waiting_parts(part) for part in pending.pending_parts()
  }
  for rank in rejections.maybe_unsettled_ranks():
    pending_part = pending_part_of_rank.get(rank)
    if pending_part is not None:
      # R3 point 2 (+ R3 point 3) for a pending unsettled rank.
      sources: Collection[_PendingClusterPart] = (pending_part,)
    else:
      # R3 point 1 (+ R3 point 3) for a non-pending unsettled rank.
      sources = pending.waiting_parts_of_rank(rank)
      # `rank` was rejected earlier, so it may belong to no currently claimed
      # process group (e.g. if the current request claimed a different process
      # group).
      if not sources:
        continue
    for target in _awaited_pending_parts_via_lagging_ranks(
        rank, pending_part_of_rank, rejections
    ):
      predecessors[target].update(sources)
  return predecessors


def _deadlock_rule_applies_to(
    pending: _PendingRequests,
    rejections: _RejectionHistory,
    has_pending_rank_behind: bool,
) -> Collection[_PendingClusterPart]:
  """Returns the pending cluster parts that R3 Deadlock applies to.

  R3 Deadlock: reject the requests of the pending cluster parts that are
  deadlocked.

  A pending cluster part *waits for* a rank r if one of these holds:
  1. r still has to claim one of the process groups of the pending cluster part
  2. r is a lagging rank (see `_RejectionHistory`) of a rank r' of the pending
     cluster part
  3. r is a lagging rank of a rank r' that the pending cluster part waits for
     and that has no pending request

  A pending cluster part *waits for* a pending cluster part, which can be
  itself, if it waits for a rank whose pending request is in that pending
  cluster part.

  A pending cluster part is *deadlocked* if it waits for itself, directly or
  through other pending cluster parts. R2 can never apply to a deadlocked
  pending cluster part, so we need this rule.

  Args:
    pending: The pending requests and the pending cluster parts they form.
    rejections: The history of the rejected requests.
    has_pending_rank_behind: Whether any pending rank is behind on some process
      group.
  """
  if has_pending_rank_behind:
    predecessors = _full_wait_predecessors(pending, rejections)
  else:
    predecessors = _missing_claim_wait_predecessors(pending)
  return _nodes_on_cycles(predecessors)


class CollectiveHandshakeConsensus:
  """Decides which compiled graphs of a distributed program are fused.

  The responses are computed as the requests arrive, by applying three rules
  until no other rules apply:
  * R1 Mismatch rejects requests (see `_mismatch_rule_applies`)
  * R2 Agreement accepts requests (see `_agreement_rule_applies`)
  * R3 Deadlock rejects requests (see `_deadlock_rule_applies_to`)

  Guarantee: if all requests keep the contract of `submit`, the requests of a
  cluster are accepted if and only if they all have the same fingerprint and
  the cluster is not on a cycle of the precedes relation. The module docstring
  defines cluster and precedes.

  Instances are not thread-safe.

  Example:
    consensus = CollectiveHandshakeConsensus()
    consensus.submit(request_of_rank_0)  # {}
    consensus.submit(request_of_rank_1)  # Same graph on the group {0, 1}.
    # {0: CollectiveHandshakeResponse(success=True),
    #  1: CollectiveHandshakeResponse(success=True)}
  """

  def __init__(self) -> None:
    """Initializes the instance."""
    # The state of every process group ever claimed.
    self._states: dict[ProcessGroupId, _ProcessGroupState] = {}
    self._pending = _PendingRequests()
    self._rejections = _RejectionHistory()
    self._pending_ranks_behind_on_some_group: set[int] = set()

  def submit(
      self, request: CollectiveHandshakeRequest
  ) -> Mapping[int, CollectiveHandshakeResponse]:
    """Submits a request and returns the responses it enables.

    Contract:
      * a rank has at most one pending request
      * on every process group, the requests of a rank continue where its
        previous request on that group ended

    Args:
      request: The request of a rank that has no pending request. The rank has
        to be a member of the process groups it claims collectives of.

    Returns:
      The responses that can be given now, by rank, for this and for earlier
      requests. A request gets at most one response.

    Raises:
      ValueError: If the rank of the request has a pending request. In debug
        mode (`handshake_messages.is_torch_tpu_debug_mode`), also if the request
        does not continue the previous request of its rank on a process group,
        or if its rank is not a member of a process group it claims. The
        request is then ignored.
    """
    self._validate(request)
    request_with_claims = self._with_process_group_claims(request)
    # R1 is checked before the request becomes pending. A pending request that
    # R1 applies to would break R2. This is because R2 assumes that the pending
    # requests on a process group all make the same claim.
    if _mismatch_rule_applies(request_with_claims):
      responses = {request.rank: self._reject(request_with_claims)}
      # The arriving request got a rejection. R1 may now apply to the pending
      # cluster parts that claim the same process groups as the arriving one.
      # Skip the call on the fast path when nothing is pending.
      if self._pending.pending_part_of_rank:
        responses.update(self._apply_mismatch_rule(request_with_claims))
      responses.update(self._apply_rules(self._pending.complete_pending_parts))
    else:
      self._pending.add_request_and_claimant(request_with_claims)
      if self._rejections.is_behind_any_rejection(request.rank):
        self._pending_ranks_behind_on_some_group.add(request.rank)
      # No rank got a response yet, so only `latest_pending_part` can newly
      # satisfy R2 on the first pass.
      latest = self._pending.latest_pending_part
      latest_complete = (
          (latest,) if latest is not None and latest.is_complete() else ()
      )
      responses = self._apply_rules(latest_complete)
    # Keeps the history from growing with every rejected request.
    self._rejections.forget_rejected_parts_without_lagging_ranks()
    return responses

  def _validate(self, request: CollectiveHandshakeRequest) -> None:
    """Raises ValueError if `request` is not valid (see `submit`)."""
    rank = request.rank
    if self._pending.has_request_of(rank):
      raise ValueError(f"rank {rank} already has a pending request.")
    if not handshake_messages.is_torch_tpu_debug_mode():
      return
    for process_group, count in request.pg_collective_counts.items():
      if not count.num_collectives_in_graph:
        continue
      if rank not in process_group:
        raise ValueError(
            f"rank {rank} claims collectives of {process_group!r}, which it is"
            " not a member of."
        )
      state = self._states.get(process_group)
      decided = 0 if state is None else state.num_decided(rank)
      start = count.collective_count_before
      if start != decided:
        raise ValueError(
            f"rank {rank} claims collectives of {process_group!r} from"
            f" {start}, but its earlier requests end at {decided}."
        )

  def _with_process_group_claims(
      self, request: CollectiveHandshakeRequest
  ) -> _RequestWithProcessGroupClaims:
    """Returns `request` together with its claims.

    The state of a process group is created when the group is first claimed.
    """
    process_group_claims = []
    executable_unique_identifier = request.executable_unique_identifier
    states = self._states
    for process_group, count in request.pg_collective_counts.items():
      if not count.num_collectives_in_graph:
        continue
      state = states.get(process_group)
      if state is None:
        state = states[process_group] = _ProcessGroupState(process_group)
      process_group_claims.append(
          _ProcessGroupClaim(
              state,
              _ExpectedHandshakeClaim(
                  count.collective_count_before,
                  count.collective_count_after,
                  executable_unique_identifier,
              ),
          )
      )
    return _RequestWithProcessGroupClaims(request, process_group_claims)

  def _apply_rules(
      self, agreement_candidates: Collection[_PendingClusterPart]
  ) -> dict[int, CollectiveHandshakeResponse]:
    """Applies R2 and R3 to the pending requests until neither applies.

    Args:
      agreement_candidates: Complete pending cluster parts to test for R2 on the
        first pass. Subsequent passes test all complete pending parts`.

    Returns:
      The responses to the requests that are no longer pending, by rank.
    """
    responses: dict[int, CollectiveHandshakeResponse] = {}
    # The rules are applied in a loop, because a response can make a rule apply
    # to other pending requests:
    # * any response can settle the ranks that they wait for (R2)
    # * any response can leave them waiting for each other (R3)
    while self._pending.pending_part_of_rank:
      # `or` is evaluated lazily, so only the first rule that applies gives
      # responses in this iteration. R2 never applies to a pending cluster part
      # that R3 applies to.
      new_responses = (
          self._apply_agreement_rule(agreement_candidates)
          or self._apply_deadlock_rule()
      )
      if not new_responses:
        # No rule applies in this iteration, so nothing changes before the
        # next `submit`.
        break
      responses.update(new_responses)
      # Responses from this pass can settle earlier waiting complete parts.
      agreement_candidates = self._pending.complete_pending_parts
    return responses

  def _apply_mismatch_rule(
      self, rejected: _RequestWithProcessGroupClaims
  ) -> dict[int, CollectiveHandshakeResponse]:
    """Applies R1 Mismatch to the pending requests after `rejected` arrived.

    R1 can newly apply only to the claimants of the process groups that
    `rejected` claims, because only their ranks got a response.

    The rejection of a pending request makes R1 apply to the requests that it
    overlaps, and so on, to all requests of its pending cluster part. So a
    pending cluster part is rejected as a whole.

    Returns:
      The responses to the rejected requests, by rank.
    """
    responses: dict[int, CollectiveHandshakeResponse] = {}
    for process_group_claim in rejected.process_group_claims:
      state = process_group_claim.state
      pending_part = state.pending_part
      if pending_part is None or not state.mismatch_rule_applies_to_claimants():
        continue
      # Removing `pending_part` clears `state.pending_part` on all its claimed
      # groups, so a part is rejected at most once.
      self._pending.remove_pending_part(pending_part)
      for request in pending_part.requests:
        responses[request.rank] = self._reject(request)
    return responses

  def _apply_agreement_rule(
      self, candidates: Collection[_PendingClusterPart]
  ) -> dict[int, CollectiveHandshakeResponse]:
    """Applies R2 Agreement to the complete pending parts in `candidates`.

    Returns:
      The responses to the accepted requests, by rank.
    """
    if not candidates:
      return {}
    if self._rejections.all_ranks_are_settled():
      in_agreement = list(candidates)
    else:
      in_agreement = [
          pending_part
          for pending_part in candidates
          if _agreement_rule_applies(pending_part, self._rejections)
      ]
    responses: dict[int, CollectiveHandshakeResponse] = {}
    for pending_part in in_agreement:
      self._pending.remove_pending_part(pending_part)
      for request in pending_part.requests:
        responses[request.rank] = self._accept(request)
    return responses

  def _apply_deadlock_rule(self) -> dict[int, CollectiveHandshakeResponse]:
    """Applies R3 Deadlock to the pending cluster parts.

    Returns:
      The responses to the rejected requests, by rank.
    """
    deadlocked = _deadlock_rule_applies_to(
        self._pending,
        self._rejections,
        has_pending_rank_behind=bool(self._pending_ranks_behind_on_some_group),
    )
    responses: dict[int, CollectiveHandshakeResponse] = {}
    for pending_part in deadlocked:
      self._pending.remove_pending_part(pending_part)
      for request in pending_part.requests:
        responses[request.rank] = self._reject(request)
    return responses

  def _accept(
      self, request: _RequestWithProcessGroupClaims
  ) -> CollectiveHandshakeResponse:
    """Accepts `request` and returns its response."""
    self._pending_ranks_behind_on_some_group.discard(request.rank)
    request.advance_rank()
    return _ACCEPTED_RESPONSE

  def _mark_pending_members_behind(
      self, request: _RequestWithProcessGroupClaims
  ) -> None:
    """Marks pending group members that fall behind when `request` rejects."""
    if not self._pending.has_pending_requests():
      return
    for state, claim in request.process_group_claims:
      if claim.end <= state.max_num_decided:
        continue
      for rank in state.process_group.ranks:
        if self._pending.has_request_of(rank):
          self._pending_ranks_behind_on_some_group.add(rank)

  def _reject(
      self, request: _RequestWithProcessGroupClaims
  ) -> CollectiveHandshakeResponse:
    """Rejects `request` and returns its response."""
    self._pending_ranks_behind_on_some_group.discard(request.rank)
    self._rejections.record_rejection(request)
    # Must run before `advance_rank()` so we can compare `claim.end` against
    # the previous `max_num_decided`. Only groups where `max_num_decided`
    # increases can make a pending member newly behind.
    self._mark_pending_members_behind(request)
    request.advance_rank()
    return _REJECTED_RESPONSE
