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

"""Model checking of Pallas kernel schedules with difference logic.

Every extracted event gets an integer timestamp. Program order, DMA causality
(start < read done <= write done), and counting-semaphore semantics (a wait
completes only after enough signals, including progressive byte arrival on DMA
semaphores) become difference and pseudo-Boolean constraints over those
timestamps. The checker then asks the Z3 SMT solver (`z3`):

* whether any complete schedule exists at all; if not, some wait can never be
  satisfied and the kernel deadlocks, and
* for each pair of conflicting accesses to overlapping memory, whether some
  schedule lets them overlap in time; if so, it reports a data race with a
  concrete counterexample schedule.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence, Set as AbstractSet
import dataclasses
import importlib
import importlib.util
import itertools
import math
from typing import Any, TYPE_CHECKING

from torch_tpu._internal.pallas.verify import findings
from torch_tpu._internal.pallas.verify import jaxpr_model


if TYPE_CHECKING:
  import z3
else:
  z3 = (
      importlib.import_module("z3")
      if importlib.util.find_spec("z3") is not None
      else None
  )

_PHASE = findings.Phase.MODEL_CHECK
_Category = findings.FindingCategory
# Memory spaces shared by all cores of a chip; VMEM and SMEM are per core.
_SHARED_MEMORY_SPACES = frozenset({"hbm", "vmem_shared"})
# Cap on conflicting access pairs checked by the solver per kernel model.
_MAX_RACE_CANDIDATES = 2048
# Default time budget per Z3 solver query.
DEFAULT_SOLVER_TIMEOUT_SECONDS = 5.0
# Signed 32-bit bounds for Z3's `PbGe` C API (`Z3_mk_pbge` takes `int`).
_CINT_MIN = -(1 << 31)
_CINT_MAX = (1 << 31) - 1


@dataclasses.dataclass(frozen=True)
class ModelCheckConfig:
  """Bounds and target configuration for kernel model extraction and solving.

  Attributes:
    max_unrolled_iterations: Bound on unrolled grid points, loop iterations, and
      scan steps per kernel.
    solver_timeout_seconds: Time budget for each solver query (`0` disables Z3
      solving).
    tpu_version: Target TPU generation used for generation-specific hardware and
      DMA done-count rules and when synthesizing a compile-only abstract mesh.
  """

  max_unrolled_iterations: int = jaxpr_model.DEFAULT_MAX_UNROLLED_ITERATIONS
  solver_timeout_seconds: float = DEFAULT_SOLVER_TIMEOUT_SECONDS
  tpu_version: findings.TpuVersion | None = None


@dataclasses.dataclass(frozen=True)
class _TimePoint:
  """A schedule timestamp: an actor event or a DMA completion."""

  key: str
  actor: jaxpr_model.ActorKey | None = None
  position: int = -1
  # For DMA completions: the actor and program position of the DMA start.
  started_by: tuple[jaxpr_model.ActorKey, int] | None = None
  # For DMA completions: earliest (actor, position) wait per actor that
  # unconditionally awaits this completion.
  completed_by: tuple[tuple[jaxpr_model.ActorKey, int], ...] = ()


def _static_order(a: _TimePoint, b: _TimePoint) -> int:
  """Returns -1 if `a` always precedes `b`, 1 if it always follows, else 0."""
  if a.key == b.key:
    return 0
  if a.actor is not None and a.actor == b.actor:
    return -1 if a.position < b.position else 1
  if a.started_by is not None and b.actor is not None:
    actor, start = a.started_by
    if actor == b.actor and b.position <= start:
      return 1  # b <= DMA start < completion a.
  if b.started_by is not None and a.actor is not None:
    actor, start = b.started_by
    if actor == a.actor and a.position <= start:
      return -1
  for actor, end in a.completed_by:
    if b.actor == actor and end < b.position:
      return -1  # a < wait < b.
    if (
        b.started_by is not None
        and b.started_by[0] == actor
        and end < b.started_by[1]
    ):
      return -1  # a < wait < b_start < b.
  for actor, end in b.completed_by:
    if a.actor == actor and end < a.position:
      return 1  # b < wait < a.
    if (
        a.started_by is not None
        and a.started_by[0] == actor
        and end < a.started_by[1]
    ):
      return 1  # b < wait < a_start < a.
  return 0


@dataclasses.dataclass(frozen=True)
class _Signal:
  point: _TimePoint
  sem: jaxpr_model.SemaphoreKey
  amount: int
  source_location: str | None
  dma_start_point: _TimePoint | None = None


@dataclasses.dataclass(frozen=True)
class _Wait:
  point: _TimePoint
  sem: jaxpr_model.SemaphoreKey
  amount: int
  _: dataclasses.KW_ONLY
  decrement: bool
  source_location: str | None


@dataclasses.dataclass(frozen=True)
class _Access:
  """A memory access that is in flight during `[start, end]`."""

  start: _TimePoint
  end: _TimePoint
  actor: jaxpr_model.ActorKey
  buffer: jaxpr_model.BufferKey
  region: jaxpr_model.HyperRectSlice
  _: dataclasses.KW_ONLY
  is_write: bool
  dma: jaxpr_model.DmaStartEvent | None
  detail: str
  source_location: str | None
  speculative: bool = False


@dataclasses.dataclass(frozen=True)
class _RaceCandidate:
  """A pair of potentially conflicting memory accesses encoded in Z3."""

  first: _Access
  second: _Access
  exact_overlap: bool
  buf_name: str
  category: findings.FindingCategory
  bucket_key: tuple[Any, ...]
  lit: z3.BoolRef


@dataclasses.dataclass(frozen=True)
class _TraceEntry:
  point: _TimePoint
  device_id: int
  core_id: int
  actor: str
  operation: str
  detail: str
  source_location: str | None


@dataclasses.dataclass
class _Schedule:
  """Synchronization structure of one kernel model."""

  signals: dict[jaxpr_model.SemaphoreKey, list[_Signal]]
  waits: dict[jaxpr_model.SemaphoreKey, list[_Wait]]
  accesses: list[_Access]
  trace: list[_TraceEntry]

  def add_trace(
      self,
      point: _TimePoint,
      actor: jaxpr_model.ActorKey,
      operation: str,
      detail: str,
      source_location: str | None,
  ) -> None:
    self.trace.append(
        _TraceEntry(
            point,
            actor.device_id,
            actor.core_id,
            actor.short_str(),
            operation,
            detail,
            source_location,
        )
    )


def _buffer_str(buf: jaxpr_model.BufferKey) -> str:
  return f"{buf.memory_space}:{buf.buffer_id}"


def _collect_schedule(
    model: jaxpr_model.KernelVerificationModel,
) -> _Schedule:
  """Turns the extracted events into time points, waits, and accesses."""
  positions: dict[int, tuple[jaxpr_model.ActorKey, int]] = {}
  for actor, event_ids in model.actor_event_orders.items():
    for pos, event_id in enumerate(event_ids):
      positions[event_id] = (actor, pos)

  def point(event_id: int) -> _TimePoint:
    actor, pos = positions[event_id]
    return _TimePoint(f"ev_{event_id}", actor, pos)

  sched = _Schedule({}, {}, [], [])
  for mem in model.memory_events:
    p = point(mem.event_id)
    if mem.is_implicit_pipeline:
      op = "pipeline_store" if mem.is_write else "pipeline_load"
    else:
      op = "vpu_store" if mem.is_write else "vpu_load"
    detail = (
        f"{'write' if mem.is_write else 'read'} {_buffer_str(mem.buffer)}"
        f"{mem.region}"
    )
    sched.accesses.append(
        _Access(
            p,
            p,
            mem.actor,
            mem.buffer,
            mem.region,
            is_write=mem.is_write,
            dma=None,
            detail=detail,
            source_location=mem.source_location,
            speculative=mem.speculative,
        )
    )
    sched.add_trace(p, mem.actor, op, detail, mem.source_location)

  for dma in model.dma_starts:
    _collect_dma(dma, point(dma.event_id), sched)

  for dwait in model.dma_waits:
    p = point(dwait.event_id)
    sched.waits.setdefault(dwait.sem, []).append(
        _Wait(
            p,
            dwait.sem,
            dwait.byte_count,
            decrement=True,
            source_location=dwait.source_location,
        )
    )
    op = "dma_wait_send" if dwait.is_wait_send else "dma_wait"
    detail = f"wait {dwait.sem.short_str()} (-{dwait.byte_count}B)"
    sched.add_trace(p, dwait.actor, op, detail, dwait.source_location)

  for sig in model.sem_signals:
    p = point(sig.event_id)
    sched.signals.setdefault(sig.target_sem, []).append(
        _Signal(p, sig.target_sem, sig.amount, sig.source_location)
    )
    detail = f"signal {sig.target_sem.short_str()} (+{sig.amount})"
    sched.add_trace(p, sig.actor, "sem_signal", detail, sig.source_location)

  for swait in model.sem_waits:
    p = point(swait.event_id)
    sched.waits.setdefault(swait.sem, []).append(
        _Wait(
            p,
            swait.sem,
            swait.amount,
            decrement=swait.decrement,
            source_location=swait.source_location,
        )
    )
    sign = "-" if swait.decrement else ">="
    detail = f"wait {swait.sem.short_str()} ({sign}{swait.amount})"
    sched.add_trace(p, swait.actor, "sem_wait", detail, swait.source_location)
  _propagate_forced_completions(model, sched)
  return sched


def _propagate_forced_completions(
    model: jaxpr_model.KernelVerificationModel,
    sched: _Schedule,
) -> None:
  """Attaches `completed_by` to DMA completion points with forced waits."""
  completed_by: dict[str, dict[jaxpr_model.ActorKey, int]] = {}
  single_actor = len(model.actor_event_orders) <= 1

  def _record_bound(key: str, actor: jaxpr_model.ActorKey, pos: int) -> None:
    per_actor = completed_by.setdefault(key, {})
    prev = per_actor.get(actor)
    if prev is None or pos < prev:
      per_actor[actor] = pos

  for sem, waits in sched.waits.items():
    complete_signals = (
        model.sync_reliable
        and not model.unwalked_sync
        and sem not in model.truncated_sem_keys
    )
    if not complete_signals and not single_actor:
      continue
    if any(not w.decrement or w.point.actor is None for w in waits):
      continue
    if any(
        _static_order(w1.point, w2.point) == 0
        for w1, w2 in itertools.combinations(waits, 2)
    ):
      continue
    signals = sched.signals.get(sem, [])
    ordered_waits = sorted(waits, key=lambda w: w.point.position)
    rhs = 0
    for wait in ordered_waits:
      rhs += wait.amount
      possible = [
          sig
          for sig in signals
          if sig.amount > 0 and _static_order(sig.point, wait.point) <= 0
      ]
      if not complete_signals and not all(
          _static_order(sig.point, wait.point) < 0
          or (
              sig.dma_start_point is not None
              and _static_order(sig.dma_start_point, wait.point) < 0
          )
          for sig in possible
      ):
        break
      total_possible = sum(sig.amount for sig in possible)
      if total_possible < rhs:
        break
      if total_possible == rhs and wait.point.actor is not None:
        wait_actor = wait.point.actor
        wait_pos = wait.point.position
        for sig in possible:
          if sig.point.actor is None:
            _record_bound(sig.point.key, wait_actor, wait_pos)
            if sig.point.key.startswith("dma_w_"):
              r_key = "dma_r_" + sig.point.key.removeprefix("dma_w_")
              _record_bound(r_key, wait_actor, wait_pos)
  if not completed_by:
    return

  def _with_bound(pt: _TimePoint) -> _TimePoint:
    per_actor = completed_by.get(pt.key)
    if not per_actor:
      return pt
    merged = dict(pt.completed_by)
    for actor, pos in per_actor.items():
      if actor not in merged or pos < merged[actor]:
        merged[actor] = pos
    return dataclasses.replace(pt, completed_by=tuple(merged.items()))

  for s_list in sched.signals.values():
    for idx, sig in enumerate(s_list):
      if sig.point.key in completed_by:
        s_list[idx] = dataclasses.replace(sig, point=_with_bound(sig.point))
  for idx, acc in enumerate(sched.accesses):
    if acc.end.key in completed_by:
      sched.accesses[idx] = dataclasses.replace(acc, end=_with_bound(acc.end))
  for idx, entry in enumerate(sched.trace):
    if entry.point.key in completed_by:
      sched.trace[idx] = dataclasses.replace(
          entry, point=_with_bound(entry.point)
      )


def _collect_dma(
    dma: jaxpr_model.DmaStartEvent, start: _TimePoint, sched: _Schedule
) -> None:
  """Adds the time points, accesses, and signals of one DMA."""
  started_by = (dma.actor, start.position)
  read_done = _TimePoint(f"dma_r_{dma.dma_id}", started_by=started_by)
  write_done = _TimePoint(f"dma_w_{dma.dma_id}", started_by=started_by)
  kind = "rdma" if dma.is_remote else "dma"
  engine = f"{kind}#{dma.dma_id}"
  src, dst = dma.src_buffer, dma.dst_buffer
  sched.add_trace(
      start,
      dma.actor,
      f"{kind}_start",
      f"launch {engine} dev{src.device_id}:{src.buffer_id}{dma.src_region}"
      f" -> dev{dst.device_id}:{dst.buffer_id}{dma.dst_region}"
      f" ({dma.byte_count}B)",
      dma.source_location,
  )
  done = f"complete write dev{dst.device_id}:{dst.buffer_id}{dma.dst_region}"
  if dma.dst_sem is not None:
    if dma.dst_sem.sem_type == "regular":
      done += f" & signal {dma.dst_sem.short_str()} (+1)"
      sig_amount = 1
    else:
      done += f" & signal {dma.dst_sem.short_str()} (+{dma.byte_count}B)"
      sig_amount = dma.byte_count
    sched.signals.setdefault(dma.dst_sem, []).append(
        _Signal(
            write_done,
            dma.dst_sem,
            sig_amount,
            dma.source_location,
            dma_start_point=start,
        )
    )
  sched.trace.append(
      _TraceEntry(
          write_done,
          dst.device_id,
          dst.core_id,
          engine,
          f"{kind}_write_done",
          done,
          dma.source_location,
      )
  )
  if dma.src_sem is not None:
    if dma.src_sem.sem_type == "regular":
      src_sig_str = "+1"
      src_sig_amount = 1
    else:
      src_sig_str = f"+{dma.byte_count}B"
      src_sig_amount = dma.byte_count
    sched.trace.append(
        _TraceEntry(
            read_done,
            src.device_id,
            src.core_id,
            engine,
            f"{kind}_read_done",
            f"finish reading & signal {dma.src_sem.short_str()}"
            f" ({src_sig_str})",
            dma.source_location,
        )
    )
    sched.signals.setdefault(dma.src_sem, []).append(
        _Signal(
            read_done,
            dma.src_sem,
            src_sig_amount,
            dma.source_location,
            dma_start_point=start,
        )
    )
  sched.accesses.append(
      _Access(
          start,
          read_done,
          dma.actor,
          src,
          dma.src_region,
          is_write=False,
          dma=dma,
          detail=f"{engine} reading {src.buffer_id}{dma.src_region}",
          source_location=dma.source_location,
      )
  )
  sched.accesses.append(
      _Access(
          start,
          write_done,
          dma.actor,
          dst,
          dma.dst_region,
          is_write=True,
          dma=dma,
          detail=(
              f"{engine} (from dev{dma.actor.device_id}) writing"
              f" {dst.buffer_id}{dma.dst_region}"
          ),
          source_location=dma.source_location,
      )
  )


def _finding(
    category: findings.FindingCategory,
    message: str,
    op_name: str,
    *,
    severity: findings.Severity = findings.Severity.ERROR,
    source_location: str | None = None,
    counterexample: Sequence[findings.CounterexampleStep] = (),
) -> findings.VerificationFinding:
  return findings.VerificationFinding(
      category=category,
      severity=severity,
      phase=_PHASE,
      message=message,
      op_name=op_name,
      source_location=source_location,
      counterexample=tuple(counterexample),
  )


def _check_conservation(
    sched: _Schedule,
    op_name: str,
    skipped: Collection[jaxpr_model.SemaphoreKey] = (),
) -> tuple[list[findings.VerificationFinding], bool]:
  """Compares total signals and waits per semaphore.

  Args:
    sched: The schedule.
    op_name: Name of the op in findings.
    skipped: Semaphores whose operations are only partly modeled.

  Returns:
    The findings, and whether a deadlock was proven.
  """
  detected: list[findings.VerificationFinding] = []
  reported: set[tuple[Any, ...]] = set()
  deadlock = False
  for sem in sorted(
      (set(sched.signals) | set(sched.waits)) - set(skipped),
      key=lambda k: (
          k.device_id,
          k.core_id,
          k.sem_id,
          k.sem_index,
          k.parallel_coords,
      ),
  ):
    sigs = sched.signals.get(sem, [])
    waits = sched.waits.get(sem, [])
    total_sig = sum(s.amount for s in sigs)
    total_dec = sum(w.amount for w in waits if w.decrement)
    needed = max([total_dec] + [w.amount for w in waits])
    if total_sig < needed:
      deadlock = True
      category = _Category.SEMAPHORE_DEADLOCK
      message = (
          f"semaphore {sem.short_str()} deadlocks: waits require {needed}"
          f" signal(s)/bytes in total, but only {total_sig} are ever issued"
      )
      loc = waits[0].source_location if waits else None
    elif total_sig > total_dec:
      category = _Category.SEMAPHORE_NONZERO_EXIT
      message = (
          f"semaphore {sem.short_str()} exits the kernel with value"
          f" +{total_sig - total_dec} (signaled {total_sig}, waited"
          f" {total_dec}); TPU semaphores must return to 0 before the kernel"
          " exits"
      )
      loc = sigs[0].source_location if sigs else None
    else:
      continue
    key = (category, sem.sem_type, sem.sem_id, sem.sem_index)
    if key not in reported:
      reported.add(key)
      detected.append(_finding(category, message, op_name, source_location=loc))
  return detected, deadlock


class _Encoder:
  """Builds the difference-logic model of a schedule."""

  def __init__(self) -> None:
    # Dedicated context per solve so concurrent callers do not share Z3's global
    # context (important under free-threaded Python).
    self.ctx = z3.Context()
    self.solver = z3.Solver(ctx=self.ctx)
    self.vars: dict[str, z3.ArithRef] = {}

  def new_bool_var(self) -> z3.BoolRef:
    return z3.FreshBool("b", self.ctx)

  def var(self, point: _TimePoint) -> z3.ArithRef:
    var = self.vars.get(point.key)
    if var is None:
      var = z3.Int(point.key, self.ctx)
      self.vars[point.key] = var
    return var

  def before(
      self,
      a: _TimePoint,
      b: _TimePoint,
      guard: z3.BoolRef | None = None,
  ) -> None:
    """Adds `t[a] + 1 <= t[b]`."""
    ct = self.var(a) + 1 <= self.var(b)
    self.solver.add(ct if guard is None else z3.Implies(guard, ct))

  def not_after(
      self,
      a: _TimePoint,
      b: _TimePoint,
      guard: z3.BoolRef | None = None,
  ) -> None:
    """Adds `t[a] <= t[b]`."""
    ct = self.var(a) <= self.var(b)
    self.solver.add(ct if guard is None else z3.Implies(guard, ct))

  def add_pb_ge(
      self,
      terms: Sequence[tuple[int, z3.BoolRef]],
      rhs: int,
  ) -> None:
    """Adds `sum(coeff * lit for coeff, lit in terms) >= rhs`."""
    if not terms:
      if rhs > 0:
        self.solver.add(False)
      return
    # Prefer native `PbGe` when weights fit in signed 32-bit `c_int`; fall back
    # to arbitrary-precision `Sum`/`If` for larger DMA byte counts.
    if _CINT_MIN <= rhs <= _CINT_MAX and all(
        _CINT_MIN <= coeff <= _CINT_MAX for coeff, _ in terms
    ):
      self.solver.add(z3.PbGe([(lit, coeff) for coeff, lit in terms], rhs))
      return
    self.solver.add(
        z3.Sum([z3.If(lit, coeff, 0) for coeff, lit in terms]) >= rhs
    )


def _encode_semaphore(
    enc: _Encoder, signals: Sequence[_Signal], waits: Sequence[_Wait]
) -> None:
  """Encodes counting-semaphore semantics for the waits on one semaphore."""
  # order[(i, j)] states whether wait i completes before wait j (i < j).
  order: dict[tuple[int, int], z3.BoolRef | bool] = {}
  for i, j in itertools.combinations(range(len(waits)), 2):
    rel = _static_order(waits[i].point, waits[j].point)
    if rel:
      order[(i, j)] = rel < 0
      continue
    lit = enc.new_bool_var()
    enc.before(waits[i].point, waits[j].point, lit)
    enc.before(waits[j].point, waits[i].point, z3.Not(lit))
    order[(i, j)] = lit

  def wait_precedes(i: int, j: int) -> z3.BoolRef | bool:
    if i < j:
      return order[(i, j)]
    rel = order[(j, i)]
    return (not rel) if isinstance(rel, bool) else z3.Not(rel)

  dma_sigs = [
      s
      for s in signals
      if s.sem.sem_type == "dma"
      and s.dma_start_point is not None
      and s.amount > 1
  ]
  max_dma_sig = max((s.amount for s in dma_sigs), default=0)
  progressive_dma_sem = bool(dma_sigs) and (
      len(signals) > 1 or any(w.amount < max_dma_sig for w in waits)
  )
  for j, wait in enumerate(waits):
    # A wait completes once the signals before it cover its own amount plus
    # what earlier decrementing waits consumed.
    terms: list[tuple[int, z3.BoolRef]] = []
    rhs = wait.amount
    unordered_wait_terms: list[tuple[int, z3.BoolRef]] = []
    for i, other in enumerate(waits):
      if i == j or not other.decrement:
        continue
      rel = wait_precedes(i, j)
      if isinstance(rel, bool):
        if rel:
          rhs += other.amount
      else:
        unordered_wait_terms.append((-other.amount, rel))

    ambiguous_signals: list[_Signal] = []
    for sig in signals:
      rel = _static_order(sig.point, wait.point)
      if rel < 0:
        rhs -= sig.amount
      elif rel == 0:
        ambiguous_signals.append(sig)

    if (
        not unordered_wait_terms
        and rhs > 0
        and sum(sig.amount for sig in ambiguous_signals) == rhs
    ):
      for sig in ambiguous_signals:
        enc.before(sig.point, wait.point)
      continue

    for sig in ambiguous_signals:
      if (
          progressive_dma_sem
          and sig.sem.sem_type == "dma"
          and sig.dma_start_point is not None
          and sig.amount > 1
      ):
        # DMA semaphores stream integer byte counts in `[0, sig.amount]`: while
        # in flight (`dma_start_point < wait <= sig.point`) at most
        # `sig.amount - 1` bytes can arrive without finishing the transfer,
        # whereas reaching all `sig.amount` bytes requires `sig.point < wait`,
        # making `(sig.amount - 1) * [start < wait] + 1 * [done < wait]` exact
        # over integer byte thresholds.
        start_rel = _static_order(sig.dma_start_point, wait.point)
        if start_rel < 0:
          rhs -= sig.amount - 1
        elif start_rel == 0:
          start_lit = enc.new_bool_var()
          enc.before(sig.dma_start_point, wait.point, start_lit)
          enc.not_after(wait.point, sig.dma_start_point, z3.Not(start_lit))
          terms.append((sig.amount - 1, start_lit))
        done_lit = enc.new_bool_var()
        enc.before(sig.point, wait.point, done_lit)
        enc.not_after(wait.point, sig.point, z3.Not(done_lit))
        terms.append((1, done_lit))
      else:
        lit = enc.new_bool_var()
        enc.before(sig.point, wait.point, lit)
        enc.not_after(wait.point, sig.point, z3.Not(lit))
        terms.append((sig.amount, lit))
    terms.extend(unordered_wait_terms)
    enc.add_pb_ge(terms, rhs)


def _encode_schedule(
    model: jaxpr_model.KernelVerificationModel,
    sched: _Schedule,
    *,
    skipped_waits: Collection[jaxpr_model.SemaphoreKey] = (),
) -> _Encoder:
  enc = _Encoder()
  for entry in sched.trace:
    enc.var(entry.point)
  for event_ids in model.actor_event_orders.values():
    for a, b in itertools.pairwise(event_ids):
      enc.before(_TimePoint(f"ev_{a}"), _TimePoint(f"ev_{b}"))
  for dma in model.dma_starts:
    read_done = _TimePoint(f"dma_r_{dma.dma_id}")
    enc.before(_TimePoint(f"ev_{dma.event_id}"), read_done)
    enc.not_after(read_done, _TimePoint(f"dma_w_{dma.dma_id}"))
  skipped_set = set(skipped_waits)
  for sem, waits in sched.waits.items():
    if sem in skipped_set:
      continue
    _encode_semaphore(enc, sched.signals.get(sem, []), waits)
  return enc


def _physical_buffer(
    buf: jaxpr_model.BufferKey,
) -> tuple[int, int, str, str, tuple[int, ...]]:
  # HBM, VMEM_SHARED, and buffers with empty `owner_coords` (`collective_axes`)
  # are shared across the cores of a chip; per-core VMEM and SMEM buffers are
  # keyed by their owning core coordinates (`owner_coords`).
  shared = buf.memory_space in _SHARED_MEMORY_SPACES or not buf.owner_coords
  return (
      buf.device_id,
      -1 if shared else buf.core_id,
      buf.memory_space,
      buf.buffer_id,
      () if shared else buf.owner_coords,
  )


def _race_candidates(sched: _Schedule) -> list[tuple[_Access, _Access]]:
  """Returns access pairs that conflict unless synchronization orders them."""
  by_buffer: dict[tuple[int, int, str, str, tuple[int, ...]], list[_Access]] = (
      {}
  )
  for access in sched.accesses:
    by_buffer.setdefault(_physical_buffer(access.buffer), []).append(access)
  point_order = {entry.point.key: idx for idx, entry in enumerate(sched.trace)}
  pairs: list[tuple[_Access, _Access]] = []
  seen_signatures: set[tuple[Any, ...]] = set()
  for group in by_buffer.values():
    for a, b in itertools.combinations(group, 2):
      if not (a.is_write or b.is_write):
        continue
      if a.dma is None and b.dma is None and a.actor == b.actor:
        continue  # Program order serializes synchronous accesses.
      if a.dma is not None and b.dma is not None and a.dma is b.dma:
        continue
      if not a.region.intersects(b.region):
        continue
      if _static_order(a.end, b.start) < 0 or _static_order(b.end, a.start) < 0:
        continue
      sig = (
          a.start.key,
          a.end.key,
          b.start.key,
          b.end.key,
          a.buffer,
          b.buffer,
          a.region,
          b.region,
          a.is_write,
          b.is_write,
      )
      if sig in seen_signatures:
        continue
      seen_signatures.add(sig)
      pairs.append((a, b))
  # Prioritize exact-overlap pairs over widened/approximate pairs, and order by
  # trace insertion index and proximity so bounded candidate slicing checks
  # early/adjacent pairs across all access kinds (including DMA-DMA pairs).
  pairs.sort(
      key=lambda pair: (
          not pair[0].region.definitely_intersects(pair[1].region),
          max(
              point_order.get(pair[0].start.key, 0),
              point_order.get(pair[1].start.key, 0),
          ),
          abs(
              point_order.get(pair[0].start.key, 0)
              - point_order.get(pair[1].start.key, 0)
          ),
      )
  )
  return pairs


def _initial_race_category(
    a: _Access, b: _Access, model: jaxpr_model.KernelVerificationModel
) -> findings.FindingCategory:
  if (a.dma is not None and a.dma.is_remote and a.is_write) or (
      b.dma is not None and b.dma.is_remote and b.is_write
  ):
    return _Category.UNTHROTTLED_REMOTE_OVERWRITE
  if (
      not model.core_axis_names
      and a.actor.parallel_coords != b.actor.parallel_coords
      and a.actor.device_id == b.actor.device_id
  ):
    return _Category.PARALLEL_GRID_CONFLICT
  return _Category.DATA_RACE


def _refine_race_category(
    a: _Access,
    b: _Access,
    initial_category: findings.FindingCategory,
    model: jaxpr_model.KernelVerificationModel,
    sched: _Schedule,
    times: Mapping[str, int],
) -> findings.FindingCategory:
  """Refines `DATA_RACE` when a shared DMA semaphore wait unblocked early."""
  if initial_category != _Category.DATA_RACE:
    return initial_category
  a_start = times.get(a.start.key)
  b_start = times.get(b.start.key)
  if a_start is None or b_start is None:
    return initial_category
  race_time = max(a_start, b_start)
  end_points = {e.point.key: e.point for e in sched.trace}
  for acc in (a, b):
    dma = acc.dma
    if dma is None:
      continue
    acc_start = times.get(acc.start.key)
    acc_end = times.get(acc.end.key)
    if acc_start is None or acc_end is None:
      continue
    sems = (
        [dma.dst_sem]
        if acc.is_write and dma.dst_sem is not None
        else [s for s in (dma.src_sem, dma.dst_sem) if s is not None]
    )
    for sem in sems:
      waited_between = [
          times[w.point.key]
          for w in sched.waits.get(sem, ())
          if w.point.key in times
          and acc_start < times[w.point.key] <= race_time
      ]
      if not waited_between:
        continue
      latest_wait_t = max(waited_between)
      for other in model.dma_starts:
        if other.dma_id == dma.dma_id:
          continue
        if other.dst_sem == sem:
          other_end_key = f"dma_w_{other.dma_id}"
        elif other.src_sem == sem:
          other_end_key = f"dma_r_{other.dma_id}"
        else:
          continue
        other_start = times.get(f"ev_{other.event_id}")
        other_end_pt = end_points.get(other_end_key)
        if (
            other_start is not None
            and other_start < latest_wait_t
            and (
                other_end_pt is None
                or _static_order(other_end_pt, acc.start) >= 0
            )
        ):
          return _Category.CONCURRENT_DMA_SEM_SHARING
  return initial_category


def _check_parallel_grid_conflicts(
    model: jaxpr_model.KernelVerificationModel,
    sched: _Schedule,
) -> tuple[list[findings.VerificationFinding], set[tuple[str, str]]]:
  """Detects parallel-grid conflicts in `pallas_call` without Z3."""
  if model.core_axis_names or "parallel" not in model.dimension_semantics:
    return [], set()
  detected: list[findings.VerificationFinding] = []
  seen_buckets: set[tuple[str, str]] = set()
  by_buffer: dict[tuple[int, int, str, str, tuple[int, ...]], list[_Access]] = (
      {}
  )
  for access in sched.accesses:
    by_buffer.setdefault(_physical_buffer(access.buffer), []).append(access)
  for group in by_buffer.values():
    for a, b in itertools.combinations(group, 2):
      if not (a.is_write or b.is_write):
        continue
      if (
          a.actor.device_id != b.actor.device_id
          or a.actor.parallel_coords == b.actor.parallel_coords
      ):
        continue
      if not a.region.definitely_intersects(b.region):
        continue
      bucket = (a.buffer.memory_space, a.buffer.buffer_id)
      if bucket in seen_buckets:
        continue
      seen_buckets.add(bucket)
      buf_name = _buffer_str(a.buffer)
      hazard = "WAW" if a.is_write and b.is_write else "RAW/WAR"
      severity = (
          findings.Severity.WARNING
          if (a.speculative or b.speculative)
          else findings.Severity.ERROR
      )
      detected.append(
          _finding(
              _Category.PARALLEL_GRID_CONFLICT,
              f"{hazard} race on {buf_name} (dev"
              f" {a.buffer.device_id}) between `{a.detail}` and `{b.detail}`",
              model.kernel_name,
              severity=severity,
              source_location=a.source_location or b.source_location,
          )
      )
  return detected, seen_buckets


def _counterexample(
    sched: _Schedule, times: Mapping[str, int], horizon: int
) -> tuple[findings.CounterexampleStep, ...]:
  """Returns the schedule prefix up to `horizon` with compacted timestamps."""
  entries = sorted(
      (
          (times[e.point.key], e.device_id, e.actor, idx)
          for idx, e in enumerate(sched.trace)
          if times[e.point.key] <= horizon
      ),
  )
  ranks = {t: r for r, t in enumerate(sorted({t for t, *_ in entries}))}
  steps = []
  for t, _, _, idx in entries:
    entry = sched.trace[idx]
    steps.append(
        findings.CounterexampleStep(
            timestamp=ranks[t],
            device_id=entry.device_id,
            core_id=entry.core_id,
            actor=entry.actor,
            operation=entry.operation,
            detail=entry.detail,
            source_location=entry.source_location,
        )
    )
  return tuple(steps)


def _solve(
    solver: z3.Solver,
    timeout_seconds: float,
    *assumptions: z3.BoolRef,
) -> z3.CheckSatResult:
  if math.isnan(timeout_seconds) or timeout_seconds <= 0.0:
    return z3.unknown
  # Clamp positive timeouts to [1, UINT_MAX] ms (Z3 treats 0 and UINT_MAX as no
  # timeout).
  timeout_ms = math.ceil(min(timeout_seconds * 1000, (1 << 32) - 1))
  # Pin the seed so solver status and counterexamples are deterministic across
  # runs.
  solver.set(timeout=timeout_ms, random_seed=0)
  return solver.check(*assumptions)


def _unknown_detail(solver: z3.Solver, timeout_seconds: float) -> str:
  """Describes why Z3 returned `unknown` for an incomplete finding."""
  reason = solver.reason_unknown()
  if reason == "timeout":
    if math.isfinite(timeout_seconds):
      return (
          f"timed out after {timeout_seconds:g}s"
          " (increase solver_timeout_seconds)"
      )
    return "timed out"
  if reason == "unknown":
    return "returned unknown"
  return f"returned unknown ({reason})"


def _deadlock_finding(
    sched: _Schedule, op_name: str
) -> findings.VerificationFinding:
  """Formats a `SEMAPHORE_DEADLOCK` finding with waited semaphore details."""
  waited_names: list[str] = []
  first_loc: str | None = None
  for sem, waits in sched.waits.items():
    if not waits:
      continue
    name = sem.short_str()
    if name not in waited_names:
      waited_names.append(name)
    if first_loc is None:
      for w in waits:
        if w.source_location is not None:
          first_loc = w.source_location
          break
  sem_detail = (
      f" (waited semaphores: {', '.join(waited_names[:4])})"
      if waited_names
      else ""
  )
  return _finding(
      _Category.SEMAPHORE_DEADLOCK,
      "no deadlock-free schedule exists: some semaphore or DMA waits"
      f" cannot all be satisfied{sem_detail}",
      op_name,
      source_location=first_loc,
  )


def _under_signaled_truncated_sems(
    model: jaxpr_model.KernelVerificationModel,
    sched: _Schedule,
) -> set[jaxpr_model.SemaphoreKey]:
  """Returns semaphores whose waits may depend on unrecorded tail signals."""
  # On a single actor without cross-device operations, any unrecorded tail runs
  # strictly after the recorded prefix in program order, so it can never satisfy
  # a wait that is already blocked inside the recorded prefix.
  if len(model.actor_event_orders) <= 1 and not model.uses_remote_operations:
    return set()
  candidates = (
      set(sched.waits)
      if (model.unwalked_sync and not model.truncated_sem_keys)
      else (set(sched.waits) & set(model.truncated_sem_keys))
  )
  if not model.uses_remote_operations and not model.core_axis_names:
    candidates = {sem for sem in candidates if not sem.parallel_coords}
  if len(model.actor_event_orders) > 1 or model.uses_remote_operations:
    return set(candidates)
  under_signaled: set[jaxpr_model.SemaphoreKey] = set()
  for sem in candidates:
    sigs = sched.signals.get(sem, [])
    waits = sched.waits.get(sem, [])
    total_sig = sum(s.amount for s in sigs)
    total_dec = sum(w.amount for w in waits if w.decrement)
    needed = max([total_dec] + [w.amount for w in waits])
    if total_sig < needed:
      under_signaled.add(sem)
  return under_signaled


def _check_races(
    model: jaxpr_model.KernelVerificationModel,
    sched: _Schedule,
    enc: _Encoder,
    config: ModelCheckConfig,
    *,
    all_candidates: Sequence[tuple[_Access, _Access]] | None = None,
    skip_parallel_buckets: AbstractSet[tuple[str, str]] = frozenset(),
) -> tuple[list[findings.VerificationFinding], bool]:
  """Checks feasibility, then checks race candidates across unresolved buckets.

  Returns:
    The findings, and whether Z3 found a schedule of the unrelaxed model in
    which every wait completes.
  """
  op_name = model.kernel_name
  timeout = config.solver_timeout_seconds
  if timeout <= 0.0:
    return [
        _finding(
            _Category.VERIFICATION_INCOMPLETE,
            "Z3 schedule and data-race checks were skipped because"
            " solver_timeout_seconds is 0",
            op_name,
            severity=findings.Severity.WARNING,
        )
    ], False
  detected: list[findings.VerificationFinding] = []
  relaxed_schedule = False
  base_status = _solve(enc.solver, timeout)
  if base_status == z3.unsat and model.sync_truncated:
    relax_sems = _under_signaled_truncated_sems(model, sched)
    if not relax_sems:
      return [_deadlock_finding(sched, op_name)], False
    relaxed_enc = _encode_schedule(model, sched, skipped_waits=relax_sems)
    relaxed_status = _solve(relaxed_enc.solver, timeout)
    if relaxed_status == z3.unsat:
      return [_deadlock_finding(sched, op_name)], False
    detected.append(
        _finding(
            _Category.VERIFICATION_INCOMPLETE,
            "no schedule of the checked iterations lets every wait complete,"
            " but the missing signals may come from unchecked iterations, so"
            " full deadlock checking was skipped (raise"
            " max_unrolled_iterations)",
            op_name,
            severity=findings.Severity.WARNING,
        )
    )
    if relaxed_status != z3.sat:
      return detected, False
    enc = relaxed_enc
    relaxed_schedule = True
  elif base_status == z3.unsat:
    return [_deadlock_finding(sched, op_name)], False
  elif base_status != z3.sat:
    detail = _unknown_detail(enc.solver, timeout)
    return [
        _finding(
            _Category.VERIFICATION_INCOMPLETE,
            f"model checking {detail}; deadlocks and races were not checked",
            op_name,
            severity=findings.Severity.WARNING,
        )
    ], False

  shared_dma_sems = {
      sem
      for sem, sigs in sched.signals.items()
      if sem.sem_type == "dma" and len(sigs) > 1
  }
  resolved_buckets: set[tuple[Any, ...]] = set()
  approx_buffers: list[str] = []
  incomplete_reason: str | None = None
  unchecked_candidates = 0
  unchecked_buffers = 0
  candidate_list = (
      list(all_candidates)
      if all_candidates is not None
      else _race_candidates(sched)
  )
  total_candidates = len(candidate_list)
  candidates = candidate_list[:_MAX_RACE_CANDIDATES]
  buckets: dict[
      tuple[Any, ...],
      list[tuple[_Access, _Access, bool, str, findings.FindingCategory]],
  ] = {}
  for a, b in candidates:
    exact_overlap = a.region.definitely_intersects(b.region)
    buf_name = _buffer_str(a.buffer)
    category = _initial_race_category(a, b, model)
    if (
        exact_overlap
        and category == _Category.PARALLEL_GRID_CONFLICT
        and (a.buffer.memory_space, a.buffer.buffer_id) in skip_parallel_buckets
    ):
      continue
    uses_shared_dma_sem = category == _Category.DATA_RACE and any(
        acc.dma is not None
        and (
            acc.dma.dst_sem in shared_dma_sems
            or acc.dma.src_sem in shared_dma_sems
        )
        for acc in (a, b)
    )
    bucket_key: tuple[Any, ...] = (
        (
            "exact",
            category,
            uses_shared_dma_sem,
            a.buffer.memory_space,
            a.buffer.buffer_id,
        )
        if exact_overlap
        else ("approx", buf_name)
    )
    buckets.setdefault(bucket_key, []).append(
        (a, b, exact_overlap, buf_name, category)
    )

  def _record_bucket_hit(
      a: _Access,
      b: _Access,
      exact_overlap: bool,
      buf_name: str,
      initial_category: findings.FindingCategory,
      times: Mapping[str, int],
  ) -> None:
    if not exact_overlap:
      approx_buffers.append(buf_name)
      return
    final_category = _refine_race_category(
        a, b, initial_category, model, sched, times
    )
    horizon = max(times[a.end.key], times[b.end.key])
    hazard = "WAW" if a.is_write and b.is_write else "RAW/WAR"
    severity = (
        findings.Severity.WARNING
        if (relaxed_schedule or a.speculative or b.speculative)
        else findings.Severity.ERROR
    )
    msg = (
        f"{hazard} race on {buf_name} (dev"
        f" {a.buffer.device_id}) between `{a.detail}` and `{b.detail}`"
    )
    if relaxed_schedule:
      msg += (
          " (truncated synchronization waits were relaxed, so schedule"
          " ordering is an over-approximation)"
      )
    detected.append(
        _finding(
            final_category,
            msg,
            op_name,
            severity=severity,
            source_location=a.source_location or b.source_location,
            counterexample=_counterexample(sched, times, horizon),
        )
    )

  # Fast path: check just the first pair of each bucket using direct overlap
  # constraints (`a0_start <= b0_end` and `b0_start <= a0_end`) as solver
  # assumptions. Without conditional boolean variables, Z3 solves this
  # much faster, and if the first pair already races we skip encoding the rest
  # of the bucket to save time.
  remaining_by_bucket: dict[
      tuple[Any, ...],
      list[tuple[_Access, _Access, bool, str, findings.FindingCategory]],
  ] = {}
  bucket_items = list(buckets.items())

  # Loop over each bucket and probe only its first candidate pair.
  for idx, (bucket_key, group) in enumerate(bucket_items):
    a0, b0, exact0, buf0, cat0 = group[0]
    a0_start = enc.var(a0.start)
    a0_end = enc.var(a0.end)
    b0_start = enc.var(b0.start)
    b0_end = enc.var(b0.end)
    probe_status = _solve(
        enc.solver, timeout, a0_start <= b0_end, b0_start <= a0_end
    )

    if probe_status == z3.sat:
      # First pair races: record the finding and skip the rest of this bucket.
      resolved_buckets.add(bucket_key)
      z3_model = enc.solver.model()
      times = {
          k: z3_model.evaluate(v, model_completion=True).as_long()
          for k, v in enc.vars.items()
      }
      _record_bucket_hit(a0, b0, exact0, buf0, cat0, times)
      continue

    if probe_status == z3.unsat:
      # First pair is safe: save any remaining pairs for the slow path below.
      if len(group) > 1:
        remaining_by_bucket[bucket_key] = group[1:]
      continue

    # Reaching here means the solver timed out or returned unknown. Stop
    # checking and count all remaining pairs so we can report a warning below.
    tail_count = sum(len(g) for _, g in bucket_items[idx:])
    prev_count = sum(len(g) for g in remaining_by_bucket.values())
    unchecked_candidates = prev_count + tail_count
    unchecked_buffers = len(remaining_by_bucket) + (len(bucket_items) - idx)
    incomplete_reason = _unknown_detail(enc.solver, timeout)
    break

  # Slow path: check any leftover pairs from buckets whose first pair was safe.
  if incomplete_reason is None and remaining_by_bucket:
    cand_entries: list[_RaceCandidate] = []
    bucket_lits: dict[tuple[Any, ...], list[z3.BoolRef]] = {}

    # Guard each remaining pair's overlap constraints with a boolean (`lit`)
    # so the solver can only set `lit` to True if the pair can race.
    for bucket_key, group in remaining_by_bucket.items():
      for a, b, exact_overlap, buf_name, category in group:
        lit = enc.new_bool_var()
        enc.not_after(a.start, b.end, lit)
        enc.not_after(b.start, a.end, lit)
        cand_entries.append(
            _RaceCandidate(
                first=a,
                second=b,
                exact_overlap=exact_overlap,
                buf_name=buf_name,
                category=category,
                bucket_key=bucket_key,
                lit=lit,
            )
        )
        bucket_lits.setdefault(bucket_key, []).append(lit)

    # Force the solver to find at least one racing pair (otherwise it could
    # trivially set every `lit` to False).
    enc.solver.add(z3.Or([entry.lit for entry in cand_entries]))

    # Find one racing pair per bucket: each iteration asks Z3 for any
    # remaining race, records that bucket's finding, and forces that bucket's
    # literals to False so the next iteration looks for races in other buckets.
    while True:
      active = [
          entry
          for entry in cand_entries
          if entry.bucket_key not in resolved_buckets
      ]
      if not active:
        break
      status = _solve(enc.solver, timeout)
      if status == z3.unsat:
        break
      if status != z3.sat:
        incomplete_reason = _unknown_detail(enc.solver, timeout)
        unchecked_candidates = len(active)
        unchecked_buffers = len({entry.bucket_key for entry in active})
        break
      z3_model = enc.solver.model()
      times = {
          k: z3_model.evaluate(v, model_completion=True).as_long()
          for k, v in enc.vars.items()
      }
      for entry in active:
        if entry.bucket_key in resolved_buckets or not z3.is_true(
            z3_model.evaluate(entry.lit, model_completion=True)
        ):
          continue
        resolved_buckets.add(entry.bucket_key)
        for other_lit in bucket_lits[entry.bucket_key]:
          enc.solver.add(z3.Not(other_lit))
        _record_bucket_hit(
            entry.first,
            entry.second,
            entry.exact_overlap,
            entry.buf_name,
            entry.category,
            times,
        )
  if total_candidates > _MAX_RACE_CANDIDATES:
    detected.append(
        _finding(
            _Category.VERIFICATION_INCOMPLETE,
            f"only the first {_MAX_RACE_CANDIDATES} of {total_candidates}"
            " conflicting access pairs were checked for races",
            op_name,
            severity=findings.Severity.WARNING,
        )
    )
  if approx_buffers:
    detected.append(
        _finding(
            _Category.VERIFICATION_INCOMPLETE,
            "concurrent accesses use runtime-dependent slice indices on "
            f"{', '.join(approx_buffers)}, so spatial disjointness could not"
            " be proven statically",
            op_name,
            severity=findings.Severity.INFO,
        )
    )
  if incomplete_reason is not None:
    detected.append(
        _finding(
            _Category.VERIFICATION_INCOMPLETE,
            f"race query {incomplete_reason}, leaving"
            f" {unchecked_candidates} candidate pair(s) across"
            f" {unchecked_buffers} buffer bucket(s) unchecked",
            op_name,
            severity=findings.Severity.WARNING,
        )
    )
  return detected, not relaxed_schedule


def _verify_model(
    model: jaxpr_model.KernelVerificationModel,
    config: ModelCheckConfig,
) -> tuple[list[findings.VerificationFinding], bool]:
  """Checks one model for static, conservation, deadlock, and race bugs.

  Args:
    model: The kernel model.
    config: Model checking configuration.

  Returns:
    The findings, and the value of `waits_proven_completable` for `model`.
  """
  op_name = model.kernel_name
  detected = jaxpr_model.static_model_findings(model)
  sched = _collect_schedule(model)
  parallel_conflicts, parallel_buckets = _check_parallel_grid_conflicts(
      model, sched
  )
  detected.extend(parallel_conflicts)
  if not model.sync_reliable:
    detected.append(
        _finding(
            _Category.VERIFICATION_INCOMPLETE,
            "deadlock and race checks were skipped because some semaphore"
            " operations could not be resolved statically or only run"
            " depending on runtime data",
            op_name,
            severity=findings.Severity.WARNING,
        )
    )
    return detected, False
  sync_complete = not model.sync_truncated and not model.unwalked_sync
  # Bounded unrolling drops the signals and waits of later iterations, so the
  # exit values of their semaphores (`truncated_sem_keys`) are unknown. When
  # synchronization operations exist in unwalked tails (`unwalked_sync`), skip
  # conservation only for `truncated_sem_keys` (when known) so unrelated leaked
  # semaphores are still caught; if unwalked sync stopped before identifying
  # truncated semaphores, report incompleteness. Semaphores never signaled at
  # any walked grid point (`not in model.signaled_sem_keys`) remain checked for
  # zero-signal deadlock when `not model.unwalked_sync`.
  deadlock = False
  if model.unwalked_sync and not model.truncated_sem_keys:
    if sched.signals or sched.waits:
      detected.append(
          _finding(
              _Category.VERIFICATION_INCOMPLETE,
              "semaphore exit-count conservation was skipped because"
              " truncated synchronization left unwalked semaphore operations"
              " unresolved",
              op_name,
              severity=findings.Severity.WARNING,
          )
      )
  else:
    skipped_sems = (
        set(model.truncated_sem_keys)
        if model.unwalked_sync
        else {
            sem
            for sem in model.truncated_sem_keys
            if sem in model.signaled_sem_keys
        }
    )
    conservation, deadlock = _check_conservation(sched, op_name, skipped_sems)
    detected.extend(conservation)
  all_candidates = _race_candidates(sched)
  if deadlock:
    return detected, False
  if not (sched.waits or all_candidates):
    return detected, sync_complete
  if z3 is None:
    detected.append(
        _finding(
            _Category.VERIFICATION_INCOMPLETE,
            "Z3 SMT solver is not installed (install with `pip install"
            ' "torch_tpu[verify]"`), so schedule-feasibility and data-race'
            " checks were skipped",
            op_name,
            severity=findings.Severity.WARNING,
        )
    )
    return detected, sync_complete and not sched.waits
  enc = _encode_schedule(model, sched)
  race_findings, waits_completable = _check_races(
      model,
      sched,
      enc,
      config,
      all_candidates=all_candidates,
      skip_parallel_buckets=parallel_buckets,
  )
  detected.extend(race_findings)
  return detected, sync_complete and (waits_completable or not sched.waits)


def _check_kernel_models(
    models: Sequence[jaxpr_model.KernelVerificationModel],
    config: ModelCheckConfig,
) -> tuple[
    findings.VerificationReport,
    tuple[jaxpr_model.KernelVerificationModel, ...],
]:
  """Model-checks `models`, returning them with `waits_proven_completable`."""
  detected: list[findings.VerificationFinding] = []
  checked: list[jaxpr_model.KernelVerificationModel] = []
  for model in models:
    waits_proven_completable = False
    try:
      model_findings, waits_proven_completable = _verify_model(model, config)
      detected.extend(model_findings)
    except Exception as exc:  # pylint: disable=broad-exception-caught
      detected.extend(jaxpr_model.static_model_findings(model))
      detected.append(
          findings.VerificationFinding(
              category=findings.FindingCategory.VERIFICATION_INCOMPLETE,
              severity=findings.Severity.WARNING,
              phase=_PHASE,
              op_name=model.kernel_name,
              message=(
                  "could not complete Z3 concurrency model checking"
                  f" ({type(exc).__name__}: {exc})"
              ),
          )
      )
    checked.append(
        dataclasses.replace(
            model, waits_proven_completable=waits_proven_completable
        )
    )
  return findings.report_of(_PHASE, detected), tuple(checked)


def verify_kernel_models(
    models: Sequence[jaxpr_model.KernelVerificationModel],
    *,
    config: ModelCheckConfig = ModelCheckConfig(),
) -> findings.VerificationReport:
  """Model-checks extracted Pallas kernel models."""
  report, _ = _check_kernel_models(models, config)
  return report


def check_kernel_concurrency_with_models(
    op_or_fn: Any,
    example_args: Sequence[Any],
    example_kwargs: Mapping[str, Any] | None = None,
    *,
    config: ModelCheckConfig = ModelCheckConfig(),
    concrete_arg_ids: AbstractSet[int] | None = None,
) -> tuple[
    findings.VerificationReport,
    tuple[jaxpr_model.KernelVerificationModel, ...] | None,
]:
  """Extracts Pallas kernels in `op_or_fn`, model-checks them, and returns both.

  Args:
    op_or_fn: The op or JAX function.
    example_args: Example positional arguments.
    example_kwargs: Example keyword arguments.
    config: Model checking configuration.
    concrete_arg_ids: Optional set of `id(tensor)` values identifying CPU
      integer or boolean tensor arguments whose concrete values are invariant
      across invocations and safe to specialize statically.

  Returns:
    The report, and the models with `waits_proven_completable` set (None if
    the kernel could not be traced).
  """
  static_report, models = jaxpr_model.check_kernel_static_models(
      op_or_fn,
      example_args,
      example_kwargs,
      max_unrolled_iterations=config.max_unrolled_iterations,
      tpu_version=config.tpu_version,
      concrete_arg_ids=concrete_arg_ids,
  )
  if not models:
    return static_report, models
  return _check_kernel_models(models, config)


def interpret_block_reason(
    models: Sequence[jaxpr_model.KernelVerificationModel] | None,
) -> str | None:
  """Returns why a CPU TPU interpret run of the kernels might never finish.

  JAX's TPU interpreter cannot abort a semaphore or DMA wait that is never
  satisfied, and a stuck run would also hang interpreter exit, so kernels may
  only run in CPU interpret mode when each of their models either has no waits
  or proves that its waits complete (`waits_proven_completable`).

  Args:
    models: Models returned by `check_kernel_concurrency_with_models`, or None
      if the kernels could not be modeled.

  Returns:
    The reason, or None if no kernel can block forever.
  """
  if models is None:
    return (
        "the kernel could not be modeled to rule out a semaphore or DMA wait"
        " that never completes"
    )
  for model in models:
    may_block = (
        bool(model.sem_waits or model.dma_waits)
        or model.sync_truncated
        or model.unwalked_sync
        or not model.sync_reliable
    )
    if not may_block or model.waits_proven_completable:
      continue
    if not model.sync_reliable:
      cause = "some semaphore operations could not be resolved statically"
    elif model.sync_truncated or model.unwalked_sync:
      cause = (
          "only some semaphore operations were modeled; raise"
          " max_unrolled_iterations"
      )
    elif z3 is None:
      cause = "the Z3 SMT solver is not installed"
    else:
      cause = "Z3 did not prove that every wait completes"
    return (
        f"{model.kernel_name} might block forever on a semaphore or DMA wait"
        f" ({cause})"
    )
  return None
