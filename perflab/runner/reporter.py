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

"""Fixed-order result reporter for structured logs, export adapter, and XML."""

from collections.abc import Sequence
import dataclasses
import enum
import os
import re
from xml.etree import ElementTree

from absl import logging
from perflab.core import discovery as discovery_lib
from perflab.core import mode as mode_lib
from perflab.core import result as result_lib
from perflab.core import target as target_lib
from perflab.runner import export as export_lib
from perflab.runner import planner

# Characters forbidden by XML 1.0 (all C0 controls except tab, LF, and CR).
_XML_INVALID_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


class XmlStatus(enum.Enum):
  PASSED = "PASSED"
  FAILED = "FAILED"
  SKIPPED = "SKIPPED"


@dataclasses.dataclass(frozen=True)
class CaseRecord:
  test_name: str
  status: XmlStatus
  reason: str = ""
  duration_seconds: float = 0.0


def sanitize_xml_text(text: str) -> str:
  """Removes control characters forbidden by XML 1.0."""
  return _XML_INVALID_CHARS.sub("", text)


def write_junit_xml(
    path: str,
    *,
    suite_name: str,
    classname: str,
    records: Sequence[CaseRecord],
) -> None:
  """Writes `records` as a JUnit XML 1.0 report."""
  parent = os.path.dirname(path)
  if parent:
    os.makedirs(parent, exist_ok=True)
  suite = ElementTree.Element(
      "testsuite",
      name=suite_name,
      tests=str(len(records)),
      failures=str(sum(r.status is XmlStatus.FAILED for r in records)),
      skipped=str(sum(r.status is XmlStatus.SKIPPED for r in records)),
      time=f"{sum(r.duration_seconds for r in records):.3f}",
  )
  for rec in records:
    case = ElementTree.SubElement(
        suite,
        "testcase",
        name=rec.test_name,
        classname=classname,
        time=f"{rec.duration_seconds:.3f}",
    )
    reason = sanitize_xml_text(rec.reason)
    if rec.status is XmlStatus.FAILED:
      ElementTree.SubElement(case, "failure", message=reason).text = reason
    elif rec.status is XmlStatus.SKIPPED:
      ElementTree.SubElement(case, "skipped", message=reason)
  root = ElementTree.Element("testsuites")
  root.append(suite)
  ElementTree.ElementTree(root).write(
      path, encoding="utf-8", xml_declaration=True
  )


class Reporter:
  """Single concrete reporter enforcing JSON log -> adapter -> XML order.

  Emission order for every recorded case:
    1. `PERFLAB_RESULT_JSON` log line (flushed immediately inside `export.py`
       so records survive shard timeouts or later crashes).
    2. Copybara-swapped `export_adapter` call via `export.export_result()`,
       deduplicated to node 0 (and shard 0 for shared skips).
    3. Buffered XML-1.0-sanitized JUnit `<testcase name="test_benchmark_...">`
       record written on `finish()`.
  """

  def __init__(
      self,
      *,
      platform: target_lib.Platform,
      framework: mode_lib.Framework,
      suite_name: str,
      node_rank: int = 0,
      shard_index: int = 0,
      xml_output_file: str | None = None,
  ) -> None:
    self._platform = platform
    self._framework = framework
    self._suite_name = suite_name
    self._is_node_0 = node_rank == 0
    self._is_first_shard = shard_index == 0
    self._xml_output_file = xml_output_file
    self._shared_records: list[CaseRecord] = []
    self._case_records: list[CaseRecord] = []

  def emit_import_failures(
      self, failures: Sequence[discovery_lib.ImportFailure]
  ) -> None:
    """Records benchmark suite import failures.

    Every shard logs the failure and exits non-zero; only shard 0 writes the
    failure entry into JUnit XML so merged shard reports list it once.
    """
    if not failures:
      return
    reason = "benchmark module(s) failed to import:\n  " + "\n  ".join(
        str(f) for f in failures
    )
    logging.error("%s", reason)
    self._shared_records.append(
        CaseRecord(
            test_name="test_benchmark_imports",
            status=XmlStatus.FAILED,
            reason=reason,
        )
    )

  def record_expected_failure(
      self,
      case: planner.PlannedCase,
      *,
      duration_seconds: float = 0.0,
  ) -> None:
    """Records a skipped case that raised as expected under `assert_raise`."""
    self._case_records.append(
        CaseRecord(
            test_name=case.test_name,
            status=XmlStatus.PASSED,
            duration_seconds=duration_seconds,
        )
    )

  def record_unexported_failure(
      self,
      case: planner.PlannedCase,
      *,
      reason: str,
      duration_seconds: float = 0.0,
  ) -> None:
    """Records a failure in XML and exit status without exporting a result."""
    logging.error("Benchmark %s failed: %s", case.name, reason)
    self._case_records.append(
        CaseRecord(
            test_name=case.test_name,
            status=XmlStatus.FAILED,
            reason=reason,
            duration_seconds=duration_seconds,
        )
    )

  def record(
      self,
      case: planner.PlannedCase,
      result: result_lib.CaseResult,
      *,
      duration_seconds: float = 0.0,
      shared: bool = False,
  ) -> None:
    """Exports `result` immediately (when authoritative) and buffers XML."""
    should_export = self._is_node_0 and (not shared or self._is_first_shard)
    if isinstance(result, result_lib.CompletedRemotely):
      if self._is_node_0:
        logging.warning(
            "Benchmark target %s completed without rank-0 metrics on node 0;"
            " skipping export.",
            case.name,
        )
    elif should_export:
      export_lib.export_result(
          result,
          spec_name=case.spec.name,
          platform=self._platform,
          framework=self._framework,
          run_mode=case.ref.run_mode,
          microbenchmark_name=export_lib.microbenchmark_name(
              case.spec, case.ref.batch_size
          ),
          batch_size=case.ref.batch_size,
      )

    if self._is_node_0 and isinstance(result, result_lib.Measured):
      logging.info("Metrics for %s:\n%s", case.name, result.metrics)

    match result:
      case result_lib.Measured(teardown_error=None):
        rec = CaseRecord(
            test_name=case.test_name,
            status=XmlStatus.PASSED,
            duration_seconds=duration_seconds,
        )
      case result_lib.CompletedRemotely():
        rec = CaseRecord(
            test_name=case.test_name,
            status=XmlStatus.PASSED,
            duration_seconds=duration_seconds,
        )
      case result_lib.Measured(teardown_error=str() as teardown_error):
        rec = CaseRecord(
            test_name=case.test_name,
            status=XmlStatus.FAILED,
            reason=teardown_error,
            duration_seconds=duration_seconds,
        )
      case result_lib.Failed(reason=reason):
        rec = CaseRecord(
            test_name=case.test_name,
            status=XmlStatus.FAILED,
            reason=reason,
            duration_seconds=duration_seconds,
        )
      case result_lib.OutOfMemory():
        rec = CaseRecord(
            test_name=case.test_name,
            status=XmlStatus.SKIPPED,
            reason=(
                f"{case.spec.name} ran out of device memory at batch size"
                f" {case.ref.batch_size}"
            ),
            duration_seconds=duration_seconds,
        )
      case result_lib.Skipped(reason=reason):
        logging.info(
            "Skipping benchmark %s on %s: %s",
            case.name,
            self._platform.value,
            reason,
        )
        rec = CaseRecord(
            test_name=case.test_name,
            status=XmlStatus.SKIPPED,
            reason=reason,
            duration_seconds=duration_seconds,
        )
      case _:
        raise ValueError(  # RAW_RAISE_OK=benchmark
            f"Unsupported case result: {result!r}"
        )

    if shared:
      self._shared_records.append(rec)
    else:
      self._case_records.append(rec)

  def _format_summary(self, records: Sequence[CaseRecord]) -> str:
    counts = {
        status: sum(1 for r in records if r.status is status)
        for status in XmlStatus
    }
    name_width = max((len(r.test_name) for r in records), default=0)
    lines = [
        f"Benchmark summary ({self._suite_name} / {self._platform.value} /"
        f" {self._framework.value}): {counts[XmlStatus.PASSED]} passed,"
        f" {counts[XmlStatus.FAILED]} failed,"
        f" {counts[XmlStatus.SKIPPED]} skipped"
    ]
    for r in records:
      lines.append(
          f"  {r.test_name:<{name_width}}  {r.status.value:<7}  {r.reason}"
          .rstrip()
      )
    return "\n".join(lines)

  def finish(self) -> int:
    """Logs the run summary, writes JUnit XML if configured, returns exit code."""
    all_records = [*self._shared_records, *self._case_records]
    logging.info("%s", self._format_summary(all_records))
    if self._xml_output_file:
      xml_records = (
          all_records if self._is_first_shard else list(self._case_records)
      )
      write_junit_xml(
          self._xml_output_file,
          suite_name=self._suite_name,
          classname=f"perflab.{self._suite_name}.{self._platform.value}",
          records=xml_records,
      )
    return 1 if any(r.status is XmlStatus.FAILED for r in all_records) else 0
