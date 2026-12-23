#!/usr/bin/env python3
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

"""Unit tests for sync_priority_labels.py."""

import io
import json
import os
import pathlib
import tempfile
from typing import Any
import unittest
from unittest import mock
import urllib.error
import urllib.parse

from tools import sync_priority_labels as spl


def _make_issue(
    *,
    number: int = 42,
    state: str = "open",
    priority: str | None = None,
    labels: tuple[str, ...] = (),
    include_field_values: bool = True,
    is_pr: bool = False,
) -> dict[str, Any]:
  issue: dict[str, Any] = {
      "number": number,
      "state": state,
      "labels": [{"name": label} for label in labels],
  }
  if include_field_values:
    field_values = []
    if priority is not None:
      field_values.append({
          "data_type": "single_select",
          "issue_field_name": "Priority",
          "single_select_option": {"name": priority},
      })
    issue["issue_field_values"] = field_values
  if is_pr:
    issue["pull_request"] = {"url": f"https://api.github.com/pulls/{number}"}
  return issue


class _FakeResponse:
  """Minimal urllib response context manager for FakeGitHubOpener."""

  def __init__(self, body: Any, headers: dict[str, str] | None = None):
    self._body = json.dumps(body).encode("utf-8") if body is not None else b""
    self.headers = headers or {}

  def read(self) -> bytes:
    return self._body

  def __enter__(self):
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    return False


class _FakeGitHubOpener:
  """Stateful fake GitHub REST API for issue listing and label updates."""

  def __init__(
      self,
      issues: dict[int, dict[str, Any]],
      *,
      list_issues: dict[int, dict[str, Any]] | None = None,
      page_size: int = 100,
      missing_delete_labels: frozenset[str] = frozenset(),
  ):
    self.issues = {num: dict(issue) for num, issue in issues.items()}
    self.list_issues = (
        {num: dict(issue) for num, issue in list_issues.items()}
        if list_issues is not None
        else self.issues
    )
    self.labels: dict[int, set[str]] = {
        num: {label["name"] for label in issue.get("labels", ())}
        for num, issue in issues.items()
    }
    self.page_size = page_size
    self.missing_delete_labels = missing_delete_labels
    self.write_count = 0

  def __call__(self, req, timeout=30.0):
    del timeout
    parsed = urllib.parse.urlparse(req.full_url)
    path = parsed.path
    method = req.get_method()

    if method == "GET" and path.endswith("/issues"):
      params = urllib.parse.parse_qs(parsed.query)
      page = int(params.get("page", ["1"])[0])
      ordered = [self.list_issues[num] for num in sorted(self.list_issues)]
      start = (page - 1) * self.page_size
      chunk = ordered[start : start + self.page_size]
      headers = {}
      if start + self.page_size < len(ordered):
        next_url = (
            f"https://api.github.com{path}?state=open"
            f"&per_page={self.page_size}&page={page + 1}"
        )
        headers["Link"] = f'<{next_url}>; rel="next"'
      return _FakeResponse(chunk, headers=headers)

    parts = path.strip("/").split("/")
    if method == "GET" and len(parts) == 5 and parts[3] == "issues":
      number = int(parts[4])
      return _FakeResponse(self.issues[number])

    if method == "POST" and len(parts) == 6 and parts[5] == "labels":
      number = int(parts[4])
      payload = json.loads(req.data.decode("utf-8"))
      self.labels.setdefault(number, set()).update(payload["labels"])
      self.write_count += 1
      return _FakeResponse(
          [{"name": label} for label in sorted(self.labels[number])]
      )

    if method == "DELETE" and len(parts) == 7 and parts[5] == "labels":
      number = int(parts[4])
      label = urllib.parse.unquote(parts[6])
      if label in self.missing_delete_labels:
        raise urllib.error.HTTPError(
            req.full_url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b"")
        )
      self.labels.setdefault(number, set()).discard(label)
      self.write_count += 1
      return _FakeResponse(None)

    raise AssertionError(f"Unexpected request: {method} {req.full_url}")


class SyncPriorityLabelsTest(unittest.TestCase):  # UNITTEST_OK=standalone

  def test_maps_all_known_priorities(self):
    cases = [
        ("Urgent", "priority:p0"),
        ("High", "priority:p1"),
        ("Medium", "priority:p2"),
        ("Low", "priority:p3"),
    ]
    for priority, expected_label in cases:
      with self.subTest(priority=priority):
        plan = spl.plan_label_changes(_make_issue(priority=priority))
        self.assertEqual(plan, spl.LabelChanges(add=(expected_label,)))

  def test_already_synced_is_noop(self):
    issue = _make_issue(
        priority="High", labels=("bug", "priority:p1", "stat:awaiting-assignee")
    )
    self.assertEqual(spl.plan_label_changes(issue), spl.LabelChanges())

  def test_replaces_stale_priority_label_and_preserves_other_labels(self):
    issue = _make_issue(
        priority="Urgent",
        labels=("stat:awaiting-assignee", "priority:p2", "priority:p3"),
    )
    self.assertEqual(
        spl.plan_label_changes(issue),
        spl.LabelChanges(
            add=("priority:p0",),
            remove=("priority:p2", "priority:p3"),
        ),
    )

  def test_clearing_priority_removes_existing_priority_label(self):
    issue = _make_issue(priority=None, labels=("bug", "priority:p1"))
    self.assertEqual(
        spl.plan_label_changes(issue),
        spl.LabelChanges(remove=("priority:p1",)),
    )

  def test_unknown_priority_option_removes_stale_labels_without_adding(self):
    issue = _make_issue(priority="Critical", labels=("priority:p2",))
    self.assertEqual(
        spl.plan_label_changes(issue),
        spl.LabelChanges(remove=("priority:p2",)),
    )

  def test_skips_pull_requests_and_closed_issues(self):
    self.assertEqual(
        spl.plan_label_changes(_make_issue(priority="High", is_pr=True)),
        spl.LabelChanges(),
    )
    self.assertEqual(
        spl.plan_label_changes(_make_issue(priority="High", state="closed")),
        spl.LabelChanges(),
    )

  def test_ignores_unrelated_issue_fields(self):
    issue = _make_issue(priority=None)
    issue["issue_field_values"] = [{
        "data_type": "single_select",
        "issue_field_name": "Effort",
        "single_select_option": {"name": "High"},
    }]
    self.assertEqual(spl.plan_label_changes(issue), spl.LabelChanges())

  def test_apply_label_changes_updates_state_and_tolerates_404_delete(self):
    fake = _FakeGitHubOpener(
        {42: _make_issue(number=42, labels=("bug", "priority:p2"))},
        missing_delete_labels=frozenset({"priority:p2"}),
    )
    spl.apply_label_changes(
        "https://api.github.com",
        "google-pytorch/torch_tpu",
        "tok",
        42,
        spl.LabelChanges(add=("priority:p1",), remove=("priority:p2",)),
        opener=fake,
    )
    self.assertIn("priority:p1", fake.labels[42])
    self.assertIn("bug", fake.labels[42])

  def test_main_issues_event_fetches_issue_when_field_values_omitted(self):
    fake = _FakeGitHubOpener(
        {7: _make_issue(number=7, priority="High", labels=("priority:p2",))}
    )
    payload = {
        "action": "field_added",
        "issue": _make_issue(
            number=7, labels=("priority:p2",), include_field_values=False
        ),
    }
    with tempfile.TemporaryDirectory() as tmp:
      event_path = pathlib.Path(tmp) / "event.json"
      event_path.write_text(json.dumps(payload), encoding="utf-8")
      env = {
          "GITHUB_TOKEN": "tok",
          "GITHUB_EVENT_PATH": str(event_path),
          "GITHUB_REPOSITORY": "google-pytorch/torch_tpu",
          "GITHUB_EVENT_NAME": "issues",
          "GITHUB_API_URL": "https://api.github.com",
      }
      with mock.patch.dict(os.environ, env, clear=True):  # PY_ENVIRON_OK=test
        spl.main(opener=fake)

    self.assertEqual(fake.labels[7], {"priority:p1"})

  def test_main_workflow_dispatch_paginates_and_respects_dry_run(self):
    issues = {
        1: _make_issue(number=1, priority="High", labels=("bug",)),
        2: _make_issue(number=2, priority="Low", is_pr=True),
        3: _make_issue(number=3, priority="Medium", labels=("priority:p1",)),
        4: _make_issue(number=4, priority="Urgent", labels=("priority:p0",)),
    }
    with tempfile.TemporaryDirectory() as tmp:
      event_path = pathlib.Path(tmp) / "event.json"
      event_path.write_text("{}", encoding="utf-8")

      # Dry run makes no writes.
      dry_fake = _FakeGitHubOpener(issues, page_size=2)
      env = {
          "GITHUB_TOKEN": "tok",
          "GITHUB_EVENT_PATH": str(event_path),
          "GITHUB_REPOSITORY": "google-pytorch/torch_tpu",
          "GITHUB_EVENT_NAME": "workflow_dispatch",
          "GITHUB_API_URL": "https://api.github.com",
          "DRY_RUN": "true",
      }
      with mock.patch.dict(os.environ, env, clear=True):  # PY_ENVIRON_OK=test
        spl.main(opener=dry_fake)
      self.assertEqual(dry_fake.write_count, 0)

      # Live run updates open issues across pages and skips PRs and synced ones.
      live_fake = _FakeGitHubOpener(issues, page_size=2)
      env["DRY_RUN"] = "false"
      with mock.patch.dict(os.environ, env, clear=True):  # PY_ENVIRON_OK=test
        spl.main(opener=live_fake)
      self.assertEqual(live_fake.labels[1], {"bug", "priority:p1"})
      self.assertEqual(live_fake.labels[2], set())
      self.assertEqual(live_fake.labels[3], {"priority:p2"})
      self.assertEqual(live_fake.labels[4], {"priority:p0"})

  def test_main_workflow_dispatch_handles_omitted_issue_field_values(self):
    # Issue #10 omits `issue_field_values` in list output, but full GET has it.
    # Issue #11 omits `issue_field_values` even in full GET: must keep label.
    full_issues = {
        10: _make_issue(number=10, priority="High", labels=("priority:p2",)),
        11: _make_issue(
            number=11, labels=("priority:p1",), include_field_values=False
        ),
    }
    listed_issues = {
        10: _make_issue(
            number=10, labels=("priority:p2",), include_field_values=False
        ),
        11: _make_issue(
            number=11, labels=("priority:p1",), include_field_values=False
        ),
    }
    fake = _FakeGitHubOpener(full_issues, list_issues=listed_issues)
    with tempfile.TemporaryDirectory() as tmp:
      event_path = pathlib.Path(tmp) / "event.json"
      event_path.write_text("{}", encoding="utf-8")
      env = {
          "GITHUB_TOKEN": "tok",
          "GITHUB_EVENT_PATH": str(event_path),
          "GITHUB_REPOSITORY": "google-pytorch/torch_tpu",
          "GITHUB_EVENT_NAME": "workflow_dispatch",
          "GITHUB_API_URL": "https://api.github.com",
          "DRY_RUN": "false",
      }
      with mock.patch.dict(os.environ, env, clear=True):  # PY_ENVIRON_OK=test
        spl.main(opener=fake)

    self.assertEqual(fake.labels[10], {"priority:p1"})
    self.assertEqual(fake.labels[11], {"priority:p1"})


if __name__ == "__main__":
  unittest.main()
