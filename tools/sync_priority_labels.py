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

"""Mirrors the GitHub native `Priority` issue field onto `priority:p*` labels.

Keeps GitHub labels (`priority:p0` through `priority:p3`) aligned with each
open issue's `Priority` single-select issue field (`Urgent`, `High`, `Medium`,
`Low`). Supports both single-issue webhook events (`issues`) and full-repo
backfill (`workflow_dispatch` with optional `DRY_RUN=true`).
"""

from collections.abc import Callable, Mapping, Sequence
import json
import os
import pathlib
import re
import sys
import types
from typing import Any, NamedTuple
import urllib.error
import urllib.parse
import urllib.request

PRIORITY_FIELD_NAME = "Priority"

PRIORITY_TO_LABEL: Mapping[str, str] = types.MappingProxyType({
    "urgent": "priority:p0",
    "high": "priority:p1",
    "medium": "priority:p2",
    "low": "priority:p3",
})

MANAGED_LABELS = frozenset(PRIORITY_TO_LABEL.values())

_NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"')


class LabelChanges(NamedTuple):
  """Planned label additions and removals for a single issue.

  Attributes:
    add: Labels to add to the issue.
    remove: Labels to remove from the issue.
  """

  add: tuple[str, ...] = ()
  remove: tuple[str, ...] = ()


def extract_priority(issue: Mapping[str, Any]) -> str | None:
  """Extracts the `Priority` single-select option name from a REST issue.

  Args:
    issue: GitHub REST API issue dictionary.

  Returns:
    The selected `Priority` option name (e.g. `"High"`), or `None` when the
    field is absent or unset.
  """
  for field_value in issue.get("issue_field_values") or ():
    if not isinstance(field_value, Mapping):
      continue
    if field_value.get("issue_field_name") != PRIORITY_FIELD_NAME:
      continue
    option = field_value.get("single_select_option")
    if isinstance(option, Mapping):
      name = option.get("name")
      if isinstance(name, str) and name.strip():
        return name.strip()
  return None


def plan_label_changes(issue: Mapping[str, Any]) -> LabelChanges:
  """Computes label updates required to mirror an issue's `Priority` field.

  Args:
    issue: GitHub REST API issue dictionary including `issue_field_values`.

  Returns:
    A `LabelChanges` specifying labels to add and remove, or empty changes for
    pull requests, closed issues, or issues already in sync.
  """
  if (
      "pull_request" in issue
      or issue.get("state") != "open"
      or "issue_field_values" not in issue
  ):
    return LabelChanges()

  priority = extract_priority(issue)
  desired_label = (
      PRIORITY_TO_LABEL.get(priority.lower()) if priority is not None else None
  )

  existing_names = [
      label["name"]
      for label in issue.get("labels") or ()
      if isinstance(label, Mapping) and isinstance(label.get("name"), str)
  ]
  existing_lower = {name.lower() for name in existing_names}

  to_add = (
      (desired_label,)
      if desired_label and desired_label.lower() not in existing_lower
      else ()
  )
  to_remove = tuple(
      name
      for name in existing_names
      if name.lower() in MANAGED_LABELS
      and (desired_label is None or name.lower() != desired_label.lower())
  )
  return LabelChanges(add=to_add, remove=to_remove)


def _headers(token: str) -> dict[str, str]:
  return {
      "Authorization": f"Bearer {token}",
      "Accept": "application/vnd.github+json",
      "User-Agent": "TorchTPU-Priority-Label-Sync",
      "X-GitHub-Api-Version": "2022-11-28",
  }


def _get_json_with_headers(
    url: str,
    token: str,
    *,
    timeout: float = 30.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> tuple[Any, Mapping[str, str]]:
  req = urllib.request.Request(url, headers=_headers(token))
  with opener(req, timeout=timeout) as resp:
    return json.loads(resp.read().decode("utf-8")), resp.headers


def list_open_issues(
    api_url: str,
    repo: str,
    token: str,
    *,
    timeout: float = 30.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> Sequence[Mapping[str, Any]]:
  """Lists all open non-PR issues in a repository via REST pagination.

  Args:
    api_url: GitHub REST API base URL (without trailing slash).
    repo: Repository slug in `"owner/name"` format.
    token: GitHub API bearer token.
    timeout: Request timeout in seconds.
    opener: URL opener callable, injectable for testing.

  Returns:
    Sequence of open non-PR issue dictionaries returned by the REST API.
  """
  issues: list[Mapping[str, Any]] = []
  url: str | None = f"{api_url}/repos/{repo}/issues?state=open&per_page=100"
  while url:
    page_items, headers = _get_json_with_headers(
        url, token, timeout=timeout, opener=opener
    )
    for item in page_items:
      if isinstance(item, Mapping) and "pull_request" not in item:
        issues.append(item)
    link_header = headers.get("Link") or headers.get("link") or ""
    match = _NEXT_LINK_RE.search(link_header)
    url = match.group(1) if match else None
  return issues


def apply_label_changes(
    api_url: str,
    repo: str,
    token: str,
    issue_number: int,
    changes: LabelChanges,
    *,
    timeout: float = 30.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> None:
  """Applies planned label additions and removals via the GitHub REST API.

  Args:
    api_url: GitHub REST API base URL (without trailing slash).
    repo: Repository slug in `"owner/name"` format.
    token: GitHub API bearer token.
    issue_number: Target GitHub issue number.
    changes: Labels to add and remove.
    timeout: Request timeout in seconds.
    opener: URL opener callable, injectable for testing.
  """
  headers = _headers(token)

  for label in changes.remove:
    encoded = urllib.parse.quote(label, safe="")
    url = f"{api_url}/repos/{repo}/issues/{issue_number}/labels/{encoded}"
    req = urllib.request.Request(url, headers=headers, method="DELETE")
    try:
      with opener(req, timeout=timeout):
        pass
    except urllib.error.HTTPError as err:
      if err.code != 404:
        raise

  if changes.add:
    url = f"{api_url}/repos/{repo}/issues/{issue_number}/labels"
    data = json.dumps({"labels": list(changes.add)}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    with opener(req, timeout=timeout):
      pass


def _sync_issue(
    api_url: str,
    repo: str,
    token: str,
    issue: Mapping[str, Any],
    *,
    dry_run: bool,
    opener: Callable[..., Any],
) -> None:
  if "pull_request" in issue or issue.get("state") != "open":
    return
  number = issue.get("number")
  if not isinstance(number, int):
    return

  # Webhook and list payloads may omit `issue_field_values`; fetch the full
  # REST issue when absent so the Priority field is always read accurately.
  if "issue_field_values" not in issue:
    issue, _ = _get_json_with_headers(
        f"{api_url}/repos/{repo}/issues/{number}", token, opener=opener
    )
    if not isinstance(issue, Mapping) or "issue_field_values" not in issue:
      return

  changes = plan_label_changes(issue)
  if not changes.add and not changes.remove:
    return
  if dry_run:
    print(
        f"[dry-run] #{number}: add={list(changes.add)} "
        f"remove={list(changes.remove)}"
    )
    return
  apply_label_changes(api_url, repo, token, number, changes, opener=opener)
  print(f"#{number}: add={list(changes.add)} remove={list(changes.remove)}")


def main(opener: Callable[..., Any] = urllib.request.urlopen) -> None:
  """Entry point for the GitHub Actions priority label sync workflow."""
  token = os.environ.get("GITHUB_TOKEN")  # PY_ENVIRON_OK=ci
  event_path = os.environ.get("GITHUB_EVENT_PATH")  # PY_ENVIRON_OK=ci
  repo = os.environ.get("GITHUB_REPOSITORY")  # PY_ENVIRON_OK=ci
  event_name = os.environ.get("GITHUB_EVENT_NAME")  # PY_ENVIRON_OK=ci
  api_url = os.environ.get(  # PY_ENVIRON_OK=ci
      "GITHUB_API_URL", "https://api.github.com"
  ).rstrip("/")
  dry_run = (
      os.environ.get("DRY_RUN", "false").lower() == "true"  # PY_ENVIRON_OK=ci
  )

  if not (token and event_path and repo and event_name):
    print("Missing required environment variables", file=sys.stderr)
    sys.exit(1)

  if event_name == "workflow_dispatch":
    for issue in list_open_issues(api_url, repo, token, opener=opener):
      _sync_issue(api_url, repo, token, issue, dry_run=dry_run, opener=opener)
    return

  payload = json.loads(pathlib.Path(event_path).read_text(encoding="utf-8"))
  issue = payload.get("issue")
  if isinstance(issue, Mapping):
    _sync_issue(api_url, repo, token, issue, dry_run=dry_run, opener=opener)


if __name__ == "__main__":
  main()
