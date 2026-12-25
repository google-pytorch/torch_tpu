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

"""Two-party ping-pong turn tracking for TorchTPU issues and pull requests.

Contract:
- Inputs:
    Environment variables:
      GITHUB_TOKEN: Bearer token for GitHub REST API authentication.
      GITHUB_EVENT_PATH: Path to the JSON event payload file from GitHub
        Actions.
      GITHUB_REPOSITORY: Repository name in 'owner/repo' format.
      GITHUB_EVENT_NAME: Event name ('issues', 'issue_comment',
        'pull_request', 'pull_request_target', 'pull_request_review',
        'pull_request_review_comment', or 'workflow_run').
      GITHUB_API_URL: (Optional) Base API URL, defaults to
        'https://api.github.com'.
    Event payloads:
      'issues': Triggered on 'opened', 'reopened', 'transferred', or
        'assigned'.
      'issue_comment': Triggered on 'created' (on issues or pull requests).
      'pull_request' / 'pull_request_target': Triggered on 'opened',
        'reopened', 'ready_for_review', 'review_requested', or 'assigned'.
      'pull_request_review': Triggered on 'submitted'.
      'pull_request_review_comment': Triggered on 'created'.
      'workflow_run': Relays a 'pull_request_review' or
        'pull_request_review_comment' run. GitHub hands those events a
        read-only token on PRs from forks, so a no-op workflow runs on them
        and this script handles its completion with a write token, looking
        open PRs up via the Search API and verifying their head SHA.

- Outputs and Return Code:
    Exit 0: Normal completion, whether labels were modified or the event was
      ignored as a no-op.
    Exit 1: Terminated due to missing required environment variables.

- Side Effects:
    Executes REST API requests (GET, DELETE, POST) against GitHub's pull
    request and issue label endpoints:
      - Adds 'stat:awaiting-assignee' on issues and 'stat:awaiting-reviewers'
        on pull requests when the item is new, reopened, transferred, or
        ready for review, when a reviewer is requested or an assignee is
        added, or when the original poster comments or submits a review.
      - Adds 'stat:awaiting-requester' when a responder comments or submits
        a review. Responders are assignees on issues, and assignees plus
        reviewers (requested or already reviewed) on pull requests. Exception:
        before 'pull ready', a repo-member PR responder's comment or COMMENTED
        review that @-mentions other responders (outside quoted lines) without
        @-mentioning the original poster leaves labels unchanged.
      - Deletes conflicting turn labels on turn flips (including
        'stat:awaiting-assignee' on pull requests).
      - Leaves labels unchanged when a review request or an assignee is
        removed ('review_request_removed', 'unassigned'), so removing a
        responder does not hand the turn back to the responders.

- Failure Cases and Ignored Events:
    - Closed or draft items: Activity on closed issues/PRs or draft PRs is
      ignored (no-op).
    - Third-party activity: Comments or reviews from users who are neither the
      original poster nor a responder are ignored (no-op).
    - Bot activity: Items authored by bots (e.g. Copybara) and comments or
      reviews from bots are ignored (no-op).
    - Self-assigned items: If the creator is also assigned to the item,
      comments or reviews are ignored to prevent self-ping-pong (no-op).
    - HTTP 404 on label deletion: Swallowed gracefully (label was already
      absent).
    - Other HTTP errors and network timeouts: Raised as exceptions causing the
      run to fail.
"""

from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence, Set
import datetime
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Final, NamedTuple
import urllib.error
import urllib.parse
import urllib.request

ASSIGNEE_LABEL: Final[str] = "stat:awaiting-assignee"
REVIEWERS_LABEL: Final[str] = "stat:awaiting-reviewers"
REQUESTER_LABEL: Final[str] = "stat:awaiting-requester"
PULL_READY_LABEL: Final[str] = "pull ready"

_REPO_MEMBER_ASSOCIATIONS: Final[frozenset[str]] = frozenset({
    "COLLABORATOR",
    "MEMBER",
    "OWNER",
})
_MENTION_RE: Final[re.Pattern[str]] = re.compile(r"@([\w-]+)")

_ISSUE_RESPONDER_ACTIONS: Final[frozenset[str]] = frozenset({
    # go/keep-sorted start
    "assigned",
    "opened",
    "reopened",
    "transferred",
    # go/keep-sorted end
})
_PR_RESPONDER_ACTIONS: Final[frozenset[str]] = frozenset({
    # go/keep-sorted start
    "assigned",
    "opened",
    "ready_for_review",
    "reopened",
    "review_requested",
    # go/keep-sorted end
})


class LabelChanges(NamedTuple):
  add: Sequence[str] = ()
  remove: Sequence[str] = ()


def _is_bot(user: Mapping[str, Any] | None) -> bool:
  if not user:
    return False
  return user.get("type") == "Bot" or (user.get("login") or "").endswith(
      "[bot]"
  )


def _logins(users: Sequence[Mapping[str, Any] | None]) -> frozenset[str]:
  return frozenset(u["login"].lower() for u in users if u and u.get("login"))


def _body_is_side_talk(
    body: str,
    sender_login: str,
    op_login: str,
    responders: Set[str],
) -> bool:
  """Returns whether `body` @-mentions another responder (unquoted) but not OP."""
  unquoted = "\n".join(
      line for line in body.splitlines() if not line.lstrip().startswith(">")
  )
  mentioned = {mention.lower() for mention in _MENTION_RE.findall(unquoted)}
  other_responders = responders - {sender_login, op_login}
  return bool(mentioned & other_responders) and op_login not in mentioned


def _is_responder_side_talk(
    event_name: str,
    payload: Mapping[str, Any],
    existing_labels: Mapping[str, str],
    is_pr: bool,
    sender_login: str,
    op_login: str,
    responders: Set[str],
) -> bool:
  """Returns whether a PR responder's comment only addresses other responders.

  Before the merge phase (`pull ready`), when a repo-member PR responder posts
  a comment or COMMENTED review that @-mentions another responder (outside
  quoted lines) without @-mentioning the PR author, it is a conversation among
  responders rather than handing the turn back to the author. For any
  COMMENTED review, every attached inline comment in
  `payload["review_comments"]` must also qualify as side talk.
  """
  if not is_pr or PULL_READY_LABEL.lower() in existing_labels:
    return False

  if event_name in ("issue_comment", "pull_request_review_comment"):
    entry = payload.get("comment") or {}
  elif event_name == "pull_request_review":
    entry = payload.get("review") or {}
    if (entry.get("state") or "").upper() != "COMMENTED":
      return False
  else:
    return False

  author_association = (entry.get("author_association") or "").upper()
  if author_association not in _REPO_MEMBER_ASSOCIATIONS:
    return False

  body = entry.get("body") or ""
  if event_name == "pull_request_review":
    review_comments = payload.get("review_comments") or []
    if body.strip() and not _body_is_side_talk(
        body, sender_login, op_login, responders
    ):
      return False
    if review_comments and not all(
        _body_is_side_talk(
            c.get("body") or "", sender_login, op_login, responders
        )
        for c in review_comments
    ):
      return False
    return bool(body.strip() or review_comments)
  return _body_is_side_talk(body, sender_login, op_login, responders)


def determine_label_changes(
    event_name: str,
    payload: Mapping[str, Any],
    reviewers: Set[str] = frozenset(),
) -> LabelChanges:
  """Determines labels to add and remove based on the event.

  `reviewers` holds lowercase logins of the PR's reviewers (requested or
  already reviewed). They count as responders alongside assignees, matching
  the review process where a reviewer, not an assignee, owns the first pass.
  """
  target = payload.get("issue") or payload.get("pull_request")
  if not target:
    return LabelChanges()

  if target.get("state") == "closed" or target.get("draft"):
    return LabelChanges()

  if _is_bot(target.get("user")) or _is_bot(payload.get("sender")):
    return LabelChanges()

  existing_labels: dict[str, str] = {}
  for item in target.get("labels", []):
    name = item if isinstance(item, str) else item.get("name")
    if name:
      existing_labels[name.lower()] = name

  is_pr = "pull_request" in payload or "pull_request" in target
  responder_label = REVIEWERS_LABEL if is_pr else ASSIGNEE_LABEL

  def awaiting_responder() -> LabelChanges:
    to_add = []
    to_remove = []
    if responder_label.lower() not in existing_labels:
      to_add.append(responder_label)
    if REQUESTER_LABEL.lower() in existing_labels:
      to_remove.append(existing_labels[REQUESTER_LABEL.lower()])
    if is_pr and ASSIGNEE_LABEL.lower() in existing_labels:
      to_remove.append(existing_labels[ASSIGNEE_LABEL.lower()])
    return LabelChanges(add=tuple(to_add), remove=tuple(to_remove))

  def awaiting_requester() -> LabelChanges:
    to_add = []
    to_remove = []
    if REQUESTER_LABEL.lower() not in existing_labels:
      to_add.append(REQUESTER_LABEL)
    if responder_label.lower() in existing_labels:
      to_remove.append(existing_labels[responder_label.lower()])
    if is_pr and ASSIGNEE_LABEL.lower() in existing_labels:
      to_remove.append(existing_labels[ASSIGNEE_LABEL.lower()])
    return LabelChanges(add=tuple(to_add), remove=tuple(to_remove))

  action = payload.get("action")
  if (event_name == "issues" and action in _ISSUE_RESPONDER_ACTIONS) or (
      event_name in ("pull_request", "pull_request_target")
      and action in _PR_RESPONDER_ACTIONS
  ):
    return awaiting_responder()

  is_comment_or_review = (
      event_name in ("issue_comment", "pull_request_review_comment")
      and action == "created"
  ) or (event_name == "pull_request_review" and action == "submitted")
  if not is_comment_or_review:
    return LabelChanges()

  sender_login = ((payload.get("sender") or {}).get("login") or "").lower()
  if not sender_login:
    return LabelChanges()

  op_login = ((target.get("user") or {}).get("login") or "").lower()
  # Replying to an inline diff thread submits a COMMENTED review, putting the
  # PR author into `reviewers`.
  responders = _logins(
      [target.get("assignee"), *(target.get("assignees") or [])]
  ) | (reviewers - {op_login})

  is_op = bool(op_login and sender_login == op_login)
  is_responder = sender_login in responders

  if is_op and is_responder:
    return LabelChanges()
  if is_responder:
    if _is_responder_side_talk(
        event_name,
        payload,
        existing_labels,
        is_pr,
        sender_login,
        op_login,
        responders,
    ):
      return LabelChanges()
    return awaiting_requester()
  if is_op:
    return awaiting_responder()
  return LabelChanges()


RELAYED_EVENTS: Final[Mapping[str, str]] = {
    "pull_request_review": "submitted",
    "pull_request_review_comment": "created",
}


def _headers(token: str) -> dict[str, str]:
  return {
      "Authorization": f"Bearer {token}",
      "Accept": "application/vnd.github+json",
      "User-Agent": "TorchTPU-Turn-Tracker",
      "X-GitHub-Api-Version": "2022-11-28",
  }


def _get_json(
    url: str, token: str, *, timeout: float, opener: Callable[..., Any]
) -> Any:
  req = urllib.request.Request(url, headers=_headers(token))
  with opener(req, timeout=timeout) as resp:
    return json.loads(resp.read().decode("utf-8"))


def _parse_iso_timestamp(value: str | None) -> datetime.datetime | None:
  """Parses an ISO-8601 timestamp string, returning None if absent/invalid."""
  if not value:
    return None
  try:
    return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
  except ValueError:
    return None


def _get_paginated_json(
    url: str,
    token: str,
    *,
    timeout: float,
    opener: Callable[..., Any],
) -> Sequence[Any]:
  """Fetches all pages of a GitHub REST list endpoint (`per_page=100`)."""
  sep = "&" if "?" in url else "?"
  results: list[Any] = []
  page = 1
  while True:
    page_url = (
        f"{url}{sep}per_page=100"
        if page == 1
        else f"{url}{sep}per_page=100&page={page}"
    )
    items = _get_json(page_url, token, timeout=timeout, opener=opener)
    results.extend(items)
    if len(items) < 100:
      return results
    page += 1


def _fetch_pr_reviews(
    api_url: str,
    repo: str,
    token: str,
    pr_number: int,
    *,
    timeout: float,
    opener: Callable[..., Any],
) -> Sequence[Mapping[str, Any]]:
  """Fetches all reviews for a pull request across all pages."""
  return _get_paginated_json(
      f"{api_url}/repos/{repo}/pulls/{pr_number}/reviews",
      token,
      timeout=timeout,
      opener=opener,
  )


def _pick_latest_entry(
    entries: Iterable[Mapping[str, Any]],
    actor_login: str,
    *,
    timestamp_key: str,
    cutoff: datetime.datetime | None,
    ignore_pending: bool = False,
) -> Mapping[str, Any] | None:
  """Picks the latest entry by `actor_login` at or before `cutoff`.

  Expects `entries` ordered newest-first so ties on 1-second timestamps (or
  entries without timestamps) prefer the most recent item.

  Args:
    entries: Review or comment objects ordered newest-first.
    actor_login: Lowercase GitHub login of the triggering actor.
    timestamp_key: Key holding the ISO-8601 timestamp (`submitted_at` or
      `created_at`).
    cutoff: Upper-bound timestamp (inclusive) from `workflow_run.created_at`.
      When `None`, no upper-bound time filtering is applied.
    ignore_pending: If True, skips entries with `state == "PENDING"`.

  Returns:
    The newest matching entry, or `None` if no entry matches `actor_login`
    within `cutoff`.
  """
  best_entry: Mapping[str, Any] | None = None
  best_ts: datetime.datetime | None = None
  for entry in entries:
    if ignore_pending and (entry.get("state") or "").upper() == "PENDING":
      continue
    user_login = ((entry.get("user") or {}).get("login") or "").lower()
    if user_login != actor_login:
      continue
    ts = _parse_iso_timestamp(entry.get(timestamp_key))
    if cutoff is not None and ts is not None and ts > cutoff:
      continue
    if best_entry is None or (
        ts is not None and (best_ts is None or ts > best_ts)
    ):
      best_entry = entry
      best_ts = ts
  return best_entry


def _fetch_relayed_entry(
    api_url: str,
    repo: str,
    token: str,
    pr_number: int,
    event_name: str,
    actor_login: str,
    cutoff: datetime.datetime | None,
    *,
    timeout: float,
    opener: Callable[..., Any],
    reviews_cache: MutableMapping[int, Sequence[Mapping[str, Any]]] | None = (
        None
    ),
) -> tuple[str, Mapping[str, Any]] | None:
  """Fetches the actor's newest review or review comment at or before `cutoff`.

  Because `workflow_run` does not carry the triggering review/comment ID, this
  selects the actor's newest entry at or before `workflow_run["created_at"]`
  (best-effort when multiple inline comments are submitted together). API
  errors propagate and fail the run rather than silently skipping side-talk
  detection.

  Args:
    api_url: Base GitHub REST API URL.
    repo: Repository in `owner/repo` format.
    token: GitHub bearer token.
    pr_number: Pull request number.
    event_name: Relayed event name (`pull_request_review` or
      `pull_request_review_comment`).
    actor_login: Lowercase GitHub login of the triggering actor.
    cutoff: Upper-bound timestamp from `workflow_run.created_at`, or `None` to
      disable upper-bound filtering.
    timeout: Request timeout in seconds.
    opener: URL opener callable for dependency injection.
    reviews_cache: Optional per-PR cache populated with the fetched review list
      for `pull_request_review` so callers can reuse it without a duplicate API
      request.

  Returns:
    A `(payload_key, entry)` tuple (`"review"` or `"comment"`), or `None` if no
    matching entry is found.
  """
  base = f"{api_url}/repos/{repo}/pulls/{pr_number}"
  if event_name == "pull_request_review":
    reviews = _fetch_pr_reviews(
        api_url, repo, token, pr_number, timeout=timeout, opener=opener
    )
    if reviews_cache is not None:
      reviews_cache[pr_number] = reviews
    entry = _pick_latest_entry(
        reversed(reviews),
        actor_login,
        timestamp_key="submitted_at",
        cutoff=cutoff,
        ignore_pending=True,
    )
    if entry is None:
      return None
    return ("review", entry)
  if event_name == "pull_request_review_comment":
    comments = _get_json(
        f"{base}/comments?sort=created&direction=desc&per_page=100",
        token,
        timeout=timeout,
        opener=opener,
    )
    entry = _pick_latest_entry(
        comments,
        actor_login,
        timestamp_key="created_at",
        cutoff=cutoff,
    )
    return ("comment", entry) if entry is not None else None
  return None


def resolve_workflow_run(
    api_url: str,
    repo: str,
    token: str,
    payload: Mapping[str, Any],
    *,
    timeout: float = 30.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
    reviews_cache: MutableMapping[int, Sequence[Mapping[str, Any]]] | None = (
        None
    ),
) -> Sequence[tuple[str, Mapping[str, Any]]]:
  """Rebuilds relayed review events from a 'workflow_run' payload.

  Returns one (event_name, payload) pair per open PR whose head is the
  relayed run's head SHA, with the run's actor as the sender and the actor's
  newest matching review or review comment at or before
  `workflow_run.created_at` attached (so side-talk suppression works on
  relayed events; best-effort for batched inline comments, and any GitHub API
  failure propagates to abort the run). Queries the Search API because
  `/commits/{sha}/pulls` omits unmerged fork commits, then fetches each
  candidate PR to check its actual head SHA.

  Args:
    api_url: Base GitHub REST API URL.
    repo: Repository in `owner/repo` format.
    token: GitHub bearer token.
    payload: GitHub `workflow_run` event payload.
    timeout: Request timeout in seconds.
    opener: URL opener callable for dependency injection.
    reviews_cache: Optional mapping populated with `pr_number -> reviews` for
      relayed `pull_request_review` runs so callers can reuse the fetched
      reviews without a duplicate API call. When `None`, fetched review lists
      are not cached.
  """
  run = payload.get("workflow_run") or {}
  event_name = run.get("event")
  head_sha = run.get("head_sha")
  actor = run.get("actor")
  if event_name not in RELAYED_EVENTS or not head_sha or not actor:
    return []

  query = urllib.parse.urlencode(
      {"q": f"repo:{repo} type:pr state:open {head_sha}"}
  )
  search = _get_json(
      f"{api_url}/search/issues?{query}",
      token,
      timeout=timeout,
      opener=opener,
  )
  pulls = [
      _get_json(
          f"{api_url}/repos/{repo}/pulls/{item['number']}",
          token,
          timeout=timeout,
          opener=opener,
      )
      for item in search["items"]
  ]

  actor_login = (actor.get("login") or "").lower()
  cutoff = _parse_iso_timestamp(run.get("created_at"))
  events: list[tuple[str, dict[str, Any]]] = []
  for pr in pulls:
    if (
        pr.get("state") != "open"
        or (pr.get("head") or {}).get("sha") != head_sha
    ):
      continue
    event_payload: dict[str, Any] = {
        "action": RELAYED_EVENTS[event_name],
        "pull_request": pr,
        "sender": actor,
    }
    entry_pair = _fetch_relayed_entry(
        api_url,
        repo,
        token,
        pr["number"],
        event_name,
        actor_login,
        cutoff,
        timeout=timeout,
        opener=opener,
        reviews_cache=reviews_cache,
    )
    if entry_pair is not None:
      key, entry = entry_pair
      event_payload[key] = dict(entry)
      # Fetch inline comments for COMMENTED reviews (both empty-bodied single
      # comments and reviews with a summary body) so side-talk detection checks
      # every inline comment alongside the summary.
      if (
          key == "review"
          and (entry.get("state") or "").upper() == "COMMENTED"
          and entry.get("id") is not None
      ):
        review_id = entry["id"]
        event_payload["review_comments"] = list(
            _get_paginated_json(
                f"{api_url}/repos/{repo}/pulls/{pr['number']}"
                f"/reviews/{review_id}/comments",
                token,
                timeout=timeout,
                opener=opener,
            )
        )
    events.append((event_name, event_payload))
  return events


def fetch_pr_reviewers(
    api_url: str,
    repo: str,
    token: str,
    pr_number: int,
    *,
    timeout: float = 30.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
    reviews: Iterable[Mapping[str, Any]] | None = None,
) -> frozenset[str]:
  """Returns lowercase logins of the PR's reviewers.

  Mirrors the "Reviewers" sidebar: pending review requests plus anyone who
  has already submitted a review. GitHub drops a reviewer from the pending
  list once they submit, so both sources are needed. Pass `reviews` to reuse
  an already-fetched review list; when `None`, all review pages are fetched.
  """
  base = f"{api_url}/repos/{repo}/pulls/{pr_number}"
  requested = _get_json(
      f"{base}/requested_reviewers", token, timeout=timeout, opener=opener
  )
  if reviews is None:
    reviews = _fetch_pr_reviews(
        api_url, repo, token, pr_number, timeout=timeout, opener=opener
    )
  return _logins(requested.get("users") or []) | _logins(
      [r.get("user") for r in reviews if r.get("state") != "PENDING"]
  )


def apply_label_changes(
    api_url: str,
    repo: str,
    token: str,
    issue_number: int,
    to_add: Sequence[str],
    to_remove: Sequence[str],
    *,
    timeout: float = 30.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> None:
  """Executes GitHub REST API requests to update labels."""
  headers = _headers(token)

  for label in to_remove:
    encoded_name = urllib.parse.quote(label)
    url = f"{api_url}/repos/{repo}/issues/{issue_number}/labels/{encoded_name}"
    req = urllib.request.Request(url, headers=headers, method="DELETE")
    try:
      with opener(req, timeout=timeout):
        pass
    except urllib.error.HTTPError as err:
      if err.code != 404:
        raise

  if to_add:
    url = f"{api_url}/repos/{repo}/issues/{issue_number}/labels"
    data = json.dumps({"labels": list(to_add)}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    with opener(req, timeout=timeout):
      pass


def main(opener: Callable[..., Any] = urllib.request.urlopen) -> None:
  token = os.environ.get("GITHUB_TOKEN")  # PY_ENVIRON_OK=ci
  event_path = os.environ.get("GITHUB_EVENT_PATH")  # PY_ENVIRON_OK=ci
  repo = os.environ.get("GITHUB_REPOSITORY")  # PY_ENVIRON_OK=ci
  event_name = os.environ.get("GITHUB_EVENT_NAME")  # PY_ENVIRON_OK=ci
  api_url = os.environ.get(  # PY_ENVIRON_OK=ci
      "GITHUB_API_URL", "https://api.github.com"
  )

  if not (token and event_path and repo and event_name):
    print("Missing required environment variables", file=sys.stderr)
    sys.exit(1)

  event_payload_path = Path(event_path)
  payload = json.loads(event_payload_path.read_text(encoding="utf-8"))

  reviews_cache: dict[int, Sequence[Mapping[str, Any]]] = {}
  if event_name == "workflow_run":
    events = resolve_workflow_run(
        api_url,
        repo,
        token,
        payload,
        opener=opener,
        reviews_cache=reviews_cache,
    )
  else:
    events = [(event_name, payload)]

  for name, event_payload in events:
    target = (
        event_payload.get("issue") or event_payload.get("pull_request") or {}
    )
    issue_number = target.get("number")
    if not issue_number:
      continue

    is_pr = "pull_request" in event_payload or "pull_request" in target
    reviewers = frozenset()
    if is_pr and name in (
        "issue_comment",
        "pull_request_review",
        "pull_request_review_comment",
    ):
      reviewers = fetch_pr_reviewers(
          api_url,
          repo,
          token,
          issue_number,
          opener=opener,
          reviews=reviews_cache.get(issue_number),
      )

    changes = determine_label_changes(name, event_payload, reviewers)
    if not changes.add and not changes.remove:
      continue

    apply_label_changes(
        api_url,
        repo,
        token,
        issue_number,
        changes.add,
        changes.remove,
        opener=opener,
    )


if __name__ == "__main__":
  main()
