# /// script
# requires-python = ">=3.12"
# dependencies = ["internetarchive==5.12.1", "requests"]
# ///
"""Copies the project's GitHub presence to the Internet Archive: the git history and every issue, pull request,
discussion and release as JSON in a dated item, each release's files in an item of their own, and the pages changed
since the last run to the Wayback Machine.

Why: on 13/11/2026 Hookshot, another Switch 2 recomp, vanished from GitHub with its author's account, issues and
releases included; only what others had saved on archive.org was left. A takedown or a suspended account here would
take the issues, discussions and releases with it.

Runs from .github/workflows/archive.yml once a day, with IA_ACCESS_KEY_ID and IA_SECRET_ACCESS_KEY (archive.org's
S3 keys, archive.org/account/s3.php) and GH_TOKEN. By hand it prints what it would do unless --apply.

Usage: uv run tools/github/archive.py snapshot BUNDLE [--apply]   (BUNDLE: `git bundle create repo.bundle --all`)
       uv run tools/github/archive.py releases [--apply]
       uv run tools/github/archive.py wayback [--hours 74] [--max 120] [--apply]
"""

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

import internetarchive as ia
import requests

REPO = os.environ.get("GITHUB_REPOSITORY", "adriadam10/mkw-recomp")
SLUG = REPO.replace("/", "-")
URL = f"https://github.com/{REPO}"
# The Wayback Machine takes about six captures a minute from one account (SPN2); one every 12 s stays under it
WAYBACK_GAP_S = 12
# It also drops the connection from a runner's address now and then (13-17/11/2026: «Connection refused» or a TLS
# timeout on 30-60 % of the pages, the rest saved). Each page is tried again after these waits (hypothesis: the block
# lasts minutes; the next runs' logs say whether the second try gets through), and after this many pages in a row
# that still fail the address counts as blocked for the day and the rest wait for tomorrow's run.
WAYBACK_RETRY_WAITS_S = (60, 180)
WAYBACK_BLOCKED_AFTER = 5
# A page saved in the last day is not captured again: the run looks three days back, so what failed one day is
# retried on the next two without spending captures on what is already there.
WAYBACK_FRESH = "1d"

DISCUSSIONS = """
query($owner: String!, $name: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    discussions(first: 20, after: $after) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number title url createdAt updatedAt closed body author { login } category { name }
        comments(first: 100) {
          nodes {
            author { login } createdAt body
            replies(first: 100) { nodes { author { login } createdAt body } }
          }
        }
      }
    }
  }
}"""


def api(path: str) -> list | dict:
    out = subprocess.run(
        ["gh", "api", "--paginate", "--slurp", f"repos/{REPO}/{path}"], capture_output=True, text=True, check=True
    ).stdout
    pages = json.loads(out)
    return [x for p in pages for x in p] if pages and isinstance(pages[0], list) else pages[0]


def discussions() -> list[dict]:
    owner, name = REPO.split("/")
    found, after = [], None
    while True:
        args = ["gh", "api", "graphql", "-f", f"query={DISCUSSIONS}", "-f", f"owner={owner}", "-f", f"name={name}"]
        if after:
            args += ["-f", f"after={after}"]
        page = json.loads(subprocess.run(args, capture_output=True, text=True, check=True).stdout)
        d = page["data"]["repository"]["discussions"]
        found += d["nodes"]
        if not d["pageInfo"]["hasNextPage"]:
            return found
        after = d["pageInfo"]["endCursor"]


def export() -> dict:
    """Everything GitHub shows of the project but git: issues and pull requests with their comments and reviews,
    discussions with their replies, releases with their files' names."""
    pulls = api("pulls?state=all&per_page=100")
    for p in pulls:
        p["reviews"] = api(f"pulls/{p['number']}/reviews?per_page=100")
    return {
        "repo": REPO,
        "exported": datetime.now(UTC).isoformat(timespec="seconds"),
        "issues": api("issues?state=all&per_page=100"),
        "issue_comments": api("issues/comments?per_page=100"),
        "pulls": pulls,
        "pull_comments": api("pulls/comments?per_page=100"),
        "discussions": discussions(),
        "releases": api("releases?per_page=100"),
        "labels": api("labels?per_page=100"),
    }


def metadata(title: str, description: str) -> dict:
    return {
        "mediatype": "software",
        "collection": "open_source_software",
        "title": title,
        "description": description,
        "source": URL,
        "subject": ["github", "recompilation", "mkw-recomp"],
    }


def upload(identifier: str, files: dict[str, str], meta: dict, apply: bool) -> list[str]:
    """Uploads one file at a time and returns those archive.org refuses for their content (HTTP 400), so that one does
    not stop the rest: on 29/12/2026 it refused a zip that was whole («error checking archive file») and the run ended
    there. Anything else (keys, network) still raises."""
    print(f"{identifier}: {', '.join(files)}", flush=True)
    refused = []
    if not apply:
        return refused
    size = str(sum(Path(f).stat().st_size for f in files.values()))
    for i, (name, path) in enumerate(files.items(), 1):
        try:
            for r in ia.upload(
                identifier,
                files={name: path},
                metadata=meta,
                headers={"x-archive-size-hint": size},
                queue_derive=i == len(files),
                retries=5,
                retries_sleep=30,
                verbose=False,
            ):
                r.raise_for_status()
        except requests.HTTPError as e:
            if e.response is None or e.response.status_code != 400:
                raise
            refused.append(name)
            print(f"::warning::{identifier}: archive.org refused {name}: {e}", flush=True)
    return refused


def snapshot(bundle: Path, apply: bool) -> None:
    """A dated item, as iagitup names them (github.com-OWNER-REPO_-_DATE), so the copies of each day stay apart."""
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / f"{SLUG}-github.json.gz"
        with gzip.open(dump, "wt", encoding="utf-8") as f:
            json.dump(export(), f)
        files = {bundle.name: str(bundle), dump.name: str(dump)}
        meta = metadata(
            f"{REPO} (GitHub) {day}",
            f"The git history of <a href='{URL}'>{URL}</a> (<code>git clone {bundle.name}</code>) and every issue, "
            "pull request, discussion and release on GitHub as JSON, copied the same day.",
        )
        if refused := upload(f"github.com-{SLUG}_-_{day}", files, meta, apply):
            sys.exit(f"snapshot incomplete: {', '.join(refused)} refused")


def releases(apply: bool) -> None:
    """Each published release's files, an item per tag: only those the item lacks, so a run cut short (the job's time
    limit, a refused file) is completed by the next ones. archive.org lists a file some time after taking it, so an
    item it is still working on is left for the next run instead of uploading the same files again."""
    for rel in api("releases?per_page=100"):
        if rel["draft"] or not rel["assets"]:
            continue
        identifier = f"{SLUG}-{rel['tag_name']}"
        item = ia.get_item(identifier)
        there = {(f["name"], int(f.get("size") or 0)) for f in item.files}
        missing = [a["name"] for a in rel["assets"] if (a["name"], a["size"]) not in there]
        if not missing:
            continue
        if item.item_metadata.get("pending_tasks"):
            print(f"::warning::{identifier}: {len(missing)} files not listed yet, archive.org is still working on it")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            if apply:
                only = [x for name in missing for x in ("-p", name)]
                subprocess.run(["gh", "release", "download", rel["tag_name"], "-R", REPO, "-D", tmp, *only], check=True)
            files = {name: str(Path(tmp) / name) for name in missing}
            notes = (rel["body"] or "").replace("\n", "<br>")
            meta = metadata(
                f"{REPO} {rel['tag_name']}", f"Release <a href='{rel['html_url']}'>{rel['tag_name']}</a>.<br>{notes}"
            )
            meta["date"] = rel["published_at"][:10]
            upload(identifier, files, meta, apply)


def changed_pages(hours: float, most: int) -> list[str]:
    since = datetime.now(UTC) - timedelta(hours=hours)
    stamp = since.strftime("%Y-%m-%dT%H:%M:%SZ")
    pages = [URL, f"{URL}/issues", f"{URL}/pulls", f"{URL}/discussions", f"{URL}/releases"]
    pages += [i["html_url"] for i in api(f"issues?state=all&since={stamp}&per_page=100")]
    pages += [d["url"] for d in discussions() if d["updatedAt"] >= stamp]
    return pages[:most]


class DayCapReached(Exception):
    """The Wayback Machine's daily cap of captures for the whole host (github.com, shared with everyone)."""


def save_page(page: str, auth: str) -> None:
    """One Save Page Now request; network errors are retried after WAYBACK_RETRY_WAITS_S, refusals are not."""
    form = {"url": page, "skip_first_archive": "1", "if_not_archived_within": WAYBACK_FRESH}
    req = urllib.request.Request(
        "https://web.archive.org/save",
        data=urllib.parse.urlencode(form).encode(),
        headers={"Authorization": auth, "Accept": "application/json"},
    )
    for wait in (*WAYBACK_RETRY_WAITS_S, None):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                reply = json.load(r)
            break
        except urllib.error.HTTPError:
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            if wait is None:
                raise
            print(f"  {e}, again in {wait} s", file=sys.stderr)
            time.sleep(wait)
    message = str(reply.get("message", ""))
    # With if_not_archived_within a page saved lately comes back without a job: «The same snapshot had been made…»
    # (wording from memory of SPN2's docs, not seen in a log yet)
    if "job_id" not in reply and "had been made" not in message:
        message = message or str(reply)
        if "times today" in message:
            raise DayCapReached(message)
        raise RuntimeError(message)


def wayback(hours: float, most: int, apply: bool) -> None:
    """Save Page Now for the pages changed in the last hours. A page it refuses is reported and the rest go on; the
    run fails only when nothing could be saved (bad keys, a code error), since partial saves are archive.org's limits
    and the pages left out are retried on the next runs. Nor does it fail when the day's cap for github.com is already
    spent on the first page (29/12/2026): others used it up, and nothing here can change that."""
    auth = f"LOW {os.environ.get('IA_ACCESS_KEY_ID', '')}:{os.environ.get('IA_SECRET_ACCESS_KEY', '')}"
    pages = changed_pages(hours, most)
    saved = failed = in_a_row = 0
    capped = False
    for i, page in enumerate(pages):
        print(page)
        if not apply:
            continue
        if i:
            time.sleep(WAYBACK_GAP_S)
        try:
            save_page(page, auth)
            saved += 1
            in_a_row = 0
        except DayCapReached as e:
            print(f"  stopping: {e}", file=sys.stderr)
            capped = True
            break
        except Exception as e:  # noqa: BLE001 - one refused page must not stop the others
            failed += 1
            in_a_row += 1
            print(f"  not saved: {e}", file=sys.stderr)
            if in_a_row >= WAYBACK_BLOCKED_AFTER:
                print(f"  stopping: {in_a_row} pages in a row refused, the address looks blocked", file=sys.stderr)
                break
    if not apply:
        return
    summary = f"Wayback: {saved} of {len(pages)} pages saved, {failed} refused, the rest left for the next run"
    print(f"::warning::{summary}" if saved < len(pages) else summary)
    if pages and not saved and (failed or not capped):
        sys.exit("no page saved")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("bundle", type=Path)
    sub.add_parser("releases")
    w = sub.add_parser("wayback")
    w.add_argument("--hours", type=float, default=74, help="pages changed in the last HOURS (the first run: 100000)")
    w.add_argument("--max", type=int, default=120, help="at most MAX pages (one every 12 s)")
    for sp in sub.choices.values():
        sp.add_argument("--apply", action="store_true")
    a = p.parse_args()
    if a.cmd == "snapshot":
        snapshot(a.bundle, a.apply)
    elif a.cmd == "releases":
        releases(a.apply)
    else:
        wayback(a.hours, a.max, a.apply)


if __name__ == "__main__":
    main()
