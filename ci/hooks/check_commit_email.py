# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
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
"""Reject commits with forbidden author/committer/Co-authored-by emails.

CI rejects commits whose author, committer, or ``Co-authored-by`` trailer uses
a ``root@`` or ``noreply@`` email address.  ``noreply@github.com`` is the only
allowed exception.  The local pre-commit hook additionally rejects emails that
contain the developer machine's hostname.

Usage:
  # local hooks (installed via pre-commit)
  python ci/hooks/check_commit_email.py --pending
  python ci/hooks/check_commit_email.py .git/COMMIT_EDITMSG

  # CI: check all commits in a pull request, including Co-authored-by trailers
  python ci/hooks/check_commit_email.py --base BASE_SHA --head HEAD_SHA
"""

import argparse
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

ALLOWED_NOREPLY_EMAIL = "noreply@github.com"
FORBIDDEN_LOCAL_PARTS = ("root", "noreply")

# "Name <email> 1234567890 +0800"
IDENT_EMAIL_RE = re.compile(r"<([^<>]*)>\s+\d+\s+[+-]\d{4}\s*$")
# Trailers such as "Co-authored-by: Name <email>" (case-insensitive).
CO_AUTHOR_LINE_RE = re.compile(r"^\s*co-authored-by\s*:\s*(.*)$", re.IGNORECASE)
EMAIL_IN_ANGLE_RE = re.compile(r"<([^<>]+)>")
BARE_EMAIL_RE = re.compile(r"[\w.!#$%&'*+/=?^`{|}~-]+@[\w.-]+")


def run_git(*args, check=True):
    return subprocess.run(
        ["git", *args],
        check=check,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def local_hostnames():
    hosts = {"localhost", "localdomain"}
    try:
        host = socket.gethostname().strip().lower()
    except OSError:
        host = ""
    if host:
        hosts.add(host)
        short = host.split(".", 1)[0]
        if short:
            hosts.add(short)
    return {host for host in hosts if host}


def email_rejection_reason(email, check_hostname=True):
    email = email.strip().lower()
    if not email:
        return None
    if "@" in email:
        local_part = email.split("@", 1)[0]
        if local_part in FORBIDDEN_LOCAL_PARTS:
            if email == ALLOWED_NOREPLY_EMAIL:
                return None
            if local_part == "root":
                return "uses forbidden 'root@' email address"
            return (
                "uses forbidden 'noreply@' email address "
                "(only 'noreply@github.com' is allowed)"
            )
    if not check_hostname or "@" not in email:
        return None
    domain = email.rsplit("@", 1)[1]
    for host in local_hostnames():
        if domain == host or domain.endswith("." + host):
            return f"contains local machine hostname '{host}'"
    return None


def check_email(commit, role, name, email, findings, check_hostname=True):
    reason = email_rejection_reason(email, check_hostname=check_hostname)
    if reason:
        findings.append((commit, role, name, email, reason))


def check_commit_message(commit, message, findings, check_hostname=True):
    for line in message.splitlines():
        match = CO_AUTHOR_LINE_RE.match(line)
        if not match:
            continue
        rest = match.group(1).strip()
        emails = EMAIL_IN_ANGLE_RE.findall(rest)
        if emails:
            name = rest[: rest.find("<")].strip()
            for email in emails:
                check_email(
                    commit,
                    "co-authored-by",
                    name,
                    email,
                    findings,
                    check_hostname=check_hostname,
                )
            continue

        bare_emails = BARE_EMAIL_RE.findall(rest)
        if bare_emails:
            for email in bare_emails:
                name = rest.replace(email, "").strip()
                check_email(
                    commit,
                    "co-authored-by",
                    name,
                    email,
                    findings,
                    check_hostname=check_hostname,
                )
        else:
            lowered = rest.lower()
            for local_part in FORBIDDEN_LOCAL_PARTS:
                if local_part + "@" in lowered:
                    if (
                        local_part == "noreply"
                        and ALLOWED_NOREPLY_EMAIL in lowered
                    ):
                        continue
                    findings.append(
                        (
                            commit,
                            "co-authored-by",
                            rest,
                            rest,
                            f"contains forbidden '{local_part}@' email address",
                        )
                    )
                    break


def check_commit(sha, findings):
    # CI rejects root@ and noreply@ (except noreply@github.com). The local
    # hook also catches the developer's hostname, which is not meaningful on
    # a CI runner.
    check_hostname = False
    result = run_git(
        "show", "-s", "--format=%an%x00%ae%x00%cn%x00%ce%x00%B", sha
    )
    parts = result.stdout.split("\x00", 4)
    if len(parts) != 5:
        return
    author_name, author_email, committer_name, committer_email, body = parts
    check_email(
        sha,
        "author",
        author_name.strip(),
        author_email.strip(),
        findings,
        check_hostname=check_hostname,
    )
    check_email(
        sha,
        "committer",
        committer_name.strip(),
        committer_email.strip(),
        findings,
        check_hostname=check_hostname,
    )
    check_commit_message(sha, body, findings, check_hostname=check_hostname)


def commits_in_range(base, head):
    merge_base_result = run_git("merge-base", base, head, check=False)
    if merge_base_result.returncode != 0:
        raise RuntimeError(
            f"cannot find merge base between {base} and {head}: "
            f"{merge_base_result.stderr.strip()}"
        )
    merge_base = merge_base_result.stdout.strip()
    result = run_git("rev-list", "--reverse", f"{merge_base}..{head}")
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def pending_identities():
    identities = []
    for role, var in (
        ("author", "GIT_AUTHOR_IDENT"),
        ("committer", "GIT_COMMITTER_IDENT"),
    ):
        result = run_git("var", var, check=False)
        if result.returncode != 0:
            continue
        line = result.stdout.strip()
        match = IDENT_EMAIL_RE.search(line)
        if not match:
            continue
        email = match.group(1).strip()
        name = line[: match.start()].strip()
        identities.append((role, name, email))
    return identities


def check_pending_identities(findings):
    # The pre-commit hook also runs from `pre-commit run --all-files` in CI,
    # where there is no pending commit identity; the CI workflow checks the
    # PR commit range itself via --base/--head.
    if os.environ.get("GITHUB_ACTIONS") == "true":
        return
    for role, name, email in pending_identities():
        check_email(None, role, name, email, findings)


def check_message_files(message_files, findings):
    for filename in message_files:
        path = Path(filename)
        if not path.is_file():
            continue
        try:
            message = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        check_commit_message(None, message, findings)


def report(findings):
    if not findings:
        print("Commit author/committer emails check passed.")
        return 0

    print("ERROR: commit author/committer email check failed.")
    print("Do not use root@ or noreply@ emails (except noreply@github.com).")
    for commit, role, name, email, reason in findings:
        where = f"commit {commit[:12]}" if commit else "pending commit"
        print(f"  - {where} {role}: {name} <{email}> ({reason})")
    print("Configure a real git identity and amend/recreate the commit(s):")
    print('    git config --global user.name "Your Name"')
    print('    git config --global user.email "you@example.com"')
    return 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Check commit author/committer emails."
    )
    parser.add_argument(
        "--base",
        help="Base commit/ref of the commit range to check (CI mode).",
    )
    parser.add_argument(
        "--head",
        help="Head commit/ref of the commit range to check (CI mode).",
    )
    parser.add_argument(
        "--pending",
        action="store_true",
        help="Only check the pending commit identity from git.",
    )
    parser.add_argument(
        "message_files",
        nargs="*",
        help="Commit message files to check for Co-authored-by trailers.",
    )
    args = parser.parse_args(argv)

    if args.base or args.head:
        if not args.base or not args.head:
            parser.error("--base and --head must be used together")
        findings = []
        try:
            commits = commits_in_range(args.base, args.head)
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        for sha in commits:
            check_commit(sha, findings)
        return report(findings)

    findings = []
    if args.pending:
        check_pending_identities(findings)
        return report(findings)

    check_pending_identities(findings)
    check_message_files(args.message_files, findings)
    return report(findings)


if __name__ == "__main__":
    sys.exit(main())
