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
"""
Check that the identity used by `git commit` belongs to a real GitHub account.

For the author and the committer of the commit being created, the GitHub login
is taken from `git config github.user` (when the identity uses the configured
`user.email`) or from the identity name otherwise. The email must then be one
of the verified emails of that login. GitHub noreply emails
(`<id>+<login>@users.noreply.github.com`) are not accepted. Evidence is
collected in this order:

1. A token in GITHUB_TOKEN / GH_TOKEN (or from `gh auth token`) that belongs to
   the login: the email must be a verified entry of `GET /user/emails`. This
   is authoritative; it needs the `user:email` scope (classic token) or the
   "Email addresses: read" permission (fine-grained token).
2. Public data: the account GitHub links to the email in the commit / user
   search, or the public profile email of the login.

The token, when present, is sent with every request: the anonymous rate limit
(60 requests per hour per IP) is easily used up behind a shared proxy.

Commits made as `root` (identity name, GitHub login or email local part) are
always rejected. Every commit is checked again from scratch; the check is
skipped in CI.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

API_URL = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
HTTP_TIMEOUT_SECONDS = 15

LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
EMAIL_RE = re.compile(
    r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*"
    r"\.[A-Za-z]{2,}$"
)
NOREPLY_RE = re.compile(
    r"(@(.+\.)?noreply\.github\.com|^noreply@github\.com)$", re.IGNORECASE
)
# Domains git falls back to when no email is configured, or that can never
# receive the GitHub verification mail.
UNDELIVERABLE_DOMAIN_RE = re.compile(
    r"(^|\.)(localhost|localdomain|local|lan|home|invalid|test|example"
    r"|example\.(com|org|net))$",
    re.IGNORECASE,
)


class NetworkError(Exception):
    pass


class RateLimitError(NetworkError):
    pass


class IdentityError(Exception):
    pass


class GitHubAPI:
    def __init__(self, token=None, api_url=API_URL):
        self.token = token
        self.api_url = api_url

    def get(self, path):
        """Return (status, json_body). Raise NetworkError if unreachable."""
        request = urllib.request.Request(self.api_url + path)
        request.add_header("Accept", "application/vnd.github+json")
        request.add_header("X-GitHub-Api-Version", "2022-11-28")
        request.add_header("User-Agent", "paddle-check-github-identity")
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(
                request, timeout=HTTP_TIMEOUT_SECONDS
            ) as response:
                return response.status, json.loads(response.read() or b"null")
        except urllib.error.HTTPError as e:
            try:
                body = json.loads(e.read() or b"null")
            except ValueError:
                body = None
            if e.code == 429 or (
                e.code == 403 and e.headers.get("X-RateLimit-Remaining") == "0"
            ):
                raise RateLimitError(
                    f"GitHub API rate limit exceeded ({path.split('?')[0]})"
                ) from None
            return e.code, body
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise NetworkError(f"cannot reach {self.api_url}: {e}") from None


def _same_login(a, b):
    return bool(a) and bool(b) and a.lower() == b.lower()


def check_not_root(name, login, email):
    if "root" in (name.lower(), login.lower(), email.lower().split("@")[0]):
        raise IdentityError(
            "committing as root is not allowed; configure your own identity "
            "with `git config user.name` / `git config user.email`"
        )


def check_format(login, email):
    if not email:
        raise IdentityError("the email is empty")
    if not EMAIL_RE.match(email):
        raise IdentityError(f"'{email}' is not a valid email address")
    if NOREPLY_RE.search(email):
        raise IdentityError(
            f"GitHub noreply email '{email}' is not allowed; commit with a "
            "real email verified on your GitHub account"
        )
    domain = email.rsplit("@", 1)[1]
    if UNDELIVERABLE_DOMAIN_RE.search(domain):
        raise IdentityError(
            f"'{email}' uses the undeliverable domain '{domain}', it cannot "
            "be a verified GitHub email (git may have guessed it from the "
            "hostname because user.email is not set)"
        )
    if not login or not LOGIN_RE.match(login):
        raise IdentityError(
            f"'{login}' is not a valid GitHub login; set it with "
            "`git config github.user <login>` or use the login as user.name"
        )


def _get_user(api, login):
    """Return the account of login, raise IdentityError if it does not exist.

    `/search/users` has its own rate limit, so it is the fallback when the
    core limit of a shared egress IP is used up.
    """
    quoted = urllib.parse.quote(login)
    try:
        status, user = api.get(f"/users/{quoted}")
    except RateLimitError:
        status, body = api.get(f"/search/users?q=user:{quoted}")
        user = None
        if status == 200:
            user = next(
                (
                    item
                    for item in body.get("items", [])
                    if _same_login(item.get("login"), login)
                ),
                None,
            )
            status = 200 if user else 404
        elif status == 422:
            status = 404
    if status == 404:
        raise IdentityError(f"GitHub account '{login}' does not exist")
    if status != 200:
        raise NetworkError(f"cannot query GitHub account '{login}': {status}")
    return user


def _verify_with_token(api, login, email):
    """Return a method string on success, None if the token cannot decide."""
    if not api.token:
        return None
    status, user = api.get("/user")
    if status == 401:
        raise IdentityError(
            "the GitHub token in GITHUB_TOKEN / GH_TOKEN is invalid or expired"
        )
    if status != 200 or not _same_login(user.get("login"), login):
        return None
    status, emails = api.get("/user/emails?per_page=100")
    if status != 200 or not isinstance(emails, list):
        return None
    for entry in emails:
        if entry.get("email", "").lower() == email.lower():
            if not entry.get("verified"):
                raise IdentityError(
                    f"'{email}' is bound to '{login}' but not verified yet; "
                    "verify it at https://github.com/settings/emails"
                )
            return "token (/user/emails)"
    raise IdentityError(
        f"'{email}' is not an email of '{login}'; add and verify it at "
        "https://github.com/settings/emails"
    )


def _linked_logins(api, email):
    """Return the accounts GitHub links to email in commit / user search."""
    quoted = urllib.parse.quote(email)
    logins = set()
    status, body = api.get(
        f"/search/commits?q=author-email:{quoted}&per_page=20"
    )
    if status == 200:
        for item in body.get("items", []):
            author = item.get("author") or {}
            if author.get("login"):
                logins.add(author["login"])
    status, body = api.get(f"/search/users?q={quoted}+in:email&per_page=5")
    if status == 200:
        logins.update(item["login"] for item in body.get("items", []))
    return logins


def _verify_public(api, login, email):
    logins = _linked_logins(api, email)
    if any(_same_login(other, login) for other in logins):
        return "GitHub search"
    if logins:
        raise IdentityError(
            f"'{email}' belongs to GitHub account "
            f"{', '.join(sorted(logins))}, not to '{login}'"
        )
    user = _get_user(api, login)
    if (user.get("email") or "").lower() == email.lower():
        return "public profile email"
    raise IdentityError(
        f"cannot prove that '{email}' belongs to '{login}' from public "
        f"data; export GITHUB_TOKEN (a token of '{login}' with the "
        "user:email scope) so that the hook can read your verified emails"
    )


def verify_identity(api, login, email):
    """Return how the identity was verified; raise IdentityError if invalid."""
    check_format(login, email)
    return _verify_with_token(api, login, email) or _verify_public(
        api, login, email
    )


def _git(*args):
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, check=False
    )
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def _ident(kind):
    code, out, err = _git("var", f"GIT_{kind}_IDENT")
    if code != 0:
        raise IdentityError(f"cannot determine the {kind.lower()}: {err}")
    match = re.match(r"^(.*?) <(.*)> \d+ [+-]\d{4}$", out)
    if not match:
        raise IdentityError(f"cannot parse the {kind.lower()} '{out}'")
    return match.group(1), match.group(2)


def collect_identities():
    """Return [(role, name, email, login)] of the commit being created."""
    github_user = _git("config", "--get", "github.user")[1]
    user_email = _git("config", "--get", "user.email")[1]
    identities = []
    for kind in ("AUTHOR", "COMMITTER"):
        name, email = _ident(kind)
        if any(email == seen[2] and name == seen[1] for seen in identities):
            continue
        uses_config = github_user and email.lower() == user_email.lower()
        login = github_user if uses_config else name
        identities.append((kind.lower(), name, email, login))
    return identities


def find_token():
    for var in ("GITHUB_TOKEN", "GH_TOKEN"):
        if os.environ.get(var):
            return os.environ[var]
    if shutil.which("gh"):
        try:
            result = subprocess.run(
                ["gh", "auth", "token"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    return None


def in_ci():
    return any(
        os.environ.get(var, "").lower() not in ("", "0", "false")
        for var in ("CI", "GITHUB_ACTIONS")
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n")[0])
    parser.add_argument("filenames", nargs="*", help="ignored")
    parser.parse_args(argv)

    if in_ci():
        return 0

    try:
        identities = collect_identities()
    except IdentityError as e:
        print(f"[github-identity] {e}", file=sys.stderr)
        return 1

    api = GitHubAPI(token=find_token())

    failed = False
    for role, name, email, login in identities:
        try:
            check_not_root(name, login, email)
            method = verify_identity(api, login, email)
        except IdentityError as e:
            print(
                f"[github-identity] {role} '{name} <{email}>' is rejected: {e}",
                file=sys.stderr,
            )
            failed = True
            continue
        except NetworkError as e:
            if isinstance(e, RateLimitError):
                hint = "Export GITHUB_TOKEN to use the authenticated rate limit"
            else:
                hint = (
                    "Set https_proxy if GitHub is only reachable through a "
                    "proxy"
                )
            print(
                f"[github-identity] cannot verify {role} '{name} <{email}>': "
                f"{e}. {hint}, or skip once with SKIP=github-identity.",
                file=sys.stderr,
            )
            failed = True
            continue
        print(
            f"[github-identity] {role} <{email}> is verified as GitHub "
            f"account '{login}' via {method}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
