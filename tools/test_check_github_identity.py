#! /usr/bin/env python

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
TestCases for codestyle/check_github_identity.py
"""

import io
import os
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from email.message import Message
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "codestyle"))

import check_github_identity as cgi

USER = {"login": "alice", "id": 1001, "email": None}


def setUpModule():
    # Keep the tests independent of the host and its DNS configuration.
    for attr, value in (
        ("gethostname", "Build-7"),
        ("getfqdn", "Build-7.corp.net."),
    ):
        patcher = mock.patch.object(cgi.socket, attr, return_value=value)
        patcher.start()
        unittest.addModuleCleanup(patcher.stop)


class FakeAPI:
    """Routes map a lower-cased path (query included only if present in the
    key) to (status, body) or to an exception instance."""

    def __init__(self, routes, token=None, network_error=False):
        self.routes = routes
        self.token = token
        self.network_error = network_error
        self.calls = []

    def get(self, path):
        self.calls.append(path)
        if self.network_error:
            raise cgi.NetworkError("unreachable")
        path = path.lower()
        result = self.routes.get(path, self.routes.get(path.split("?")[0]))
        if result is None:
            return 404, {"message": "Not Found"}
        if isinstance(result, Exception):
            raise result
        return result


def commits(*logins):
    return (200, {"items": [{"author": {"login": x}} for x in logins]})


def public_routes(user=USER, commit_logins=(), user_logins=()):
    return {
        "/users/alice": (200, user),
        "/search/commits": commits(*commit_logins),
        "/search/users": (200, {"items": [{"login": x} for x in user_logins]}),
    }


RATE_LIMITED = cgi.RateLimitError("rate limit")


class TestCheckNotRoot(unittest.TestCase):
    def test_allows_normal_identity(self):
        cgi.check_not_root("Alice", "alice", "alice@company.com")
        cgi.check_not_root("rooter", "groot", "root.cause@company.com")

    def test_rejects_root(self):
        for name, login, email in [
            ("root", "alice", "alice@company.com"),
            ("Alice", "ROOT", "alice@company.com"),
            ("Alice", "alice", "root@company.com"),
            ("Alice", "alice", "Root@node1.localdomain"),
        ]:
            with self.assertRaisesRegex(cgi.IdentityError, "root is not"):
                cgi.check_not_root(name, login, email)


class TestCheckFormat(unittest.TestCase):
    def test_valid(self):
        cgi.check_format("alice", "alice@company.com")
        cgi.check_format("a-b-1", "a.b+tag@mail.example.cn")

    def test_rejects_bad_email(self):
        for email in ["", "alice", "alice@", "alice@host", "a b@x.com"]:
            with self.assertRaises(cgi.IdentityError, msg=email):
                cgi.check_format("alice", email)

    def test_rejects_undeliverable_domain(self):
        for email in [
            "root@node1.localdomain",
            "alice@localhost.localdomain",
            "alice@mac.local",
            "alice@example.com",
            "alice@foo.invalid",
        ]:
            with self.assertRaises(cgi.IdentityError, msg=email):
                cgi.check_format("alice", email)

    def test_rejects_bad_login(self):
        for login in ["", "Alice Smith", "-alice", "alice-", "a--b", "a" * 40]:
            with self.assertRaises(cgi.IdentityError, msg=login):
                cgi.check_format(login, "alice@company.com")


class TestCheckNotHostname(unittest.TestCase):
    def test_local_hostnames_are_normalized(self):
        self.assertEqual(cgi.local_hostnames(), {"build-7", "build-7.corp.net"})

    def test_reverse_dns_does_not_add_numeric_hostname(self):
        with mock.patch.object(
            cgi.socket, "getfqdn", return_value="1.test.in-addr.arpa."
        ):
            self.assertEqual(cgi.local_hostnames(), {"build-7"})
            cgi.check_not_hostname("alice1@company.com")

    def test_rejects_hostname_embedded_in_email(self):
        for email in (
            "alice@BUILD-7.corp.net",
            "build-7@company.com",
            "alice@mybuild-77.com",
            "alice@build-7",
        ):
            with self.subTest(email=email):
                api = FakeAPI({}, token="t")
                with self.assertRaisesRegex(
                    cgi.IdentityError, "contains the local hostname"
                ) as caught:
                    cgi.verify_identity(api, "Alice", "alice", email)
                self.assertNotIn("build-7", str(caught.exception).lower())
                self.assertEqual(api.calls, [])

    def test_rejects_email_embedded_in_hostname(self):
        api = FakeAPI({})
        with (
            mock.patch.object(
                cgi.socket,
                "gethostname",
                return_value="prefix-ALICE@company.com-suffix",
            ),
            self.assertRaisesRegex(
                cgi.IdentityError, "local hostname"
            ) as caught,
        ):
            cgi.verify_identity(api, "Alice", "alice", "alice@company.com")
        self.assertNotIn("alice@company.com", str(caught.exception).lower())
        self.assertEqual(api.calls, [])

    def test_short_hostname_is_checked(self):
        with (
            mock.patch.object(cgi.socket, "gethostname", return_value="Z7"),
            self.assertRaisesRegex(cgi.IdentityError, "local hostname"),
        ):
            cgi.check_not_hostname("alice@x-z7.company.com")

    def test_allows_unrelated_email(self):
        cgi.check_not_hostname("alice@company.com")


class TestCommitMessage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "COMMIT_EDITMSG"

    def run_hook(self):
        with (
            mock.patch.object(cgi, "collect_identities") as identities,
            mock.patch.object(cgi, "find_token") as token,
            mock.patch.object(cgi, "GitHubAPI") as api,
            mock.patch.object(sys, "stderr", new_callable=io.StringIO) as err,
            mock.patch.object(sys, "stdout", new_callable=io.StringIO) as out,
        ):
            code = cgi.main(["--commit-msg", str(self.path)])
        identities.assert_not_called()
        token.assert_not_called()
        api.assert_not_called()
        return code, out.getvalue() + err.getvalue()

    def test_rejects_hostname_anywhere_without_echoing_message(self):
        for message in (
            "Fix BUILD-7 startup",
            "Fix startup\n\nSeen on build-7.corp.net.\n",
            "Fix startup\n\nSigned-off-by: Alice <alice@Build-7>\n",
            "Fix startup\n\n# Co-authored-by: Build-7 <alice@company.com>\n",
            "Fix startup\n\nSee https://build-7:8080/path\n",
        ):
            with self.subTest(message=message):
                self.path.write_text(message, encoding="utf-8")
                code, output = self.run_hook()
                self.assertEqual(code, 1)
                self.assertIn(
                    "commit message contains the local hostname", output
                )
                self.assertNotIn("build-7", output.lower())
                self.assertNotIn("Fix", output)

    def test_allows_unrelated_message_without_modifying_it(self):
        message = "Fix startup\n\nCheck the hostname before connecting.\n"
        self.path.write_text(message, encoding="utf-8")
        self.assertEqual(self.run_hook(), (0, ""))
        self.assertEqual(self.path.read_text(encoding="utf-8"), message)

    def test_hostname_boundaries_and_generic_names(self):
        with mock.patch.object(
            cgi,
            "local_hostnames",
            return_value={"dev", "ab", "123", "localhost"},
        ):
            self.path.write_text(
                "Develop devtools on localhost: fix ab 123 and dev-2",
                encoding="utf-8",
            )
            self.assertEqual(self.run_hook(), (0, ""))
            self.path.write_text("Connect to DEV.company.com", encoding="utf-8")
            self.assertEqual(self.run_hook()[0], 1)

    def test_ignores_editor_comments_and_verbose_diff(self):
        for marker in ("#", ";", "//"):
            with (
                self.subTest(marker=marker),
                mock.patch.object(
                    cgi, "_comment_markers", return_value=(marker,)
                ),
            ):
                self.path.write_text(
                    "Fix startup\n\n"
                    f"{marker} On branch build-7\n"
                    f"{marker}\tmodified:   src/build-7/test.py\n"
                    f"{marker} ------------------------ >8 ------------------------\n"
                    "diff --git a/file b/file\n+build-7\n"
                    f"{marker} Co-authored-by: root <root@company.com>\n",
                    encoding="utf-8",
                )
                self.assertEqual(self.run_hook(), (0, ""))

    def test_trailer_parse_failure_blocks_commit_without_echoing_git_error(
        self,
    ):
        self.path.write_text(
            "Subject\n\nCo-authored-by: alice <alice@company.com>",
            encoding="utf-8",
        )
        with mock.patch.object(
            cgi, "_git", return_value=(1, "", "error at build-7")
        ):
            code, output = self.run_hook()
        self.assertEqual(code, 1)
        self.assertIn("cannot parse commit trailers", output)
        self.assertNotIn("build-7", output)

    def test_non_utf8_message_can_be_passed_back_to_git(self):
        self.path.write_bytes(b"Invalid: \xff\n\nBody\n")
        self.assertEqual(self.run_hook(), (0, ""))

    def test_missing_message_blocks_commit(self):
        code, output = self.run_hook()
        self.assertEqual(code, 1)
        self.assertIn("cannot read the commit message", output)

    def test_ci_does_not_skip_explicit_message_check(self):
        self.path.write_bytes(b"Non-UTF8: \xff\n\nBUILD-7")
        with mock.patch.dict(os.environ, {"CI": "true"}):
            self.assertEqual(self.run_hook()[0], 1)


class TestNoreply(unittest.TestCase):
    def test_all_noreply_addresses_are_rejected_without_network(self):
        for email in (
            "1001+alice@users.noreply.github.com",
            "Alice@Users.NoReply.GitHub.com",
            "noreply@github.com",
            "NoReply@company.com",
            "no-reply+alice@company.com",
            "alice@no-reply.company.com",
            "alice+noreply@company.com",
        ):
            with self.subTest(email=email):
                api = FakeAPI(
                    public_routes(commit_logins=("alice",)), token="t"
                )
                with self.assertRaisesRegex(cgi.IdentityError, "noreply"):
                    cgi.verify_identity(api, "Alice", "alice", email)
                self.assertEqual(api.calls, [])

    def test_unrelated_address_is_still_checked(self):
        api = FakeAPI(public_routes(commit_logins=("alice",)))
        self.assertEqual(
            cgi.verify_identity(
                api, "Alice", "alice", "noreplyteam@company.com"
            ),
            "GitHub search",
        )


class TestRateLimitFallback(unittest.TestCase):
    def search_user(self, *items):
        return (200, {"items": [{"login": x, "id": i} for x, i in items]})

    def test_account_found_via_user_search(self):
        routes = public_routes()
        routes["/users/alice"] = RATE_LIMITED
        routes["/search/users?q=user:alice"] = self.search_user(("Alice", 1))
        with self.assertRaisesRegex(cgi.IdentityError, "cannot prove"):
            cgi.verify_identity(
                FakeAPI(routes), "Alice", "alice", "alice@company.com"
            )

    def test_missing_account_via_user_search(self):
        routes = public_routes()
        routes["/users/alice"] = RATE_LIMITED
        routes["/search/users?q=user:alice"] = (422, {"message": "Validation"})
        with self.assertRaisesRegex(cgi.IdentityError, "does not exist"):
            cgi.verify_identity(
                FakeAPI(routes), "Alice", "alice", "alice@company.com"
            )

    def test_public_search_does_not_need_core_api(self):
        routes = public_routes(commit_logins=("alice",))
        routes["/users/alice"] = RATE_LIMITED
        api = FakeAPI(routes)
        self.assertEqual(
            cgi.verify_identity(api, "Alice", "alice", "alice@company.com"),
            "GitHub search",
        )
        self.assertNotIn("/users/alice", api.calls)

    def test_search_rate_limited_too(self):
        api = FakeAPI({"/search/commits": RATE_LIMITED})
        with self.assertRaises(cgi.RateLimitError):
            cgi.verify_identity(api, "Alice", "alice", "alice@company.com")


class TestGitHubAPI(unittest.TestCase):
    def setUp(self):
        self.api = cgi.GitHubAPI(api_url="https://api.github.com")
        patcher = mock.patch.object(cgi.urllib.request, "urlopen")
        self.urlopen = patcher.start()
        self.addCleanup(patcher.stop)

    def http_error(self, status, body=b"{}", remaining=None):
        headers = Message()
        if remaining is not None:
            headers["X-RateLimit-Remaining"] = remaining
        self.urlopen.side_effect = urllib.error.HTTPError(
            self.api.api_url + "/user",
            status,
            "error",
            headers,
            io.BytesIO(body),
        )

    def test_rate_limits(self):
        for status, remaining in ((429, None), (403, "0")):
            with self.subTest(status=status):
                self.http_error(status, remaining=remaining)
                with self.assertRaises(cgi.RateLimitError):
                    self.api.get("/user")

    def test_other_http_errors_keep_status(self):
        self.http_error(403, b'{"message":"Forbidden"}')
        self.assertEqual(self.api.get("/user"), (403, {"message": "Forbidden"}))
        self.http_error(502, b"<html>bad gateway</html>")
        self.assertEqual(self.api.get("/user"), (502, {}))

    def test_non_json_success_is_a_network_error(self):
        response = self.urlopen.return_value.__enter__.return_value
        response.read.return_value = b"<html>sign in</html>"
        response.status = 200
        with self.assertRaisesRegex(cgi.NetworkError, "not JSON"):
            self.api.get("/user")

    def test_transport_error(self):
        self.urlopen.side_effect = urllib.error.URLError("connection lost")
        with self.assertRaisesRegex(cgi.NetworkError, "cannot reach"):
            self.api.get("/user")

    def test_empty_body_and_null_become_objects_but_lists_are_preserved(self):
        response = self.urlopen.return_value.__enter__.return_value
        response.status = 200
        for body, expected in ((b"", {}), (b"null", {}), (b"[]", [])):
            with self.subTest(body=body):
                response.read.return_value = body
                self.assertEqual(self.api.get("/user/emails"), (200, expected))


class TestToken(unittest.TestCase):
    def test_token_environment_variables_in_priority_order(self):
        tokens = {
            "GITHUB_API_TOKEN": "api-token",
            "GITHUB_TOKEN": "github-token",
            "GH_TOKEN": "gh-token",
        }
        with (
            mock.patch.dict(os.environ, tokens, clear=True),
            mock.patch.object(cgi.shutil, "which", return_value=None),
        ):
            for var, token in tokens.items():
                self.assertEqual(cgi.find_token(), token)
                del os.environ[var]
            self.assertIsNone(cgi.find_token())

    def routes(self, emails, token_login="alice"):
        routes = public_routes()
        routes["/user"] = (200, {"login": token_login})
        routes["/user/emails"] = (200, emails)
        return routes

    def test_verified_email(self):
        api = FakeAPI(
            self.routes(
                [
                    {"email": "a@other.com", "verified": True},
                    {"email": "Alice@Company.com", "verified": True},
                ]
            ),
            token="t",
        )
        method = cgi.verify_identity(api, "Alice", "alice", "alice@company.com")
        self.assertEqual(method, "token (/user/emails)")

    def test_unverified_email(self):
        api = FakeAPI(
            self.routes([{"email": "alice@company.com", "verified": False}]),
            token="t",
        )
        with self.assertRaisesRegex(cgi.IdentityError, "not verified"):
            cgi.verify_identity(api, "Alice", "alice", "alice@company.com")

    def test_email_not_bound_is_final(self):
        routes = self.routes([{"email": "a@other.com", "verified": True}])
        routes["/search/commits"] = commits("alice")
        api = FakeAPI(routes, token="t")
        with self.assertRaisesRegex(cgi.IdentityError, "is not an email of"):
            cgi.verify_identity(api, "Alice", "alice", "alice@company.com")

    def test_invalid_token(self):
        routes = self.routes([])
        routes["/user"] = (401, {"message": "Bad credentials"})
        api = FakeAPI(routes, token="t")
        with self.assertRaisesRegex(cgi.IdentityError, "invalid or expired"):
            cgi.verify_identity(api, "Alice", "alice", "alice@company.com")

    def test_token_of_other_user_falls_back_to_public(self):
        routes = self.routes([], token_login="bob")
        routes["/search/commits"] = commits("alice")
        api = FakeAPI(routes, token="t")
        method = cgi.verify_identity(api, "Alice", "alice", "alice@company.com")
        self.assertEqual(method, "GitHub search")

    def test_token_without_email_scope_falls_back_to_public(self):
        routes = self.routes([])
        routes["/user/emails"] = (404, {"message": "Not Found"})
        routes["/search/commits"] = commits("alice")
        api = FakeAPI(routes, token="t")
        method = cgi.verify_identity(api, "Alice", "alice", "alice@company.com")
        self.assertEqual(method, "GitHub search")


class TestPublic(unittest.TestCase):
    def test_public_profile_email(self):
        user = dict(USER, email="Alice@Company.com")
        api = FakeAPI(public_routes(user=user))
        method = cgi.verify_identity(api, "Alice", "alice", "alice@company.com")
        self.assertEqual(method, "public profile email")

    def test_commit_search_case_insensitive(self):
        api = FakeAPI(public_routes(commit_logins=("Alice",)))
        method = cgi.verify_identity(api, "Alice", "alice", "alice@company.com")
        self.assertEqual(method, "GitHub search")

    def test_user_search(self):
        api = FakeAPI(public_routes(user_logins=("alice",)))
        cgi.verify_identity(api, "Alice", "alice", "alice@company.com")

    def test_email_of_another_account(self):
        api = FakeAPI(public_routes(commit_logins=("bob",)))
        with self.assertRaisesRegex(cgi.IdentityError, "belongs to .*bob"):
            cgi.verify_identity(api, "Alice", "alice", "alice@company.com")

    def test_unlinked_commit_authors_are_no_evidence(self):
        routes = public_routes()
        routes["/search/commits"] = (200, {"items": [{"author": None}]})
        api = FakeAPI(routes)
        with self.assertRaisesRegex(cgi.IdentityError, "cannot prove"):
            cgi.verify_identity(api, "Alice", "alice", "alice@company.com")

    def test_no_evidence(self):
        api = FakeAPI(public_routes())
        with self.assertRaisesRegex(cgi.IdentityError, "GITHUB_API_TOKEN"):
            cgi.verify_identity(api, "Alice", "alice", "alice@company.com")

    def test_account_missing(self):
        api = FakeAPI({})
        with self.assertRaisesRegex(cgi.IdentityError, "does not exist"):
            cgi.verify_identity(api, "Alice", "alice", "alice@company.com")

    def test_server_error_is_network_error(self):
        api = FakeAPI({"/users/alice": (502, None)})
        with self.assertRaises(cgi.NetworkError):
            cgi.verify_identity(api, "Alice", "alice", "alice@company.com")

    def test_failed_search_is_not_treated_as_missing_evidence(self):
        for path in ("/search/commits", "/search/users"):
            for status in (403, 500):
                with self.subTest(path=path, status=status):
                    routes = public_routes()
                    routes[path] = (status, {})
                    with self.assertRaisesRegex(cgi.NetworkError, str(status)):
                        cgi.verify_identity(
                            FakeAPI(routes),
                            "Alice",
                            "alice",
                            "alice@company.com",
                        )


class GitRepoTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.env = mock.patch.dict(
            os.environ,
            {
                "HOME": self.tmp.name,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
            },
        )
        self.env.start()
        for var in list(os.environ):
            if var.startswith(("GIT_AUTHOR_", "GIT_COMMITTER_")) or var in (
                "CI",
                "GITHUB_ACTIONS",
                "GIT_CONFIG_COUNT",
                "GIT_CONFIG_PARAMETERS",
                *cgi.TOKEN_VARS,
            ):
                del os.environ[var]
        subprocess.run(["git", "init", "-q"], check=True)
        self.git("config", "user.name", "Alice Smith")
        self.git("config", "user.email", "alice@company.com")

    def tearDown(self):
        self.env.stop()
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def git(self, *args):
        subprocess.run(["git", *args], check=True)


class TestCollectIdentities(GitRepoTestCase):
    def test_github_user_is_login(self):
        self.git("config", "github.user", "alice")
        self.assertEqual(
            cgi.collect_identities(),
            [("author", "Alice Smith", "alice@company.com", "alice")],
        )

    def test_name_is_login_without_github_user(self):
        self.git("config", "user.name", "alice")
        self.assertEqual(cgi.collect_identities()[0][3], "alice")

    def test_author_override_uses_its_own_name(self):
        self.git("config", "github.user", "alice")
        os.environ["GIT_AUTHOR_NAME"] = "bob"
        os.environ["GIT_AUTHOR_EMAIL"] = "bob@other.com"
        self.assertEqual(
            cgi.collect_identities(),
            [
                ("author", "bob", "bob@other.com", "bob"),
                ("committer", "Alice Smith", "alice@company.com", "alice"),
            ],
        )


class TestCoauthors(GitRepoTestCase):
    def run_message(self, trailers, api):
        path = Path(".git/COMMIT_EDITMSG")
        path.write_text(f"Subject\n\n{trailers}\n", encoding="utf-8")
        with (
            mock.patch.object(cgi, "find_token", return_value=None),
            mock.patch.object(cgi, "GitHubAPI", return_value=api),
            mock.patch.object(sys, "stderr", new_callable=io.StringIO) as err,
            mock.patch.object(sys, "stdout", new_callable=io.StringIO) as out,
        ):
            code = cgi.main(["--commit-msg", str(path)])
        return code, err.getvalue() + out.getvalue()

    def test_each_coauthor_is_verified_using_their_own_login(self):
        self.git("config", "github.user", "alice")
        routes = public_routes(user=dict(USER, email="alice@company.com"))
        routes["/users/bob"] = (200, {"login": "bob", "email": "bob@other.com"})
        api = FakeAPI(routes)
        code, _ = self.run_message(
            "Co-Authored-By: Alice Smith <alice@company.com>\n"
            "Signed-off-by: Someone <someone@company.com>\n"
            "co-AUTHORED-by: Bob\n <bob@other.com>\n\n# Git comment",
            api,
        )
        self.assertEqual(code, 0)
        self.assertEqual(
            [path for path in api.calls if path.startswith("/users/")],
            ["/users/alice", "/users/Bob"],
        )

    def test_second_coauthor_mismatch_rejects_commit(self):
        api = FakeAPI(public_routes(commit_logins=("alice",)))
        code, output = self.run_message(
            "Co-authored-by: alice <alice@company.com>\n"
            "Co-authored-by: bob <alice@company.com>",
            api,
        )
        self.assertEqual(code, 1)
        self.assertIn("co-author #2 is rejected", output)
        self.assertIn("belongs to GitHub account", output)

    def test_rejects_invalid_coauthors_before_network(self):
        for value, reason in (
            ("root <alice@company.com>", "root is not"),
            ("alice <ROOT@company.com>", "root is not"),
            ("alice <alice@users.noreply.github.com>", "noreply"),
            ("alice <1001+alice@users.noreply.github.com>", "noreply"),
            ("Any Name <noreply@company.com>", "noreply"),
            ("alice <alice@build-7.company.com>", "local hostname"),
            ("alice <invalid>", "not a valid email"),
            ("Bob Smith <bob@other.com>", "not a valid GitHub login"),
            ("alice", "expected Co-authored-by"),
            ("", "expected Co-authored-by"),
        ):
            with self.subTest(value=value):
                api = FakeAPI({})
                code, output = self.run_message(f"Co-authored-by: {value}", api)
                self.assertEqual(code, 1)
                self.assertIn(reason, output)
                self.assertNotIn("build-7", output.lower())
                self.assertEqual(api.calls, [])

    def test_network_failure_blocks_coauthor(self):
        code, output = self.run_message(
            "Co-authored-by: alice <alice@company.com>",
            FakeAPI({}, network_error=True),
        )
        self.assertEqual(code, 1)
        self.assertIn("cannot verify co-author #1", output)

    def test_commented_coauthors_are_checked_even_outside_trailer_block(self):
        for line, reason in (
            ("# Co-authored-by: root <alice@company.com>", "root is not"),
            ("  ##CO-AUTHORED-BY: alice <noreply@company.com>", "noreply"),
            ("#Co-authored-by: alice <invalid>", "not a valid email"),
            ("# Co-authored-by: alice", "expected Co-authored-by"),
        ):
            with self.subTest(line=line):
                api = FakeAPI({})
                code, output = self.run_message(
                    f"{line}\n# A comment\n\nBody text\n\nFixes: #123", api
                )
                self.assertEqual(code, 1)
                self.assertIn(reason, output)
                self.assertEqual(api.calls, [])

    def test_live_and_commented_trailers_share_github_verification(self):
        api = FakeAPI(public_routes(commit_logins=("alice",)))
        code, output = self.run_message(
            "Co-authored-by: alice <alice@company.com>\n\n"
            "# Co-authored-by: bob\n#  <alice@company.com>\n# Git instructions",
            api,
        )
        self.assertEqual(code, 1)
        self.assertIn("co-author #1 <alice@company.com> is verified", output)
        self.assertIn("co-author #2 is rejected", output)
        self.assertIn("belongs to GitHub account", output)

    def test_custom_comment_marker(self):
        self.git("config", "core.commentChar", ";")
        api = FakeAPI(public_routes(commit_logins=("alice",)))
        code, output = self.run_message(
            "; Co-authored-by: alice <alice@company.com>", api
        )
        self.assertEqual(code, 0)
        self.assertIn("co-author #1 <alice@company.com> is verified", output)

    def test_other_trailers_and_comments_do_not_trigger_verification(self):
        for key in ("Signed-off-by", "Reviewed-by", "Acked-by"):
            with self.subTest(key=key):
                api = FakeAPI({})
                code, _ = self.run_message(
                    f"{key}: root <root@company.com>\n\n"
                    f"# {key}: alice <noreply@company.com>",
                    api,
                )
                self.assertEqual(code, 0)
                self.assertEqual(api.calls, [])


class TestMain(GitRepoTestCase):
    def run_main(self, routes, argv=()):
        api = FakeAPI(routes)
        with mock.patch.object(cgi, "GitHubAPI", return_value=api):
            return cgi.main(list(argv)), api

    def test_checked_again_on_every_commit(self):
        self.git("config", "github.user", "alice")
        routes = public_routes(commit_logins=("alice",))
        for _ in range(2):
            code, api = self.run_main(routes)
            self.assertEqual(code, 0)
            self.assertTrue(api.calls)
        self.assertFalse(
            [f for f in os.listdir(".git") if "github-identity" in f]
        )

    def test_reject(self):
        self.git("config", "github.user", "alice")
        code, _ = self.run_main(public_routes(commit_logins=("bob",)))
        self.assertEqual(code, 1)

    def test_root_rejected_without_network(self):
        for key, value in [("user.name", "root"), ("user.email", "root@x.com")]:
            self.git("config", key, value)
            code, api = self.run_main(public_routes(commit_logins=("root",)))
            self.assertEqual(code, 1)
            self.assertEqual(api.calls, [])

    def test_noreply_blocked_for_author_and_committer(self):
        self.git("config", "user.name", "alice")
        for role in ("author", "committer"):
            address = "1001+alice@users.noreply.github.com"
            with (
                self.subTest(role=role),
                mock.patch.dict(
                    os.environ, {f"GIT_{role.upper()}_EMAIL": address}
                ),
                mock.patch.object(
                    sys, "stderr", new_callable=io.StringIO
                ) as err,
            ):
                code, api = self.run_main(
                    public_routes(commit_logins=("alice",))
                )
                self.assertEqual(code, 1)
                self.assertIn(f"{role} is rejected: noreply", err.getvalue())
                self.assertFalse(any("noreply" in path for path in api.calls))

    def test_root_committer_rejected(self):
        self.git("config", "user.name", "root")
        self.git("config", "user.email", "root@x.com")
        os.environ["GIT_AUTHOR_NAME"] = "alice"
        os.environ["GIT_AUTHOR_EMAIL"] = "alice@company.com"
        code, _ = self.run_main(public_routes(commit_logins=("alice",)))
        self.assertEqual(code, 1)

    def test_hostname_rejected_and_not_logged_for_either_role(self):
        self.git("config", "user.name", "alice")
        for role in ("author", "committer"):
            with (
                self.subTest(role=role),
                mock.patch.dict(
                    os.environ, {f"GIT_{role.upper()}_EMAIL": "alice@build-7"}
                ),
                mock.patch.object(
                    sys, "stderr", new_callable=io.StringIO
                ) as err,
            ):
                code, api = self.run_main(
                    public_routes(commit_logins=("alice",))
                )
                self.assertEqual(code, 1)
                self.assertIn(f"{role} is rejected", err.getvalue())
                self.assertNotIn("build-7", err.getvalue().lower())
                self.assertTrue(api.calls)
                self.assertTrue(
                    all("build-7" not in path for path in api.calls)
                )

    def test_git_ident_error_does_not_log_guessed_email(self):
        with (
            mock.patch.object(
                cgi, "_git", return_value=(1, "", "at alice@build-7")
            ),
            self.assertRaisesRegex(
                cgi.IdentityError, "cannot determine"
            ) as err,
        ):
            cgi._ident("AUTHOR")
        self.assertNotIn("build-7", str(err.exception))

    def test_network_error_fails(self):
        self.git("config", "github.user", "alice")
        api = FakeAPI({}, network_error=True)
        with mock.patch.object(cgi, "GitHubAPI", return_value=api):
            self.assertEqual(cgi.main([]), 1)

    def test_skipped_in_ci(self):
        os.environ["CI"] = "true"
        code, api = self.run_main({})
        self.assertEqual(code, 0)
        self.assertEqual(api.calls, [])


if __name__ == "__main__":
    unittest.main()
