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

import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "codestyle"))

import check_github_identity as cgi

USER = {"login": "alice", "id": 1001, "email": None}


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


class TestNoreply(unittest.TestCase):
    def test_rejected_without_network(self):
        for email in [
            "1001+alice@users.noreply.github.com",
            "alice@users.noreply.github.com",
            "Alice@Users.NoReply.GitHub.com",
            "noreply@github.com",
        ]:
            api = FakeAPI(public_routes(commit_logins=("alice",)), token="t")
            with self.assertRaisesRegex(
                cgi.IdentityError, "noreply email .* not allowed", msg=email
            ):
                cgi.verify_identity(api, "alice", email)
            self.assertEqual(api.calls, [])

    def test_similar_domains_are_not_noreply(self):
        cgi.check_format("alice", "alice@noreply.example.cn")
        cgi.check_format("alice", "noreply.github.com@company.com")


class TestRateLimitFallback(unittest.TestCase):
    def search_user(self, *items):
        return (200, {"items": [{"login": x, "id": i} for x, i in items]})

    def test_account_found_via_user_search(self):
        routes = public_routes()
        routes["/users/alice"] = RATE_LIMITED
        routes["/search/users?q=user:alice"] = self.search_user(("Alice", 1))
        with self.assertRaisesRegex(cgi.IdentityError, "cannot prove"):
            cgi.verify_identity(FakeAPI(routes), "alice", "alice@company.com")

    def test_missing_account_via_user_search(self):
        routes = public_routes()
        routes["/users/alice"] = RATE_LIMITED
        routes["/search/users?q=user:alice"] = (422, {"message": "Validation"})
        with self.assertRaisesRegex(cgi.IdentityError, "does not exist"):
            cgi.verify_identity(FakeAPI(routes), "alice", "alice@company.com")

    def test_public_search_does_not_need_core_api(self):
        routes = public_routes(commit_logins=("alice",))
        routes["/users/alice"] = RATE_LIMITED
        api = FakeAPI(routes)
        self.assertEqual(
            cgi.verify_identity(api, "alice", "alice@company.com"),
            "GitHub search",
        )
        self.assertNotIn("/users/alice", api.calls)

    def test_search_rate_limited_too(self):
        api = FakeAPI({"/search/commits": RATE_LIMITED})
        with self.assertRaises(cgi.RateLimitError):
            cgi.verify_identity(api, "alice", "alice@company.com")


class TestToken(unittest.TestCase):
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
        method = cgi.verify_identity(api, "alice", "alice@company.com")
        self.assertEqual(method, "token (/user/emails)")

    def test_unverified_email(self):
        api = FakeAPI(
            self.routes([{"email": "alice@company.com", "verified": False}]),
            token="t",
        )
        with self.assertRaisesRegex(cgi.IdentityError, "not verified"):
            cgi.verify_identity(api, "alice", "alice@company.com")

    def test_email_not_bound_is_final(self):
        routes = self.routes([{"email": "a@other.com", "verified": True}])
        routes["/search/commits"] = commits("alice")
        api = FakeAPI(routes, token="t")
        with self.assertRaisesRegex(cgi.IdentityError, "is not an email of"):
            cgi.verify_identity(api, "alice", "alice@company.com")

    def test_invalid_token(self):
        routes = self.routes([])
        routes["/user"] = (401, {"message": "Bad credentials"})
        api = FakeAPI(routes, token="t")
        with self.assertRaisesRegex(cgi.IdentityError, "invalid or expired"):
            cgi.verify_identity(api, "alice", "alice@company.com")

    def test_token_of_other_user_falls_back_to_public(self):
        routes = self.routes([], token_login="bob")
        routes["/search/commits"] = commits("alice")
        api = FakeAPI(routes, token="t")
        method = cgi.verify_identity(api, "alice", "alice@company.com")
        self.assertEqual(method, "GitHub search")

    def test_token_without_email_scope_falls_back_to_public(self):
        routes = self.routes([])
        routes["/user/emails"] = (404, {"message": "Not Found"})
        routes["/search/commits"] = commits("alice")
        api = FakeAPI(routes, token="t")
        method = cgi.verify_identity(api, "alice", "alice@company.com")
        self.assertEqual(method, "GitHub search")


class TestPublic(unittest.TestCase):
    def test_public_profile_email(self):
        user = dict(USER, email="Alice@Company.com")
        api = FakeAPI(public_routes(user=user))
        method = cgi.verify_identity(api, "alice", "alice@company.com")
        self.assertEqual(method, "public profile email")

    def test_commit_search_case_insensitive(self):
        api = FakeAPI(public_routes(commit_logins=("Alice",)))
        method = cgi.verify_identity(api, "alice", "alice@company.com")
        self.assertEqual(method, "GitHub search")

    def test_user_search(self):
        api = FakeAPI(public_routes(user_logins=("alice",)))
        cgi.verify_identity(api, "alice", "alice@company.com")

    def test_email_of_another_account(self):
        api = FakeAPI(public_routes(commit_logins=("bob",)))
        with self.assertRaisesRegex(cgi.IdentityError, "belongs to .*bob"):
            cgi.verify_identity(api, "alice", "alice@company.com")

    def test_unlinked_commit_authors_are_no_evidence(self):
        routes = public_routes()
        routes["/search/commits"] = (200, {"items": [{"author": None}]})
        api = FakeAPI(routes)
        with self.assertRaisesRegex(cgi.IdentityError, "cannot prove"):
            cgi.verify_identity(api, "alice", "alice@company.com")

    def test_no_evidence(self):
        api = FakeAPI(public_routes())
        with self.assertRaisesRegex(cgi.IdentityError, "GITHUB_TOKEN"):
            cgi.verify_identity(api, "alice", "alice@company.com")

    def test_account_missing(self):
        api = FakeAPI({})
        with self.assertRaisesRegex(cgi.IdentityError, "does not exist"):
            cgi.verify_identity(api, "alice", "alice@company.com")

    def test_server_error_is_network_error(self):
        api = FakeAPI({"/users/alice": (502, None)})
        with self.assertRaises(cgi.NetworkError):
            cgi.verify_identity(api, "alice", "alice@company.com")


class GitRepoTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {"HOME": self.tmp.name})
        self.env.start()
        for var in list(os.environ):
            if var.startswith(("GIT_AUTHOR_", "GIT_COMMITTER_")) or var in (
                "CI",
                "GITHUB_ACTIONS",
                "GITHUB_TOKEN",
                "GH_TOKEN",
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

    def test_root_committer_rejected(self):
        self.git("config", "user.name", "root")
        self.git("config", "user.email", "root@x.com")
        os.environ["GIT_AUTHOR_NAME"] = "alice"
        os.environ["GIT_AUTHOR_EMAIL"] = "alice@company.com"
        code, _ = self.run_main(public_routes(commit_logins=("alice",)))
        self.assertEqual(code, 1)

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
