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
TestCases for ci/hooks/check_commit_email.py
"""

import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HOOKS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, "ci", "hooks"
)
SCRIPT = os.path.join(HOOKS_DIR, "check_commit_email.py")
sys.path.insert(0, HOOKS_DIR)

import check_commit_email as cce

ROOT_REASON = "uses forbidden 'root@' email address"
NOREPLY_REASON = (
    "uses forbidden 'noreply@' email address "
    "(only 'noreply@github.com' is allowed)"
)
HOSTNAME_REASON = "contains local machine hostname"


def setUpModule():
    # Keep the tests independent of the host name of the machine.
    patcher = mock.patch.object(
        cce.socket, "gethostname", return_value="Build-7.corp.net"
    )
    patcher.start()
    unittest.addModuleCleanup(patcher.stop)


def fake_git(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess(
        ["git"], returncode, stdout=stdout, stderr=stderr
    )


class TestLocalHostnames(unittest.TestCase):
    def test_full_and_short_hostname(self):
        self.assertEqual(
            cce.local_hostnames(),
            {"localhost", "localdomain", "build-7.corp.net", "build-7"},
        )

    def test_hostname_is_stripped_and_lowercased(self):
        with mock.patch.object(
            cce.socket, "gethostname", return_value=" Build-7.Corp.NET\n"
        ):
            self.assertEqual(
                cce.local_hostnames(),
                {"localhost", "localdomain", "build-7.corp.net", "build-7"},
            )

    def test_short_hostname(self):
        with mock.patch.object(cce.socket, "gethostname", return_value="Z7"):
            self.assertEqual(
                cce.local_hostnames(), {"localhost", "localdomain", "z7"}
            )

    def test_unavailable_hostname(self):
        for value in ("", "   "):
            with (
                self.subTest(value=value),
                mock.patch.object(
                    cce.socket, "gethostname", return_value=value
                ),
            ):
                self.assertEqual(
                    cce.local_hostnames(), {"localhost", "localdomain"}
                )
        with mock.patch.object(
            cce.socket, "gethostname", side_effect=OSError("no host")
        ):
            self.assertEqual(
                cce.local_hostnames(), {"localhost", "localdomain"}
            )


class TestEmailRejectionReason(unittest.TestCase):
    def test_allows_normal_addresses(self):
        for email in (
            "alice@company.com",
            "  Alice@Company.com  ",
            "rooter@company.com",
            "root.cause@company.com",
            "myroot@company.com",
            "noreply.user@company.com",
            "alice@users.noreply.github.com",
            "1001+alice@users.noreply.github.com",
            "noreply.github.com@company.com",
            "alice@noreply.example.cn",
            "alice@users.noreply.github.com.company.com",
        ):
            with self.subTest(email=email):
                self.assertIsNone(cce.email_rejection_reason(email))

    def test_malformed_addresses_are_ignored(self):
        for email in ("", "   ", "alice", "root", "noreply", "@company.com"):
            with self.subTest(email=email):
                self.assertIsNone(cce.email_rejection_reason(email))

    def test_rejects_root(self):
        for email in (
            "root@company.com",
            "ROOT@company.com",
            " Root@node1.localdomain ",
            "root@build-7",
        ):
            with self.subTest(email=email):
                self.assertEqual(cce.email_rejection_reason(email), ROOT_REASON)

    def test_rejects_noreply(self):
        for email in (
            "noreply@example.com",
            "NoReply@Example.com",
            "noreply@users.noreply.github.com",
            "noreply@github.com.evil.com",
            "noreply@github.com.",
        ):
            with self.subTest(email=email):
                self.assertEqual(
                    cce.email_rejection_reason(email), NOREPLY_REASON
                )

    def test_allows_noreply_at_github(self):
        for email in (
            "noreply@github.com",
            "NoReply@GitHub.COM",
            " noreply@github.com ",
        ):
            with self.subTest(email=email):
                self.assertIsNone(cce.email_rejection_reason(email))

    def test_rejects_local_hostname(self):
        for email in (
            "alice@build-7",
            "alice@BUILD-7.corp.net",
            "alice@x.build-7.corp.net",
            "alice@localhost",
            "alice@foo.localdomain",
        ):
            with self.subTest(email=email):
                self.assertIn(
                    HOSTNAME_REASON, cce.email_rejection_reason(email)
                )

    def test_allows_lookalike_domains(self):
        for email in (
            "alice@mybuild-7.corp.net",
            "alice@build-70",
            "alice@build-7x",
            "alice@build-7.company.com",
            "alice@notbuild-7",
            "build-7@company.com",
        ):
            with self.subTest(email=email):
                self.assertIsNone(cce.email_rejection_reason(email))

    def test_hostname_check_can_be_disabled(self):
        self.assertIsNone(
            cce.email_rejection_reason("alice@build-7", check_hostname=False)
        )
        self.assertEqual(
            cce.email_rejection_reason("root@build-7", check_hostname=False),
            ROOT_REASON,
        )
        self.assertEqual(
            cce.email_rejection_reason("noreply@build-7", check_hostname=False),
            NOREPLY_REASON,
        )


class TestCheckEmail(unittest.TestCase):
    def test_only_violations_are_recorded(self):
        findings = []
        cce.check_email("abc", "author", "Alice", "alice@company.com", findings)
        cce.check_email("abc", "author", "root", "root@company.com", findings)
        cce.check_email("abc", "committer", "Carol", "noreply@x.com", findings)
        self.assertEqual(
            findings,
            [
                ("abc", "author", "root", "root@company.com", ROOT_REASON),
                ("abc", "committer", "Carol", "noreply@x.com", NOREPLY_REASON),
            ],
        )


class TestCheckCommitMessage(unittest.TestCase):
    def findings(self, message, **kwargs):
        findings = []
        cce.check_commit_message("sha", message, findings, **kwargs)
        return findings

    def test_angle_bracket_address(self):
        self.assertEqual(
            self.findings("Co-authored-by: Bob <root@x.com>"),
            [("sha", "co-authored-by", "Bob", "root@x.com", ROOT_REASON)],
        )

    def test_every_angle_bracket_address_is_checked(self):
        findings = self.findings(
            "Co-authored-by: A <B> <bob@x.com> <root@y.com>"
        )
        self.assertEqual(
            findings,
            [("sha", "co-authored-by", "A", "root@y.com", ROOT_REASON)],
        )

    def test_angle_bracket_address_without_name(self):
        self.assertEqual(
            self.findings("Co-authored-by: <noreply@x.com>"),
            [("sha", "co-authored-by", "", "noreply@x.com", NOREPLY_REASON)],
        )

    def test_bare_address(self):
        self.assertEqual(
            self.findings("Co-authored-by: Bob root@x.com"),
            [("sha", "co-authored-by", "Bob", "root@x.com", ROOT_REASON)],
        )

    def test_bare_address_without_name(self):
        self.assertEqual(
            self.findings("Co-authored-by: noreply@x.com"),
            [("sha", "co-authored-by", "", "noreply@x.com", NOREPLY_REASON)],
        )

    def test_unparsable_address(self):
        # No address can be extracted, so the text is matched as a whole.
        for line, local_part in (
            ("Co-authored-by: root@", "root"),
            ("Co-authored-by: Bob noreply@", "noreply"),
            ("Co-authored-by: root@ <>", "root"),
            ("Co-authored-by: root@ localhost", "root"),
        ):
            with self.subTest(line=line):
                rest = line.split(":", 1)[1].strip()
                reason = f"contains forbidden '{local_part}@' email address"
                self.assertEqual(
                    self.findings(line),
                    [("sha", "co-authored-by", rest, rest, reason)],
                )

    def test_unparsable_address_reports_first_local_part(self):
        self.assertEqual(
            self.findings("Co-authored-by: root@ noreply@"),
            [
                (
                    "sha",
                    "co-authored-by",
                    "root@ noreply@",
                    "root@ noreply@",
                    "contains forbidden 'root@' email address",
                )
            ],
        )

    def test_unparsable_noreply_at_github_is_allowed(self):
        # White-box: for real text one of the two address patterns always
        # matches 'noreply@github.com', so this pins the exception of the
        # text-matching branch only.
        never = re.compile(r"(?!x)x")
        with (
            mock.patch.object(cce, "EMAIL_IN_ANGLE_RE", never),
            mock.patch.object(cce, "BARE_EMAIL_RE", never),
        ):
            self.assertEqual(
                self.findings("Co-authored-by: Bob noreply@github.com"), []
            )
            self.assertEqual(
                self.findings("Co-authored-by: Bob noreply@github.com root@"),
                [
                    (
                        "sha",
                        "co-authored-by",
                        "Bob noreply@github.com root@",
                        "Bob noreply@github.com root@",
                        "contains forbidden 'root@' email address",
                    )
                ],
            )

    def test_trailer_key_is_case_insensitive(self):
        for line in (
            "co-authored-by: Bob <root@x.com>",
            "CO-AUTHORED-BY : Bob <root@x.com>",
            "  Co-Authored-By:Bob <root@x.com>",
            "\tco-authored-by:Bob <root@x.com>",
        ):
            with self.subTest(line=line):
                self.assertEqual(
                    self.findings(line),
                    [
                        (
                            "sha",
                            "co-authored-by",
                            "Bob",
                            "root@x.com",
                            ROOT_REASON,
                        )
                    ],
                )

    def test_every_trailer_is_checked(self):
        message = (
            "Co-authored-by: Bob <bob@x.com>\n"
            "Co-authored-by: Carol <root@y.com>\n"
            "Signed-off-by: Dan <noreply@z.com>\n"
            "Co-authored-by: Eve <noreply@github.com>\n"
            "Co-authored-by: Frank noreply@z.com\n"
        )
        self.assertEqual(
            self.findings(message),
            [
                ("sha", "co-authored-by", "Carol", "root@y.com", ROOT_REASON),
                (
                    "sha",
                    "co-authored-by",
                    "Frank",
                    "noreply@z.com",
                    NOREPLY_REASON,
                ),
            ],
        )

    def test_only_trailer_lines_are_checked(self):
        for line in (
            "Signed-off-by: Bob <root@x.com>",
            "see Co-authored-by: root@x.com",
            "Co-authored-by root@x.com",
            "Co-authored-by",
            "Co-authored-by:",
            "Co-authored-by: <>",
        ):
            with self.subTest(line=line):
                self.assertEqual(self.findings(line), [])

    def test_malformed_trailers(self):
        self.assertEqual(
            self.findings("Co-authored-by: <root@x.com"),
            [("sha", "co-authored-by", "<", "root@x.com", ROOT_REASON)],
        )
        self.assertEqual(
            self.findings("Co-authored-by: root@x.com>"),
            [("sha", "co-authored-by", ">", "root@x.com", ROOT_REASON)],
        )
        for line in ("Co-authored-by: <a><b>", "Co-authored-by: <<>>"):
            with self.subTest(line=line):
                self.assertEqual(self.findings(line), [])

    def test_empty_message(self):
        for message in ("", "\n\n", "title\n\nbody\n"):
            with self.subTest(message=message):
                self.assertEqual(self.findings(message), [])

    def test_crlf_line_endings(self):
        message = (
            "Co-authored-by: Bob <root@x.com>\r\n"
            "Co-authored-by: Carol noreply@y.com\r\n"
        )
        self.assertEqual(
            self.findings(message),
            [
                ("sha", "co-authored-by", "Bob", "root@x.com", ROOT_REASON),
                (
                    "sha",
                    "co-authored-by",
                    "Carol",
                    "noreply@y.com",
                    NOREPLY_REASON,
                ),
            ],
        )

    def test_hostname_in_trailer(self):
        for line in (
            "Co-authored-by: Bob <alice@build-7>",
            "Co-authored-by: Bob alice@x.build-7.corp.net",
        ):
            with self.subTest(line=line):
                self.assertEqual(len(self.findings(line)), 1)
                self.assertIn(HOSTNAME_REASON, self.findings(line)[0][4])
                self.assertEqual(self.findings(line, check_hostname=False), [])


class GitRepoTestCase(unittest.TestCase):
    ALICE = ("Alice Smith", "alice@company.com")

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.cwd)
        self.env = mock.patch.dict(
            os.environ,
            {
                "HOME": self.tmp.name,
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        for var in list(os.environ):
            # Keep the tests independent of any git hook they may run from.
            if var.startswith(("GIT_AUTHOR_", "GIT_COMMITTER_")) or var in (
                "GITHUB_ACTIONS",
                "GIT_CONFIG_COUNT",
                "GIT_CONFIG_PARAMETERS",
                "GIT_DIR",
                "GIT_WORK_TREE",
                "GIT_INDEX_FILE",
                "GIT_OBJECT_DIRECTORY",
                "GIT_ALTERNATE_OBJECT_DIRECTORIES",
                "GIT_COMMON_DIR",
                "GIT_PREFIX",
            ):
                del os.environ[var]
        self.git("init", "-q")
        self.git("config", "user.name", self.ALICE[0])
        self.git("config", "user.email", self.ALICE[1])
        self.tree = subprocess.run(
            ["git", "mktree"],
            input="",
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
        self.clock = 1700000000

    def git(self, *args):
        return subprocess.run(
            ["git", *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    def commit(self, message, *parents, author=None, committer=None):
        # Fixed and increasing dates keep the rev-list order deterministic.
        self.clock += 60
        date = f"{self.clock} +0000"
        args = ["commit-tree", self.tree]
        for parent in parents:
            args += ["-p", parent]
        env = dict(
            os.environ,
            GIT_AUTHOR_NAME=(author or self.ALICE)[0],
            GIT_AUTHOR_EMAIL=(author or self.ALICE)[1],
            GIT_AUTHOR_DATE=date,
            GIT_COMMITTER_NAME=(committer or self.ALICE)[0],
            GIT_COMMITTER_EMAIL=(committer or self.ALICE)[1],
            GIT_COMMITTER_DATE=date,
        )
        return subprocess.run(
            ["git", *args],
            input=message + "\n",
            text=True,
            capture_output=True,
            check=True,
            env=env,
        ).stdout.strip()


class TestPendingIdentities(GitRepoTestCase):
    def test_configured_identity(self):
        self.assertEqual(
            cce.pending_identities(),
            [
                ("author", "Alice Smith", "alice@company.com"),
                ("committer", "Alice Smith", "alice@company.com"),
            ],
        )

    def test_environment_overrides_config(self):
        os.environ["GIT_AUTHOR_NAME"] = "bob"
        os.environ["GIT_AUTHOR_EMAIL"] = "bob@other.com"
        self.assertEqual(
            cce.pending_identities(),
            [
                ("author", "bob", "bob@other.com"),
                ("committer", "Alice Smith", "alice@company.com"),
            ],
        )

    def test_ident_parsing(self):
        for line, expected in (
            (
                "Alice Smith <alice@company.com> 1700000000 +0800",
                ("Alice Smith", "alice@company.com"),
            ),
            (
                "Alice < alice@company.com > 1700000000 +0000\n",
                ("Alice", "alice@company.com"),
            ),
            ("A <B> C <a@b.com> 1 +0800", ("A <B> C", "a@b.com")),
            ("<a@b.com> 1 +0800", ("", "a@b.com")),
        ):
            with (
                self.subTest(line=line),
                mock.patch.object(
                    cce, "run_git", return_value=fake_git(stdout=line)
                ),
            ):
                self.assertEqual(
                    cce.pending_identities(),
                    [("author", *expected), ("committer", *expected)],
                )

    def test_unusable_ident_is_skipped(self):
        for result in (
            fake_git(returncode=128, stderr="error: no identity"),
            fake_git(stdout="Alice Smith <alice@company.com>"),
            fake_git(stdout=""),
        ):
            with (
                self.subTest(result=result),
                mock.patch.object(cce, "run_git", return_value=result),
            ):
                self.assertEqual(cce.pending_identities(), [])


class TestCheckPendingIdentities(GitRepoTestCase):
    def test_allows_normal_identity(self):
        findings = []
        cce.check_pending_identities(findings)
        self.assertEqual(findings, [])

    def test_rejects_author_and_committer(self):
        for role, name_var, email_var in (
            ("author", "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL"),
            ("committer", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"),
        ):
            with self.subTest(role=role):
                os.environ[name_var] = "root"
                os.environ[email_var] = "root@x.com"
                findings = []
                cce.check_pending_identities(findings)
                self.assertEqual(
                    findings, [(None, role, "root", "root@x.com", ROOT_REASON)]
                )
                del os.environ[name_var]
                del os.environ[email_var]

    def test_rejects_local_hostname(self):
        os.environ["GIT_AUTHOR_EMAIL"] = "alice@build-7"
        findings = []
        cce.check_pending_identities(findings)
        self.assertEqual(len(findings), 1)
        self.assertEqual(
            findings[0][:4],
            (None, "author", "Alice Smith", "alice@build-7"),
        )
        self.assertIn(HOSTNAME_REASON, findings[0][4])

    def test_allows_noreply_at_github(self):
        os.environ["GIT_COMMITTER_EMAIL"] = "noreply@github.com"
        findings = []
        cce.check_pending_identities(findings)
        self.assertEqual(findings, [])

    def test_skipped_in_github_actions(self):
        os.environ["GITHUB_ACTIONS"] = "true"
        os.environ["GIT_AUTHOR_EMAIL"] = "root@x.com"
        findings = []
        cce.check_pending_identities(findings)
        self.assertEqual(findings, [])

    def test_unusable_ident_is_skipped(self):
        for result in (
            fake_git(returncode=128, stderr="error: no identity"),
            fake_git(stdout="garbage"),
        ):
            with (
                self.subTest(result=result),
                mock.patch.object(cce, "run_git", return_value=result),
            ):
                findings = []
                cce.check_pending_identities(findings)
                self.assertEqual(findings, [])


class TestCheckMessageFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def write(self, name, data):
        path = os.path.join(self.dir, name)
        with open(path, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode())
        return path

    def test_message_file_is_checked(self):
        findings = []
        cce.check_message_files(
            [
                self.write(
                    "COMMIT_EDITMSG",
                    "title\n\nCo-authored-by: Bob <root@x.com>\n",
                )
            ],
            findings,
        )
        self.assertEqual(
            findings,
            [(None, "co-authored-by", "Bob", "root@x.com", ROOT_REASON)],
        )

    def test_every_message_file_is_checked(self):
        findings = []
        cce.check_message_files(
            [
                self.write("a", "Co-authored-by: Bob <root@x.com>\n"),
                self.write("b", "Co-authored-by: Carol <noreply@y.com>\n"),
            ],
            findings,
        )
        self.assertEqual(
            [f[3] for f in findings], ["root@x.com", "noreply@y.com"]
        )

    def test_missing_path_and_directory_are_skipped(self):
        findings = []
        cce.check_message_files(
            [os.path.join(self.dir, "missing"), self.dir, ""], findings
        )
        self.assertEqual(findings, [])

    def test_unreadable_file_is_skipped(self):
        path = self.write(
            "COMMIT_EDITMSG", "Co-authored-by: Bob <root@x.com>\n"
        )
        with mock.patch.object(
            cce.Path, "read_text", side_effect=OSError("denied")
        ):
            findings = []
            cce.check_message_files([path], findings)
        self.assertEqual(findings, [])

    def test_invalid_utf8_does_not_crash(self):
        path = self.write(
            "COMMIT_EDITMSG",
            b"Co-authored-by: Bob <root@x.com>\n\xff\xfe\x00\n",
        )
        findings = []
        cce.check_message_files([path], findings)
        self.assertEqual(
            findings,
            [(None, "co-authored-by", "Bob", "root@x.com", ROOT_REASON)],
        )


class TestCheckCommit(GitRepoTestCase):
    def test_allows_normal_commit(self):
        sha = self.commit("title\n\nCo-authored-by: Bob <bob@x.com>\n")
        findings = []
        cce.check_commit(sha, findings)
        self.assertEqual(findings, [])

    def test_rejects_author(self):
        sha = self.commit("title", author=("root", "root@x.com"))
        findings = []
        cce.check_commit(sha, findings)
        self.assertEqual(
            findings, [(sha, "author", "root", "root@x.com", ROOT_REASON)]
        )

    def test_rejects_committer(self):
        sha = self.commit("title", committer=("Carol", "noreply@x.com"))
        findings = []
        cce.check_commit(sha, findings)
        self.assertEqual(
            findings,
            [(sha, "committer", "Carol", "noreply@x.com", NOREPLY_REASON)],
        )

    def test_allows_noreply_at_github(self):
        sha = self.commit(
            "title\n\nCo-authored-by: Bob <noreply@github.com>\n",
            author=("Bob", "noreply@github.com"),
            committer=("Carol", "NoReply@GitHub.com"),
        )
        findings = []
        cce.check_commit(sha, findings)
        self.assertEqual(findings, [])

    def test_ignores_local_hostname(self):
        # The hostname of a CI runner says nothing about the committer.
        sha = self.commit(
            "title\n\nCo-authored-by: Bob <bob@build-7>\n",
            author=("Alice", "alice@build-7"),
            committer=("Alice", "alice@x.build-7.corp.net"),
        )
        findings = []
        cce.check_commit(sha, findings)
        self.assertEqual(findings, [])

    def test_rejects_co_authored_by(self):
        sha = self.commit("title\n\nCo-authored-by: Bob <root@x.com>\n")
        findings = []
        cce.check_commit(sha, findings)
        self.assertEqual(
            findings,
            [(sha, "co-authored-by", "Bob", "root@x.com", ROOT_REASON)],
        )

    def test_reports_every_violation(self):
        sha = self.commit(
            "title\n\nCo-authored-by: Bob <root@x.com>\n",
            author=("root", "root@x.com"),
            committer=("Carol", "noreply@y.com"),
        )
        findings = []
        cce.check_commit(sha, findings)
        self.assertEqual(
            findings,
            [
                (sha, "author", "root", "root@x.com", ROOT_REASON),
                (sha, "committer", "Carol", "noreply@y.com", NOREPLY_REASON),
                (sha, "co-authored-by", "Bob", "root@x.com", ROOT_REASON),
            ],
        )

    def test_unknown_commit_fails_closed(self):
        with self.assertRaises(subprocess.CalledProcessError):
            cce.check_commit("0" * 40, [])

    def test_malformed_show_output_is_skipped(self):
        with mock.patch.object(
            cce,
            "run_git",
            return_value=fake_git(stdout="Alice\x00alice@x.com"),
        ):
            findings = []
            cce.check_commit("sha", findings)
        self.assertEqual(findings, [])


class TestCommitsInRange(GitRepoTestCase):
    def test_linear_range_is_oldest_first(self):
        base = self.commit("base")
        first = self.commit("first", base)
        second = self.commit("second", first)
        self.assertEqual(cce.commits_in_range(base, second), [first, second])
        self.assertEqual(cce.commits_in_range(first, second), [second])

    def test_empty_range(self):
        base = self.commit("base")
        self.assertEqual(cce.commits_in_range(base, base), [])
        self.assertEqual(cce.commits_in_range(base, base + "^{commit}"), [])

    def test_merge_includes_both_sides(self):
        base = self.commit("base")
        main = self.commit("main", base)
        side = self.commit("side", base)
        merge = self.commit("merge", main, side)
        self.assertEqual(cce.commits_in_range(base, merge), [main, side, merge])

    def test_refs_as_endpoints(self):
        base = self.commit("base")
        head = self.commit("head", base)
        self.git("update-ref", "refs/heads/base", base)
        self.git("update-ref", "refs/heads/head", head)
        self.assertEqual(cce.commits_in_range("base", "head"), [head])

    def test_unrelated_histories(self):
        base = self.commit("base")
        orphan = self.commit("orphan")
        with self.assertRaisesRegex(RuntimeError, "cannot find merge base"):
            cce.commits_in_range(base, orphan)

    def test_unknown_ref(self):
        base = self.commit("base")
        with self.assertRaisesRegex(RuntimeError, "cannot find merge base"):
            cce.commits_in_range(base, "0" * 40)


class TestMain(GitRepoTestCase):
    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cce.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def message_file(self, message):
        path = os.path.join(self.tmp.name, "COMMIT_EDITMSG")
        with open(path, "w") as f:
            f.write(message)
        return path

    def test_ci_range_passes(self):
        base = self.commit("base")
        head = self.commit(
            "head\n\nCo-authored-by: Bob <noreply@github.com>\n", base
        )
        code, out, _ = self.run_main("--base", base, "--head", head)
        self.assertEqual(code, 0)
        self.assertIn("passed", out)

    def test_ci_range_reports_every_commit(self):
        base = self.commit("base")
        first = self.commit("first", base, author=("root", "root@x.com"))
        second = self.commit(
            "second\n\nCo-authored-by: Bob <root@y.com>\n",
            first,
            committer=("Carol", "noreply@y.com"),
        )
        code, out, err = self.run_main("--base", base, "--head", second)
        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        self.assertIn(
            f"commit {first[:12]} author: root <root@x.com> ({ROOT_REASON})",
            out,
        )
        self.assertIn(
            f"commit {second[:12]} committer: Carol <noreply@y.com> "
            f"({NOREPLY_REASON})",
            out,
        )
        self.assertIn(
            f"commit {second[:12]} co-authored-by: Bob <root@y.com> "
            f"({ROOT_REASON})",
            out,
        )
        self.assertIn("git config --global user.email", out)

    def test_ci_range_ignores_local_hostname(self):
        base = self.commit("base")
        head = self.commit("head", base, author=("Alice", "alice@build-7"))
        self.assertEqual(self.run_main("--base", base, "--head", head)[0], 0)

    def test_ci_range_ignores_pending_identity(self):
        self.git("config", "user.name", "root")
        self.git("config", "user.email", "root@x.com")
        base = self.commit("base")
        head = self.commit("head", base)
        self.assertEqual(self.run_main("--base", base, "--head", head)[0], 0)

    def test_ci_range_without_merge_base(self):
        base = self.commit("base")
        orphan = self.commit("orphan")
        code, _, err = self.run_main("--base", base, "--head", orphan)
        self.assertEqual(code, 1)
        self.assertIn("cannot find merge base", err)

    def test_base_and_head_must_be_paired(self):
        base = self.commit("base")
        for argv in (["--base", base], ["--head", base], ["--base"]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as caught:
                    self.run_main(*argv)
                self.assertEqual(caught.exception.code, 2)

    def test_pending_passes(self):
        code, out, _ = self.run_main("--pending")
        self.assertEqual(code, 0)
        self.assertIn("passed", out)

    def test_pending_rejects(self):
        os.environ["GIT_COMMITTER_EMAIL"] = "root@x.com"
        code, out, _ = self.run_main("--pending")
        self.assertEqual(code, 1)
        self.assertIn(
            f"pending commit committer: Alice Smith <root@x.com> "
            f"({ROOT_REASON})",
            out,
        )

    def test_pending_skipped_in_github_actions(self):
        os.environ["GITHUB_ACTIONS"] = "true"
        os.environ["GIT_AUTHOR_EMAIL"] = "root@x.com"
        self.assertEqual(self.run_main("--pending")[0], 0)

    def test_pending_ignores_message_files(self):
        path = self.message_file("Co-authored-by: Bob <root@x.com>\n")
        self.assertEqual(self.run_main("--pending", path)[0], 0)

    def test_pending_identity_and_message_file(self):
        path = self.message_file("Co-authored-by: Bob <root@y.com>\n")
        code, out, _ = self.run_main(path)
        self.assertEqual(code, 1)
        self.assertEqual(out.count("pending commit"), 1)
        self.assertIn(
            f"pending commit co-authored-by: Bob <root@y.com> ({ROOT_REASON})",
            out,
        )

        os.environ["GIT_AUTHOR_EMAIL"] = "noreply@x.com"
        code, out, _ = self.run_main(path)
        self.assertEqual(code, 1)
        self.assertEqual(out.count("pending commit"), 2)
        self.assertIn(
            f"pending commit author: Alice Smith <noreply@x.com> "
            f"({NOREPLY_REASON})",
            out,
        )

    def test_message_file_is_checked_in_github_actions(self):
        os.environ["GITHUB_ACTIONS"] = "true"
        os.environ["GIT_AUTHOR_EMAIL"] = "root@x.com"
        path = self.message_file("Co-authored-by: Bob <root@y.com>\n")
        code, out, _ = self.run_main(path)
        self.assertEqual(code, 1)
        self.assertEqual(out.count("pending commit"), 1)

    def test_clean_message_file(self):
        path = self.message_file("title\n\nCo-authored-by: Bob <bob@x.com>\n")
        self.assertEqual(self.run_main(path)[0], 0)

    def test_without_arguments(self):
        self.assertEqual(self.run_main()[0], 0)

    def run_cli(self, *argv):
        return subprocess.run(
            [sys.executable, SCRIPT, *argv],
            capture_output=True,
            text=True,
            cwd=self.tmp.name,
        )

    def test_cli_exit_codes(self):
        base = self.commit("base")
        clean = self.commit("clean", base)
        bad = self.commit("bad\n\nCo-authored-by: Bob <root@x.com>\n", base)
        result = self.run_cli("--base", base, "--head", clean)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("passed", result.stdout)
        result = self.run_cli("--base", base, "--head", bad)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(f"commit {bad[:12]} co-authored-by", result.stdout)

    def test_cli_without_head(self):
        base = self.commit("base")
        result = self.run_cli("--base", base)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--base and --head must be used together", result.stderr)


if __name__ == "__main__":
    unittest.main()
