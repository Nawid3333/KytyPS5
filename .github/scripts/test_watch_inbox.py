#!/usr/bin/env python3
"""Tests for watch_inbox.py's link report (run: python3 -I .github/scripts/test_watch_inbox.py)."""

import datetime as dt
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import watch_inbox as wi  # noqa: E402

UTC = dt.timezone.utc
UNTIL = dt.datetime(2026, 12, 11, 22, 40, 0, tzinfo=UTC)
SINCE = UNTIL - dt.timedelta(minutes=10)


def issue(number, author, created="2026-12-01T00:00:00Z", pull=False, body="", title="t"):
    item = {"number": number, "title": title, "user": {"login": author}, "state": "open", "closed_at": None,
            "html_url": f"https://github.com/{wi.UPSTREAM}/issues/{number}", "created_at": created, "body": body}
    if pull:
        item["pull_request"] = {}
    return item


class FakeApi:
    def __init__(self, listed, comments):
        self.listed, self.comments, self.calls = listed, comments, 0

    def pages(self, path, params):
        return self.listed if path.endswith("/issues") else []

    def get(self, path, params=None):
        if path == "/search/issues":
            return {"items": []}
        number = int(path.rsplit("/", 1)[1])
        found = [i for i in self.listed if i["number"] == number]
        if not found:
            raise RuntimeError(f"404 {path}")
        return found[0]

    def tail(self, path, pages=2):
        return self.comments.get(int(path.split("/")[-2]), [])


class Links(unittest.TestCase):
    def collect(self, listed, comments):
        collector = wi.Collector(FakeApi(listed, comments), SINCE, UNTIL, set())
        collector.threads_since()
        collector.links()
        return collector.events

    def test_new_pr_naming_a_thread_we_commented_on_is_reported(self):
        listed = [issue(2765, "Ekt0re"),
                  issue(2768, "Ekt0re", "2026-12-11T22:35:00Z", pull=True, body="Refs #2765", title="MSAA copies")]
        events = self.collect(listed, {2765: [{"user": {"login": wi.USER}}]})
        self.assertEqual([(e["n"], e["kind"]) for e in events], [(2765, "linked by PR #2768")])

    def test_pr_naming_a_thread_we_are_not_in_is_ignored(self):
        listed = [issue(2765, "Ekt0re"),
                  issue(2768, "Ekt0re", "2026-12-11T22:35:00Z", pull=True, body="Refs #2765")]
        self.assertEqual(self.collect(listed, {2765: [{"user": {"login": "someone"}}]}), [])

    def test_old_pr_own_pr_url_reference_and_unknown_number(self):
        url = f"see https://github.com/{wi.UPSTREAM}/issues/2765 and #999999 and a&#8203;#12"
        listed = [issue(2765, "Ekt0re"),
                  issue(2700, "Ekt0re", "2026-12-01T00:00:00Z", pull=True, body="Fixes #2765"),
                  issue(2701, wi.USER, "2026-12-11T22:35:00Z", pull=True, body="Fixes #2765"),
                  issue(2769, "Ekt0re", "2026-12-11T22:36:00Z", pull=True, body=url)]
        events = self.collect(listed, {2765: [{"user": {"login": wi.USER}}]})
        self.assertEqual([(e["n"], e["kind"]) for e in events], [(2765, "linked by PR #2769")])


if __name__ == "__main__":
    unittest.main()
