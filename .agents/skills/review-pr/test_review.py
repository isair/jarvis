"""Offline checks for review decisions and evidence."""
import unittest

from review import decide, pages, coverage, missing_patches


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = dict(paths=['a'], head='a'*40, gaps=[], body='one')
        self.report = dict(reviewed=['a'], gaps=[], findings=[], verdict='APPROVE',
                           verification='confirmed', evidence='digest')
        self.snapshot['digest'] = 'digest'

    def check(self):
        return decide(self.snapshot, self.report)

    def test_clean(self):
        self.assertEqual(self.check(), 'APPROVE')

    def test_incomplete(self):
        for change in [dict(reviewed=[]), dict(verification='missing'),
                       dict(evidence='stale'), dict(gaps=['missing blob']),
                       dict(findings=[dict(level='advice', proof='missing test')])]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                decide(self.snapshot, self.report | change)

    def test_unavailable_patch(self):
        self.snapshot['gaps'] = ['binary']
        with self.assertRaises(ValueError):
            self.check()
        self.report['verdict'] = 'COMMENT'
        self.assertEqual(self.check(), 'COMMENT')

    def test_blocker_overrides_gaps(self):
        self.report.update(findings=[dict(level='urgent', proof='parse exposes secrets')],
                           gaps=['missing logs'])
        with self.assertRaises(ValueError):
            self.check()
        self.report['verdict'] = 'REQUEST_CHANGES'
        self.assertEqual(self.check(), 'REQUEST_CHANGES')

    def test_opaque_file(self):
        self.assertTrue(missing_patches([dict(filename='asset', changes=1)]))
        self.assertTrue(missing_patches([dict(filename='a', changes=2, patch='@@ h @@\n+x')]))
        self.assertFalse(missing_patches([dict(filename='a', changes=1, patch='@@ h @@\n+x')]))

    def test_manifest(self):
        self.assertFalse(coverage(['a'], 1))
        self.assertTrue(coverage(['a', 'a'], 2))
        self.assertTrue(coverage(['a'], 2))

    def test_late_reply(self):
        def fetch(cursor):
            return dict(nodes=[cursor or 'first'],
                        pageInfo=dict(hasNextPage=cursor is None, endCursor='last'))
        self.assertEqual(pages(fetch), ['first', 'last'])
        with self.assertRaises(ValueError):
            pages(lambda _: fetch(None))


if __name__ == '__main__':
    unittest.main()
