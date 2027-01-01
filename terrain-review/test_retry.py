import unittest
import prefetch


class Retry(unittest.TestCase):
    def test_retry(self):
        for code in (6, 7, 18, 22, 28, 52, 55, 56):
            pauses = []
            def read():
                if len(pauses) < 2:
                    raise IOError(f"Retrieval failed at 16143987370, curl {code}. Retry later with same cache.")
                return 44
            self.assertEqual(prefetch.with_backoff(read, pauses.append), 44)
            self.assertEqual(pauses, [90, 180])

    def test_bounded(self):
        def broken():
            raise IOError("Retrieval failed at 16182458047, curl 22. Retry later with same cache.")
        pauses = []
        with self.assertRaises(OSError):
            prefetch.with_backoff(broken, pauses.append)
        self.assertEqual(pauses, [90, 180, 300])

    def test_integrity(self):
        for error in (IOError("disk full"), ValueError("source changed"), PermissionError("denied")):
            def stop():
                raise error
            with self.assertRaises(type(error)):
                prefetch.with_backoff(stop, self.fail)


if __name__ == "__main__":
    unittest.main()
