from fractions import Fraction as F
import unittest

from edit_time import EditError, drift_segments, frame_rate, timecode


class TimeTests(unittest.TestCase):
    def test_drop_frame_known_labels(self):
        rate = F(30000, 1001)
        self.assertEqual(timecode("01:00:00;00", rate), (107892, True))
        self.assertEqual(timecode("00:00:59;29", rate), (1799, True))
        self.assertEqual(timecode("00:01:00;02", rate), (1800, True))
        self.assertEqual(timecode("00:10:00;00", rate), (17982, True))
        self.assertEqual(timecode("01:00:00;00", F(60000, 1001)), (215784, True))
        self.assertEqual(timecode("01:00:00:00", frame_rate("23.976")), (86400, False))
        with self.assertRaisesRegex(EditError, "skipped"):
            timecode("00:01:00;00", rate)
        with self.assertRaisesRegex(EditError, "requires"):
            timecode("00:01:00;00", F(24))

    def test_last_frame_is_held_where_a_recording_ends(self):
        spans = drift_segments(378, 426, F(0), F(1) + F(1, 10**7), F(1), F(25), F(25), F(1, 50), F(0), F(16))
        self.assertEqual([span[:2] for span in spans], [(378, 425), (425, 426)])
        self.assertEqual(spans[-1][2], F(399, 25))
        with self.assertRaises(EditError):
            drift_segments(378, 428, F(0), F(1), F(1), F(25), F(25), F(1, 50), F(0), F(16))

    def test_hour_at_fifty_ppm(self):
        for rate, tolerance in ((F(24), F(1, 48)), (F(48000), F(999, 100000))):
            with self.subTest(rate=rate):
                speed = F(20001, 20000)
                length = int(rate * 3600)
                spans = drift_segments(0, length, F(0), F(0), speed, rate, rate, tolerance)
                self.assertGreater(len(spans), 1)
                self.assertEqual(spans[0][0], 0)
                self.assertEqual(spans[-1][1], length)
                measured = F(0)
                for i, (start, end, source, bound) in enumerate(spans):
                    if i:
                        self.assertEqual(spans[i - 1][1], start)
                    for tick in (start, (start + end) // 2, end - 1):
                        actual = (source + F(tick - start, rate)) * speed
                        measured = max(measured, abs(actual - F(tick, rate)))
                    self.assertLessEqual(bound, tolerance)
                self.assertEqual(measured, max(span[3] for span in spans))
                print(f"{rate} ticks/s: {len(spans)} spans, worst {float(measured)*1000:.6f} ms")
