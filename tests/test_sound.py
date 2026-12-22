import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one maths thread before numpy loads: brain sums alike to the last bit, whatever else runs
import unittest

from display.Sound import GAP, GROWL_VOICE, LENGTH, MOO_VOICE, RATE, call_sequence, call_sound, click_sound


class SoundTests(unittest.TestCase):
    def test_the_click_lasts_a_quarter_second_starts_sharp_and_ends_silent(self):
        samples = click_sound(RATE)
        self.assertEqual(len(samples), int(LENGTH * RATE))
        self.assertLessEqual(max(abs(sample) for sample in samples), 1.0)
        self.assertGreater(max(abs(sample) for sample in samples[:200]), 0.1)  # the click, at once
        self.assertLess(abs(samples[-1]), 1e-6)  # faded out, no pop

    def test_a_calls_sounds_are_a_sixth_as_long_and_play_one_after_another(self):
        self.assertEqual(len(call_sound(3, RATE)), int(0.32 / 6 * RATE))  # the trill, a sixth of its 0.32 seconds
        self.assertEqual(len(call_sound(1, RATE)), int(0.26 * RATE))  # the alert, sounded alone, as it was
        two = call_sequence((2, 3, 4, 2, 6, 5), RATE)  # two words of three sounds
        self.assertEqual(len(two), sum(len(call_sound(sound, RATE)) + int(GAP * RATE) for sound in (2, 3, 4, 2, 6, 5)))
        self.assertLess(len(two) / RATE, 0.5)  # both words within half a second

    def test_each_species_voices_the_same_sounds_lower_in_its_own_way(self):
        def crossings(samples):  # how often it crosses zero: lower for a lower voice
            return sum(1 for a, b in zip(samples, samples[1:]) if a < 0 <= b)
        for sound in range(2, 7):
            plain, moo, growl = (call_sound(sound, RATE, voice) for voice in (0, MOO_VOICE, GROWL_VOICE))
            self.assertEqual(len(plain), len(moo))  # the same sound, as long
            self.assertEqual(len(plain), len(growl))
            self.assertLessEqual(max(abs(sample) for sample in moo + growl), 1.0)
            self.assertNotEqual(moo, growl)
            if sound != 5:  # the croak, already low
                self.assertLess(crossings(moo), crossings(plain))
                self.assertNotEqual(growl, plain)  # rasped, so its crossings are many: rough, not higher

    def test_a_larger_caller_sounds_lower_and_a_smaller_higher(self):
        from display.Sound import call_pitch, call_sequence
        self.assertEqual(call_pitch(4), 1.0)  # the sounds as made are a size-4 animal's
        self.assertLess(call_pitch(7), 1.0)
        self.assertGreater(call_pitch(0), 1.0)
        middle, large, small = (call_sequence((3,), RATE, 0, size) for size in (4, 7, 0))
        self.assertGreater(len(large), len(middle))  # lower, so slower
        self.assertLess(len(small), len(middle))
        self.assertLessEqual(max(abs(sample) for sample in large + small), 1.0)


if __name__ == "__main__":
    unittest.main()
