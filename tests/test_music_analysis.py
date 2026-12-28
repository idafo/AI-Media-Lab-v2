import unittest
import numpy as np
from engine.audio import analyze_music


class MusicAnalysisTests(unittest.TestCase):
    def test_detects_click_train_and_tempo_hypothesis(self):
        sr = 11025
        duration = 12.0
        audio = np.zeros(int(sr * duration), dtype=np.float32)
        # 120 BPM click track, with short broadband impulses.
        for t in np.arange(0.25, duration, 0.5):
            i = int(t * sr)
            audio[i:i+24] += np.hanning(48)[::2] * 0.9
        result = analyze_music(audio, sr)
        self.assertIsNotNone(result.bpm)
        self.assertTrue(any(abs(candidate - 120.0) < 3.0 or abs(candidate - 60.0) < 2.0
                            for candidate in result.tempo_candidates_bpm))
        self.assertGreater(len(result.onset_times), 10)
        self.assertGreater(len(result.beat_times), 10)

    def test_silence_has_no_false_onsets_or_tempo(self):
        result = analyze_music(np.zeros(22050, dtype=np.float32), 11025)
        self.assertEqual(result.onset_times, ())
        self.assertIsNone(result.bpm)
        self.assertEqual(result.beat_times, ())

    def test_rejects_bad_audio_and_parameters(self):
        with self.assertRaises(ValueError):
            analyze_music(np.zeros((10, 2)), 11025)
        with self.assertRaises(ValueError):
            analyze_music(np.zeros(10), 500)

    def test_output_is_json_compatible(self):
        result = analyze_music(np.random.default_rng(4).normal(0, .01, 22050).astype(np.float32), 11025)
        import json
        json.dumps(result.to_dict())


if __name__ == "__main__":
    unittest.main()
