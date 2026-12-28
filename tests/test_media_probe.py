import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from engine.media.probe import probe_media, sha256_file


class MediaProbeTests(unittest.TestCase):
    def test_hash_is_stable_and_content_based(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "clip.mp4"
            path.write_bytes(b"sample-media")
            first = sha256_file(path)
            self.assertEqual(first, sha256_file(path))
            path.write_bytes(b"changed")
            self.assertNotEqual(first, sha256_file(path))

    def test_probe_preserves_pts_timebase_and_stream_indices(self):
        metadata = {
            "streams": [
                {"index": 2, "codec_type": "video", "time_base": "1/90000",
                 "duration_ts": 180000, "avg_frame_rate": "24000/1001",
                 "r_frame_rate": "24000/1001", "disposition": {"attached_pic": 0}},
                {"index": 3, "codec_type": "audio"},
            ],
            "format": {"duration": "2.0"},
        }
        completed = Mock(stdout=json.dumps(metadata), stderr="")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "clip.mp4"
            path.write_bytes(b"fake")
            with patch("engine.media.probe.shutil.which", return_value="/usr/bin/ffprobe"), \
                 patch("engine.media.probe.subprocess.run", return_value=completed):
                asset = probe_media(path)
        self.assertEqual(asset.duration_pts, 180000)
        self.assertEqual((asset.time_base_num, asset.time_base_den), (1, 90000))
        self.assertEqual((asset.fps_num, asset.fps_den), (24000, 1001))
        self.assertEqual(asset.video_stream_index, 2)
        self.assertEqual(asset.audio_stream_index, 3)

    def test_rejects_audio_only_file(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "audio.mp3"
            path.write_bytes(b"fake")
            completed = Mock(stdout=json.dumps({"streams": [{"index": 0, "codec_type": "audio"}]}), stderr="")
            with patch("engine.media.probe.shutil.which", return_value="/usr/bin/ffprobe"), \
                 patch("engine.media.probe.subprocess.run", return_value=completed):
                with self.assertRaisesRegex(ValueError, "no video stream"):
                    probe_media(path)


if __name__ == "__main__":
    unittest.main()
