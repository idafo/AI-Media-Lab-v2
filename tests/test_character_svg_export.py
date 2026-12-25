import tempfile
import unittest
from pathlib import Path

from engine.character.artwork import ArtworkLayer, CharacterArtwork, VectorShape, VectorPath
from engine.character.svg_export import artwork_to_svg, export_character_svg


class CharacterSvgExportTests(unittest.TestCase):
    def make_artwork(self):
        return CharacterArtwork("A-01", (
            ArtworkLayer("hair-back", "hair_back", (
                VectorPath("hair-mass", "M 10,20 C 20,0 40,0 50,20 Z", fill="#171a2c"),
            )),
            ArtworkLayer("face", "face", (
                VectorShape("face-base", ((.2,.2),(.8,.2),(.75,.8),(.25,.8)), fill="#e9b99a"),
            )),
            ArtworkLayer("lineart", "lineart", (
                VectorShape("jaw", ((.25,.4),(.5,.2),(.75,.4)), closed=False,
                            stroke="#17131d", stroke_width=.006),
            ), opacity=.9),
        ), canvas=(100, 160))

    def test_svg_preserves_back_to_front_layer_order_and_metadata(self):
        svg = artwork_to_svg(self.make_artwork())
        self.assertLess(svg.index('id="hair-back"'), svg.index('id="face"'))
        self.assertLess(svg.index('id="face"'), svg.index('id="lineart"'))
        self.assertIn('data-role="hair_back"', svg)
        self.assertIn('id="hair-mass"', svg)
        self.assertIn('id="jaw"', svg)
        self.assertIn('scale(1 -1)', svg)

    def test_export_writes_utf8_svg(self):
        art = self.make_artwork()
        with tempfile.TemporaryDirectory() as temp:
            target = export_character_svg(art, Path(temp) / "A-01" / "character.svg")
            self.assertTrue(target.is_file())
            self.assertIn("<svg", target.read_text(encoding="utf-8"))

    def test_rejects_unknown_shape(self):
        class Unknown:
            shape_id = "unknown"
        art = CharacterArtwork("bad", (ArtworkLayer("base", "skin", (Unknown(),)),))
        with self.assertRaises(TypeError):
            artwork_to_svg(art)


if __name__ == "__main__":
    unittest.main()
