import unittest
from scripts.export_a01_character import build_a01
from engine.character.svg_export import artwork_to_svg


class A01CharacterAssetTests(unittest.TestCase):
    def test_a01_has_production_semantic_layers(self):
        art = build_a01()
        roles = [layer.role for layer in art.layers]
        self.assertIn("hair_back", roles)
        self.assertIn("face", roles)
        self.assertIn("hair_front", roles)
        self.assertIn("lineart", roles)
        self.assertGreaterEqual(len(art.layers), 8)

    def test_a01_svg_is_nonempty_and_layered(self):
        svg = artwork_to_svg(build_a01())
        self.assertIn('id="face-features"', svg)
        self.assertIn('id="hair-front"', svg)
        self.assertIn('id="cyan-trim"', svg)
        self.assertGreater(svg.count("<path"), 20)


if __name__ == "__main__":
    unittest.main()
