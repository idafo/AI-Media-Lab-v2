import json
import unittest
from engine.character.artwork import (
    ArtworkLayer, CharacterArtwork, VectorShape
)


class CharacterArtworkSchemaTests(unittest.TestCase):
    def test_round_trip_manifest_is_json_serializable(self):
        shape = VectorShape("face", ((-.2, -.3), (.2, -.3), (.18, .3), (-.18, .3)),
                            fill="#e8b99a", bone_weights=(("head", 1.0),))
        art = CharacterArtwork("hero", (
            ArtworkLayer("face-base", "skin", (shape,)),
            ArtworkLayer("ink", "lineart", (
                VectorShape("jaw", ((-.18, -.1), (.0, -.2), (.18, -.1)),
                            closed=False, stroke="#171727", stroke_width=.012),
            )),
        ))
        manifest = art.to_manifest()
        self.assertEqual(manifest["schema"], "ai-media-lab.character-artwork.v1")
        self.assertEqual(json.loads(json.dumps(manifest))["character_id"], "hero")

    def test_rejects_non_finite_points(self):
        with self.assertRaises(ValueError):
            VectorShape("bad", ((0, 0), (1, 0), (float("nan"), 1)), fill="#fff")

    def test_rejects_empty_shape_and_missing_paint(self):
        with self.assertRaises(ValueError):
            VectorShape("empty", ((0, 0), (1, 0)), closed=True, fill="#fff")
        with self.assertRaises(ValueError):
            VectorShape("unpainted", ((0, 0), (1, 0)), closed=False)

    def test_rejects_invalid_weights(self):
        with self.assertRaises(ValueError):
            VectorShape("bad-weight", ((0, 0), (1, 0), (0, 1)),
                        fill="#fff", bone_weights=(("arm", -1.0),))
        with self.assertRaises(ValueError):
            VectorShape("zero-weight", ((0, 0), (1, 0), (0, 1)),
                        fill="#fff", bone_weights=(("arm", 0.0),))

    def test_rejects_duplicate_layer_and_shape_ids(self):
        shape = VectorShape("same", ((0, 0), (1, 0), (0, 1)), fill="#fff")
        with self.assertRaises(ValueError):
            ArtworkLayer("face", "skin", (shape, shape))
        layer = ArtworkLayer("face", "skin", (shape,))
        with self.assertRaises(ValueError):
            CharacterArtwork("hero", (layer, layer))

    def test_rejects_invalid_layer_configuration(self):
        shape = VectorShape("face", ((0, 0), (1, 0), (0, 1)), fill="#fff")
        with self.assertRaises(ValueError):
            ArtworkLayer("bad", "unknown", (shape,))
        with self.assertRaises(ValueError):
            ArtworkLayer("bad-opacity", "skin", (shape,), opacity=1.5)


if __name__ == "__main__":
    unittest.main()
