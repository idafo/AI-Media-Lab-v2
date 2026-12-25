"""Export the authored A-01 anime character artwork as editable layered SVG.

Run from repository root:
    python scripts/export_a01_character.py
"""
from pathlib import Path
from engine.character.artwork import ArtworkLayer, CharacterArtwork, VectorPath
from engine.character.svg_export import export_character_svg


INK = "#171522"
HAIR = "#171b2c"
HAIR_LIGHT = "#303950"
JACKET = "#252b3b"
JACKET_LIGHT = "#3a4358"
SKIN = "#e9b99a"
SKIN_SHADOW = "#bd8875"
CYAN = "#39bde5"
AMBER = "#e9a43c"
PANTS = "#202433"
BOOT = "#171d2b"


def p(name, d, fill=None, stroke=INK, sw=.003):
    return VectorPath(name, d, fill=fill, stroke=stroke, stroke_width=sw)


def build_a01():
    """A stylized front-view bust-to-full-body vector master, split by semantic layer."""
    layers = (
        ArtworkLayer("hair-back", "hair_back", (
            p("rear-hair-mass", "M .34,.88 C .28,.94 .29,.99 .38,.985 L .62,.985 C .72,.97 .72,.91 .66,.86 L .63,.77 L .36,.77 Z", HAIR),
            p("rear-lock-left", "M .36,.84 C .28,.78 .29,.68 .34,.62 L .40,.73 Z", HAIR_LIGHT),
            p("rear-lock-right", "M .64,.84 C .72,.78 .71,.68 .66,.62 L .60,.73 Z", HAIR_LIGHT),
        )),
        ArtworkLayer("legs", "clothing", (
            p("trousers", "M .39,.39 L .61,.39 L .64,.18 L .59,.12 L .53,.12 L .50,.32 L .47,.12 L .40,.12 L .36,.18 Z", PANTS),
            p("left-cargo-pocket", "M .37,.31 L .44,.30 L .43,.24 L .36,.245 Z", JACKET_LIGHT),
            p("right-cargo-pocket", "M .56,.30 L .63,.31 L .64,.245 L .57,.24 Z", JACKET_LIGHT),
            p("left-boot", "M .40,.14 L .47,.14 L .48,.08 L .45,.055 L .34,.055 L .33,.075 L .37,.09 Z", BOOT),
            p("right-boot", "M .53,.14 L .60,.14 L .63,.09 L .67,.075 L .66,.055 L .55,.055 L .52,.075 Z", BOOT),
        )),
        ArtworkLayer("skin-base", "skin", (
            p("neck", "M .45,.72 L .55,.72 L .56,.64 L .44,.64 Z", SKIN),
            p("left-ear", "M .345,.79 C .31,.82 .32,.75 .36,.74 Z", SKIN),
            p("right-ear", "M .655,.79 C .69,.82 .68,.75 .64,.74 Z", SKIN),
            p("face", "M .36,.84 C .36,.93 .43,.96 .50,.96 C .57,.96 .64,.93 .64,.84 L .62,.75 C .60,.69 .56,.66 .50,.66 C .44,.66 .40,.69 .38,.75 Z", SKIN),
            p("face-shadow", "M .50,.66 C .56,.66 .60,.69 .62,.75 L .60,.77 C .56,.73 .54,.72 .50,.72 Z", SKIN_SHADOW, stroke=None, sw=0),
        )),
        ArtworkLayer("arms", "skin", (
            p("left-arm", "M .39,.61 C .35,.58 .32,.52 .30,.45 L .32,.42 C .36,.48 .40,.53 .44,.56 Z", SKIN),
            p("right-arm", "M .61,.61 C .65,.58 .68,.52 .70,.45 L .68,.42 C .64,.48 .60,.53 .56,.56 Z", SKIN),
            p("left-glove", "M .30,.46 L .33,.44 L .32,.39 L .28,.39 L .27,.43 Z", JACKET),
            p("right-glove", "M .70,.46 L .67,.44 L .68,.39 L .72,.39 L .73,.43 Z", JACKET),
        )),
        ArtworkLayer("jacket", "clothing", (
            p("jacket-body", "M .42,.70 L .36,.67 C .32,.65 .31,.60 .34,.55 L .39,.48 L .40,.40 L .60,.40 L .61,.48 L .66,.55 C .69,.60 .68,.65 .64,.67 L .58,.70 Z", JACKET),
            p("left-sleeve", "M .38,.66 C .32,.66 .29,.62 .27,.57 L .31,.52 L .40,.58 Z", JACKET),
            p("right-sleeve", "M .62,.66 C .68,.66 .71,.62 .73,.57 L .69,.52 L .60,.58 Z", JACKET),
            p("collar-left", "M .40,.70 L .43,.77 L .49,.72 L .47,.66 Z", JACKET_LIGHT),
            p("collar-right", "M .60,.70 L .57,.77 L .51,.72 L .53,.66 Z", JACKET_LIGHT),
            p("shirt", "M .46,.68 L .54,.68 L .56,.59 L .44,.59 Z", "#343849"),
        )),
        ArtworkLayer("face-features", "face", (
            p("left-brow", "M .405,.835 Q .435,.85 .462,.835", stroke=INK, sw=.004),
            p("right-brow", "M .538,.835 Q .565,.85 .595,.835", stroke=INK, sw=.004),
            p("left-eye-white", "M .405,.815 Q .435,.84 .465,.815 Q .44,.785 .405,.815 Z", "#fff1df", sw=.0015),
            p("right-eye-white", "M .535,.815 Q .565,.84 .595,.815 Q .56,.785 .535,.815 Z", "#fff1df", sw=.0015),
            p("left-iris", "M .425,.817 C .425,.802 .435,.795 .445,.817 C .445,.832 .425,.832 .425,.817 Z", AMBER, sw=.001),
            p("right-iris", "M .555,.817 C .555,.802 .565,.795 .575,.817 C .575,.832 .555,.832 .555,.817 Z", AMBER, sw=.001),
            p("left-pupil", "M .434,.817 C .434,.807 .440,.807 .440,.817 C .440,.824 .434,.824 .434,.817 Z", INK, stroke=None, sw=0),
            p("right-pupil", "M .564,.817 C .564,.807 .570,.807 .570,.817 C .570,.824 .564,.824 .564,.817 Z", INK, stroke=None, sw=0),
            p("nose", "M .50,.80 L .493,.775 L .505,.773", stroke=SKIN_SHADOW, sw=.002),
            p("mouth", "M .475,.735 Q .50,.725 .525,.735", stroke=INK, sw=.0025),
        )),
        ArtworkLayer("hair-front", "hair_front", (
            p("fringe-base", "M .35,.84 C .32,.91 .37,.97 .43,.98 L .48,.95 L .50,.99 L .54,.95 L .60,.98 C .68,.94 .68,.87 .65,.83 L .62,.87 L .60,.82 L .56,.87 L .53,.80 L .49,.87 L .45,.81 L .43,.88 L .39,.84 L .38,.89 Z", HAIR),
            p("left-hair-highlight", "M .37,.89 Q .39,.94 .44,.95", stroke=HAIR_LIGHT, sw=.004),
            p("right-hair-highlight", "M .56,.95 Q .62,.94 .64,.89", stroke=HAIR_LIGHT, sw=.004),
            p("cowlick", "M .48,.96 Q .44,1.02 .49,1.0 Q .51,.99 .52,.97", HAIR),
        )),
        ArtworkLayer("cyan-trim", "highlight", (
            p("left-jacket-piping", "M .405,.66 L .385,.58 L .415,.52", stroke=CYAN, sw=.003),
            p("right-jacket-piping", "M .595,.66 L .615,.58 L .585,.52", stroke=CYAN, sw=.003),
            p("collar-piping", "M .405,.70 L .435,.755 L .49,.72 M .595,.70 L .565,.755 L .51,.72", stroke=CYAN, sw=.0025),
        )),
        ArtworkLayer("lineart", "lineart", (
            p("jacket-zipper", "M .50,.69 L .50,.42", stroke=INK, sw=.002),
            p("belt", "M .39,.405 L .61,.405", stroke="#11131d", sw=.006),
            p("belt-buckle", "M .48,.414 L .52,.414 L .52,.39 L .48,.39 Z", fill=None, stroke="#858b9b", sw=.003),
            p("pant-seam-left", "M .47,.36 L .455,.20", stroke="#42485a", sw=.002),
            p("pant-seam-right", "M .53,.36 L .545,.20", stroke="#42485a", sw=.002),
            p("boot-sole-left", "M .34,.065 Q .40,.045 .47,.065", stroke="#555d70", sw=.003),
            p("boot-sole-right", "M .53,.065 Q .60,.045 .66,.065", stroke="#555d70", sw=.003),
        ), opacity=1.0),
    )
    return CharacterArtwork("A-01", layers, canvas=(900, 1600))


if __name__ == "__main__":
    output = Path("artifacts/characters/A-01/A-01_front.svg")
    export_character_svg(build_a01(), output)
    print(f"Saved editable layered SVG: {output}")
