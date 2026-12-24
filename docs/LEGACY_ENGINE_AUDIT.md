## Приложение. Побайтовая сверка

SHA-256 вычислены по локальным ZIP и распакованным байтам без декодирования. Знак = означает совпадение с рабочим файлом. Для safe видео эталон cloud/engine/safe.py, для PNG реконструкция по cloud/pack_still.py:17–20.

### CLOUD_RENDER.zip

cfa2681292899930acf772e7807e0091342aa54a44177528e5b9637bdd61aef9 · присутствует в CRUSH_Colab.ipynb — True

Совпадение с v3 для fx, размера, FPS и выбранных строк монтажа — True.

| Файл | SHA-256 внутри | Эталон |
|---|---|---|
| assets/Demon Slayer - S2E5 (56).mp4 | 6ec3288bf238ef233f08660c3e3dc3a841a2182d50ec7f2004ff14d81564c79b | = / manifest True |
| assets/Demon Slayer - S2E5 (18).mp4 | c246e76fc76c747e48ec55bc39f41ed9bcf88760d80ee62a55e9dfeffd13371e | = / manifest True |
| assets/Demon Slayer - S2E5 (59).mp4 | 78750e24609a4aab3d8dec22f664ee55e6dc8d3947a7e27cd9c102ae34de2124 | = / manifest True |
| assets/Demon Slayer - S2E5 (46).mp4 | 9bd2929eb5bfa581b860c370787eda44756628755642823f735a7c6badcf285d | = / manifest True |
| assets/Demon Slayer - S2E5 (27).mp4 | 3f24ceffa00bdf054b98d57139fce1a2f948f231c5be0d89b9a8f8814e419240 | = / manifest True |
| assets/Demon Slayer - S2E5 (72).mp4 | af74da160a1a352287dd30b413404bce3b95d2e5458c79fb24859dcab46c6e6b | = / manifest True |
| assets/music/crush_excerpt.mp3 | 8045041f1da0c1861ad5c25145caaa629dd1e48d72d6e6b927c48819a07e262e | производный / manifest True |
| timeline.json | bc14881818ca5cdf84eea05f7242ea518744b2b54824fd8eccd15bfab5096745 | производный |
| engine/config.toml | 3195a3a302707572a0a4fcd7fd8b0e6585adb2332e167da52ad65ad4fc4869fe | = |
| engine/graph.py | 5ad321d25825cd3ce34bfc4ec0063025fa65b4c2eb94977415dcf1d6ea45595d | = |
| engine/keys.py | 15e93b51c356b3fe94fd99b6a9ab3c9db31e694662f8aa069a1be9b11262d0e1 | = |
| effects/pulse.py | 68d9db56a3a5d1f4c1e0dc1ba7a3a7912bee6fe78c9aa7c0ccb33f6869f48006 | = |
| effects/streak.py | cfefa12e37cd96ec020beebe02083f41efda93dd9710bdb4a8e2b6762bb5f1be | = |
| knowledge/notes/crush02_continuity.md | d2a61054dc1806c6cdb2741da3086d16425964c8b8de6de962fb36fedc6fcd69 | = |
| knowledge/notes/crush02_sound.md | 99e375b74dc800517801f06c65dfeb16d451506bdc5e0b7fe377556779ad4517 | = |
| knowledge/notes/action_driven_01.md | fef68c4e3dad293519b055d66c4300876e337627af7f99b352b3300cff0ef751 | = |
| knowledge/notes/crush02_edit.md | b4a1feae61d96fa129dc9026ad86eedcf72059519d923d0ea7f83673e7cad61f | = |
| projects/vfx03/presets.json | e5b25c9d252ea047e2e6ea36c620b4a3432c21785832ef85c4c11fca69cc01a1 | = |
| projects/crush-test-02/v3/plan.md | edad96d40fd23e183bdd8f3389d33e3f1a1f10404cbdb8cdd9aaced56f985448 | = |
| effects/dark_hit.py | 171bb0714becb075755956a9ecb8ea8f8ecdffcc05b66a9b2e2627e53d0a91fc | = |
| effects/deep_glow.py | e1b5996696b76d88f0831572f1e9d5218ce349b5714b86200b5ba57f098e9403 | = |
| effects/edge_rays.py | fb8bc62f63eaf6dde058e27ff986711910ae98a21a295ab3dce5a8defb1e65de | = |
| effects/energy_trails.py | 35961f6135a03e55c7149c1d8a8656653ebb4e16bbe449968267295f15569048 | = |
| effects/light_sweep.py | 166288b7be3e86cc6a3717c307bdcad4f68e49ad7b91984aff8ed57cb295bdfb | = |
| effects/optical_flares.py | a39a9f427586daa63aef60d6077d73cb09a4ed9b1013b3cac0c9ce11b56da5d6 | = |
| effects/procedural_particles.py | c211e933b9b1bfcea079e1a02a37ca0b4835a71b49796d3f87a8c1fac81e36e5 | = |
| effects/saber.py | 6eaab0fcf53b08ef8e2b6c92c42ded23bdff61e8efc432d252149ddb04c1b5fd | = |
| effects/shine.py | a7708148891135fc7c19cba4e67a30135bf9a7c26131eaa0f329c3c0247350b9 | = |
| effects/shockwave.py | a9ed1b5a1fe6bfe6fb678f9bd56354cdbc8eac23a54b9b4ec699ab2f672feddd | = |
| effects/turbulent_displacement.py | 21fbdc867c2d3d538fe0fd9cfa4304f93a700a2d2cd0357866e495a25d0efe49 | = |
| engine/safe.py | f55e31b112275ec1d4ab202b9858e7c573f0f454936c8feb3cd589d48f541b2c | = |
| PHONE.md | 41e2e9adcde07b099f8a582260241e3b08e4316c4a18590c674ff9665de39611 | = |
| engine/__init__.py | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | = |
| effects/__init__.py | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | = |

### CINEMATIC_FRAME.zip

97ee0675252281451f1bf3689519c1b868f1b69e5b600ff78f75893d57db4d9a · присутствует в CINEMATIC_FRAME.ipynb — True

Совпадение с v3 для fx, размера, FPS и выбранных строк монтажа — True.

| Файл | SHA-256 внутри | Эталон |
|---|---|---|
| assets/Demon Slayer - S2E5 (27).mp4 | 3f24ceffa00bdf054b98d57139fce1a2f948f231c5be0d89b9a8f8814e419240 | = / manifest True |
| timeline.json | bdb97d443f303edb0a3cfe62571272ff433b0b21e0d9eccb206edf05f95c1438 | производный |
| engine/safe.py | 549d40004d1b2512d5299662b98849f6b6a86480672c233735b0e03acb800a2c | = |
| engine/__init__.py | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | = |
| effects/__init__.py | e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855 | = |
| effects/pulse.py | 68d9db56a3a5d1f4c1e0dc1ba7a3a7912bee6fe78c9aa7c0ccb33f6869f48006 | = |
| effects/streak.py | cfefa12e37cd96ec020beebe02083f41efda93dd9710bdb4a8e2b6762bb5f1be | = |
| engine/config.toml | 3195a3a302707572a0a4fcd7fd8b0e6585adb2332e167da52ad65ad4fc4869fe | = |
| engine/graph.py | 5ad321d25825cd3ce34bfc4ec0063025fa65b4c2eb94977415dcf1d6ea45595d | = |
| engine/keys.py | 15e93b51c356b3fe94fd99b6a9ab3c9db31e694662f8aa069a1be9b11262d0e1 | = |
| effects/deep_glow.py | e1b5996696b76d88f0831572f1e9d5218ce349b5714b86200b5ba57f098e9403 | = |
| effects/energy_trails.py | 35961f6135a03e55c7149c1d8a8656653ebb4e16bbe449968267295f15569048 | = |
| effects/cinematic.py | d9d358b02db70003bb9ff6023838ea746a69867fdc2448795444342cbce50c8b | = |
| projects/cinematic/frame.json | 879d37fa5acf4e625349d2ea41930d367e87fba89507db7e9e4166f8546d5d89 | = |
| knowledge/notes/cinematic_627.md | 5c0d7949818007674aa624ce20a70520574b89cf140cb9994f6cf445f249cf7e | = |
| knowledge/notes/action_driven_01.md | fef68c4e3dad293519b055d66c4300876e337627af7f99b352b3300cff0ef751 | = |
