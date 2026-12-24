# VFX Engine 0.2
- 01 engine/graph.py — реализован. Реестр, цепочки, параллельные ветви от общего входа, группы, маски, 6 режимов. Проверка после интеграции.
- 02 engine/keys.py — реализованы числа, векторы, линейная, ступенчатая и кубическая Bézier-интерполяция, именованные метки.
- 03 effects/deep_glow.py — реализован трёхмасштабный ореол. До рендера статус предварительный.
- 04 effects/shine.py — реализовано накопление лучей к заданному источнику с затуханием.
- 05 effects/saber.py — реализованы дуга, ломаная, светлое ядро и ореол. Дальше рендеры по ступеням.
- 06 540p30 — три пары декодированы. Saber: первый вариант терялся в пламени, второй смещён внутрь. Для 1080p выбран второй.
- 07 Пройдены smoke.py и qc.py 540/1080. Три эффекта технически проверены, художественная оценка открыта. Пары в renders/vfx02, параметры и схема в projects/vfx02. Прочитать projects/vfx02/README.md и ROADMAP.md. Готовые выходы не перезаписывать.
- Следующая сессия — пункт 1 ROADMAP только по запросу. Инвентаризация и повторный анализ не нужны. Showcase отложен.

- 0.3 optical_flares — implemented; masked keyframe smoke passed. See projects/vfx03/registry.json.

- 0.3 edge_rays — implemented; masked keyframe smoke passed. See projects/vfx03/registry.json.

- 0.3 light_sweep — implemented; masked keyframe smoke passed. See projects/vfx03/registry.json.

- 0.3 turbulent_displacement — implemented; masked keyframe smoke passed. See projects/vfx03/registry.json.

- 0.3 shockwave — implemented; masked keyframe smoke passed. See projects/vfx03/registry.json.

- 0.3 energy_trails — implemented; masked keyframe smoke passed. See projects/vfx03/registry.json.

- 0.3 procedural_particles — implemented; masked keyframe smoke passed. See projects/vfx03/registry.json.

- 0.3 dark_hit — implemented; masked keyframe smoke passed. See projects/vfx03/registry.json.
- 0.3 Все три пары 540p30 проверены, выборка projects/vfx03/qc540.jpg. Переход к 1080p60.
- 0.3 завершено. Семь модулей и адаптер dark_hit, три пресета. Проверены пары 540p30 и 1080p60, 11 отключений слоёв. См. projects/vfx03/README.md, registry.json и renders/vfx03. Первый запуск прерван, пустые файлы .aborted. Дальше — художественная оценка и оптимизация Inferno.
