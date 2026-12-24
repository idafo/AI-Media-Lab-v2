# CRUSH TEST 02 · инвентаризация

[Манифест](manifest.json) содержит 76 файлов с разными SHA256. Список путей сверён с assets рекурсивно, исключён .gitkeep. Каталог assets/footage отсутствует. Файлы оставлены на месте.

| Материалы | Длительность | Видео | Звук |
|---|---|---|---|
| assets/Demon Slayer - S2E5 (1…75).mp4 | 567,776 с суммарно, по 1,710–15,307 с | H.264, 1920×1080, 24000/1001 кадр/с во всех 75 | в каждом одна AAC stereo 48 кГц |
| assets/music/2hollis crush official video.mp3 | 160,091 с по контейнеру | только обложка PNG 500×500 | одна MP3 stereo 44,1 кГц, 128 кбит/с |

Времена относятся к началу соответствующего файла. Для точного монтажа брать дробную частоту из avg_frame_rate. Длительность контейнера MP3 может включать задержку кодирования и заполнение.

## Происхождение музыки

Для анализа выбран единственный MP3 из assets/music. В тегах указаны 2hollis, crush (official video), 2024. Обложка отмечена attached_pic=1. Ни один из 19 завершённых референсов в prepared/manifest.json не совпал с MP3 по SHA256 или длительности. Незавершённый .part исключён. Звук референсов не извлекался. Проверка подтверждает отдельный входной файл. Теги и хеш контейнера не устанавливают историю перекодирования или первоисточник записи.

## Материалы анализа

- [Музыкальная карта и ограничения](../../knowledge/notes/crush02_sound.md)
- [Отбор фрагментов по локальным таймкодам](../../knowledge/notes/crush02_edit.md)

## Повторная инвентаризация

Из корня проекта в PowerShell с FFprobe и Python из .venv

```powershell
.venv\Scripts\python.exe -X utf8 -B scripts/catalog.py assets | Set-Content -Encoding utf8 projects/crush-test-02/catalog.json
.venv\Scripts\python.exe -B projects/crush-test-02/inventory.py
```
