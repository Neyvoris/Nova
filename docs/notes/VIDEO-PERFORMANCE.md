# Nova Video Engine: производительность (2026-12-18)

Реальные модели в этом раунде я не запускал (условие Mark); первый реальный замер сделал Mark, он в разделе 0. Ниже: (1) что измерено на заглушках, (2) ОЦЕНКИ, (3) таблица, которую заполнит бенчмарк.

## 0. Первый реальный замер (Mark, 2026-12-18 15:44, задача 1218-154424-1de7) — MEASURED
960×960×81 (= 75 600 токенов, как 720p/81), оптимизированный движок, LightX2V 4 шага, стриминг diffusers:
- 330–339 с на шаг (ОЦЕНКА была 398), денойзинг 4 шага ≈ 22.4 мин, VAE decode + MP4 ≈ 2.7 мин, **всего 27.0 мин**; T5 12.9 с; загрузка экспертов 3–4 с (файлы в кэше).
- Пик VRAM **4.82 GiB** (ОЦЕНКА 5.51; старый движок ≈ 10 GiB и не закончил ни шага за 40 мин).
- Общая память 1.61 GB в начале (предупреждение; в счёт входят pinned-буферы), RAM до 31.4 из 31.8 GB — **узкое место теперь системная память**.

## 1. Измерено на заглушках (MEASURED, крошечные размеры)

| Что | Сток | Новое |
|---|---|---|
| Пик памяти одного блока (малые dims) | 58.0 MiB (22.0 Б/токен/dim) | 20.3 MiB (7.7 Б/токен/dim) |
| Совпадение выхода блока (chunk None/128/97/1000) | — | бит-в-бит |
| Латенты всего пайплайна (крошечная Wan): optimized vs baseline | — | отн. ошибка 0.0000 |
| Латенты: свой стример vs baseline | — | отн. ошибка 0.0000 |
| Пик T5 (заглушка), стриминг | 31.6 MiB весь энкодер; legacy-оффлоад 46.2 MiB | 23.2 MiB, результат идентичен |
| Sage INT8 attention vs точное (64 токена) | — | cos 0.99989 |
| Свободная VRAM при простое | 6.94 из 8.00 GiB (≈1.8 GB занято браузерами, VS, Bambu Studio и т.п.) | |

## 2. ОЦЕНКИ (ESTIMATE, не замер)

Основа: 4060 BF16 tensor ≈ 30 TFLOPS (FP32-аккумуляция), эффективность линейных 70 %, attention 50 %, 4 шага, PCIe 4.0 x8 ≈ 12 GB/s. Это расчёт `wan_bench.py` (dry run).

| Кейс | Токены | TFLOP/шаг | Доля attention | с/шаг | Денойзинг | VRAM optimized | VRAM сток |
|---|---:|---:|---:|---:|---:|---:|---:|
| 416×240×17 | 1 950 | 50 | 6 % | 2.4 | ~0.2 мин | 1.75 GiB | 1.69 |
| 832×480×17 | 7 800 | 236 | 21 % | 12 | ~0.8 мин | 2.58 | 2.36 |
| 832×480×49 (3 с) | 20 280 | 822 | 41 % | 46 | ~3.0 мин | 3.92 | 3.79 |
| 832×480×81 (5 с) | 32 760 | 1 662 | 53 % | 96 | ~6.4 мин | 4.28 | 5.22 |
| 1280×720×49 | 46 800 | 2 913 | 62 % | 173 | ~11.5 мин | 4.68 | 6.82 |
| 1280×720×81 (5 с) | 75 600 | 6 489 | 72 % | 398 | ~26.5 мин | 5.51 | **10.12** |

Плюс к денойзингу (ОЦЕНКА): загрузка экспертов с диска (холодный старт, 2 × 14.5 GB), T5 (или 0 при попадании в кэш), VAE encode/decode (десятки секунд – минуты на 720p/81).

Сравнение с целями Mark (цели, не гарантии):
- 480p 3 с < 5 мин: **реально** по оценке (~3 мин денойзинга + загрузка).
- 480p 5 с < 8 мин: **реально, но впритык** (~6.4 мин денойзинга + загрузка и VAE).
- 720p 5 с < 15 мин: **по оценке нет** (~26.5 мин только денойзинг). Вычисления на 72 % attention; без приближённого attention (Sage INT8, опция `--attention sage --allow-approximate`) или кэширования шагов цель недостижима на 4060. Растяжённые цели (1–2 / 2–4 / 5–8 мин) на этой карте без потери качества недостижимы по оценке.
- Главное улучшение для 720p/81 сейчас — **что оно вообще помещается** (5.5 против 10.1 GiB), а не скорость: раньше такое видео уходило в общую память и не заканчивало ни шага за 40 минут.

Стриминг весов (ОЦЕНКА): ~15.6 GB весов (FP8 эксперт + LoRA) за шаг ≈ 1.3 с при 12 GB/s; на кейсах ≥ 480p/49 это < 3 % шага и прячется за вычислениями. FP8-деквантизация ≈ 0.1 с/шаг — несущественно.

## 3. Таблица итогов

| Optimization | Implemented | Tested | Measured Speedup | VRAM Impact | Quality Impact | Remaining Work |
|---|---|---|---|---|---|---|
| V1 телеметрия + heartbeat + perf.md | да | заглушки | — (не ускорение) | ~0 | нет | замер накладных расходов detailed на реальной модели |
| V2 стриминг T5 по блокам (фикс R1) | да | заглушки, бит-в-бит | не измерено | ОЦЕНКА: 10.7 GB → < 1 GiB | нет (идентично) | проверить на реальном umT5 |
| V2 кэш эмбеддингов промпта | да | заглушки | не измерено | убирает T5 при повторе | нет | — |
| V2 чанковый блок + бюджет + жёсткий потолок | да | заглушки, бит-в-бит | не измерено | ОЦЕНКА 720p/81: 10.1 → 5.5 GiB | нет (та же математика) | реальный пик; подбор чанка по скорости |
| V2 ранний выпуск VAE | да | заглушки | не измерено | минус VAE (~0.5 GB) во время денойзинга | нет | — |
| V3 свой стример весов | да, выключен | заглушки, точно | не измерено | + ~0.7 GB pinned RAM | нет | реальный прогон кейсов 1–2, затем по умолчанию |
| V4 выбор attention (auto=efficient, без math) | да | заглушки | не измерено | — | нет | сравнить efficient vs cudnn |
| V4 Sage INT8 attention | да, только с --allow-approximate | самопроверка cos 0.99989 | не измерено | меньше | **приближённо** | метрики качества в бенчмарке |
| V5 FP8 matmul (`--fp8-matmul`) | было, добавлено в бенчмарк | нет | не измерено | ~0 | **приближённо** | замер качества и скорости |
| V6 torch.compile / Triton | нет | — | — | — | — | NOT SUPPORTED: нет Triton |
| V6 CUDA graphs | нет | — | — | — | — | NOT SUPPORTED со стримингом |
| V7 NVENC для MP4 | да, опционально | нет | не измерено | ~0 | возможна разница битрейта | проверить |
| V8 First Block Cache | да, выключен | нет | не измерено | ~0 | **приближённо** | при 4 шагах выигрыш ≈ 0 |
| V9 сторож, история попыток, без повтора после краша GPU | да | тесты контроллера | — | — | — | реальный застой не воспроизводился |
| V10 бенчмарк + диагностика + лаунчеры | да | dry run, метрики на синтетике | — | — | — | запуск Mark |

Measured Speedup везде «не измерено»: реальных прогонов не было.

## 4. Тесты
- `tools/selftest/test_video_engine.py`: 30/30 PASS.
- `tools/wan_selftest.py`: ALL SELF-TESTS PASSED.
- `multimodal/tests`: до изменений 27 OK; после — 36 тестов (27 старых + 9 новых `test_video_guard`), финальный прогон 36/36 OK (230 с).

## 5. Как измерить
```
Nova-Video-Safe-Test.cmd
Nova-Video-Diagnostics.cmd
Nova-Video-Benchmark.cmd --run --cases 1
Nova-Video-Benchmark.cmd --run --cases 2,3 --repeat 2
Nova-Video-Benchmark.cmd --run --cases 4 --engines baseline,optimized,optimized-custom-stream,optimized-cudnn
Nova-Video-Benchmark.cmd --run --cases 6 --engines optimized
```
Кейсы 5 и 6 в baseline по плану (6.8 и 10.1 GiB) не помещаются в бюджет ~6.4 GiB и будут отклонены до загрузки модели (без `--force`), это ожидаемо и безопасно. `--force` для них не рекомендую: это ровно сценарий инцидента. Результаты: `outputs\wan\bench\<время>\REPORT.md`.

## 6. Round V11–V15 (2026-12-19) — замеры Mark 832×480×49 (MEASURED)
optimized 261.9 с → свой стример 247.6 (латенты побитно равны) → +cuDNN 229.8 → +cuDNN+FP8 202.2 (−22.8 %).
Пересчёт отчётом V15 против optimized: cuDNN SSIM 0.9712 / PSNR 32.1 dB, cuDNN+FP8 0.9672 / 30.5 dB
(расхождение сэмплера, не обязательно потеря качества). Найдено: верхний эксперт не освобождался при смене
(RAM 31.6 из 31.8 GB на нижних шагах) — исправлено `--expert-release`. Новые функции V11–V15 на GPU ещё
не измерялись. Подробно: VIDEO-ENGINE-V11-V15.md. Команда на завтра: `Nova-Video-Bench-V15.cmd`.

## 7. Changelog V16–V19.1 (2026-12-20)

- **V16–V18** (see VIDEO-ENGINE-V16-V18.md): live dashboard in the console, monitor and controller cards;
  memory manager (physical VRAM, RAM pressure, guard); memory-aware VAE tiles; GPU frame conversion;
  V17.1 measured residency. **V18.1**: residency promotion caused a CUDA OOM (run 20261220-014702) → 0 resident
  blocks / 2 slots by default, adaptive residency only on explicit request, max one block per step.
- **V19.1** (see VIDEO-ENGINE-V19-1.md): profiles `v19.1` (FP8, approximate) and `v19.1-exact`; VAE tile mode
  `measured` (reserved-memory model in physically free VRAM; 720x320 → 2 tiles 320x424); `--physical-cap`;
  single-pass FP8 activation scale (bit-identical); persistent conditioning-latent cache; GPU cleanup after
  every job; EXPERIMENTAL guarded expert prefetch; autotune rejects OOM / spill / regression records and uses
  measured VAE tile timings; dashboard Active/Weights lines; bench cases 7/8, presets `v18-1-compat`, `v19-1`,
  `v19-1-exact`, `v19-1-nocache`; launchers Bench/Compare/Quick-Test V19.1; REPORT.md stage breakdown.
  Not run on the GPU yet; expected 720x320x49 ≈ 100–120 s cold (ESTIMATE).
