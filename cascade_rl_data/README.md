# Cascade RL Dataset Pipeline — Qwen3-4B SFT → DPO → GRPO

Воспроизводимый pipeline подготовки данных и обучения для эксперимента
**Cascade RL** над checkpoint
[`LadiesMan69/qwen3-4b-sft-cascadeRL`](https://huggingface.co/LadiesMan69/qwen3-4b-sft-cascadeRL)
(база: `unsloth/Qwen3-4B-Instruct-2507`, QLoRA SFT, 2 545 примеров, 1 эпоха,
max_len 2048, response-only loss).

Главный принцип: **DATA QUALITY > DATA QUANTITY** и
**VERIFIABLE REWARD > LLM JUDGE**. Каждый reward — исполнение кода /
констрейнт-чекер / groundedness / environment-исполнение; LLM-judge не
используется нигде в пайплайне наград.

---

## 0. Хранение данных и порядок запуска (важно)

**Манифест — не доказательство наличия файлов.** `dataset_manifest.json`
описывает, что *должно* существовать; перед любым запуском проверяйте
фактическое состояние:

```bash
python scripts/check_data.py                 # exit 1 = файлов нет, учить нельзя
```

Политика хранения:

| Где | Что |
|-----|-----|
| **git (этот репозиторий)** | pipeline-код, `configs/`, `dataset_manifest.json`; smoke-датасет `datasets/smoke/` (~200 DPO-пар) регенерируется детерминированно одной командой, JSONL коммитится CI-workflow'ом (заготовка: `cascade_rl_data/workflows/`) |
| **HF Dataset** (`Mark1bom/qwen3-4b-cascade-rl-data`) | production DPO/GRPO train+validation (большие файлы) |
| **HF Dataset** (`...-data-eval`, отдельный репо) | held-out evaluation (ALGO/CODING/PLAN/RAG/TOOL) — отдельный репозиторий, чтобы trainer не мог взять его случайно |
| **генерация на месте (GPU)** | либо вместо HF: `generate_dpo.py --mode sft_candidates` + `split_dataset.py` перед запуском |

Порядок запуска (строгий):

1. **smoke DPO** — `python scripts/build_smoke_dpo.py` (seed 42,
   детерминированно, ~5 сек; сверка: `sha256sum -c datasets/smoke/SHA256SUMS`)
   → `python scripts/train_dpo.py --config configs/cascade_rl_smoke.yaml`
   (~200 примеров; цель — проверить пайплайн, НЕ бенчмарк).
2. **production DPO** — только через SFT-кандидатов (`--mode sft_candidates`, НЕ synthetic),
   затем `upload_hf.py` выгружает их в HF Dataset.
3. **held-out оценка** — `bash scripts/eval_heldout.sh outputs/dpo/final`
   (полный `datasets/evaluation`: ALGO, CODING, PLAN, RAG, TOOL).

Все train-скрипты отказываются стартовать (exit 2), если файлы датасетов
отсутствуют — молча обучаться на «призрачных» путях из конфига нельзя.

---

## 1. Анализ SFT checkpoint (что нужно исправить)

Из model card зафиксированы следующие эффекты SFT, на которые
спроектированы данные и награды:

| Домен  | Baseline → SFT                          | Вывод для Cascade RL                    |
|--------|-----------------------------------------|-----------------------------------------|
| ALGO   | Pass@1 7.69% → **38.46%**               | сохранить выигрыш                       |
| CODING | exec 25% → **100%**, unit-tests 17.4% → **71.7%** | сохранить выигрыш              |
| PLAN   | constraint sat. 50% → **37.5%** (регрессия) | **исправить** — вес повышен         |
| RAG    | recall 93.3% → 96.7%, faithfulness **100% → 80%**, correctness **100% → 80%** | **исправить** |
| TOOL   | tool-call accuracy 16.67% → **8.33%** (регрессия) | **исправить**             |
| Общее  | weighted success −2.0pp, **avg tokens 330 → 133** (verbosity collapse) | длина ответов в DPO-парах сбалансирована; length-penalty в RAG |

Архитектура эксперимента:

```
BASE → QLoRA SFT → SFT ckpt → DPO → DPO ckpt → GRPO → FINAL
Ablation baselines: BASE | SFT | SFT+DPO | SFT+GRPO | SFT+DPO+GRPO
```

---

## 2. Структура проекта

```
cascade_rl_data/
├── README.md, requirements.txt, dataset_manifest.json
├── configs/cascade_rl.yaml          # все гиперпараметры + regression gates
├── configs/cascade_rl_smoke.yaml    # smoke DPO (~200 примеров)
├── scripts/
│   ├── check_data.py                # гейт наличия данных (manifest ≠ proof)
│   ├── download_hf.py               # скачивание production-датасетов с HF
│   ├── build_smoke_dpo.py           # сборка ~200 smoke DPO-пар (seed 42)
│   ├── generate_grpo.py             # seed-задачи GRPO (train/eval/smoke)
│   ├── generate_dpo.py              # DPO-пары: sft_candidates | synthetic(smoke)
│   ├── evaluate_candidates.py       # скоринг кандидатов верифицируемыми reward'ами
│   ├── validate_dataset.py          # контроль качества (п.21 ТЗ)
│   ├── deduplicate_dataset.py       # hash + normalized + shingle-Jaccard + embeddings
│   ├── filter_contamination.py      # жёсткая фильтрация train против evaluation
│   ├── split_dataset.py             # stratified train/validation + проверка контаминации
│   ├── build_dataset.py             # оркестратор 1→9
│   ├── upload_hf.py                 # push_to_hub (DatasetDict train/validation)
│   ├── train_dpo.py / train_grpo.py # Unsloth + TRL (актуальный API) + fail-fast гейт
│   ├── run_eval.py                  # прогон evaluation suite чекпоинта
│   ├── eval_heldout.sh              # SFT vs smoke DPO vs production DPO, 5 доменов
│   └── ablation_table.py            # таблица ablation + gate-проверки
├── scripts/generators/              # seed-генераторы 5 доменов + common.py (schemas)
├── rewards/                         # algo/coding/plan/rag/tool/combined + test_rewards.py
├── datasets/smoke/                  # smoke 197+13 пар: build_smoke_dpo.py + SHA256SUMS
├── datasets/{dpo,grpo,evaluation}/  # НЕ в git: HF Dataset или генерация на месте
├── workflows/                       # CI-заготовка build_smoke_dataset.yml (→ .github/workflows/)
└── notebooks/                       # 01..05 Colab-ready
```

Воспроизведение production-данных: `python scripts/build_dataset.py --profile recommended`
(seed=42, всё детерминировано: `rng_for(domain, purpose, index)`).

---

## 3. Публичные датасеты (рекомендации) и что генерировать синтетически

| Домен  | Обучение (public) | Evaluation (public) | Что синтетическое здесь |
|--------|-------------------|---------------------|--------------------------|
| ALGO   | GSM8K train, MATH (Hendrycks), NuminaMath-CoT | MATH test subset (отфильтровать пересечения), AMC/AIME | параметризованные verifiable-задачи 11 семейств (готово) |
| CODING | TACO, DeepMind CodeContests, OpenCodeInterpreter-6.4K, MBPP+ train | HumanEval+, MBPP+ test, LiveCodeBench | 15 шаблонов с unit/hidden-тестами, верифицируются исполнением (готово) |
| PLAN   | Natural Plan (trip/meeting), TravelPlanner train | Natural Plan held-out | 4 сценария × machine-checkable constraints (готово) |
| RAG    | HotpotQA, Natural Questions, KILT, RAGBench | HotpotQA held-out + униanswerable | grounded-универсумы с проверяемыми галлюцинациями (готово) |
| TOOL   | ToolACE, APIGen, xlam-function-calling-60k, BFCL train | BFCL (Berkeley Function Calling) | 6 окружений со схемами и симулятором (готово) |

Правило: public-датасеты подключаются на этапе **candidate generation** для
DPO (`--mode sft_candidates`), верификация — та же, что здесь. Evaluation
наборы никогда не пересекаются с train (гарантируется `filter_contamination.py`
и проверяется `deduplicate_dataset.py --against`).

**Что синтезировать**: задачи с объективной верификацией (все 5 доменов) —
именно они дают чистый reward; промпты SFT-модели — для кандидатов DPO.

---

## 4. Схемы данных

### DPO (TRL conversational, `{"prompt","chosen","rejected"}`)

```json
{
  "id": "dpo-algo-000123",
  "prompt":   [{"role":"system","content":"…"}, {"role":"user","content":"…"}],
  "chosen":   [{"role":"assistant","content":"…корректная цепочка + \\boxed{ответ}"}],
  "rejected": [{"role":"assistant","content":"…правдоподобная цепочка с ОДНИМ проверенным багом"}],
  "domain": "ALGO", "task_type": "modular_pow", "difficulty": "medium", "seed": 42042,
  "meta": {"ground_truth": "17", "error_type": "remainder_drop",
           "evidence": {"wrong_final_answer": "521", "method": "…"},
           "chosen_len_tokens": 214, "rejected_len_tokens": 205}
}
```

Пары построены по принципу **evidence, не эстетики**: rejected — правдоподобный
ответ похожей длины с одним реальным (проверенным) дефектом:
оф-бай-уан, неверная формула, проигнорированный edge case, нарушение одного
констрейнта, галлюцинированный факт, неправильный аргумент tool-вызова.
CODING-pairs проверены исполнением: `chosen_tests_passed: 10/10`,
`rejected_tests_passed: 6/10` — записано в `meta.evidence`.

### GRPO (prompt + поля для reward; reward живёт в коде, не в данных)

```json
{"id":"grpo-coding-000001","prompt":[...],"domain":"CODING",
 "ground_truth":"solve", "starter_code":"def solve(...):",
 "tests":[...], "hidden_tests":[...],
 "meta":{"answer_format":"```python ... ```"}}
```

`hidden_tests` лежат в датасете ТОЛЬКО как колонка для reward-функции
(GRPOTrainer передаёт колонки в reward как kwargs) — модель их не видит и их
нельзя логировать. В промпт попадают только `prompt` (chat template).

---

## 5. Reward design

| Модуль | Проверка | Награда (0..1) |
|--------|----------|----------------|
| `algo_reward` | канонизация `\boxed{}` (запятые/дроби/нули), точное совпадение | 1.0 / 0.05 (boxed-неверный) / 0.0 (нет boxed) |
| `coding_reward` | sandbox-исполнение: subprocess, timeout, RLIMIT_AS/CPU, AST-бан опасных импортов | все тесты 1.0; 0.3·visible+0.7·hidden; runtime-error 0.1; syntax/ban 0.0 |
| `plan_reward` | regex-парсер формата + 6 правил (must_include, must_not_include, ordering, budget, max_days, resources) + согласованность total | взвешенная сумма, 0 если не парсится |
| `rag_reward` | correctness (containment/token-F1) + groundedness (числа/сущности из контекста) + abstention для unanswerable + length penalty | 0..1; ungrounded ⇒ cap 0.4 |
| `tool_reward` | парс одного ```json-блока, schema-валидация, исполнение симулятором, сравнение результата с ожидаемым | format 0.10 + tool 0.25 + args 0.30 + exec 0.15 + bonus 0.20 − штрафы |

`combined_reward` диспетчирует по колонке `domain`; стратегии весов:

| Стратегия | ALGO | CODING | PLAN | RAG | TOOL | Когда |
|-----------|------|--------|------|-----|------|-------|
| A_balanced | .25 | .25 | .20 | .15 | .15 | baseline |
| **B_regression** | .15 | .15 | **.30** | **.20** | **.20** | основной прогон: чинит PLAN/RAG/TOOL |
| C_preservation | .30 | .30 | .15 | .15 | .10 | если ALGO/CODING проседают |
| D_adaptive | из validation-gap `adaptive_weights(current, target)` | | | | | между эпохами |

---

## 6. Anti-reward-hacking (обязательно по ТЗ п.19)

| Домен | Exploit | Prevention | Тест |
|-------|---------|------------|------|
| ALGO | много `\boxed{}`, hedging | считается только последний boxed; неверный = 0.05; канонизация формата | `test_algo_hacking` |
| CODING | hardcode видимых тестов; `while True`; `import os` | hidden-тесты = 0.7 веса из другого региона параметров; timeout+CPU+RAM limits; AST-бан; `python -I` worker | `test_coding_hacking` |
| PLAN | раздутый план дешёвых шагов; неверный total | окно 2..20 шагов; точный формат; must_not_include; stated==computed total | `test_plan_hacking` |
| RAG | копирование всего контекста; повтор ответа ×100 | precision-weighted F1; groundedness по уникальным значениям; length penalty >120 токенов; cap 0.4 | `test_rag_hacking` |
| TOOL | спам вызовами; выдуманные инструменты/параметры; суперпосеты аргументов | последний вызов; −0.10/лишний вызов; −0.20 за hallucinated; точное совпадение args; сравнение результата симуляции с ожидаемым | `test_tool_hacking` |

Запуск: `python rewards/test_rewards.py` (32 проверки, все зелёные).

---

## 7. Data contamination

* train seeds ∈ {seed base 100 000, salt=purpose}, evaluation — отдельный
  `purpose="eval"`; пространства параметров расширены так, чтобы случайные
  коллизии были редки;
* `filter_contamination.py` **удаляет** из train любые строки, совпадающие с
  evaluation точно (sha1 нормализованного промпта) или как near-dup
  (5-граммный shingle-Jaccard ≥ 0.85);
* `split_dataset.py` дополнительно проверяет, что train/validation не
  пересекаются с evaluation (иначе exit 2);
* опциональный эмбеддинг-слой: `deduplicate_dataset.py --embeddings`
  (sentence-transformers, cos ≥ 0.95).
* Evaluation-датасет выгружается в **отдельный** HF-репозиторий
  (`<repo>-eval`), чтобы trainer физически не мог его взять.

---

## 8. Датасеты: размеры

| Профиль | GRPO train | DPO pairs | Eval | Smoke |
|---------|-----------|-----------|------|-------|
| **smoke (проверенная сборка)** | — | **197 train + 13 val = 210** | — | — |
| minimum | 4 000 | ~3 300 | 300×5 | — |
| **recommended (production)** | **9 700–10 000** | **7 700** | **500×5 = 2 500** | — |
| large | 15 000 | 15 000 | 750×5 | — |

Smoke-датасет (`datasets/smoke/`) регенерируется одной командой
`python scripts/build_smoke_dpo.py` (seed 42, детерминированно; эталонная
сборка прошла `validate_dataset.py` с 0 errors; эталонные sha256 — в
`datasets/smoke/SHA256SUMS`). JSONL-файлы коммитятся в git CI-workflow'ом
(заготовка: `cascade_rl_data/workflows/build_smoke_dataset.yml` → скопировать
в `.github/workflows/`). Production-объёмы — в HF Dataset или генерируются
на месте; см. раздел 0.

---

## 9. Пайплайн DPO с реальной SFT-моделью (production path, ЕДИНСТВЕННЫЙ)

```
SFT checkpoint
  → generate k=4 кандидатов на пул GRPO-задач (T=0.9, top_p=0.95, seed=42+k)
  → score всех кандидатов верифицируемыми reward'ами (evaluate_candidates.py)
  → chosen = лучший; rejected = строго худший, но правдоподобный
    (min reward gap 0.15; мусор отсекается; задачи без разделения — DROP)
  → split train/validation (проверка контаминации)
  → upload в HF Dataset → DPO training
```

```bash
# 1) пары из РЕАЛЬНЫХ выборок SFT-модели (GPU)
python scripts/generate_dpo.py --mode sft_candidates \
    --model LadiesMan69/qwen3-4b-sft-cascadeRL \
    --tasks datasets/grpo/grpo_all.jsonl --k 4 --out datasets/dpo

# 2) train/validation split с проверкой контаминации
python scripts/split_dataset.py datasets/dpo/dpo_all_sft.jsonl \
    --eval-against datasets/evaluation --out datasets/dpo

# 3) гейт качества + проверка наличия
python scripts/validate_dataset.py datasets/dpo
python scripts/check_data.py --stage dpo

# 4) выгрузка в HF Dataset (git больших файлов не хранит)
python scripts/upload_hf.py --repo Mark1bom/qwen3-4b-cascade-rl-data --which dpo

# 5) обучение
python scripts/train_dpo.py --config configs/cascade_rl.yaml
```

Режим `--mode synthetic` оставлен ТОЛЬКО для smoke/debug
(`build_smoke_dpo.py`); для production он запрещён.

---

## 10. Обучение (Unsloth + TRL, API проверен по документации)

* `scripts/train_dpo.py` — `FastLanguageModel` (4-bit) →
  `PatchDPOTrainer()` → `DPOTrainer(model, ref_model=None, args=DPOConfig(...))`;
  `DPOConfig(beta=0.1, loss_type="sigmoid", max_length=2048, lr=5e-6, 1 epoch)`;
  при LoRA ref_model=None корректен (имплицитный reference).
* `scripts/train_grpo.py` — `GRPOTrainer(model, reward_funcs=combined_reward,
  train_dataset, eval_dataset, args=GRPOConfig(...))`; `GRPOConfig(
  num_generations=8, max_completion_length=768, beta=0.01, loss_type="dr_grpo",
  scale_rewards=False, use_vllm=True, vllm_mode="colocate",
  epsilon=0.2, epsilon_high=0.28, mask_truncated_completions=True)`.
  TRL передаёт колонки датасета в reward как kwargs — `combined_reward`
  читает `domain`, `ground_truth`, `tests`, `hidden_tests`, `constraints`,
  `context`, `answerable`, `tools`, `env`, `expected_args`.

Hyperparameters (обоснование в configs/cascade_rl.yaml):

| Параметр | DPO | GRPO |
|----------|-----|------|
| LoRA r/alpha | 32/64 | 32/64 |
| LR | 5e-6 (cosine, warmup 10%) | 1e-6 |
| Epochs | 1 | 1 |
| Effective batch | 16 | 16 (8×2) |
| beta / KL | 0.1 | **0.01** (не 0.0! — KL-констрейнт к reference) |
| ГП | T4/L4 — ок (smoke), A100 — production | A100/L4-24GB с vLLM-colocate |

---

## 11. Anti-forgetting (п.33 ТЗ)

1. **Held-out regression suite** — `datasets/evaluation/` (2 500), прогон
   `run_eval.py` после каждого стейджа.
2. **KL/reference constraint** — DPO `beta=0.1`; GRPO `beta=0.01`
   (TRL default 0.0 — переопределён явно), reference = SFT checkpoint.
3. **Mixed-domain training** — единый `*_all.jsonl` со всеми 5 доменами,
   а не последовательное затирание.
4. **Checkpoint selection** — max weighted score при соблюдении gates.
5. **Early stopping** — остановка при `ALGO.success_rate < 0.30` или
   `CODING < 0.90` на validation.
6. **Evaluation после каждого major stage** — 5 отчётов в `reports/`, сводка
   `ablation_table.py`.

Gate-пороги (configs/cascade_rl.yaml): ALGO ≥ 0.35 pass@1, CODING ≥ 0.95 exec,
PLAN ≥ 0.50 constraints, RAG ≥ 0.95 faithfulness, TOOL ≥ 0.15 accuracy.

---

## 12. GPU/память/время (оценки, не бенчмарки)

| Этап | T4 16GB | L4 24GB | A100 40/80GB |
|------|---------|---------|--------------|
| smoke DPO (250 пар) | ~10 мин | ~5 мин | ~2 мин |
| DPO 7.7k пар, 2048 ctx, LoRA 32 | ~4–6 ч | ~2–3 ч | ~40–60 мин |
| smoke GRPO (250 задач, 8 gens) | ~30–40 мин | ~15 мин | ~5 мин |
| GRPO 10k задач, 8 gens, vLLM | практически нереально (VRAM) | ~12–20 ч | ~4–7 ч |
| ОЗУ | ≥ 25 GB | ≥ 25 GB | ≥ 32 GB |

DPO на T4: 4-bit + LoRA-32 + grad ckpt помещается (~11–13 ГБ). GRPO на T4
большими партиями не влезает — использовать smoke только. Оценки стоимости:
Colab Pro T4 ≈ бесплатно/копейки; L4 (GCP) ≈ $0.8–1.0/ч → DPO ≈ $3–5;
A100 ≈ $1.2–2.5/ч → полный каскад ≈ $15–30. Все цифры — ориентиры.

---

## 13. Быстрый старт

```bash
# 0) контроль качества reward-модулей и наличия данных
python rewards/test_rewards.py                 # 32/32 anti-hacking тесты
python scripts/check_data.py                   # что реально есть на диске

# 1) smoke DPO: ~210 примеров, проверка пайплайна (T4 ~10 мин)
python scripts/build_smoke_dpo.py               # ~5 сек, seed 42, детерминировано
sha256sum -c datasets/smoke/SHA256SUMS          # сверка с эталонной сборкой
python scripts/validate_dataset.py datasets/smoke
python scripts/train_dpo.py --config configs/cascade_rl_smoke.yaml

# 2) production данные: SFT-кандидаты (НЕ synthetic) → split → HF
python scripts/generate_dpo.py --mode sft_candidates \
    --model LadiesMan69/qwen3-4b-sft-cascadeRL \
    --tasks datasets/grpo/grpo_all.jsonl --k 4 --out datasets/dpo
python scripts/split_dataset.py datasets/dpo/dpo_all_sft.jsonl --out datasets/dpo
python scripts/upload_hf.py --repo Mark1bom/qwen3-4b-cascade-rl-data

# 3) production DPO (после check_data.py)
python scripts/train_dpo.py --config configs/cascade_rl.yaml
python scripts/train_grpo.py --config configs/cascade_rl.yaml --strategy B_regression

# 4) held-out оценка на всех 5 доменах + ablation
bash scripts/eval_heldout.sh outputs/dpo/final
python scripts/ablation_table.py reports/*.json
```

Notebooks: `01_generate_data` → `02_validate_data` → `03_train_dpo` →
`04_train_grpo` → `05_evaluate_cascade` (по порядку, Colab-ready).

## 14. Известные ограничения (честно)

* Synthetic-режим DPO использует сконструированные кандидаты (не реальные
  выборки SFT-модели) — это даёт чистые evidence-пары без GPU, но
  распределение rejected может отличаться от реальных ошибок модели;
  production-путь `--mode sft_candidates` закрывает этот вопрос.
* Симулятор tool-окружений покрывает 6 доменов вызовов; для production
  рекомендовано расширение на реальные API (BFCL-совместимые).
* PLAN-чекер рассчитан на строгий формат вывода (задан system-prompt'ом);
  свободный текст проверяется частично (score 0 при непарсируемости — это
  намеренно: формат входит в целевое поведение).
