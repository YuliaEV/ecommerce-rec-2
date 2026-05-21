# ecommerce-rec-2 — рекомендации товаров в электронной коммерции

## Краткое описание

Цель проекта — построить рекомендательную систему для интернет-магазина: по истории событий пользователя предложить товары, которые с высокой вероятностью будут добавлены в корзину. Проект ориентирован на add-to-cart как основное целевое действие, при этом покупки используются как сильный позитивный сигнал и как фильтр товаров, которые уже не нужно повторно рекомендовать.

Использованные технологии: Python, pandas, NumPy, FastAPI, Docker, MLflow, Airflow, Prometheus, pytest.

## Данные

Датасет из задания доступен по публичной ссылке Yandex Disk:

```text
https://disk.yandex.ru/d/XPthmNk_pqEDaQ
```

Ожидаемые таблицы:

- `events.csv` — лог событий: `timestamp`, `visitorid`, `event`, `itemid`, `transactionid`.
- `item_properties.csv` — свойства товаров: `timestamp`, `itemid`, `property`, `value`.
- `category_tree.csv` — дерево категорий.

В репозитории данные не хранятся: `.gitignore` исключает `*.csv`, `*.cache`, сырые данные и временные артефакты. Для проверки API в архив включён только smoke-артефакт `models/model.bin`, обученный на синтетических данных.

## Структура репозитория

```text
ecommerce-rec-2/
├── app/                         # FastAPI-сервис
│   └── main.py
├── configs/                     # Конфигурация обучения и сервинга
│   └── config.yaml
├── dags/                        # Airflow DAG для переобучения
│   └── retrain_recommender.py
├── data/                        # Локальные данные, не коммитятся
│   ├── raw/.gitkeep
│   └── processed/.gitkeep
├── models/                      # model.bin для запуска API
├── monitoring/                  # Prometheus и описание мониторинга
├── notebooks/                   # EDA и эксперименты
│   ├── 01_eda.ipynb
│   └── 02_modeling_experiments.ipynb
├── reports/                     # Model Card
├── scripts/                     # CLI-скрипты запуска
├── src/ecommerce_rec/           # ML-пакет
├── tests/                       # Unit/smoke tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Установка окружения

```bash
git clone <repo-url>
cd ecommerce-rec-2
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Быстрый smoke-запуск без большого датасета

```bash
bash scripts/smoke_train.sh
bash scripts/run_api.sh
```

Проверка API:

```bash
curl -X POST http://127.0.0.1:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"visitorid": 1001, "history_item_ids": [10010, 10011], "k": 5}'
```

Healthcheck:

```bash
curl http://127.0.0.1:8000/health
```

Prometheus-метрики API:

```bash
curl http://127.0.0.1:8000/metrics
```

## Загрузка реальных данных

```bash
python scripts/download_data.py \
  --url https://disk.yandex.ru/d/XPthmNk_pqEDaQ \
  --output data/raw/archive.zip \
  --extract-dir data/raw
```

Скрипт использует публичный API Yandex Disk. Если в архиве лежат `item_properties_part1.csv` и `item_properties_part2.csv`, они автоматически объединяются в `data/raw/item_properties.csv`.

## Трансляция бизнес-задачи в ML-задачу

Бизнес-цель — увеличить вероятность того, что пользователь добавит товар в корзину. В offline-постановке это top-K ranking:

- для каждого пользователя берётся история событий до контрольного периода;
- модель ранжирует кандидатов товаров;
- релевантными считаются товары, которые в контрольном периоде были добавлены в корзину или куплены;
- товары, уже купленные пользователем, исключаются из рекомендаций.

Основные offline-метрики:

- `recall@K` — доля целевых товаров, найденных в top-K;
- `map@K` — качество порядка в выдаче;
- `hit_rate@K` — доля пользователей с хотя бы одним попаданием;
- `coverage@K` — насколько широкий каталог покрывает модель.

`recall@K` и `hit_rate@K` хорошо соответствуют задаче роста add-to-cart, а `coverage@K` нужен, чтобы модель не сводилась к нескольким популярным товарам.

## EDA

EDA находится в `notebooks/01_eda.ipynb`. В нём предусмотрены следующие блоки:

1. Проверка структуры событий и пропусков.
2. Распределение событий `view`, `addtocart`, `transaction`.
3. Временная динамика и сезонность.
4. Воронка пользовательских действий.
5. Длинный хвост товаров и пользователей.
6. Восстановление последовательностей и сессий по временным разрывам.
7. Анализ категорий через `categoryid` из `item_properties.csv` и `category_tree.csv`.
8. Выводы для стратегии моделирования.

Ключевые выводы, которые используются в модели:

- добавления в корзину — целевой сигнал, но покупки усиливают уверенность в интересе пользователя;
- данные событийные и временные, поэтому используется temporal split, а не случайное разбиение;
- ожидается сильный long-tail по товарам, поэтому нужен popularity fallback и coverage-контроль;
- cold-start пользователи получают популярные и категорийные рекомендации.

## MLflow

Запуск MLflow:

```bash
bash scripts/run_mlflow.sh
```

Интерфейс будет доступен на `http://127.0.0.1:5000`.

Обучение с логированием:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
bash scripts/train_model.sh
```

В MLflow логируются параметры модели, offline-метрики, metadata модели и бинарный артефакт.

## Моделирование

Эксперименты находятся в `notebooks/02_modeling_experiments.ipynb` и в CLI `src/ecommerce_rec/train.py`.

Сравниваются три подхода:

1. `popularity` — time-decayed weighted popularity.
2. `cooccurrence` — item-item collaborative filtering по историям пользователей.
3. `hybrid` — co-occurrence + category fallback + popularity fallback.

Схема весов событий:

```text
view = 1.0
addtocart = 5.0
transaction = 8.0
```

Такой выбор отражает разную силу сигналов: просмотр — слабый интерес, корзина — целевой сигнал, покупка — подтверждённый высокий интерес.

## Запуск обучения

```bash
python -m ecommerce_rec.train \
  --events data/raw/events.csv \
  --item-properties data/raw/item_properties.csv \
  --model-out models/model.bin \
  --validation-days 14 \
  --max-eval-users 5000 \
  --mlflow-uri http://127.0.0.1:5000
```

После обучения создаются:

- `models/model.bin` — pickle-артефакт лучшей модели;
- `models/model.metrics.json` — offline-метрики лучшей модели;
- MLflow runs с параметрами, метриками и артефактами.

## API

Запуск локально:

```bash
bash scripts/run_api.sh
```

Основные endpoints:

- `GET /health` — статус сервиса и загруженной модели.
- `POST /recommend` — top-K рекомендации.
- `POST /feedback` — приём онлайн-событий для будущего дообучения.
- `GET /metrics` — Prometheus-метрики.

Формат запроса:

```json
{
  "visitorid": 1001,
  "history_item_ids": [10010, 10011],
  "exclude_item_ids": [10012],
  "k": 10
}
```

Формат ответа:

```json
{
  "visitorid": 1001,
  "recommendations": [
    {"item_id": 10020, "score": 0.42, "reason": "cooccurrence"}
  ],
  "model_version": "hybrid",
  "fallback_used": false
}
```

## Docker

Сборка и запуск API:

```bash
docker build -t ecommerce-rec-2 .
docker run --rm -p 8000:8000 -e MODEL_PATH=/app/models/model.bin ecommerce-rec-2
```

Запуск полного стенда:

```bash
docker compose up --build
```

Сервисы:

- API: `http://127.0.0.1:8000`;
- MLflow: `http://127.0.0.1:5000`;
- Prometheus: `http://127.0.0.1:9090`;
- Airflow: `http://127.0.0.1:8080`.

## Airflow: пайплайн дообучения

DAG: `dags/retrain_recommender.py`.

Граф выполняет шаги:

1. Установка зависимостей проекта.
2. Загрузка датасета с Yandex Disk.
3. Обучение модели с логированием в MLflow.
4. Проверка, что `models/model.bin` создан и содержит кандидатов рекомендаций.

Расписание: каждый понедельник в 03:00.

## Мониторинг

Описание мониторинга находится в `monitoring/monitoring.md`. FastAPI-сервис уже отправляет технические метрики через Prometheus client. Для production-контроля также описаны data drift, offline quality и бизнес-метрики.

## Тесты

```bash
PYTHONPATH=src pytest -q
```

Тесты проверяют ranking-метрики, обучение на smoke-данных, работу рекомендаций и загрузку модели.

## Воспроизводимость

- `random_state = 42` зафиксирован в конфиге, генераторе smoke-данных и обучении.
- Зависимости зафиксированы в `requirements.txt`.
- Сырые данные не хранятся в Git; загрузка воспроизводится через `scripts/download_data.py`.
- Эксперименты логируются в MLflow.
