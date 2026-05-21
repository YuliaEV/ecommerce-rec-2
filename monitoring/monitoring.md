# Мониторинг рекомендательной системы

## Что контролируем

### 1. Технические метрики сервиса

Метрики отправляются из FastAPI-приложения через `/metrics` в формате Prometheus:

- `recommendation_requests_total{endpoint,status}` — количество запросов и ошибок.
- `recommendation_request_latency_seconds{endpoint}` — latency API; основной SLO: p95 ниже 300 мс для загруженной модели.
- `recommendations_returned_total` — сколько товарных рекомендаций было отдано.
- `cold_start_requests_total` — запросы без истории пользователя и без переданного списка товаров.
- `model_info{model_version,model_type}` — загруженная версия модели.

### 2. Data drift и стабильность данных

Для ежедневного/еженедельного контроля логируются:

- доля событий `view`, `addtocart`, `transaction`;
- число уникальных `visitorid` и `itemid`;
- add-to-cart rate и purchase rate;
- распределение событий по категориям;
- доля новых пользователей и новых товаров;
- PSI/Jensen-Shannon distance по категориям и популярным товарам относительно обучающего окна.

### 3. Offline-качество

После каждого переобучения Airflow DAG запускает временной holdout и логирует в MLflow:

- `recall@5/10/20` — насколько часто целевой товар попал в выдачу;
- `map@10` — качество ранжирования релевантных товаров;
- `hit_rate@10` — доля пользователей, для которых найден хотя бы один релевантный товар;
- `coverage@10` — разнообразие каталога в рекомендациях.

### 4. Бизнес-метрики

В production желательно дополнить offline-метрики A/B-тестом:

- add-to-cart uplift;
- GMV uplift;
- conversion rate из просмотра рекомендации в корзину;
- revenue per visitor;
- доля повторных рекомендаций уже купленных товаров.

## Алерты

- p95 latency выше 300 мс 10 минут подряд.
- Доля ошибок API выше 1%.
- `cold_start_requests_total / recommendation_requests_total` выше 60% — модель недостаточно покрывает пользователей.
- Падение `recall@10` или `map@10` более чем на 20% относительно предыдущей версии.
- Резкое изменение event mix: например, доля `addtocart` ниже исторического диапазона.

## Где смотреть

- Prometheus: `http://localhost:9090`.
- API metrics: `http://localhost:8000/metrics`.
- MLflow: `http://localhost:5000`.
- Airflow: `http://localhost:8080`.
