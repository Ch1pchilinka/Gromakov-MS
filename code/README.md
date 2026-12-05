# Gromakov-MS

Рабочее окружение: Python 3.14.4, scikit-learn 1.9.1, `uv`.

```bash
uv sync --locked
```

Примеры с обучением и выводами находятся в `notebooks/test.ipynb`, раздел
«MODELS — обучение моделей». Все параметры короткого запуска заданы в его
первой ячейке. `QUICK=True` оставляет проверку небольшой.

Модели импортируются из одного места:

```python
from interaction_research.models import (
    ConservativeGradientBoostingRegressor,
    ConservativeGradientBoostingClassifier,
    PaperMLPMRegressor,
    nid_scores,
)
```

RIT-бустинг наследует цикл обучения и функции потерь sklearn. Базовые деревья —
оригинальные `rit.tree.DecisionTreeRegressor`. `rit_alpha=None` отключает
консервативность; положительный `rit_alpha < 1` передаётся деревьям напрямую.
Значение по умолчанию — `0.0`. Бустинг работает на CPU; параметра `device` у него нет.

Ограничения и отличия:

- `ccp_alpha > 0` пока выдаёт `NotImplementedError`: обрезка требует другого
  Cython-типа дерева. Исходники RIT не изменяются.
- `feature_importances_` бустинга использует обычную формулу sklearn GB,
  а не специальное усреднение важностей в RIT-лесе.
- Повторный `warm_start` без увеличения числа деревьев сохраняет правильный
  `n_estimators_`; в sklearn 1.9.1 этот частный случай завышает счётчик на один.
- Адаптация использует внутренние методы sklearn 1.9.1. При обновлении sklearn
  нужно повторно пройти короткие проверки совместимости в `notebooks/test.ipynb`.
- TreeSHAP использует сохранённые деревья RIT-леса или RIT-бустинга. Для регрессии
  объясняется `predict`, для классификации бустингом — `decision_function`.
  У многоклассового бустинга нужный выход выбирается через `output_index`.
  Для бустинга поддерживается постоянная инициализация или `init="zero"`;
  начальная модель, зависящая от X, требует отдельного объяснения и пока не поддержана.

```python
from interaction_research.detectors import shap_interactions

pairs = shap_interactions(reg, X_test[:32])
# Многоклассовый бустинг: выход класса с индексом 1.
class_pairs = shap_interactions(multiclass_model, X_test[:32], output_index=1)
```

MLP-M требует отдельную validation-выборку:

```python
model = PaperMLPMRegressor(max_epochs=100, device="cuda")
model.fit(X_train, y_train, validation_data=(X_val, y_val))
pairs = nid_scores(model, max_order=2, pairwise=True)
```

`interactions=((0, 1), (2, 3))` включает MLP-Cutoff с заданными группами;
`interactions=()` оставляет только главные эффекты. Рейтинг NID извлекается из
полной MLP-M. `sample_weight` у этой нейросети не поддержан.

Модель сама стандартизирует X и y по train, восстанавливает лучший validation
checkpoint и возвращает прогноз в исходном масштабе y. Не нужно заранее
стандартизировать данные ради вызова этого класса. Test передаётся только в predict.

В `uv.lock` закреплена CUDA-сборка PyTorch с официального индекса cu128.
После `uv sync --locked` перезапусти уже открытое ядро Jupyter, чтобы оно загрузило
новую сборку. Проверка: `torch.cuda.is_available()` должна возвращать `True`.
`device="cuda"` выбирает GPU явно; `device="auto"` выбирает его при наличии,
`device="cpu"` оставляет обучение на процессоре.

MLP-M и MLP-Cutoff обучаются и предсказывают на выбранном устройстве. Между
вызовами веса хранятся на CPU, чтобы освободить видеопамять. Устройство фактического
обучения записано в `fit_device_`, прогноза — в `prediction_device_`.

## Исследовательские методы

Небольшие выполненные примеры добавлены в существующий `notebooks/test.ipynb`.
Обучение моделей остаётся в ноутбуке; методы ниже работают с готовым прогнозом
или уже обученными деревьями.

| Часть | Что сделано |
|---|---|
| Структура деревьев | Все 14 статистик уже были: частоты, массы, Gain и нормировки сохранены. Добавлены диагностики заданного набора признаков. |
| NID и TreeSHAP | Используются существующие реализации. |
| ANOVA | Добавлены marginal, conditional Möbius и конечнобазисная иерархическая аппроксимация; Gaussian oracle и интегрирование листьев RF. |
| Метрики | AP, AUC, Precision/Recall@K, интервалы рангов при ties, доля истинных оценок и запас. |
| Поиск alpha | Перенесён адаптивный поиск по внешнему callback с уточнением переходов и прогрессом. |
| Higher-order SHAP | Отдельный SII заданного порядка, NumPy без обязательного Numba. |
| Графики | Четыре функции: линии, столбцы, сгруппированные столбцы и heatmap. |

```python
from interaction_research.anova import product_marginal_anova
from interaction_research.detectors.metrics import evaluate_interactions
from interaction_research.utils import adaptive_alpha_search, compute_higher_order_interactions

# forest — уже обученный регрессионный RF или RIT RF.
effects = product_marginal_anova(forest.predict, background=X_train, X=X_test)
pair_components = effects.pair_effects
quality = evaluate_interactions(scores, truth, candidates=candidates, missing="zero")
search = adaptive_alpha_search(evaluate, [0, .2, .5, .9], limit_rmse=baseline_rmse + .02)
triples = compute_higher_order_interactions(forest, X_test[:16], order=3)["scores"]
```

`evaluate(alpha)` должен возвращать ошибку качества; обучение и CV задаёт вызывающий
ноутбук. Выбирается максимальный **проверенный** допустимый положительный alpha.
Узкий допустимый интервал между проверенными точками может остаться незамеченным.

Marginal использует произведение маргиналей Q. Conditional Möbius использует
совместное распределение P и в общем случае не является ортогональным ANOVA.
`empirical_hierarchical_anova` — приближение HOFD в конечном базисе, не точная Truth.
Дисперсия компоненты и её второй момент различаются при ненулевом среднем;
в результатах также указана мера оценки. При зависимости сохраняются ковариации.

В метриках `match="exact"`, `"subset"` и `"superset"` оцениваются отдельно;
последние два означают строгое подмножество и надмножество. Пропущенные оценки
не становятся нулями без явного `missing="zero"`; неопределённые метрики дают NaN.
SII — отдельный индекс: для пар он равен `2*Phi_ij`, а не одной записи матрицы TreeSHAP.

## Эксперимент RIT + TreeSHAP

`notebooks/RIT-TreeSHAP.ipynb`: сначала короткий запуск `QUICK=True`, затем
`False` для основной серии. Полные настройки: 3000 объектов, 200 деревьев,
128 объясняемых объектов, пять seed, четыре функции и две схемы корреляции.
Подбор alpha выполняется для каждого условия на отдельной validation-выборке.
Это допуск 0.02 по R², а не проверка статистической значимости.

Законченные условия сохраняются в `results/rit_treeshap_quality/` отдельно
для каждого протокола. Модели не записываются. После перезапуска выполни
настройки и определения до блока загрузки; графики строятся без обучения.
Вычислительные ячейки продолжают отсутствующие условия.

Временные автоматические проверки выполняются вне проекта; постоянные
pytest-файлы не добавляются. В `tests/` оставлены два исходных скрипта сверки RIT.
