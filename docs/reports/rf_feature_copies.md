Проводим эксперимент по проверке сохранения силы взаимодействия в моделях RF, RF + RIT, RF + TreeSHAP.
Проверяем на датасете Airfoil, 1503 измерения, 5 признаков. В Airfoil сначала фиксируем Частоту и добавляем
копии Толщины вытеснения, затем наоборот. Добавляем $k = 0, 1, 2, 4, 8$ копий.

Подбор гиперпараметров идет следующим образом. Сначала выбирается rit_alpha, затем по CV подбираются остальные
гиперпараметры. Обычный RF = RIT с rit_alpha = 0. Для RIT сравниваем получившееся качество с качеством на RF.
Вместо условия RMSE(RIT) <= RMSE(RF)для того, чтобы rit_alpha был не почти 0 (0.02 где-то получалось с этим
условием либо вообще не подбирался), иначе не было бы нужного эффекта, я сделал подбор rit_alpha до значимого
ухудшения качества либо до падения на 5%.

**TreeSHAP считаем по ТОМУ ЖЕ RF**

При проведении эксперимента в первый раз получил такой результат:

## Итак, сначала фиксируем Толщину вытестения и копируем Частоту.

### Без копий:

**Подбор alpha:**

![Подбор alpha](images/rf_feature_copies/image-56.png)

**Взаимодействия:**

![Взаимодействия](images/rf_feature_copies/image-57.png)

**Важности:**

![Важности](images/rf_feature_copies/image-58.png)

### 1 копия:

**Подбор alpha:**

![alt text](images/rf_feature_copies/image-59.png)

**Взаимодействия:**

![alt text](images/rf_feature_copies/image-60.png)

**Важности:**

![alt text](images/rf_feature_copies/image-61.png)

### 2 копии:

**Подбор alpha:**

![alt text](images/rf_feature_copies/image-62.png)

**Взаимодействия:**

![alt text](images/rf_feature_copies/image-63.png)

**Важности:**

![alt text](images/rf_feature_copies/image-64.png)

### 4 копии:

**Подбор alpha:**

![alt text](images/rf_feature_copies/image-65.png)

**Взаимодействия:**

![alt text](images/rf_feature_copies/image-66.png)

**Важности:**

![alt text](images/rf_feature_copies/image-67.png)

### 8 копий:

**Подбор alpha:**

![alt text](images/rf_feature_copies/image-68.png)

**Взаимодействия:**

![alt text](images/rf_feature_copies/image-69.png)

**Важности:**

![alt text](images/rf_feature_copies/image-70.png)

### Вывод:

Как и ожидалось, взаимодействия и важности распределяются между копиями и оригиналом примерно равномерно.
TreeSHAP выделяет другое взаимодействие выше копий, чего не делал когда копий не было, RIT оставляет все копии
в топе.

## Теперь фиксируем Частоту и копируем Толщину вытестения.

### Без копий:

**Подбор alpha:**

![Подбор alpha](images/rf_feature_copies/image-56.png)

**Взаимодействия:**

![alt text](images/rf_feature_copies/image-71.png)

**Важности:**

![alt text](images/rf_feature_copies/image-72.png)

### 1 копия:

**Подбор alpha:**

![alt text](images/rf_feature_copies/image-73.png)

**Взаимодействия:**

![alt text](images/rf_feature_copies/image-74.png)

**Важности:**

![alt text](images/rf_feature_copies/image-75.png)

### 2 копии:

**Подбор alpha:**

![alt text](images/rf_feature_copies/image-76.png)

**Взаимодействия:**

![alt text](images/rf_feature_copies/image-77.png)

**Важности:**

![alt text](images/rf_feature_copies/image-78.png)

### 4 копии:

**Подбор alpha:**

![alt text](images/rf_feature_copies/image-79.png)

**Взаимодействия:**

![alt text](images/rf_feature_copies/image-80.png)

**Важности:**

![alt text](images/rf_feature_copies/image-81.png)

### 8 копий:

**Подбор alpha:**

![alt text](images/rf_feature_copies/image-82.png)

**Взаимодействия:**

![alt text](images/rf_feature_copies/image-83.png)

**Важности:**

![alt text](images/rf_feature_copies/image-84.png)

### Вывод:

Здесь аналогичная симметричная картина

## Посчитаем также некоторые статистики по полученным взаимодействиям:

![alt text](images/rf_feature_copies/image-85.png)

![alt text](images/rf_feature_copies/image-86.png)

Мне показалось это странным, что RIT не сохраняет важность признаков в топе, поэтому я решил переделать
эксперимент, выяснив причину этого. Оказалось все дело в параметрах RIT, а именно subforest_importance и
normalize_importance. Вот пример на синтетике:

![alt text](images/rf_feature_copies/image-87.png)

У меня было до этого subforest_importance - False, normalize_importance = True.

Поэтому я перепровел эксперименты с этими параметрами subforest_importance - True, normalize_importance =
False. Но на графики взаимодействий это не повлияло, поэтому далее выкладываю только графики важностей:

## Фиксируем Толщину вытестения и копируем Частоту.

### Без копий:

**Важности:**

![alt text](images/rf_feature_copies/image-88.png)

### 1 копия:

**Важности:**

![alt text](images/rf_feature_copies/image-89.png)

### 2 копии:

**Важности:**

![alt text](images/rf_feature_copies/image-90.png)

### 4 копии:

**Важности:**

![alt text](images/rf_feature_copies/image-91.png)

### 8 копий:

**Важности:**

![alt text](images/rf_feature_copies/image-92.png)

## Фиксируем Частоту и копируем Толщину вытестения.

### Без копий:

**Важности:**

![alt text](images/rf_feature_copies/image-93.png)

### 1 копия:

**Важности:**

![alt text](images/rf_feature_copies/image-94.png)

### 2 копии:

**Важности:**

![alt text](images/rf_feature_copies/image-95.png)

### 4 копии:

**Важности:**

![alt text](images/rf_feature_copies/image-96.png)

### 8 копий:

**Важности:**

![alt text](images/rf_feature_copies/image-97.png)
