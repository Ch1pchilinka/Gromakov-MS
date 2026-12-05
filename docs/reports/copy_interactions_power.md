Проверяем гипотезу, что RIT лучше справляется с сохранением силы взаимодействия, чем другие методы.
Сравниваем бустинг на CART и RIT с методом Gain C и TreeSHAP, а также нейросетью NID.

Используем датасет Airfoil, 1503 измерения, 5 признаков (т.к. там наиболее выраженное
взаимодействие). Смотрим на взаимодействие Частота х Толщина вытеснения. Сначала фиксируем Частоту и
добавляем копии признака Толщина вытеснения (0, 1, 2, 4 и 8). Затем аналогично с Толщиной
вытеснения. Также ради интереса сделаем с синтетической парой $x_1, x_2$ в $y = x_1 \times x_2$.

Зелёный - оригинальная пара, светлозеленые - копии.

## Итак, сначала Частота:

![alt text](images/copy_interactions_power/image-33.png)

![alt text](images/copy_interactions_power/image-34.png)

![alt text](images/copy_interactions_power/image-35.png)

![alt text](images/copy_interactions_power/image-36.png)

![alt text](images/copy_interactions_power/image-37.png)

Видим, что RIT с методом Gain C сохраняет взаимодействие в топе для всех количеств копий, в то время
как TreeSHAP и нейросеть меняют лидера на 8 копиях и дают больше баллов другим взаимодействиям

## И Толщина вытеснения

![alt text](images/copy_interactions_power/image-38.png)

![alt text](images/copy_interactions_power/image-39.png)

![alt text](images/copy_interactions_power/image-40.png)

![alt text](images/copy_interactions_power/image-41.png)

![alt text](images/copy_interactions_power/image-42.png)

Видим схожую картину, но на 8 копиях в топ проходит другое взаимодействие, хотя и с небольшим
отрывом

## Посмотрим, что на синтетике, копируем $x_1$:

![alt text](images/copy_interactions_power/image-43.png)

![alt text](images/copy_interactions_power/image-44.png)

![alt text](images/copy_interactions_power/image-45.png)

![alt text](images/copy_interactions_power/image-46.png)

![alt text](images/copy_interactions_power/image-47.png)

Здесь сложно сказать, что какой-то метод лучше или хуже, но с точностью можно сказать, что CART +
Gain C теряет взаимодействие.

## Посчитаем такие статистики:

### 1. Ровность.

Считаем, на сколько одинаковых столбиков похоже распределение баллов:

Назовём семейством пары оригинал x второй признак и каждая копия × второй признак. При k копиях у
нас m = k + 1 столбиков с баллами $s_0,\ldots,s_k$. Пары копий между собой в семейство не входят

$$
N_{\mathrm{eff}}=\frac{(\sum_{j=0}^{k}s_j)^2}{\sum_{j=0}^{k}s_j^2},
\qquad
E=\frac{N_{\mathrm{eff}}-1}{m-1}
$$

- 100%: все столбики одинаковые и положительные.
- 0%: положительный столбик только один, остальные нулевые.

### 2. Лидерство.

Ровные столбики могут быть очень маленькими. Поэтому отдельно оцениваем лидерство.

Пусть $b=\max_j s_j$ — лучший балл в семействе, а $c$ — максимальный балл среди всех остальных пар,
включая пары копий между собой. Для $c$ берём полный список пар, а не только семь показанных на
графике.

$$
D=\frac{b-c}{b+c}.
$$

### Airfoil, Частота

![alt text](images/copy_interactions_power/image-48.png)

![alt text](images/copy_interactions_power/image-49.png)

### Airfoil, Толщина вытеснения

![alt text](images/copy_interactions_power/image-50.png)

![alt text](images/copy_interactions_power/image-51.png)

### $x_1\times x_2$, синтетика

![alt text](images/copy_interactions_power/image-52.png)

![alt text](images/copy_interactions_power/image-53.png)

Также посчитаем, сколько процентов исходного балла сохраняется у лучшей пары оригинал или копия ×
второй признак:

![alt text](images/copy_interactions_power/image-54.png)

| Что копируем                | Gain CART | Gain RIT | TreeSHAP CART | TreeSHAP RIT | NID   |
| --------------------------- | --------: | -------: | ------------: | -----------: | ----: |
| B: x1                       | 7.6%      | 20.2%    | 19.0%         | 25.1%        | 84.4% |
| Airfoil: частоту            | 5.0%      | 14.1%    | 17.2%         | 24.1%        | 45.4% |
| Airfoil: толщину вытеснения | 3.5%      | 14.3%    | 18.2%         | 23.1%        | 66.3% |

## Вывод:
1. RIT действительно лучше сохраняет best лучше, чем CART, как для Gain C, так и для TreeSHAP. Но это подтверждает гипотезу только в сравнении с CART, если же смотреть на NID, то сохранение best там гораздо лучше.

2. По предсказнию взаимодействия. На реальных данных можно заключить, что Gain C лучше работает с
   копиями чем, TreeSHAP, но сам RIT бустинг работает чуть хуже или также, как и CART бустинг.
   TreeSHAP работает примерно одинаково как на RIT, так и на CART бустингах. На синтетических данных
   TreeSHAP аналогично работает одинаково как на RIT так и на CART, но RIT Gain C намного лучше чем,
   CART Gain C. Overall, не могу сделать вывод, что RIT лучше CART в этом рассмотрении. Возможно,
   нужны какие-то другие эксперименты.
