# 独立验证案例原图

按已归档LPIPS排序选出最大改善、细节类改善及最大恶化，均为事后展示，不代表平均表现。原图未经修改；低LPIPS只表示更接近无缓存参考，不等同于语义正确或更美观。

## 独立集最大LPIPS改善：holdout-text-03-s2027

A red theater ticket with the word ADMIT clearly printed above the number 2, photographed on a desk.

| 无缓存参考 | 直接复用 | 原二阶 | 二阶阻尼0.25 |
| --- | --- | --- | --- |
| LPIPS 0.00000<br><img src="holdout-text-03-s2027/baseline28.png" width="220"> | LPIPS 0.28885<br><img src="holdout-text-03-s2027/tea04-r0.png" width="220"> | LPIPS 0.32287<br><img src="holdout-text-03-s2027/tea04-r2.png" width="220"> | LPIPS 0.18920<br><img src="holdout-text-03-s2027/damped04-r2-l025.png" width="220"> |

## 独立集细节类改善案例：holdout-detail-04-s2027

A stone courtyard after rain, with detailed moss between cobblestones and reflections in shallow puddles.

| 无缓存参考 | 直接复用 | 原二阶 | 二阶阻尼0.25 |
| --- | --- | --- | --- |
| LPIPS 0.00000<br><img src="holdout-detail-04-s2027/baseline28.png" width="220"> | LPIPS 0.30100<br><img src="holdout-detail-04-s2027/tea04-r0.png" width="220"> | LPIPS 0.35832<br><img src="holdout-detail-04-s2027/tea04-r2.png" width="220"> | LPIPS 0.23284<br><img src="holdout-detail-04-s2027/damped04-r2-l025.png" width="220"> |

## 独立集最大LPIPS恶化：holdout-text-02-s2027

A simple white ceramic mug printed with the words GOOD MORNING in dark green letters.

| 无缓存参考 | 直接复用 | 原二阶 | 二阶阻尼0.25 |
| --- | --- | --- | --- |
| LPIPS 0.00000<br><img src="holdout-text-02-s2027/baseline28.png" width="220"> | LPIPS 0.09657<br><img src="holdout-text-02-s2027/tea04-r0.png" width="220"> | LPIPS 0.30072<br><img src="holdout-text-02-s2027/tea04-r2.png" width="220"> | LPIPS 0.14334<br><img src="holdout-text-02-s2027/damped04-r2-l025.png" width="220"> |
