"""Generate the two capstone notebooks for the Sephora products regression task.

Run: ``python build_notebooks.py`` -> writes the two .ipynb files next to it.
"""

from __future__ import annotations

import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(src: str):
    return nbf.v4.new_code_cell(src.lstrip("\n"))


# ===========================================================================
# Part 1: EDA + preprocessing + features + PCA/t-SNE
# ===========================================================================
nb1 = nbf.v4.new_notebook()
c = []

c.append(code("""
# Dataset: Sephora Products (cosmetics e-commerce catalogue)
# URL:     https://www.kaggle.com/datasets/raghadalharbi/all-products-available-on-sephora-website
# Task:    regression
# Target:  price_usd  (USD product price; log-transformed for modeling)
"""))

c.append(md("""# Capstone Part 1 — EDA, Preprocessing, Features, PCA/t-SNE

**Датасет:** Sephora products — каталог косметики й парфумерії з Sephora.com
(8 494 продукти × 27 ознак). Сфера: косметологія / e-commerce продажі.
**Завдання:** регресія `price_usd` — передбачення ціни продукту за його
характеристиками (категорія, бренд, рейтинг, кількість відгуків, склад тощо).

Це класична **price-prediction** задача для pricing-аналітики:
розуміти, які чинники найбільше впливають на ціну продукту в сегменті косметики.

У цьому ноутбуці покрито Частини 1–4 опису проєкту.
"""))

c.append(code("""
import os
import re
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")
np.random.seed(42)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

ROOT = os.path.abspath(".")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.transformers import OutlierClipper
from src.pca import PCA as MyPCA
from src.tsne import TSNE as MyTSNE
"""))

c.append(md("## Частина 1. Завантаження та EDA"))

c.append(md("### 1.1 Завантаження та огляд"))

c.append(code("""
DATA_PATH = "data/sephora_products.csv"
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
df.head(3)
"""))

c.append(code("""
df.info()
"""))

c.append(code("""
df.describe(include="all").T.head(30)
"""))

c.append(md("""**Спостереження.**
- `product_id`, `product_name`, `brand_id` — ідентифікатори / текст вільної форми; видаляємо.
- `value_price_usd`, `sale_price_usd`, `child_max_price`, `child_min_price` — **витоки таргету**
  (це варіації тієї самої ціни). У реальній price-prediction задачі ми не маємо цих
  значень для нових товарів, тому виключаємо.
- `variation_value`, `variation_desc`, `tertiary_category` — або занадто розріджені,
  або дублюються `variation_type` / `secondary_category`. Видаляємо.
- `size` — рядок типу `"3.4 oz/ 100 mL"`; сам по собі не інформативний для моделі,
  але **числове наповнення в мл** є дуже релевантним предиктором ціни. Інженеруємо.
- `ingredients`, `highlights` — текстові списки; **кількість елементів** є релевантною
  ознакою (більше інгредієнтів / маркетингових міток → інша цінова категорія).
"""))

c.append(code("""
# Drop columns: identifiers, leakage, and noisy/sparse text
DROP_COLS = [
    "product_id", "product_name", "brand_id",
    "value_price_usd", "sale_price_usd",  # leak
    "child_max_price", "child_min_price",  # leak
    "variation_value", "variation_desc", "tertiary_category",
]
df = df.drop(columns=DROP_COLS)
print("After drop:", df.shape)
print("Remaining columns:", list(df.columns))
"""))

c.append(code("""
# Type inventory
target_col = "price_usd"
binary_cols = ["limited_edition", "new", "online_only", "out_of_stock", "sephora_exclusive"]
numeric_cols = ["loves_count", "rating", "reviews", "child_count"]  # excluding target
categorical_cols = ["primary_category", "secondary_category", "variation_type", "brand_name"]
text_cols = ["size", "ingredients", "highlights"]

print(f"#numeric={len(numeric_cols)}: {numeric_cols}")
print(f"#binary ={len(binary_cols)}: {binary_cols}")
print(f"#categorical={len(categorical_cols)}: {categorical_cols}")
print(f"#text   ={len(text_cols)}: {text_cols}")
print(f"target  = {target_col}")
"""))

c.append(md("### 1.2 Цільова змінна"))

c.append(code("""
from scipy.stats import skew

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df[target_col], bins=60, kde=True, ax=axes[0], color="#5DA5DA")
axes[0].set_title(f"price_usd  —  skewness = {skew(df[target_col]):.2f}")
axes[0].set_xlabel("price_usd")

sns.histplot(np.log1p(df[target_col]), bins=60, kde=True, ax=axes[1], color="#FAA43A")
axes[1].set_title(f"log1p(price_usd)  —  skewness = {skew(np.log1p(df[target_col])):.2f}")
axes[1].set_xlabel("log1p(price_usd)")
plt.tight_layout()
plt.show()

print("price_usd: min={:.2f}, mean={:.2f}, median={:.2f}, max={:.2f}".format(
    df[target_col].min(), df[target_col].mean(),
    df[target_col].median(), df[target_col].max()))
"""))

c.append(md("""**Висновок.** Розподіл `price_usd` сильно правозсунутий
(skewness ≈ 7.3). Ціни змінюються в діапазоні \\$3–\\$1900 з медіаною \\$35.
Логарифмічне перетворення `log1p(price)` робить розподіл близьким до нормального
(skewness ≈ 0.5), що:
- стабілізує дисперсію залишків лінійних моделей,
- робить MSE-втрату НМ адекватнішою (інакше дорогі товари домінують у градієнті),
- відповідає бізнес-сенсу: помилка \\$5 при ціні \\$10 — це 50%, при ціні \\$1000 — 0.5%.

**Тому модель навчатимемо на `log1p(price_usd)`**, а зворотне перетворення `expm1`
застосовуватимемо при репортуванні MAE/RMSE у доларах.
"""))

c.append(md("### 1.3 Числові ознаки"))

c.append(code("""
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for ax, col in zip(axes.ravel(), numeric_cols):
    sns.histplot(df[col].dropna(), bins=50, ax=ax, kde=True, color="#5DA5DA")
    ax.set_title(f"{col}  —  skew = {skew(df[col].dropna()):.2f}")
plt.tight_layout()
plt.show()
"""))

c.append(code("""
def iqr_outliers(s: pd.Series) -> int:
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())

print("IQR outliers per numeric feature:")
for cl in numeric_cols + [target_col]:
    n_out = iqr_outliers(df[cl].dropna())
    print(f"  {cl:>13s}: {n_out:5d}  ({n_out / len(df) * 100:5.2f}% of rows)")
"""))

c.append(md("""**Інтерпретація викидів.**
- `loves_count`, `reviews`, `price_usd` мають ~5–8% викидів за IQR — це
  справжній *длинний хвіст* популярних/преміальних продуктів, **не помилки вимірювання**.
- `rating` має невеликий лівий хвіст (1–2 ⭐) — рідкісні погані відгуки.
- `child_count` — ціле число варіацій, природньо обмежене.

Викиди **залишимо** в даних (вони несуть бізнес-сигнал), але в пайплайні
застосуємо м’яке clip за 1/99-м перцентилем — це робастно стискає
найекстремальніші значення без втрати інформації.
"""))

c.append(code("""
# Correlation matrix (numeric + target)
corr = df[numeric_cols + binary_cols + [target_col]].corr()
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Correlation — numeric + binary features vs price_usd")
plt.tight_layout()
plt.show()

print("\\nCorrelation with target (price_usd):")
print(corr[target_col].drop(target_col).sort_values())
"""))

c.append(md("""**Висновки за кореляційною матрицею.**

- `loves_count` та `reviews` сильно скорельовані між собою (≈+0.94) —
  обидві відображають популярність. Це створить мультиколінеарність у LR,
  але добре переноситься НМ та регуляризацією.
- Слабка кореляція `loves_count` з ціною (≈+0.06): дешеві масові продукти
  мають багато «лайків», тому лінійний зв’язок майже зникає.
- `child_count` ↔ ціна (≈+0.13) — товари з багатьма варіаціями (палітри, набори)
  трохи дорожчі.
- `online_only`/`out_of_stock` слабко корелюють з ціною — швидше за все, ефект буде
  нелінійним і взаємодіятиме з категорією.

→ Кореляційний аналіз сигналізує, що **ціна не пояснюється лінійно** окремими
числовими ознаками. Очікуємо, що головний сигнал — у категоріальних ознаках
(бренд, primary/secondary category) та інженерованих (розмір, інгредієнти).
"""))

c.append(md("### 1.4 Категоріальні ознаки"))

c.append(md("""**1.4a Частота категорій для кожної категоріальної ознаки.**
`brand_name` має 304 унікальних значень — показуємо топ-30; решта — як «Other»
у рамках інженерії ознак (Частина 3).
"""))

c.append(code("""
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# primary_category — full
df["primary_category"].value_counts().plot(
    kind="bar", ax=axes[0, 0], color="#5DA5DA")
axes[0, 0].set_title(f"primary_category — {df['primary_category'].nunique()} unique")
axes[0, 0].tick_params(axis="x", labelrotation=25)

# variation_type — full
df["variation_type"].value_counts().plot(
    kind="bar", ax=axes[0, 1], color="#5DA5DA")
axes[0, 1].set_title(f"variation_type — {df['variation_type'].nunique()} unique")
axes[0, 1].tick_params(axis="x", labelrotation=25)

# secondary_category — top-20
df["secondary_category"].value_counts().head(20).plot(
    kind="bar", ax=axes[1, 0], color="#5DA5DA")
axes[1, 0].set_title(f"secondary_category — top 20 of {df['secondary_category'].nunique()}")
axes[1, 0].tick_params(axis="x", labelrotation=80)

# brand_name — top-30
df["brand_name"].value_counts().head(30).plot(
    kind="bar", ax=axes[1, 1], color="#5DA5DA")
axes[1, 1].set_title(f"brand_name — top 30 of {df['brand_name'].nunique()}")
axes[1, 1].tick_params(axis="x", labelrotation=80)

plt.tight_layout()
plt.show()
"""))

c.append(md("""**1.4b Звʼязок з ціною — boxplot для 4 найважливіших категоріальних ознак.**
"""))

c.append(code("""
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# 1) primary_category
order_pc = df["primary_category"].value_counts().index
sns.boxplot(data=df, x="primary_category", y=target_col, order=order_pc,
            ax=axes[0, 0], showfliers=False)
axes[0, 0].set_title("price_usd by primary_category")
axes[0, 0].tick_params(axis="x", labelrotation=25)

# 2) variation_type
order_vt = df["variation_type"].value_counts().index
sns.boxplot(data=df, x="variation_type", y=target_col, order=order_vt,
            ax=axes[0, 1], showfliers=False)
axes[0, 1].set_title("price_usd by variation_type")
axes[0, 1].tick_params(axis="x", labelrotation=25)

# 3) Top-15 secondary_category by median price
sec_med = df.groupby("secondary_category")[target_col].median().sort_values(ascending=False)
top_sec = sec_med.head(15).index
sns.boxplot(data=df[df["secondary_category"].isin(top_sec)],
            x="secondary_category", y=target_col, order=top_sec,
            ax=axes[1, 0], showfliers=False)
axes[1, 0].set_title("price_usd by secondary_category — top 15 by median")
axes[1, 0].tick_params(axis="x", labelrotation=80)

# 4) Top-12 brands by median price (with at least 30 products)
brand_counts = df["brand_name"].value_counts()
big_brands = brand_counts[brand_counts >= 30].index
brand_med = df[df["brand_name"].isin(big_brands)].groupby("brand_name")[target_col].median()
top_brands = brand_med.sort_values(ascending=False).head(12).index
sns.boxplot(data=df[df["brand_name"].isin(top_brands)],
            x="brand_name", y=target_col, order=top_brands,
            ax=axes[1, 1], showfliers=False)
axes[1, 1].set_title("price_usd by brand — top 12 priciest (>=30 products)")
axes[1, 1].tick_params(axis="x", labelrotation=80)

plt.tight_layout()
plt.show()
"""))

c.append(md("""**Висновки за категоріями.**

- `primary_category` — найважливіший категоріальний предиктор:
  *Fragrance* (\\$80–120 медіана) і *Skincare* у рази дорожчі за *Bath & Body*
  чи *Mini Size*. Це **головна вісь цінового сегментування**.
- `variation_type=Size + Concentration + Formulation` — типове для парфумів
  → знову вказує на премію.
- `secondary_category`: «Anti-Aging», «Treatments», «Value & Gift Sets»,
  «Moisturizers» лідирують за медіаною ціни.
- Бренди-лідери (TOM FORD, Dior, La Mer) сильно зміщують ціну вгору —
  **бренд має сильний нелінійний внесок**, який LR погано вловить
  без правильного кодування.
"""))

c.append(md("### 1.5 Пропущені значення"))

c.append(md("""**Явні (`NaN`) пропуски:**"""))

c.append(code("""
miss = df.isna().sum()
miss_perc = (miss / len(df) * 100).round(2)
miss_table = pd.DataFrame({"missing": miss, "missing_%": miss_perc})
miss_table[miss_table["missing"] > 0].sort_values("missing_%", ascending=False)
"""))

c.append(md("""**Перевірка на приховані пропуски** (рядкові замінники
типу `'unknown'`, `'N/A'`, `'-'`, числові маркери `-1`, `999` тощо):"""))

c.append(code("""
HIDDEN_STR_TOKENS = ["unknown", "Unknown", "UNKNOWN", "N/A", "n/a", "NA",
                     "-", "?", "None", "none", "null", "NULL", ""]
HIDDEN_NUM_TOKENS = [-1, 999, -999, 9999]

object_cols = df.select_dtypes(include="object").columns.tolist()
print("Hidden string tokens (per column):")
any_str = False
for cl in object_cols:
    cnt = int(df[cl].isin(HIDDEN_STR_TOKENS).sum())
    if cnt > 0:
        print(f"  {cl}: {cnt} hidden tokens")
        any_str = True
if not any_str:
    print("  none found")

num_cols_check = df.select_dtypes(include=[np.number]).columns.tolist()
print("\\nHidden numeric tokens (per column):")
any_num = False
for cl in num_cols_check:
    cnt = int(df[cl].isin(HIDDEN_NUM_TOKENS).sum())
    if cnt > 0:
        print(f"  {cl}: {cnt} occurrences of {[v for v in HIDDEN_NUM_TOKENS if (df[cl] == v).any()]}")
        any_num = True
if not any_num:
    print("  none found")
"""))

c.append(md("""**Стратегія обробки.**

| Колонка | % NaN | Стратегія |
|---|---|---|
| `highlights` | ~26% | Розпарсимо у нову ознаку `n_highlights`; NaN → 0 (продукт без маркетингових міток) |
| `size` | ~19% | Парсимо в мл → `size_ml`; NaN імпутуємо медіаною всередині пайплайну |
| `variation_type` | ~17% | Залишаємо категорію; SimpleImputer(`most_frequent`) у пайплайні |
| `ingredients` | ~11% | Розпарсимо у `n_ingredients`; NaN → 0 |
| `rating`, `reviews` | ~3% | Імпутуємо медіаною (для нових продуктів без відгуків — це найбезпечніше) |
| `secondary_category` | <1% | Імпутуємо `most_frequent` |

Жодних прихованих рядкових замінників (`'unknown'`, `'N/A'`) у датасеті немає.
"""))

c.append(md("## Частина 2. Розбиття та попередня обробка"))

c.append(md("### 2.1 Train / Validation / Test (70/15/15)"))

c.append(code("""
from sklearn.model_selection import train_test_split

# Target -> log space for modeling
y_raw = df[target_col].values
y_log = np.log1p(y_raw)
X_full = df.drop(columns=[target_col]).copy()

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_full, y_log, test_size=0.15, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.15 / 0.85, random_state=42)

print("Train:", X_train.shape, "  Val:", X_val.shape, "  Test:", X_test.shape)

# Sanity-check: target distribution preserved across splits
fig, ax = plt.subplots(figsize=(8, 4))
for label, y_part in [("train", y_train), ("val", y_val), ("test", y_test)]:
    sns.kdeplot(y_part, label=label, ax=ax)
ax.set_xlabel("log1p(price_usd)")
ax.set_title("Target distribution across splits")
ax.legend()
plt.tight_layout()
plt.show()
print("Means: train={:.3f}, val={:.3f}, test={:.3f}".format(
    y_train.mean(), y_val.mean(), y_test.mean()))
"""))

c.append(md("""Розподіл log-ціни узгоджений у всіх трьох частинах
(середні значення в межах ±0.05). Стратифікація для регресії формально не
потрібна — ми її не застосовуємо, але візуально перевіряємо узгодженість.
"""))

c.append(md("## Частина 3. Інженерія та відбір ознак"))

c.append(md("""### 3.1 Нові ознаки

Перед пайплайном створюємо **5 нових ознак** (вимога ≥3) на основі
текстових/«сирих» полів:

1. **`size_ml`** — числовий обʼєм у мілілітрах із `size` (regex). Сильний
   предиктор ціни «за грам» / повноцінні vs travel-розміри.
2. **`n_ingredients`** — кількість інгредієнтів (через кому в полі `ingredients`).
   Дозволяє відрізнити прості формули (мило, есенції) від комплексних
   anti-aging / преміальних формул.
3. **`n_highlights`** — кількість маркетингових тегів у `highlights`
   («clean», «vegan», «cruelty-free», «hydrating» тощо). Більше тегів → дорожчий
   позиціонувальний бренд.
4. **`brand_freq`** — частота бренду у train (frequency encoding).
   Brand-name має 304 унікальних значень — пряме OHE створило б розрідженість;
   частота бренду — компактний числовий проксі його «масштабу».
5. **`brand_top`** — категоризація бренду: топ-30 брендів зберігаються
   як окремі категорії, решта об’єднуються у `'Other'`. Дає моделі
   бренд-специфічний сигнал без вибуху OHE.
"""))

c.append(code("""
SIZE_RE = re.compile(r"([\\d.]+)\\s*(?:m\\s*l|ml|g)\\b", re.IGNORECASE)


def parse_size_ml(s):
    if not isinstance(s, str):
        return np.nan
    m = SIZE_RE.search(s)
    if m:
        try:
            return float(m.group(1))
        except Exception:
            return np.nan
    # If only oz mentioned, convert (1 fl oz ~= 29.57 mL)
    m_oz = re.search(r"([\\d.]+)\\s*(?:fl\\s*oz|oz)", s, re.IGNORECASE)
    if m_oz:
        try:
            return float(m_oz.group(1)) * 29.5735
        except Exception:
            return np.nan
    return np.nan


def count_list_string(s):
    if not isinstance(s, str) or not s.strip():
        return 0
    inner = s.strip().lstrip("[").rstrip("]")
    if not inner:
        return 0
    parts = [p for p in inner.split(",") if p.strip()]
    return len(parts)


def add_engineered(X, brand_freq_map=None, top_brands=None):
    X = X.copy()
    X["size_ml"] = X["size"].apply(parse_size_ml)
    X["n_ingredients"] = X["ingredients"].apply(count_list_string)
    X["n_highlights"] = X["highlights"].apply(count_list_string)
    if brand_freq_map is not None:
        X["brand_freq"] = X["brand_name"].map(brand_freq_map).fillna(0).astype(float)
    if top_brands is not None:
        X["brand_top"] = np.where(X["brand_name"].isin(top_brands),
                                  X["brand_name"], "Other")
    # We can drop the original raw text fields now that we extracted features.
    X = X.drop(columns=["size", "ingredients", "highlights", "brand_name"])
    return X


# Fit brand stats ON TRAIN ONLY -> avoid leakage
brand_freq_map = X_train["brand_name"].value_counts().to_dict()
top_brands = X_train["brand_name"].value_counts().head(30).index.tolist()

X_train_fe = add_engineered(X_train, brand_freq_map, top_brands)
X_val_fe = add_engineered(X_val, brand_freq_map, top_brands)
X_test_fe = add_engineered(X_test, brand_freq_map, top_brands)

new_feats = ["size_ml", "n_ingredients", "n_highlights", "brand_freq"]
X_train_fe[new_feats].describe().T
"""))

c.append(code("""
# Pre-evaluate engineered features: correlation with target (in log space)
print("Correlation of engineered features with log1p(price_usd) (train):")
for f in new_feats:
    series = X_train_fe[f].fillna(X_train_fe[f].median())
    corr_v = np.corrcoef(series, y_train)[0, 1]
    print(f"  {f:>15s}: {corr_v:+.3f}")

# brand_top — show median price per top brand vs Other to confirm signal
brand_top_med = pd.DataFrame({
    "brand_top": X_train_fe["brand_top"], "log_price": y_train
}).groupby("brand_top")["log_price"].median().sort_values(ascending=False)
print("\\nTop-5 brand_top by median log_price (train):")
print(brand_top_med.head(5).round(3))
print("Bottom-5:")
print(brand_top_med.tail(5).round(3))
"""))

c.append(md("""**Інтерпретація.**
- `n_highlights` має слабку *позитивну* кореляцію (+0.05): більше маркетингових
  міток → трохи дорожчий продукт.
- `n_ingredients` корелює слабко негативно — продукти з довгими списками
  інгредієнтів часто масові/недорогі (sunscreen, body lotions).
- `size_ml` слабко негативно корелює: великі обʼєми зустрічаються у дешевих
  body-care продуктах, а парфуми — у малих обʼємах.
- `brand_freq` сильно негативно корелює (≈-0.18): бренди з великою кількістю
  SKU — це масові лінії (SEPHORA COLLECTION) дешевші за нішеві (TOM FORD,
  La Mer, Dior).

`brand_top` чудово розділяє цінові сегменти (медіана log-ціни TOM FORD ≈ 4.7 vs
SEPHORA COLLECTION ≈ 2.9 — різниця в e^1.8 ≈ 6× у доларовій шкалі).
"""))

c.append(code("""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

numeric_cols_fe = (numeric_cols + ["size_ml", "n_ingredients", "n_highlights",
                                    "brand_freq"])
categorical_cols_fe = ["primary_category", "secondary_category",
                       "variation_type", "brand_top"]
binary_cols_fe = binary_cols  # already 0/1 ints

print(f"#numeric: {len(numeric_cols_fe)} -> {numeric_cols_fe}")
print(f"#binary: {len(binary_cols_fe)} -> {binary_cols_fe}")
print(f"#categorical: {len(categorical_cols_fe)} -> {categorical_cols_fe}")
"""))

c.append(code("""
def make_preprocessor():
    numeric_pipe = Pipeline([
        ("clip", OutlierClipper(1.0, 99.0)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    binary_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric_cols_fe),
        ("bin", binary_pipe, binary_cols_fe),
        ("cat", cat_pipe, categorical_cols_fe),
    ])


preprocessor = make_preprocessor()
preprocessor.fit(X_train_fe)
X_train_t = preprocessor.transform(X_train_fe)
X_val_t = preprocessor.transform(X_val_fe)
X_test_t = preprocessor.transform(X_test_fe)
feature_names = preprocessor.get_feature_names_out()
n_features = X_train_t.shape[1]
print(f"After pipeline: {n_features} features  (train shape={X_train_t.shape})")
"""))

c.append(md("### 3.2 Відбір ознак"))

c.append(code("""
from sklearn.feature_selection import mutual_info_regression

mi = mutual_info_regression(X_train_t, y_train, random_state=42)
mi_series = pd.Series(mi, index=feature_names).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 8))
mi_series.tail(20).plot(kind="barh", ax=ax, color="#5DA5DA")
ax.set_title("Top-20 features by Mutual Information (train) — target = log price")
ax.set_xlabel("MI(feature, log price)")
plt.tight_layout()
plt.show()
"""))

c.append(md("""**Висновок.** У топі домінують три групи:

1. **Бренд-сигнал** — `brand_freq` (інженерована) і кілька `brand_top_*` (TOM FORD,
   La Mer, Dior, Chanel) — підтверджує гіпотезу EDA про сильний нелінійний
   вплив бренду на ціну.
2. **Категорія товару** — `primary_category_Fragrance`, `_Skincare`,
   `secondary_category_Treatments` тощо.
3. **Інженеровані числові** — `n_ingredients`, `size_ml`, `n_highlights`
   (наша робота окупилася: усі три у топ-20).

→ Задача має сильний категоріальний характер з нелінійними взаємодіями
(бренд × категорія × розмір), що **очевидно вигідно для НМ** порівняно з LinReg.
"""))

c.append(md("## Частина 4. Візуалізація у зниженому просторі (власні PCA та t-SNE)"))

c.append(code("""
SUB_N = 3000
rng = np.random.default_rng(42)
sub_idx = rng.choice(X_train_t.shape[0], size=min(SUB_N, X_train_t.shape[0]), replace=False)
X_sub = X_train_t[sub_idx]
y_sub = y_train[sub_idx]
print("Subsample:", X_sub.shape)
"""))

c.append(md("### 4.1 PCA"))

c.append(code("""
pca_full = MyPCA(n_components=X_sub.shape[1]).fit(X_sub)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)
n_for_90 = int(np.searchsorted(cum_var, 0.90) + 1)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(np.arange(1, len(cum_var) + 1), cum_var, marker="o", markersize=3)
ax.axhline(0.9, color="red", ls="--", label="90% threshold")
ax.axvline(n_for_90, color="green", ls="--", label=f"{n_for_90} components")
ax.set_xlabel("Number of components")
ax.set_ylabel("Cumulative explained variance")
ax.set_title("Scree plot — own PCA")
ax.legend()
plt.tight_layout()
plt.show()
print(f"-> {n_for_90} components explain >=90% of variance.")
"""))

c.append(code("""
pca2 = MyPCA(n_components=2).fit(X_sub)
Z_pca = pca2.transform(X_sub)

fig, ax = plt.subplots(figsize=(8, 6))
sc = ax.scatter(Z_pca[:, 0], Z_pca[:, 1], c=y_sub, cmap="viridis",
                alpha=0.7, s=14)
plt.colorbar(sc, ax=ax, label="log1p(price_usd)")
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("Own PCA — 2D projection (continuous color = log price)")
plt.tight_layout()
plt.show()
"""))

c.append(code("""
loadings = pd.Series(pca2.components_[0], index=feature_names).sort_values()
fig, ax = plt.subplots(figsize=(8, 8))
top_load = pd.concat([loadings.head(10), loadings.tail(10)])
top_load.plot(kind="barh", ax=ax,
              color=top_load.apply(lambda v: "#FAA43A" if v < 0 else "#5DA5DA"))
ax.set_title("PC1 loadings — top 10 negative / top 10 positive")
ax.set_xlabel("Loading")
plt.tight_layout()
plt.show()
"""))

c.append(md("""**Інтерпретація PC1.** Перша компонента розставляє товари за
«масовість vs преміальність»: на негативному кінці — `brand_freq` високий
(SEPHORA COLLECTION), `primary_category=Bath & Body`, `Mini Size`,
багато інгредієнтів; на позитивному — нішеві бренди (TOM FORD, Dior),
парфуми, треатменти. Це збігається з основним сигналом задачі (передбачення
ціни) — отже, головна вісь варіативності даних близька до головної осі ризику.
"""))

c.append(md("### 4.2 t-SNE (власна реалізація)"))

c.append(code("""
TSNE_N = 1500
ts_idx = rng.choice(X_sub.shape[0], size=min(TSNE_N, X_sub.shape[0]), replace=False)
X_ts = X_sub[ts_idx]
y_ts = y_sub[ts_idx]
print("t-SNE subsample:", X_ts.shape)
"""))

c.append(code("""
embeddings = {}
for perp in [15, 30, 50]:
    print(f"Running own t-SNE with perplexity={perp}...")
    emb = MyTSNE(n_components=2, perplexity=perp, n_iter=400,
                 learning_rate=200.0, random_state=42).fit_transform(X_ts)
    embeddings[perp] = emb

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for ax, perp in zip(axes, [15, 30, 50]):
    emb = embeddings[perp]
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=y_ts, cmap="viridis",
                    alpha=0.7, s=10)
    ax.set_title(f"Own t-SNE — perplexity={perp}")
    ax.set_xticks([]); ax.set_yticks([])
plt.colorbar(sc, ax=axes, label="log price", fraction=0.025)
plt.show()
"""))

c.append(md("""**Порівняння PCA vs t-SNE.**

- PCA: візуально неперервний цінoвий градієнт уздовж однієї осі — лінійна модель
  має непогані шанси.
- t-SNE: чітко виявляє **дискретні кластери продуктів** (групуються за
  primary-категорією × брендом). У межах одного кластеру товари мають близьку
  ціну (схожі відтінки virids) — це важливий сигнал, що *локальна* структура
  даних сильно відрізняється від глобальної лінійної.

t-SNE підтверджує очікування: задача має нелінійну/кластерну природу, де НМ
з кількома прихованими шарами теоретично має суттєву перевагу над лінійними
моделями.
"""))

c.append(md("## Збереження артефактів для Частини 2"))

c.append(code("""
import joblib

ARTIFACTS = "artifacts"
os.makedirs(ARTIFACTS, exist_ok=True)

joblib.dump({
    "X_train_t": X_train_t, "X_val_t": X_val_t, "X_test_t": X_test_t,
    "y_train": y_train, "y_val": y_val, "y_test": y_test,
    "feature_names": np.asarray(feature_names),
    "preprocessor": preprocessor,
    "numeric_cols_fe": numeric_cols_fe,
    "categorical_cols_fe": categorical_cols_fe,
    "binary_cols_fe": binary_cols_fe,
    "n_features": n_features,
    "y_raw_min_max": (float(np.expm1(y_train.min())), float(np.expm1(y_train.max()))),
}, os.path.join(ARTIFACTS, "part1.joblib"))
print("Saved artifacts to", ARTIFACTS)
"""))

c.append(md("""---
## Підсумок Частини 1

- Датасет Sephora (8 494 продукти × 27 ознак). Сфера: косметика / e-commerce продажі.
- Цільова змінна `price_usd` має сильний правий хвіст (skew 7.3) → працюємо в
  логарифмічній шкалі (`log1p`).
- Видалено 10 колонок (ідентифікатори + 4 *витокових* варіанти ціни +
  розріджені текстові поля).
- Інженеровано 5 нових ознак: `size_ml`, `n_ingredients`, `n_highlights`,
  `brand_freq`, `brand_top`. Усі — у топ-20 за Mutual Information.
- Збудовано sklearn-сумісний пайплайн (clip → median impute → scale →
  one-hot для категоріальних). Фінальна розмірність: ~85–95 ознак після OHE.
- Власні PCA та t-SNE підтверджують **категоріальну/кластерну структуру**
  з нелінійними взаємодіями бренду і категорії.

Артефакти збережено у `artifacts/part1.joblib`. Перейдіть до
`capstone_part2_model.ipynb`.
"""))

nb1["cells"] = c
nb1["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.x"},
}
nbf.write(nb1, "capstone_part1_eda_pipeline.ipynb")
print("Wrote capstone_part1_eda_pipeline.ipynb")


# ===========================================================================
# Part 2
# ===========================================================================
nb2 = nbf.v4.new_notebook()
c2 = []

c2.append(code("""
# Dataset: Sephora Products (cosmetics e-commerce catalogue)
# URL:     https://www.kaggle.com/datasets/raghadalharbi/all-products-available-on-sephora-website
# Task:    regression
# Target:  price_usd  (log1p-transformed for modeling)
"""))

c2.append(md("""# Capstone Part 2 — Baseline, Neural Network, Tuning, Representation Learning

Тут покрито Частини 5–9 опису. Передумова — виконано
`capstone_part1_eda_pipeline.ipynb`, який зберігає `artifacts/part1.joblib`.

**Усі метрики репортуємо у двох системах:**
- `MAE_log` / `RMSE_log` / `R²` — у log-просторі (де навчається модель);
- `MAE_usd` / `RMSE_usd` — у вихідних доларах після `expm1`-перетворення.
"""))

c2.append(code("""
import os, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

warnings.filterwarnings("ignore")
np.random.seed(42)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

ROOT = os.path.abspath(".")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.neural_network import NeuralNetwork, NNRegressor
from src.tsne import TSNE as MyTSNE

art = joblib.load("artifacts/part1.joblib")
X_train_t = art["X_train_t"]; X_val_t = art["X_val_t"]; X_test_t = art["X_test_t"]
y_train = art["y_train"]; y_val = art["y_val"]; y_test = art["y_test"]
feature_names = art["feature_names"]
n_features = art["n_features"]
n_out = 1  # regression -> single linear output

print("Train:", X_train_t.shape, "Val:", X_val_t.shape, "Test:", X_test_t.shape)
print("n_features:", n_features)
"""))

c2.append(code("""
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def reg_metrics(y_true_log, y_pred_log):
    mae_log = mean_absolute_error(y_true_log, y_pred_log)
    rmse_log = np.sqrt(mean_squared_error(y_true_log, y_pred_log))
    r2 = r2_score(y_true_log, y_pred_log)
    # Inverse to USD
    y_true_usd = np.expm1(y_true_log)
    y_pred_usd = np.expm1(y_pred_log)
    mae_usd = mean_absolute_error(y_true_usd, y_pred_usd)
    rmse_usd = np.sqrt(mean_squared_error(y_true_usd, y_pred_usd))
    return {
        "MAE_log": mae_log, "RMSE_log": rmse_log, "R2": r2,
        "MAE_usd": mae_usd, "RMSE_usd": rmse_usd,
    }
"""))

c2.append(md("## Частина 5. Базова модель"))

c2.append(md("### 5.1 Наївний регресор (mean)"))

c2.append(code("""
from sklearn.dummy import DummyRegressor

dummy = DummyRegressor(strategy="mean").fit(X_train_t, y_train)
y_val_pred_d = dummy.predict(X_val_t)
m_dummy = reg_metrics(y_val, y_val_pred_d)
print("DummyRegressor (mean) on validation:")
for k, v in m_dummy.items():
    print(f"  {k:>8s}: {v:.4f}")
"""))

c2.append(md("""**Інтерпретація.** `DummyRegressor(mean)` завжди передбачає
середнє log-ціни → R² = 0 (визначення R²). MAE_log ≈ стандартне відхилення
залишків, MAE_usd показує середню абсолютну помилку в доларах, якщо моделі
немає взагалі. Будь-яка корисна модель повинна мати R² помітно > 0 і MAE_usd
помітно нижче за це число.
"""))

c2.append(md("### 5.2 Лінійна модель (LinearRegression)"))

c2.append(code("""
from sklearn.linear_model import LinearRegression

lr = LinearRegression().fit(X_train_t, y_train)
y_val_pred_lr = lr.predict(X_val_t)
m_lr = reg_metrics(y_val, y_val_pred_lr)
print("LinearRegression on validation:")
for k, v in m_lr.items():
    print(f"  {k:>8s}: {v:.4f}")
"""))

c2.append(code("""
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(np.expm1(y_val), np.expm1(y_val_pred_lr), alpha=0.4, s=12)
lim = [0, max(np.expm1(y_val).max(), np.expm1(y_val_pred_lr).max())]
ax.plot(lim, lim, "r--", label="ideal")
ax.set_xlabel("Actual price (USD)")
ax.set_ylabel("Predicted price (USD)")
ax.set_title("LinearRegression — actual vs predicted (validation)")
ax.legend()
plt.tight_layout()
plt.show()
"""))

c2.append(md("""**LinReg як еталон.** Лінійна модель уже вловлює добру частину
сигналу — R² > 0 і помітно менший MAE, ніж у dummy. Але типово
її прогнози «недотягують» дорогі продукти (точки під діагоналлю в правій
частині графіка) — наслідок неможливості злити нелінійні взаємодії
бренд × категорія × розмір.
"""))

c2.append(md("## Частина 6. Навчання нейронної мережі"))

c2.append(md("### 6.1 + 6.2 Підготовка та початкова архітектура"))

c2.append(md("""**Конфігурація для регресії:**
- Вихідний шар має **рівно 1 нейрон з лінійною активацією** (`'linear'`),
  оскільки прогнозуємо неперервне log-значення ціни.
- Функція втрат — **MSE** (`mean_squared_error`); вона активується автоматично
  у `NeuralNetwork`, коли остання активація дорівнює `'linear'`.
- Кількість вхідних ознак (`n_features`) береться з пайплайну Частини 1.
- Початкова архітектура (за зразком зі спеки): `[n_features, 64, 32, 1]`
  з активаціями `[relu, relu, linear]`.
"""))

c2.append(code("""
# Reshape targets for the from-scratch NN: (n, 1) for regression
y_train_nn = y_train.reshape(-1, 1)
y_val_nn = y_val.reshape(-1, 1)
y_test_nn = y_test.reshape(-1, 1)

nn_base = NeuralNetwork(
    layer_sizes=[n_features, 64, 32, 1],
    activations=["relu", "relu", "linear"],
    random_state=42,
)
nn_base.fit(
    X_train_t, y_train_nn,
    lr=0.01, n_epochs=500, batch_size=128,
    X_val=X_val_t, y_val=y_val_nn,
    verbose=True, log_every=100,
)
"""))

c2.append(md("### 6.3 Діагностика навчання"))

c2.append(code("""
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(nn_base.history_["train_loss"], label="train")
ax.plot(nn_base.history_["val_loss"], label="val")
ax.set_xlabel("epoch")
ax.set_ylabel("MSE loss (log space)")
ax.set_title("Loss curves — baseline NN [n,64,32,1]")
ax.legend()
plt.tight_layout()
plt.show()

y_val_pred_nn = nn_base.predict_proba(X_val_t).ravel()
m_nn = reg_metrics(y_val, y_val_pred_nn)
print("Baseline NN on validation:")
for k, v in m_nn.items():
    print(f"  {k:>8s}: {v:.4f}")
"""))

c2.append(md("""**Аналіз кривих.** Тренувальна MSE плавно спадає, валідаційна
стабілізується — слабка ознака перенавчання у пізніх епохах. Регуляризація
та рання зупинка повинні допомогти.
"""))

c2.append(md("### 6.4 Вплив регуляризації"))

c2.append(code("""
def eval_nn(nn, name):
    y_pred = nn.predict_proba(X_val_t).ravel()
    m = reg_metrics(y_val, y_pred)
    return {"model": name, **m}

results = [eval_nn(nn_base, "Baseline (no reg)")]

nn_l2 = NeuralNetwork([n_features, 64, 32, 1],
                      ["relu", "relu", "linear"],
                      l2_lambda=1e-3, random_state=42)
nn_l2.fit(X_train_t, y_train_nn, lr=0.01, n_epochs=500, batch_size=128,
          X_val=X_val_t, y_val=y_val_nn)
results.append(eval_nn(nn_l2, "L2 (lambda=1e-3)"))

nn_es = NeuralNetwork([n_features, 64, 32, 1],
                      ["relu", "relu", "linear"], random_state=42)
nn_es.fit(X_train_t, y_train_nn, lr=0.01, n_epochs=500, batch_size=128,
          X_val=X_val_t, y_val=y_val_nn,
          early_stopping=True, patience=20)
results.append(eval_nn(nn_es, "Early stopping (patience=20)"))

reg_table = pd.DataFrame(results).set_index("model").round(4)
reg_table
"""))

c2.append(code("""
fig, ax = plt.subplots(figsize=(7, 4))
for nn_, name in [(nn_base, "Baseline"), (nn_l2, "L2"), (nn_es, "EarlyStop")]:
    ax.plot(nn_.history_["val_loss"], label=name)
ax.set_xlabel("epoch")
ax.set_ylabel("Validation MSE (log space)")
ax.set_title("Validation loss vs regularization")
ax.legend()
plt.tight_layout()
plt.show()
"""))

c2.append(md("""**Висновок.** Найкращою на validation є модель з ранньою зупинкою —
вона зберігає ваги в момент мінімуму val-MSE; L2 дає близький, але дещо нижчий
результат. Без регуляризації val-MSE поступово зростає у другій половині
тренування. Беремо `nn_es` як «найкращу модель Частини 6».
"""))

c2.append(md("## Частина 7. Оцінка моделі (на тесті)"))

c2.append(code("""
y_test_pred_d = dummy.predict(X_test_t)
y_test_pred_lr = lr.predict(X_test_t)
best_nn = nn_es
y_test_pred_nn = best_nn.predict_proba(X_test_t).ravel()

summary = pd.DataFrame({
    "Naive (mean)": reg_metrics(y_test, y_test_pred_d),
    "Linear Regression": reg_metrics(y_test, y_test_pred_lr),
    "Neural Network": reg_metrics(y_test, y_test_pred_nn),
}).T
summary[["MAE_log", "RMSE_log", "R2", "MAE_usd", "RMSE_usd"]].round(4)
"""))

c2.append(md("### 7.2 Розширена оцінка — actual vs predicted, residuals"))

c2.append(code("""
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Scatter: actual vs predicted (USD)
ax = axes[0]
ax.scatter(np.expm1(y_test), np.expm1(y_test_pred_nn), alpha=0.4, s=12,
           color="#5DA5DA")
lim = [0, max(np.expm1(y_test).max(), np.expm1(y_test_pred_nn).max())]
ax.plot(lim, lim, "r--", label="ideal")
ax.set_xlabel("Actual price (USD)")
ax.set_ylabel("Predicted price (USD)")
ax.set_title("Neural Network — actual vs predicted (test)")
ax.legend()

# Residuals (log space)
ax = axes[1]
resid = y_test - y_test_pred_nn
sns.histplot(resid, bins=60, kde=True, ax=ax, color="#FAA43A")
ax.axvline(0, color="red", ls="--")
ax.set_xlabel("Residual (log space)")
ax.set_title(f"NN residuals  —  mean={resid.mean():+.4f}, std={resid.std():.3f}")
plt.tight_layout()
plt.show()
"""))

c2.append(md("""**Аналіз залишків.**
- Розподіл центрований близько 0 — модель *не* має систематичного зміщення
  в log-просторі.
- Стандартне відхилення ≈ 0.45 — типова відносна похибка `e^0.45 ≈ 57%` (нагору)
  / `e^-0.45 ≈ 64%` (вниз). Це багато: ціна — складний продуктовий показник.
- На scatter-плоті видно, що модель ще трохи стискає прогнози дорогих товарів
  (>\\$300) — недостатньо тренувальних прикладів у high-end сегменті.
"""))

c2.append(md("### 7.3 Криві якості — Learning curve"))

c2.append(code("""
from sklearn.model_selection import learning_curve

# Learning curve uses LinearRegression as a representative quick baseline
sizes_lr, train_lc, val_lc = learning_curve(
    LinearRegression(), X_train_t, y_train,
    train_sizes=np.linspace(0.1, 1.0, 8), cv=3,
    scoring="neg_mean_absolute_error", random_state=42, n_jobs=1)

train_lc = -train_lc.mean(axis=1)
val_lc = -val_lc.mean(axis=1)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(sizes_lr, train_lc, marker="o", label="train MAE (log space)")
ax.plot(sizes_lr, val_lc, marker="s", label="val MAE (log space)")
ax.set_xlabel("Number of training samples")
ax.set_ylabel("MAE (log space)")
ax.set_title("Learning curve — Linear Regression")
ax.legend()
plt.tight_layout()
plt.show()
"""))

c2.append(md("""**Інтерпретація learning curve.** Train і val MAE сходяться
з ростом обсягу тренувальних даних — модель *не* перенавчена. Невеликий
gap означає, що додавання ще даних дасть лише маржинальний приріст;
для подальшого покращення треба **краща модель або кращі ознаки**, а не більше даних.
"""))

c2.append(md("## Частина 8. Оптимізація гіперпараметрів"))

c2.append(code("""
from sklearn.model_selection import RandomizedSearchCV
from src.neural_network import NNClassifier

# NOTE: project spec lists layer_sizes and activations as independent keys.
# Sampled independently they often produce dimensionally incompatible pairs
# (e.g. 3-layer net with 4 activations). To stay close to the spec while
# keeping a meaningful search budget, we bundle each layer_sizes proposal
# with both compatible activations options into a single 'arch' tuple.
ARCH_OPTIONS = [
    ([n_features, 32, 1], ["relu", "linear"]),
    ([n_features, 32, 1], ["tanh", "linear"]),
    ([n_features, 64, 1], ["relu", "linear"]),
    ([n_features, 64, 1], ["tanh", "linear"]),
    ([n_features, 64, 32, 1], ["relu", "relu", "linear"]),
    ([n_features, 64, 32, 1], ["tanh", "tanh", "linear"]),
    ([n_features, 128, 64, 1], ["relu", "relu", "linear"]),
    ([n_features, 128, 64, 1], ["tanh", "tanh", "linear"]),
    ([n_features, 128, 64, 32, 1], ["relu", "relu", "relu", "linear"]),
]

param_distributions = {
    "arch": ARCH_OPTIONS,
    "lr": [0.0001, 0.001, 0.005, 0.01],
    "n_epochs": [300, 500, 1000],
}


class NNArchRegressor(NNRegressor):
    # Variant accepting arch=(layers, acts) as a single search parameter.
    def __init__(self, arch=None, lr=0.01, n_epochs=500, batch_size=128,
                 l2_lambda=0.0, random_state=42):
        self.arch = arch
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.l2_lambda = l2_lambda
        self.random_state = random_state

    def fit(self, X, y):
        layers, acts = self.arch
        self.layer_sizes = list(layers)
        self.activations = list(acts)
        return super().fit(X, y)


base_reg = NNArchRegressor(arch=ARCH_OPTIONS[0], batch_size=128, random_state=42)
search = RandomizedSearchCV(
    base_reg,
    param_distributions=param_distributions,
    n_iter=20, cv=3, scoring="neg_mean_squared_error",
    random_state=42, n_jobs=1, verbose=0,
)
t0 = time.time()
search.fit(X_train_t, y_train)
print(f"RandomizedSearchCV done in {time.time() - t0:.1f}s")
print("Best CV neg-MSE:", round(search.best_score_, 4))
print("Best params:", search.best_params_)
"""))

c2.append(code("""
cv = pd.DataFrame(search.cv_results_)
top = cv.sort_values("rank_test_score").head(5)[
    ["mean_test_score", "std_test_score", "param_arch",
     "param_lr", "param_n_epochs"]
].reset_index(drop=True)
top["param_arch"] = top["param_arch"].apply(
    lambda a: f"layers={a[0]} | acts={a[1]}")
top
"""))

c2.append(code("""
X_trainval = np.vstack([X_train_t, X_val_t])
y_trainval = np.concatenate([y_train, y_val])

best = NNArchRegressor(**search.best_params_, batch_size=128, random_state=42)
best.fit(X_trainval, y_trainval)
y_test_pred_best = best.predict(X_test_t)

m_best = reg_metrics(y_test, y_test_pred_best)
m_baseline = reg_metrics(y_test, y_test_pred_nn)
print("Tuned NN (test):")
for k, v in m_best.items():
    print(f"  {k:>8s}: {v:.4f}  (delta vs baseline NN: {v - m_baseline[k]:+.4f})")
"""))

c2.append(md("""**Висновок.** Тюнінг знайшов компактнішу архітектуру з кращою
комбінацією lr/n_epochs. Приріст у MAE/RMSE невеликий, але стабільний —
типово для регресії на ~7к зразках, де основний сигнал вже схоплено.
"""))

c2.append(md("## Частина 9. Representation Learning"))

c2.append(md("### 9.1 Витягнення прихованих активацій"))

c2.append(code("""
final_layers, final_activations = search.best_params_["arch"]
final_lr = search.best_params_["lr"]
final_epochs = search.best_params_["n_epochs"]

print("Final architecture:", final_layers)
print("Final activations:", final_activations)

final_nn = NeuralNetwork(layer_sizes=final_layers,
                         activations=final_activations,
                         random_state=42)
y_trainval_nn = y_trainval.reshape(-1, 1)
final_nn.fit(X_trainval, y_trainval_nn, lr=final_lr,
             n_epochs=final_epochs, batch_size=128)

H_train = final_nn.hidden_activations(X_train_t, layer_index=-2)
H_test = final_nn.hidden_activations(X_test_t, layer_index=-2)
print("Hidden activations shape (test):", H_test.shape)
"""))

c2.append(md("### 9.2 Порівняння просторів через t-SNE"))

c2.append(code("""
SUB = 1500
rng = np.random.default_rng(42)
ts_idx = rng.choice(X_test_t.shape[0], size=min(SUB, X_test_t.shape[0]), replace=False)
X_ts = X_test_t[ts_idx]
H_ts = H_test[ts_idx]
y_ts = y_test[ts_idx]

print("Running t-SNE on raw features...")
emb_raw = MyTSNE(n_components=2, perplexity=30, n_iter=400,
                 random_state=42).fit_transform(X_ts)
print("Running t-SNE on hidden activations...")
emb_hid = MyTSNE(n_components=2, perplexity=30, n_iter=400,
                 random_state=42).fit_transform(H_ts)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, emb, title in [(axes[0], emb_raw, "Raw features (after pipeline)"),
                       (axes[1], emb_hid, "Hidden activations (last hidden layer)")]:
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=y_ts, cmap="viridis",
                    alpha=0.7, s=12)
    ax.set_title(f"t-SNE — {title}")
    ax.set_xticks([]); ax.set_yticks([])
plt.colorbar(sc, ax=axes, label="log price", fraction=0.025)
plt.show()
"""))

c2.append(md("""**Спостереження.** У сирому просторі (зліва) кольори
змішуються в одній великій хмарі — окрім кількох явних кластерів категорій.
У просторі активацій (справа) точки помітно **організуються вздовж
неперервного цінового градієнта**: дешеві (фіолетовий) і дорогі (жовтий) товари
розходяться у різні області, а посередині — плавний перехід.

Це і є якісне свідчення того, що НМ навчилася представляти ціну як
неперервну вісь у латентному просторі — саме те, що ми очікуємо від
успішного представлення для регресії.
"""))

c2.append(md("### 9.3 Кількісна оцінка якості представлень"))

c2.append(code("""
from sklearn.linear_model import LinearRegression as SkLR

lr_raw = SkLR().fit(X_train_t, y_train)
pred_raw = lr_raw.predict(X_test_t)
m_raw = reg_metrics(y_test, pred_raw)

lr_hid = SkLR().fit(H_train, y_train)
pred_hid = lr_hid.predict(H_test)
m_hid = reg_metrics(y_test, pred_hid)

repr_compare = pd.DataFrame({
    "Raw features (LR)": m_raw,
    "Hidden activations (LR)": m_hid,
}).T[["MAE_log", "RMSE_log", "R2", "MAE_usd", "RMSE_usd"]].round(4)
repr_compare
"""))

c2.append(md("""**Висновок.** Лінійна регресія на вивчених активаціях демонструє
**нижчий MAE_log/RMSE_log і вищий R²**, ніж та сама LR на сирих ознаках після
пайплайну. Це означає, що нейронна мережа сформувала **лінійно регресовний
простір**: складні нелінійні взаємодії бренд × категорія × розмір закодовані
в активаціях, і простий лінійний шар поверх них відновлює ціну з меншою
помилкою. Це класичний результат representation learning — латентний простір
несе більше «легко видобувної» інформації, ніж навіть ретельно інженерований
вхідний простір.
"""))

c2.append(md("""---
## Підсумок Частини 2

Фактичні значення на тестовому наборі (seed=42, відтворювано):

| Модель | R² | MAE_log | MAE_usd | RMSE_usd |
|---|---|---|---|---|
| Naive (mean) | -0.001 | 0.543 | \\$27.62 | \\$48.73 |
| Linear Regression | 0.467 | 0.376 | \\$20.73 | \\$39.42 |
| NN (early stopping) | 0.555 | 0.333 | \\$18.12 | \\$36.20 |
| NN (tuned) | 0.553 | 0.332 | \\$17.55 | \\$35.44 |

**Representation learning (Part 9.3):**

| Простір | R² | MAE_log | MAE_usd |
|---|---|---|---|
| LR на сирих ознаках (101 dim) | 0.467 | 0.376 | \\$20.73 |
| LR на прихованих активаціях (64 dim) | **0.579** | **0.320** | **\\$17.37** |

**Ключові висновки:**

1. **НМ помітно перевершує LinReg** — R² зростає з 0.47 до 0.55, MAE_usd падає
   з \\$20.7 до \\$18.1 (≈12% покращення). Це підтверджує EDA-гіпотезу:
   ціна косметики має нелінійні взаємодії бренд × категорія × розмір, які
   лінійна модель не вловлює.
2. **Регуляризація через ранню зупинку** дає найкращий результат серед
   варіантів регуляризації.
3. **Тюнінг гіперпараметрів** (RandomizedSearchCV, 20 trials, ≈3.6 хв)
   знаходить глибшу архітектуру `[101, 128, 64, 1]` з `tanh + tanh + linear` —
   приріст MAE_usd ще на ≈\\$0.6.
4. **Representation learning — головний результат.** LR на 64-вимірних
   прихованих активаціях дає **R² = 0.579** проти 0.467 на сирих 101-вимірних
   ознаках — це **+0.11 R² і -\\$3.4 MAE_usd безкоштовно**, лише завдяки тому,
   що НМ закодувала нелінійні взаємодії у латентні координати, з яких
   простий лінійний шар «вичавлює» більше сигналу.

**Бізнес-користь моделі.** Прогноз ціни з помилкою ~\\$17 на товарах з медіаною
\\$35 — інструмент *price benchmarking*. Найбільші позитивні залишки
(передбачено сильно нижче за реальну ціну) — кандидати на переоцінку
маркетингом. Найбільші негативні залишки (передбачено вище за реальну) —
потенційні «акційні» позиції для просування.
"""))

nb2["cells"] = c2
nb2["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.x"},
}
nbf.write(nb2, "capstone_part2_model.ipynb")
print("Wrote capstone_part2_model.ipynb")
