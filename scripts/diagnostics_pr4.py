from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

df = pd.read_csv(ROOT / "docs/pr4/test_predictions.csv")

actual = df["actual"].to_numpy() / 1e6
pred = df["predicted"].to_numpy() / 1e6
residual = actual - pred

plt.rcParams.update({"font.size": 11})

# 1. Предсказание — факт
plt.figure(figsize=(8, 6))
plt.scatter(actual, pred, alpha=0.3, s=12, color="steelblue")
limit = max(actual.max(), pred.max())
plt.plot([0, limit], [0, limit], "r--",
         label="Идеальный прогноз")
plt.xlabel("Фактическая стоимость, млн руб.")
plt.ylabel("Предсказанная стоимость, млн руб.")
plt.title("Сопоставление фактических и предсказанных цен")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(FIG / "pr4_actual_vs_predicted.png", dpi=200)
plt.close()

# 2. Распределение остатков
plt.figure(figsize=(8, 5))
plt.hist(residual, bins=70, color="steelblue",
         edgecolor="white")
plt.axvline(0, color="red", linestyle="--",
            label="Нулевая ошибка")
plt.axvline(residual.mean(), color="orange",
            linestyle="--", label="Средний остаток")
plt.xlabel("Остаток, млн руб.")
plt.ylabel("Количество объектов")
plt.title("Распределение остатков модели")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "pr4_residual_distribution.png", dpi=200)
plt.close()

# 3. Остатки в зависимости от прогноза
plt.figure(figsize=(8, 5))
plt.scatter(pred, residual, alpha=0.3,
            s=12, color="steelblue")
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Предсказанная стоимость, млн руб.")
plt.ylabel("Остаток, млн руб.")
plt.title("Зависимость остатков от предсказанной стоимости")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(FIG / "pr4_residuals_vs_predicted.png", dpi=200)
plt.close()

print("=== Анализ остатков ===")
print(f"Количество объектов: {len(df)}")
print(f"Средний остаток: {residual.mean():.4f} млн руб.")
print(f"Медиана остатков: {np.median(residual):.4f} млн руб.")
print(f"Стандартное отклонение: {residual.std(ddof=1):.4f}")
print(f"Минимальный остаток: {residual.min():.4f}")
print(f"Максимальный остаток: {residual.max():.4f}")
print(f"Асимметрия: {skew(residual):.4f}")
print(f"Эксцесс: {kurtosis(residual):.4f}")
print(f"Доля заниженных прогнозов: {np.mean(residual > 0)*100:.2f}%")
print(f"Доля завышенных прогнозов: {np.mean(residual < 0)*100:.2f}%")
print(f"Корреляция факта и прогноза: {np.corrcoef(actual, pred)[0,1]:.4f}")
print(f"Корреляция остатков и прогноза: {np.corrcoef(residual, pred)[0,1]:.4f}")

print("\n=== Квантили остатков (млн руб.) ===")
for q in [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]:
    print(f"{q*100:.0f}%: {np.quantile(residual, q):.4f}")

print("\n=== Графики сохранены ===")
for path in sorted(FIG.glob("pr4_*.png")):
    print(path.name)
