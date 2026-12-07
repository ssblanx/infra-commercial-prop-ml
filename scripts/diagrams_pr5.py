from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"

# задаем цвета элементов
BLUE = "#DBEAFE"
GREEN = "#CCFBF1"
GRAY = "#E2E8F0"
PURPLE = "#EDE9FE"
EDGE = "#334155"


# создаем блок
def block(ax, x, y, w, h, title, description, color):

    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04",
        facecolor=color,
        edgecolor=EDGE,
        linewidth=1.3,
        zorder=3
    ))

    ax.text(
        x + w / 2, y + h * 0.73,
        title,
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        zorder=4
    )

    ax.text(
        x + w / 2, y + h * 0.32,
        description,
        ha="center",
        va="center",
        fontsize=9,
        zorder=4
    )


# создаем направленную связь
def arrow(ax, points, label="", label_pos=None):

    for start, end in zip(points[:-2], points[1:-1]):

        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color=EDGE,
            linewidth=1.3,
            zorder=2
        )

    ax.annotate(
        "",
        xy=points[-1],
        xytext=points[-2],
        arrowprops={
            "arrowstyle": "->",
            "color": EDGE,
            "linewidth": 1.3
        },
        zorder=2
    )

    if label and label_pos:

        ax.text(
            *label_pos,
            label,
            ha="center",
            va="center",
            fontsize=8,
            bbox={
                "facecolor": "white",
                "edgecolor": "none",
                "pad": 1.5
            },
            zorder=5
        )


# создаем границу системы
def boundary(ax, x, y, w, h, title, color):

    ax.add_patch(Rectangle(
        (x, y), w, h,
        facecolor=color,
        edgecolor="#64748B",
        linestyle="--",
        linewidth=1.4,
        zorder=0
    ))

    ax.text(
        x + 0.25, y + h - 0.3,
        title,
        fontsize=10,
        fontweight="bold",
        va="top"
    )


# создаем диаграмму контейнеров c4
fig, ax = plt.subplots(figsize=(19, 13))

ax.set_xlim(0, 20)
ax.set_ylim(0, 14)
ax.axis("off")

ax.set_title(
    "C4 Container — архитектура системы анализа стоимости недвижимости",
    fontsize=18,
    pad=20
)

boundary(
    ax, 0.3, 0.3, 19.4, 10.8,
    "система анализа стоимости недвижимости",
    "#F8FAFC"
)

# внешние участники
block(
    ax, 0.7, 12, 5.2, 1.5,
    "аналитик / администратор",
    "[person]\nзагрузка и мониторинг данных",
    GRAY
)

block(
    ax, 7.4, 12, 5.2, 1.5,
    "ml-инженер",
    "[person]\nпереобучение и управление версиями",
    GRAY
)

block(
    ax, 14.1, 12, 5.2, 1.5,
    "пользователь",
    "[person]\nполучение прогноза стоимости",
    GRAY
)

# прикладные контейнеры
block(
    ax, 0.7, 8.5, 4.1, 1.6,
    "обработка батчей",
    "[Python CLI]\nвалидация, прогнозы, метрики",
    BLUE
)

block(
    ax, 5.5, 8.5, 4.1, 1.6,
    "дашборд",
    "[Streamlit]\nпоказатели и предупреждения",
    BLUE
)

block(
    ax, 10.3, 8.5, 4.1, 1.6,
    "переобучение",
    "[Python CLI]\nобучение и приемка моделей",
    BLUE
)

block(
    ax, 15.1, 8.5, 4.1, 1.6,
    "REST API",
    "[FastAPI]\nпрогноз, метрики, доступность",
    BLUE
)

# хранилища и управление версиями
block(
    ax, 0.7, 4.8, 4.1, 1.7,
    "исходные данные",
    "[CSV]\nисторические и новые порции",
    GREEN
)

block(
    ax, 6, 4.8, 7.5, 1.7,
    "хранилище результатов",
    "[SQLite]\nraw_data, predictions, metrics_history\nruns, quality_violations",
    GREEN
)

block(
    ax, 15.1, 4.8, 4.1, 1.7,
    "реестр моделей",
    "[Joblib / JSON]\nверсии v1–v3, current.json",
    GREEN
)

block(
    ax, 10.3, 1.3, 4.1, 1.6,
    "управление версиями",
    "[Python CLI]\nактивация и откат",
    PURPLE
)

block(
    ax, 15.1, 1.3, 4.1, 1.6,
    "журнал моделей",
    "[JSONL]\nистория переключений",
    GREEN
)

# связи пользователей
arrow(ax, [(2.7, 12), (2.7, 10.1)],
      "cli", (3.1, 11.5))

arrow(ax, [(5.9, 12.5), (7.5, 10.1)],
      "http", (6.6, 11.4))

arrow(ax, [(11, 12), (12.3, 10.1)],
      "cli", (12, 11.5))

arrow(ax, [(17.2, 12), (17.2, 10.1)],
      "http / json", (18, 11.5))

# обработка и хранение данных
arrow(ax, [(2.7, 8.5), (2.7, 6.5)],
      "чтение csv", (3.5, 7.5))

arrow(ax, [(4.8, 9), (5.1, 9),
           (5.1, 5.7), (6, 5.7)],
      "запись sql", (5.1, 7.1))

arrow(ax, [(7.5, 8.5), (7.5, 6.5)],
      "чтение sql", (8.3, 7.5))

arrow(ax, [(12.3, 8.5), (12.3, 6.5)],
      "данные и метрики", (12.3, 7.5))

arrow(ax, [(15.1, 9), (14.6, 9),
           (14.6, 5.7), (13.5, 5.7)],
      "чтение метрик", (14.6, 7.2))

# загрузка и сохранение моделей
arrow(ax, [(17.2, 8.5), (17.2, 6.5)],
      "загрузка модели", (18, 7.5))

arrow(ax, [(14.4, 9.7), (14.8, 9.7),
           (14.8, 6.8), (16, 6.8), (16, 6.5)],
      "кандидат", (15.5, 6.9))

arrow(ax, [(0.7, 9.7), (0.45, 9.7),
           (0.45, 3.8), (17.2, 3.8),
           (17.2, 4.8)],
      "загрузка активной модели", (7.4, 3.8))

arrow(ax, [(10.3, 9.8), (9.9, 9.8),
           (9.9, 7.9), (3.8, 7.9),
           (3.8, 6.5)],
      "исходная выборка", (6.9, 7.9))

# чтение информации об активной модели
arrow(ax, [(9.6, 9.2), (9.75, 9.2),
           (9.75, 7.0), (15.5, 7.0),
           (15.5, 6.5)],
      "чтение current.json", (12.0, 7.0))

# управление версиями и журналирование
arrow(ax, [(14.4, 2.6), (15.6, 4.8)],
      "current.json", (15.2, 3.3))

arrow(ax, [(14.4, 1.9), (15.1, 1.9)],
      "событие", (14.75, 2.2))

arrow(ax, [(10, 13.5), (10, 13.8),
           (19.5, 13.8), (19.5, 0.8),
           (12.3, 0.8), (12.3, 1.3)],
      "команды управления", (16, 0.8))

fig.savefig(
    FIG / "pr5_c4_container.png",
    dpi=220,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)


# создаем диаграмму физического развертывания
fig, ax = plt.subplots(figsize=(19, 12))

ax.set_xlim(0, 20)
ax.set_ylim(0, 13)
ax.axis("off")

ax.set_title(
    "UML Deployment — физическое развертывание системы",
    fontsize=18,
    pad=20
)

boundary(
    ax, 0.3, 0.3, 19.4, 12.2,
    "«device» MacBook Air / macOS",
    "#F8FAFC"
)

boundary(
    ax, 0.7, 4.1, 18.6, 5.6,
    "«executionEnvironment» Anaconda / Python 3.13.5",
    "#EFF6FF"
)

# клиентские приложения
block(
    ax, 1.1, 10.2, 8.3, 1.5,
    "VS Code / Terminal",
    "запуск и управление процессами",
    GRAY
)

block(
    ax, 10.6, 10.2, 8.3, 1.5,
    "веб-браузер",
    "дашборд и Swagger UI",
    GRAY
)

# процессы и программные артефакты
block(
    ax, 1.1, 7.1, 4.1, 1.6,
    "«artifact» обработка",
    "process_batch.py\nstorage.py / metrics.py",
    BLUE
)

block(
    ax, 5.7, 7.1, 4.1, 1.6,
    "«artifact» управление ML",
    "retrain.py\nmodel_manager.py",
    PURPLE
)

block(
    ax, 10.3, 7.1, 4.1, 1.6,
    "«artifact» Streamlit",
    "dashboard.py\nlocalhost:8501",
    BLUE
)

block(
    ax, 14.9, 7.1, 4.1, 1.6,
    "«artifact» FastAPI",
    "api.py / Uvicorn\n127.0.0.1:8000",
    BLUE
)

block(
    ax, 5.7, 4.6, 8.7, 1.5,
    "«library» ML-пайплайн",
    "features.py / scikit-learn / joblib\nподготовка признаков, fit, predict",
    BLUE
)

# файловая система
block(
    ax, 1.1, 1.1, 4.1, 1.8,
    "«artifact» CSV",
    "data/raw/\ndata/incoming/\ntrain и holdout",
    GREEN
)

block(
    ax, 5.7, 1.1, 4.1, 1.8,
    "«artifact» SQLite",
    "data/real_estate.db\n5 таблиц",
    GREEN
)

block(
    ax, 10.3, 1.1, 4.1, 1.8,
    "«artifact» модели",
    "models/*.joblib\nmodels/*.json",
    GREEN
)

block(
    ax, 14.9, 1.1, 4.1, 1.8,
    "«artifact» результаты",
    "docs/pr5/\nCSV, TXT, JSONL",
    GREEN
)

# связи клиентских приложений
arrow(ax, [(3.1, 10.2), (3.1, 8.7)],
      "cli", (3.5, 9.9))

arrow(ax, [(7.7, 10.2), (7.7, 8.7)],
      "cli", (8.1, 9.9))

arrow(ax, [(12.3, 10.2), (12.3, 8.7)],
      "http:8501", (13.1, 9.9))

arrow(ax, [(17, 10.2), (17, 8.7)],
      "http:8000", (17.8, 9.9))

# использование ml-пайплайна
arrow(ax, [(5.2, 7.6), (5.45, 7.6),
           (5.45, 5.4), (5.7, 5.4)],
      "predict", (5.45, 6.6))

arrow(ax, [(7.7, 7.1), (7.7, 6.1)],
      "fit / predict", (8.5, 6.6))

arrow(ax, [(14.9, 7.6), (14.65, 7.6),
           (14.65, 5.4), (14.4, 5.4)],
      "predict", (14.65, 6.6))

# файловые операции
arrow(ax, [(2.5, 7.1), (2.5, 2.9)],
      "чтение csv", (3.2, 3.5))

arrow(ax, [(4.2, 7.1), (4.2, 3.4),
           (6.3, 3.4), (6.3, 2.9)],
      "запись sql", (5.3, 3.4))

arrow(ax, [(5.7, 7.3), (5.35, 7.3),
           (5.35, 3.1), (7.2, 3.1),
           (7.2, 2.9)],
      "чтение sql", (6.2, 3.1))

arrow(ax, [(12.3, 4.6), (12.3, 2.9)],
      "joblib", (13, 3.7))

arrow(ax, [(14.4, 8.0), (14.55, 8.0),
           (14.55, 3.6), (8.5, 3.6),
           (8.5, 2.9)],
      "чтение sql", (9.3, 3.6))

arrow(ax, [(17, 7.1), (17, 3.8),
           (9.3, 3.8), (9.3, 2.9)],
      "чтение sql", (16.1, 3.8))

arrow(ax, [(9.8, 8.4), (10.05, 8.4),
           (10.05, 9), (19.1, 9),
           (19.1, 3.3), (18, 3.3),
           (18, 2.9)],
      "журнал и результаты", (17.1, 9))



fig.savefig(
    FIG / "pr5_uml_deployment.png",
    dpi=220,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("диаграммы успешно сохранены:")
print("figures/pr5_c4_container.png")
print("figures/pr5_uml_deployment.png")
