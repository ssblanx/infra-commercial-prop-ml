from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/pr4"
INCOMING = ROOT / "data/incoming"

OUT.mkdir(parents=True, exist_ok=True)

# проверяем общую площадь
def check_full_sq(df):
    return ~df["full_sq"].between(10, 300)

# проверяем соотношение жилой и общей площади
def check_life_sq(df):
    return df["life_sq"] > df["full_sq"]

# проверяем этаж и этажность здания
def check_floor(df):
    return df["floor"] > df["max_floor"]

# проверяем год постройки
def check_build_year(df):
    year = pd.Timestamp.now().year

    return (
        df["build_year"].notna()
        & ~df["build_year"].between(1860, year)
    )

# проверяем состояние недвижимости
def check_state(df):
    return (
        df["state"].notna()
        & ~df["state"].isin([1, 2, 3, 4])
    )

# проверяем стоимость недвижимости
def check_price(df):
    return (
        df["price_doc"].isna()
        | (df["price_doc"] <= 0)
        | (df["price_doc"] > 50_000_000)
    )

# проверяем уникальность идентификаторов
def check_id(df, known_ids):
    return (
        df["id"].isna()
        | df["id"].duplicated(keep=False)
        | df["id"].isin(known_ids)
    )

# объединяем правила проверки
def validate_batch(df, known_ids, batch_name):

    required = [
        "id", "timestamp", "full_sq", "life_sq",
        "floor", "max_floor", "build_year",
        "state", "price_doc"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Отсутствуют столбцы: {missing}"
        )

    rules = {
        "Q01": (
            "Некорректная общая площадь",
            check_full_sq(df),
            "exclude"
        ),
        "Q02": (
            "Жилая площадь больше общей",
            check_life_sq(df),
            "exclude"
        ),
        "Q03": (
            "Этаж больше этажности",
            check_floor(df),
            "manual_review"
        ),
        "Q04": (
            "Некорректный год постройки",
            check_build_year(df),
            "replace_nan"
        ),
        "Q05": (
            "Некорректное состояние объекта",
            check_state(df),
            "replace_nan"
        ),
        "Q06": (
            "Некорректная стоимость",
            check_price(df),
            "exclude"
        ),
        "Q07": (
            "Неуникальный или отсутствующий ID",
            check_id(df, known_ids),
            "reject_batch"
        )
    }

    summary = []
    details = []

    invalid = pd.Series(False, index=df.index)
    excluded = pd.Series(False, index=df.index)
    manual = pd.Series(False, index=df.index)

    corrected = df.copy()
    reject_batch = False

    print(f"\n=== {batch_name} ===")
    print("Количество строк:", len(df))

    for code, (description, mask, action) in rules.items():

        mask = mask.fillna(False)
        count = int(mask.sum())

        invalid |= mask

        summary.append({
            "batch": batch_name,
            "rule": code,
            "description": description,
            "violations": count,
            "violation_pct": count / len(df) * 100,
            "action": action
        })

        print(
            f"{code}: {description}: "
            f"{count} ({count/len(df)*100:.2f}%)"
        )

        # записываем нарушения в журнал
        for idx in df.index[mask]:
            details.append({
                "batch": batch_name,
                "row_index": idx,
                "id": df.loc[idx, "id"],
                "rule": code,
                "description": description,
                "action": action
            })

        # определяем действия при обнаружении ошибок
        if action == "exclude":
            excluded |= mask

        elif action == "manual_review":
            manual |= mask

        elif code == "Q04":
            corrected.loc[mask, "build_year"] = np.nan

        elif code == "Q05":
            corrected.loc[mask, "state"] = np.nan

        elif action == "reject_batch" and count > 0:
            reject_batch = True

    # исключаем строки с критическими нарушениями
    accepted = corrected.loc[
        ~(excluded | manual)
    ].copy()

    if reject_batch:
        accepted = corrected.iloc[0:0].copy()

    print(f"Строк с нарушениями: {invalid.sum()}")
    print(f"Доля строк с нарушениями: {invalid.mean()*100:.2f}%")
    print(f"Строк на исключение: {excluded.sum()}")
    print(f"Строк на ручную проверку: {manual.sum()}")
    print(f"Допущено строк: {len(accepted)}")

    if reject_batch:
        status = "REJECTED"
    elif invalid.any():
        status = "ACCEPTED_WITH_WARNINGS"
    else:
        status = "ACCEPTED"

    print("Статус:", status)

    info = {
        "batch": batch_name,
        "total_rows": len(df),
        "invalid_rows": int(invalid.sum()),
        "invalid_pct": invalid.mean() * 100,
        "excluded_rows": int(excluded.sum()),
        "manual_review_rows": int(manual.sum()),
        "accepted_rows": len(accepted),
        "status": status
    }

    return accepted, summary, details, info


def main():

    # получаем идентификаторы исторических данных
    train = pd.read_csv(
        ROOT / "data/train_pr3.csv",
        usecols=["id"]
    )

    test = pd.read_csv(
        ROOT / "data/test_holdout_pr3.csv",
        usecols=["id"]
    )

    known_ids = set(train["id"]) | set(test["id"])

    files = sorted(INCOMING.glob("batch_*.csv"))

    if not files:
        raise FileNotFoundError("Батчи не найдены")

    # создаем искусственно испорченный файл
    corrupted = pd.read_csv(files[0]).head(100).copy()
    corrupted = corrupted.reset_index(drop=True)

    corrupted.loc[0, "full_sq"] = -10

    corrupted.loc[1, "full_sq"] = 40
    corrupted.loc[1, "life_sq"] = 100

    corrupted.loc[2, "floor"] = 30
    corrupted.loc[2, "max_floor"] = 10

    corrupted.loc[3, "build_year"] = 1700
    corrupted.loc[4, "state"] = 99
    corrupted.loc[5, "price_doc"] = -500000
    corrupted.loc[6, "id"] = corrupted.loc[7, "id"]

    corrupted.to_csv(
        OUT / "corrupted_demo.csv",
        index=False
    )

    _, demo_summary, demo_details, demo_info = validate_batch(
        corrupted,
        known_ids,
        "corrupted_demo"
    )

    # проверяем обнаружение специально созданных ошибок
    expected = {
        "Q01": 0,
        "Q02": 1,
        "Q03": 2,
        "Q04": 3,
        "Q05": 4,
        "Q06": 5,
        "Q07": 6
    }

    print("\n=== Проверка искусственных ошибок ===")

    for rule, row_index in expected.items():

        detected = any(
            item["rule"] == rule
            and item["row_index"] == row_index
            for item in demo_details
        )

        print(rule, "PASS" if detected else "FAIL")

        assert detected, f"Ошибка {rule} не обнаружена"

    # проверяем реальные батчи
    all_summary = demo_summary.copy()
    all_details = demo_details.copy()
    batch_info = [demo_info]

    accepted_dir = OUT / "validated_batches"
    accepted_dir.mkdir(exist_ok=True)

    for path in files:

        df = pd.read_csv(path)

        accepted, summary, details, info = validate_batch(
            df,
            known_ids,
            path.stem
        )

        all_summary.extend(summary)
        all_details.extend(details)
        batch_info.append(info)

        accepted.to_csv(
            accepted_dir / path.name,
            index=False
        )

        # обновляем реестр принятых идентификаторов
        known_ids.update(accepted["id"])

    # сохраняем журналы и сводные таблицы
    pd.DataFrame(all_summary).to_csv(
        OUT / "quality_rules_summary.csv",
        index=False
    )

    pd.DataFrame(all_details).to_csv(
        OUT / "quality_violations_log.csv",
        index=False
    )

    result = pd.DataFrame(batch_info)

    result.to_csv(
        OUT / "quality_batches_summary.csv",
        index=False
    )

    print("\n=== Итоговая таблица ===")
    print(result.round(4).to_string(index=False))

    print("\nРезультаты сохранены в docs/pr4/")


if __name__ == "__main__":
    main()
