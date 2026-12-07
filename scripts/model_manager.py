import argparse
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime

import joblib


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DOCS = ROOT / "docs" / "pr5"

CURRENT = MODELS / "current.json"
HISTORY = DOCS / "model_history.jsonl"


# читаем json-файл
def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


# безопасно обновляем указатель активной модели
def write_current(data):

    temporary = CURRENT.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=4
        ),
        encoding="utf-8"
    )

    temporary.replace(CURRENT)


# проверяем наличие и целостность модели
def validate_version(version):

    if not re.fullmatch(r"v[1-9]\d*", version):
        raise ValueError("некорректный номер версии")

    model_path = MODELS / f"model_{version}.joblib"
    metadata_path = MODELS / f"model_{version}.json"

    if not model_path.exists():
        raise FileNotFoundError(model_path)

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    metadata = read_json(metadata_path)

    expected_hash = metadata.get("model_sha256")

    if expected_hash:

        actual_hash = hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest()

        if actual_hash != expected_hash:
            raise ValueError(
                "контрольная сумма модели не совпадает"
            )

    # проверяем возможность загрузки пайплайна
    model = joblib.load(model_path)

    if not hasattr(model, "predict"):
        raise ValueError(
            "модель не поддерживает прогнозирование"
        )

    return metadata


# сохраняем историю переключений
def log_event(action, old_version, new_version, reason):

    DOCS.mkdir(parents=True, exist_ok=True)

    event = {
        "timestamp": datetime.now().isoformat(),
        "action": action,
        "old_version": old_version,
        "new_version": new_version,
        "reason": reason
    }

    with HISTORY.open(
        "a", encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(
                event,
                ensure_ascii=False
            ) + "\n"
        )


# выводим состояние реестра моделей
def show_status():

    current = read_json(CURRENT)

    print("=== реестр моделей ===")
    print("активная версия:", current["version"])

    print(
        "предыдущая версия:",
        current.get("previous_version", "не указана")
    )

    print("\nдоступные версии:")

    for path in sorted(
        MODELS.glob("model_v*.json")
    ):

        version = path.stem.replace("model_", "")
        metadata = read_json(path)

        status = (
            "ACTIVE"
            if version == current["version"]
            else metadata.get("decision", "AVAILABLE")
        )

        print(f"{version}: {status}")

    print("\nактивный файл:", current["model_file"])


# переключаем активную версию
def switch_version(version, action, reason):

    current = read_json(CURRENT)
    old_version = current["version"]

    if version == old_version:
        print("указанная версия уже активна")
        return

    validate_version(version)

    new_current = {
        "version": version,
        "model_file": f"model_{version}.joblib",
        "metadata_file": f"model_{version}.json",
        "previous_version": old_version,
        "activated_at": datetime.now().isoformat()
    }

    write_current(new_current)

    log_event(
        action,
        old_version,
        version,
        reason
    )

    print("операция:", action)
    print("предыдущая модель:", old_version)
    print("активная модель:", version)
    print("причина:", reason)
    print("файлы предыдущей модели сохранены")


# активируем модель после проверки критериев
def activate(version):

    metadata = validate_version(version)

    if metadata.get("approved") is not True:
        raise ValueError(
            "активация запрещена: "
            "модель не прошла критерии приемки"
        )

    if not metadata.get("acceptance_checks"):
        raise ValueError(
            "отсутствуют результаты проверки критериев"
        )

    if not all(metadata["acceptance_checks"].values()):
        raise ValueError(
            "не все критерии приемки выполнены"
        )

    if not metadata.get("relative_checks"):
        raise ValueError(
            "отсутствует сравнение моделей"
        )

    if not all(metadata["relative_checks"].values()):
        raise ValueError(
            "новая модель не превосходит предыдущую"
        )

    switch_version(
        version,
        "ACTIVATE",
        "модель прошла критерии приемки"
    )


# возвращаем предыдущую версию
def rollback(reason):

    current = read_json(CURRENT)

    previous = current.get("previous_version")

    if not previous:
        raise ValueError(
            "предыдущая версия не указана"
        )

    switch_version(
        previous,
        "ROLLBACK",
        reason
    )


# обрабатываем команды пользователя
def main():

    parser = argparse.ArgumentParser(
        description="управление версиями моделей"
    )

    commands = parser.add_subparsers(
        dest="command",
        required=True
    )

    commands.add_parser("status")

    activate_parser = commands.add_parser(
        "activate"
    )

    activate_parser.add_argument("version")

    rollback_parser = commands.add_parser(
        "rollback"
    )

    rollback_parser.add_argument(
        "--reason",
        required=True
    )

    args = parser.parse_args()

    if args.command == "status":
        show_status()

    elif args.command == "activate":
        activate(args.version)

    elif args.command == "rollback":
        rollback(args.reason)


if __name__ == "__main__":
    main()
