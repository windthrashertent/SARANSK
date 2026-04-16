import argparse
import json

from shared.config import get_config
from shared import database as db
from agents.agent_loader.pipeline import process_url, process_local_file, process_local_dir
from agents.agent_loader.moderator import init_default_requirements


def main():
    parser = argparse.ArgumentParser(
        description="Agent Loader — загрузка и модерация учебных материалов",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_url = sub.add_parser("url", help="Загрузить материал по URL")
    p_url.add_argument("url", help="URL файла")
    p_url.add_argument("--subject", default="", help="Подсказка дисциплины")
    p_url.add_argument("--topic", default="", help="Подсказка темы")

    p_file = sub.add_parser("file", help="Обработать локальный файл")
    p_file.add_argument("path", help="Путь к файлу")
    p_file.add_argument("--subject", default="", help="Подсказка дисциплины")
    p_file.add_argument("--topic", default="", help="Подсказка темы")

    p_dir = sub.add_parser("dir", help="Обработать все файлы в директории")
    p_dir.add_argument("path", help="Путь к директории")
    p_dir.add_argument("--subject", default="", help="Подсказка дисциплины")

    sub.add_parser("list", help="Список всех материалов в БД")

    args = parser.parse_args()
    cfg = get_config()
    db.init_db(cfg.database.abs_path)
    init_default_requirements()

    if args.command == "url":
        result = process_url(args.url, args.subject, args.topic)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))

    elif args.command == "file":
        result = process_local_file(args.path, args.subject, args.topic)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))

    elif args.command == "dir":
        results = process_local_dir(args.path, args.subject)
        print(json.dumps(results, ensure_ascii=False, indent=2, default=str))

    elif args.command == "list":
        materials = db.get_all_materials()
        for m in materials:
            print(f"[{m['id']}] {m['subject']} / {m['topic']} — {m['moderation_verdict']}")
        if not materials:
            print("БД пуста. Загрузите материалы через url/file/dir.")


if __name__ == "__main__":
    main()
