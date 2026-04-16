import subprocess
import sys
from pathlib import Path


def build():
    root = Path(__file__).parent
    main_script = root / "demo.py"

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm",
        "--onedir",
        "--name", "saransk",
        "--add-data", f"{root / 'config.yaml'};.",
        "--add-data", f"{root / 'agents'};agents",
        "--add-data", f"{root / 'shared'};shared",
        "--hidden-import", "sklearn.ensemble",
        "--hidden-import", "sklearn.tree",
        "--hidden-import", "sklearn.neighbors",
        "--hidden-import", "sklearn.cluster",
        "--hidden-import", "sklearn.feature_extraction.text",
        "--hidden-import", "sklearn.manifold",
        "--hidden-import", "sklearn.model_selection",
        "--hidden-import", "sklearn.metrics",
        "--hidden-import", "sklearn.preprocessing",
        "--hidden-import", "xgboost",
        "--hidden-import", "catboost",
        "--hidden-import", "scipy.stats",
        "--hidden-import", "pandas",
        "--hidden-import", "numpy",
        "--hidden-import", "yaml",
        "--hidden-import", "pydantic",
        "--collect-submodules", "sklearn",
        "--collect-submodules", "xgboost",
        "--collect-submodules", "catboost",
        str(main_script),
    ]

    print("Запуск PyInstaller...")
    print(" ".join(cmd))
    result = subprocess.run(cmd, cwd=str(root))
    if result.returncode == 0:
        print("\nСборка завершена: dist/saransk/")
        print("Запуск: dist\\saransk\\saransk.exe")
    else:
        print(f"\nОшибка сборки (код {result.returncode})")
        sys.exit(result.returncode)


if __name__ == "__main__":
    build()
