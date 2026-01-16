from pathlib import Path



ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "whoop_fitness_dataset_100k.csv"

OUT_DIR = ROOT / "outputs"

FIG_DIR = OUT_DIR / "figures"

MODEL_DIR = OUT_DIR / "models"



FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

