"""Central paths and constants shared by training and serving."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "SeoulBikeData.csv"

# MODEL_DIR can be overridden, e.g. to serve a model restored from the artifact bucket.
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "models"))
MODEL_PATH = MODEL_DIR / "model.onnx"
MODEL_CARD_PATH = MODEL_DIR / "model_card.json"

REPORTS_DIR = BASE_DIR / "reports"

RANDOM_STATE = 42

# Rolling-origin backtest: forecast each of the last N weeks with a model
# trained only on the data before that week.
BACKTEST_WEEKS = 12
