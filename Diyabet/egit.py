from pathlib import Path
import sys

kok = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(kok))
from deneyler import deney

if __name__ == "__main__":
    print(deney("diyabet", kok / "veri/diabetes_prediction_dataset.csv", batch=256,
                cikti=kok / "sonuclar").to_string(index=False))
