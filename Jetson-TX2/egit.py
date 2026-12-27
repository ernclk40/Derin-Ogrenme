from pathlib import Path
import sys

kok = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(kok))
from deneyler import deney

if __name__ == "__main__":
    print(deney("jetson", kok / "veri/imdb.csv", batch=8,
                cikti=kok / "sonuclar").to_string(index=False))
