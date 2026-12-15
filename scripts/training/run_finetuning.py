"""Punto de entrada CLI para el sistema de ajuste fino supervisado."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.training.finetuning import main


if __name__ == "__main__":
    main()
