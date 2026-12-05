"""Train HMCFormer using BasicSR options from this repository."""
from pathlib import Path

from basicsr.train import train_pipeline
import hmcformer_main_arch  # Register HMCFormer with BasicSR before model construction.


if __name__ == "__main__":
    train_pipeline(str(Path(__file__).resolve().parents[1]))
