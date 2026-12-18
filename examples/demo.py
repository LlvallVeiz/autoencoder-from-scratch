"""Full demo: train denoising AE, evaluate, write assets/preview.png."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from autoencoder.cli import main

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.exit(main(["demo", "--preview", str(root / "assets" / "preview.png")]))
