#!/usr/bin/env python
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scenic.data.build_scenic_full_training_and_contrastive import main


if __name__ == "__main__":
    main()
