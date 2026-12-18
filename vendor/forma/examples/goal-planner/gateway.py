"""Start the cross-engine goal planner."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rigid-stack"))
from coordination import main

if __name__ == "__main__":
    main(prefix="goal-planner-")
