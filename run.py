"""Run TRACE from a source checkout."""
from pathlib import Path
import sys
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env", override=False)

from trace_rag.runner import main

if __name__ == "__main__":
    main()
