"""Download optional Qwen Q4_K_M model into the Hugging Face cache."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from local_qwen import download_model  # noqa: E402

if __name__ == "__main__":
    print(f"Qwen model is ready at: {download_model()}")
