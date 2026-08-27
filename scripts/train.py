"""CLI script to train the model."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model.trainer import train_model
from src.model.evaluator import evaluate_model

if __name__ == "__main__":
    print("=" * 60)
    print("  AI Payment Risk Analyzer — Training Pipeline")
    print("=" * 60)
    success = train_model()
    if success:
        print("\n" + "=" * 60)
        print("  Generating detailed evaluation metrics...")
        print("=" * 60)
        evaluate_model()
        print("\n🎉 All done! Model is ready.")
    else:
        print("\n❌ Training failed. Check errors above.")
