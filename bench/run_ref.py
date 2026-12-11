"""Run upstream experiments/compare_training.py unmodified (argv passed through)."""
import runpy, sys
repo = sys.argv[1]
sys.path.insert(0, repo)
sys.argv = ["compare_training.py"] + sys.argv[2:]
runpy.run_module("experiments.compare_training", run_name="__main__")
