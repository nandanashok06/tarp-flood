"""One command for the whole pipeline.
python run_all.py        -> fake data
python run_all.py real   -> real data
"""
import subprocess
import sys

STEPS = {
    "fake": ["src/data/make_fake_data.py"],
    "real": ["src/data/load_real.py",
             "src/data/split_events.py",   # must run after the loader
             "src/data/build_graph.py"],
}
# B and C add their scripts here when ready
LATER = []

mode = sys.argv[1] if len(sys.argv) > 1 else "fake"
for script in STEPS[mode] + LATER:
    print("\n===", script, "===", flush=True)
    subprocess.run([sys.executable, script], check=True)
print("\nALL DONE")
