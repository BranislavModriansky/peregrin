from pathlib import Path
import sys

lib = Path(__file__).resolve().parents[1] / "lib"
sys.path[:0] = [str(lib), str(lib / "peregrin")]

from peregrin import load_data, make_tree
from peregrin.data import load_exemplary, exemplary_metadata


data = load_exemplary('b_cells')


