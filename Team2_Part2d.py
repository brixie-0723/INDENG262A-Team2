"""Part II(d), Track C. Run alongside the original team scripts.

python Team2_Part2d.py                   # both families, all 18 instances
python Team2_Part2d.py --representative  # the two instances in the report
"""
import argparse

from Team2_Part2 import subgradient_method
from Team2_Part2_Submission import capped_dual_optimum, run_d, track_c_start_comparison


def run_instance(fam, seed, ratio):
    """Run the shared comparison with the original Part 2 subgradient routine."""
    return track_c_start_comparison(fam, seed, ratio, subgradient_method)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representative", action="store_true", help="only S/201/2 and L/203/8")
    run_d(parser.parse_args(), evaluate=run_instance)


if __name__ == "__main__":
    main()
