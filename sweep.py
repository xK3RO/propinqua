import sys

from cases import make_case
from compare import check_seed
from databases import read_command, report

if __name__ == "__main__":
    count, db = read_command(100)
    failed = matched = 0
    for seed in range(count):
        _, _, problems = check_seed(db, seed)
        matched += not problems
        failed += report(
            db, seed, make_case(seed), problems, lambda rule: check_seed(db, seed, rule)[2]
        )
    print(f"{matched} of {count} seeds matched, {failed} new mismatches")
    sys.exit(1 if failed else 0)
