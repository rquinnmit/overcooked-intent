import sys

sys.path.insert(0, "experiments")
from multiprocessing import Pool

from value_of_inference import score

if __name__ == "__main__":
    jobs = [
        (5.0, rho, f, 300_000, 1000)
        for rho in (0.02, 0.1)
        for f in ("learned oracle", "belief-level", "plan-blind")
    ]
    with Pool(6) as p:
        for row in p.starmap(score, jobs):
            print(row, flush=True)
