"""Runs the experiments of the paper: the full model (phact) and its six ablations at GEO and PIR, with three seeds
each (42 runs).

Each run pre-trains the network on the PVGIS source, then trains and tests the cases k = 0..12 months of plant
data, and writes its results to results/<PLANT>/seed<n>/<variant>/. A run is done when its run_<variant>.json
exists. Runs that are done are skipped, so the script can be stopped and started again.

Usage (from the repository root, after data_collection/ has written data/processed/):
    python run_experiments.py                                      # all 42 runs, 2 at a time
    python run_experiments.py --plants GEO --variants phact --seeds 0
    python run_experiments.py --epochs 1 --results results/_smoke  # quick check of the pipeline
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from phact import experiment as ex  # noqa: E402


def result_dir(results: Path, plant: str, seed: int) -> Path:
    return results / plant / f"seed{seed}"


def done(results: Path, plant: str, variant: str, seed: int) -> bool:
    return (result_dir(results, plant, seed) / variant / f"run_{variant}.json").exists()


def run_one(results: Path, plant: str, variant: str, seed: int, epochs: int, data_dir: Path, cache_dir: Path):
    from phact.data import load_site
    cfg = ex.make_config(plant, variant, epochs=epochs, seed=seed)
    site = load_site(data_dir, plant)
    prep = ex.prepare(site, cfg, cache_dir)
    print(f"{plant} {variant} seed {seed}: mounting {prep.source.inputs.get('mounting_system')}", flush=True)
    res = ex.run(prep, log=lambda m: print(m, flush=True))
    met = res["metrics"]
    tr = met[met.model == "Transfer"].set_index("months")["RMSE_pu_daytime"]
    print(f"RMSE Transfer 0 m {tr[0]:.4f}, 12 m {tr[12]:.4f}", flush=True)
    ex.save(prep, res, result_dir(results, plant, seed))


def queue(plants, variants, seeds):
    """In the order of `plants` (GEO first by default: it is faster); at each plant, seed by seed, all variants."""
    out = []
    for p in plants:
        for s in seeds:
            for v in ex.VARIANTS[p]:
                if not variants or v in variants:
                    out.append((p, v, s))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plants", nargs="*", default=["GEO", "PIR"], choices=list(ex.VARIANTS))
    ap.add_argument("--variants", nargs="*", help="default: all seven (" + ", ".join(ex.VARIANTS["GEO"]) + ")")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--processes", type=int, default=2, help="runs at the same time (default 2)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--data-dir", default=str(ex.DATA_DIR), help="output of data_collection/ (default data/processed)")
    ap.add_argument("--pvgis-cache", default=str(ex.CACHE_DIR), help="PVGIS responses (default data/pvgis_cache)")
    ap.add_argument("--_one", nargs=3, help=argparse.SUPPRESS)
    a = ap.parse_args()
    results = Path(a.results).resolve()
    data_dir, cache_dir = Path(a.data_dir).resolve(), Path(a.pvgis_cache).resolve()
    if a._one:
        run_one(results, a._one[0], a._one[1], int(a._one[2]), a.epochs, data_dir, cache_dir)
        return
    unknown = sorted(set(a.variants or []) - set(ex.VARIANTS["GEO"]))
    if unknown:
        ap.error(f"unknown variants: {', '.join(unknown)}")

    jobs = queue(a.plants, a.variants, a.seeds)
    pending = [j for j in jobs if not done(results, *j)]
    print(f"{len(jobs)} runs; {len(jobs) - len(pending)} done; {len(pending)} in the queue "
          f"({a.processes} at a time, {a.epochs} epochs) -> {results}", flush=True)
    running, t_start = {}, time.time()
    while pending or running:
        while pending and len(running) < a.processes:
            p_, v, s = j = pending.pop(0)
            (results / p_ / "logs").mkdir(parents=True, exist_ok=True)
            log = open(results / p_ / "logs" / f"{v}_seed{s}.log", "a", encoding="utf-8")
            p = subprocess.Popen([sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()),
                                  "--_one", p_, v, str(s), "--epochs", str(a.epochs), "--results", str(results),
                                  "--data-dir", str(data_dir), "--pvgis-cache", str(cache_dir)],
                                 stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO))
            running[j] = (p, log, time.time())
            print(f"{time.strftime('%d/%m %H:%M')} {p_} {v} seed {s}: started", flush=True)
        time.sleep(15)
        for j, (p, log, t0) in list(running.items()):
            if p.poll() is not None:
                log.close()
                del running[j]
                # on Windows the process sometimes exits with 0xC0000409 when CUDA shuts down, with everything
                # already written: the run file decides
                status = "ok" if done(results, *j) else f"FAILED (exit code {p.returncode}; see the log)"
                print(f"{time.strftime('%d/%m %H:%M')} {j[0]} {j[1]} seed {j[2]}: {status} in "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
    failed = [j for j in jobs if not done(results, *j)]
    print(f"finished in {(time.time() - t_start) / 60:.1f} min. Failures: {failed if failed else 'none'}", flush=True)


if __name__ == "__main__":
    main()
