"""
Download the eight Xiph.org CIF test sequences used in the benchmark (~330 MB) into dataset/.

    python scripts/download_dataset.py            # all eight sequences
    python scripts/download_dataset.py foreman bus

Source: Xiph.org Video Test Media [derf's collection], https://media.xiph.org/video/derf/
The sequences are not redistributed in this repository; see the Xiph.org page for their terms of use.
"""
import os
import sys
import urllib.request

BASE = "https://media.xiph.org/video/derf/y4m/"
SEQS = ["akiyo", "news", "hall_monitor", "container", "foreman", "coastguard", "bus", "mobile"]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("STEGO_DATASET", os.path.join(ROOT, "dataset"))


def download(name):
    fn = f"{name}_cif.y4m"
    dst = os.path.join(OUT, fn)
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"{fn}: already present, skipped")
        return
    tmp = dst + ".part"

    def hook(blocks, bs, total):
        if total > 0:
            done = min(100, blocks * bs * 100 // total)
            print(f"\r{fn}: {done:3d}% of {total / 1e6:.0f} MB", end="", flush=True)

    urllib.request.urlretrieve(BASE + fn, tmp, hook)
    os.replace(tmp, dst)
    print()


def main():
    names = sys.argv[1:] or SEQS
    unknown = [n for n in names if n not in SEQS]
    if unknown:
        sys.exit(f"unknown sequence(s): {unknown}; choose from {SEQS}")
    os.makedirs(OUT, exist_ok=True)
    for n in names:
        download(n)
    print("done ->", OUT)


if __name__ == "__main__":
    main()
