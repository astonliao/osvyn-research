"""Resume verified ranges on transient archive errors. Never retry an integrity failure."""
import sys
import time
from pathlib import Path
import json
import re
import source


def with_backoff(read, pause=time.sleep):
    for delay in (90, 180, 300, None):
        try:
            return read()
        except OSError as exc:
            if delay is None or not re.fullmatch(
                r"Retrieval failed at \d+, curl (?:6|7|18|22|28|52|55|56)\. Retry later with same cache\.",
                str(exc)):
                raise
            print(f"Public range unavailable. Waiting {delay} seconds.", file=sys.stderr, flush=True)
            pause(delay)


def prepare(cache):
    expected = json.loads((source.ROOT/"source.json").read_text())
    report, _ = with_backoff(lambda: source.collect(cache))
    if report != expected:
        raise ValueError("source changed")
    print("Confirmed input directory and", report["members"], "selected member digests.")


def finish(cache, models, out):
    import native
    import pipeline
    expected = pipeline.read(source.ROOT/"reference.json")
    for phase in ("development", "test"):
        if pipeline.read(models/(phase+".json")) != expected[phase]:
            raise ValueError("earlier results differ")
    if pipeline.weights_lock(models) != pipeline.read(models/"lock.json"):
        raise ValueError("stored models changed")
    result = with_backoff(lambda: native.run(cache, models))
    if result != pipeline.read(source.ROOT/"native.json"):
        raise ValueError("native-resolution comparison changed")
    pipeline.write(out, result)
    print("Full-resolution reconstruction matches.")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        prepare(Path(sys.argv[1]))
    elif len(sys.argv) == 4 and sys.argv[1] == "--native":
        folder = Path(sys.argv[2])
        finish(Path(sys.argv[3]), folder/"models", folder/"native-retry.json")
    else:
        raise SystemExit("prefetch.py CACHE or prefetch.py --native RUN CACHE")
