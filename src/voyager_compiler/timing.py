"""Wall-clock time of the compiler's stages.

``timed(name)`` times the stage run in its block and prints
``[time] <path>: <seconds> s`` when the stage ends. The path joins the
names of the stages running at that moment, outermost first, so a stage
inside another reads as ``compile prefill/fusion``. Every compile prints
these lines, so a run's log shows where its time went.

``tallied(category, key)`` adds a block's seconds to ``key``'s total in
``category`` (each kernel's tile searches, say) and ``print_tally`` prints
the costliest keys as ``[time] <category> <key>: <seconds> s in <n>
calls`` lines. A single call slower than ``SLOW_CALL_SECONDS`` is also
printed when it ends.
"""

import collections
import contextlib
import time

# A tallied call at least this slow gets a line of its own.
SLOW_CALL_SECONDS = 10.0

# The names of the stages running now, outermost first.
_running = []

# Category -> key -> [calls, seconds].
_tallies = collections.defaultdict(
    lambda: collections.defaultdict(lambda: [0, 0.0])
)


@contextlib.contextmanager
def timed(name):
    """Times the stage ``name`` run in this block and prints its seconds.

    Args:
        name: The stage's name, as the ``[time]`` line shows it.
    """
    _running.append(name)
    path = "/".join(_running)
    start = time.perf_counter()
    try:
        yield
    finally:
        _running.pop()
        seconds = time.perf_counter() - start
        print(f"[time] {path}: {seconds:.1f} s", flush=True)


@contextlib.contextmanager
def tallied(category, key):
    """Adds the block's seconds to ``key``'s total in ``category``.

    Args:
        category: What is tallied, as ``print_tally`` names it.
        key: What the block works on, such as a kernel's name.
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        seconds = time.perf_counter() - start
        tally = _tallies[category][key]
        tally[0] += 1
        tally[1] += seconds
        if seconds >= SLOW_CALL_SECONDS:
            print(f"[time] slow {category} {key}: {seconds:.1f} s", flush=True)


def print_tally(category, top=20):
    """Prints ``category``'s ``top`` costliest keys and its total, then
    clears it.

    Args:
        category: The category ``tallied`` filled.
        top: How many keys to print.
    """
    tallies = _tallies.pop(category, {})
    if not tallies:
        return
    total = sum(seconds for _, seconds in tallies.values())
    calls = sum(n for n, _ in tallies.values())
    print(
        f"[time] {category}: {total:.1f} s in {calls} calls over "
        f"{len(tallies)} keys",
        flush=True,
    )
    ranked = sorted(tallies.items(), key=lambda item: -item[1][1])
    for key, (n, seconds) in ranked[:top]:
        print(f"[time] {category} {key}: {seconds:.1f} s in {n} calls")
