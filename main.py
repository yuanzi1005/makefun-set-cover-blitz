"""Set Cover Blitz: minimum subsets, least CPU.

Reads T exact set-cover instances from stdin (each: U M, then
M lines of k followed by k element indices) and prints, one
per line, the smallest number of subsets covering {0..U-1},
or -1 if their union misses an element.

The solver is a bitmask branch and bound tuned for small,
dense instances: dominated subsets are removed once at the
root, several greedy tie-breaks seed the upper bound, search
branches on the uncovered element with the fewest covering
subsets, a top-k gain bound prunes, and visited uncovered
masks are memoised by depth.
"""

import sys

sys.setrecursionlimit(10000)


def greedy_cover(masks, full, variant):
    """Greedy cover count; variant flips the tie-break rule."""
    uncovered = full
    chosen = 0
    while uncovered:
        pick = 0
        pick_key = None
        for mask in masks:
            gain = (mask & uncovered).bit_count()
            if not gain:
                continue
            size = mask.bit_count()
            if variant == 0:
                key = (gain, size)
            elif variant == 1:
                key = (gain, -size)
            else:
                key = (gain * gain * 64 // size, gain)
            if pick_key is None or key > pick_key:
                pick_key = key
                pick = mask
        uncovered &= ~pick
        chosen += 1
    return chosen


def minimum_cover(universe, raw_masks):
    full = (1 << universe) - 1
    union = 0
    for mask in raw_masks:
        union |= mask
    if union != full:
        return -1
    if not full:
        return 0

    # Keep only maximal subsets: a true subset of another can
    # never belong to a strictly better cover.
    ordered = sorted(set(raw_masks) - {0},
                     key=lambda m: -m.bit_count())
    masks = []
    for mask in ordered:
        if not any(mask | kept == kept for kept in masks):
            masks.append(mask)

    covering = [[] for _ in range(universe)]
    for index, mask in enumerate(masks):
        bits = mask
        while bits:
            low = bits & -bits
            covering[low.bit_length() - 1].append(index)
            bits ^= low

    best = min(greedy_cover(masks, full, v) for v in range(3))
    visited = {}

    def search(uncovered, depth):
        nonlocal best
        if not uncovered:
            best = min(best, depth)
            return
        if visited.get(uncovered, 1 << 30) <= depth:
            return
        visited[uncovered] = depth

        remaining = uncovered.bit_count()
        gains = sorted(
            ((mask & uncovered).bit_count() for mask in masks),
            reverse=True,
        )
        gains = [gain for gain in gains if gain]
        # Top-k bound: even the k largest gains must reach the
        # uncovered count, so k lower-bounds subsets still due.
        reached = 0
        lower = 0
        for gain in gains:
            reached += gain
            lower += 1
            if reached >= remaining:
                break
        if depth + lower >= best:
            return

        # MRV branching: fewest covering subsets first, and a
        # single option means that subset is forced.
        branch = None
        bits = uncovered
        while bits:
            low = bits & -bits
            options = covering[low.bit_length() - 1]
            if branch is None or len(options) < len(branch):
                branch = options
                if len(options) == 1:
                    break
            bits ^= low

        seen_parts = set()
        candidates = []
        for index in branch:
            part = masks[index] & uncovered
            if part not in seen_parts:
                seen_parts.add(part)
                candidates.append((part.bit_count(), masks[index]))
        # Widest new coverage first, so incumbents tighten fast.
        candidates.sort(reverse=True)
        for _, mask in candidates:
            search(uncovered & ~mask, depth + 1)

    search(full, 0)
    return best


def main():
    numbers = list(map(int, sys.stdin.buffer.read().split()))
    if not numbers:
        return
    cursor = 1
    answers = []
    for _ in range(numbers[0]):
        if cursor >= len(numbers):
            break
        universe, count = numbers[cursor], numbers[cursor + 1]
        cursor += 2
        masks = []
        for _ in range(count):
            size = numbers[cursor]
            cursor += 1
            mask = 0
            for element in numbers[cursor:cursor + size]:
                mask |= 1 << element
            cursor += size
            masks.append(mask)
        answers.append(str(minimum_cover(universe, masks)))
    sys.stdout.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
