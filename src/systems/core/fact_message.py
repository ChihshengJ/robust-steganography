"""The message layer of the stated/silent scheme: one bit per fact.

The sender and receiver share a key k. For each entry (one base story) the
sender appends a keyed checksum of c bits to the k-bit message and masks the
result with a keystream, so the bits that decide which facts the story states
are uniform whatever the message is:

    target = (message || checksum(message)) XOR keystream        (1 = stated)

The receiver reads every fact, unmasks, and checks the checksum. If it fails, it
retries with a few reads flipped, the reads D was least sure of first, and takes
the first candidate whose checksum holds. A wrong candidate passes by chance
with probability 2^-c, so the number of retries the checksum can afford grows
with c.

Both the checksum and the keystream are HMAC-SHA256 under the shared key, with
the entry id and a label in the input so no two uses share an output.
"""

from __future__ import annotations

import hashlib
import hmac
from itertools import combinations
from math import comb


def _prf_bits(key: bytes, label: str, entry: str, data: bytes, n: int) -> list[int]:
    out: list[int] = []
    counter = 0
    while len(out) < n:
        block = hmac.new(key, f"{label}|{entry}|{counter}|".encode() + data, hashlib.sha256).digest()
        out += [byte >> i & 1 for byte in block for i in range(7, -1, -1)]
        counter += 1
    return out[:n]


def keystream(key: bytes, entry: str, n: int) -> list[int]:
    """n mask bits for one entry."""
    return _prf_bits(key, "stream", entry, b"", n)


def checksum(key: bytes, entry: str, message: list[int], c: int) -> list[int]:
    """The c-bit keyed checksum of a message for one entry."""
    return _prf_bits(key, "checksum", entry, bytes(message), c) if c else []


def encode(key: bytes, entry: str, message: list[int], c: int) -> list[int]:
    """The status each fact must have, in fact order (1 = stated)."""
    payload = list(message) + checksum(key, entry, message, c)
    return [p ^ z for p, z in zip(payload, keystream(key, entry, len(payload)))]


def decode(
    key: bytes,
    entry: str,
    reads: list[int],
    c: int,
    order: list[int] | None = None,
    max_flips: int = 0,
) -> tuple[list[int] | None, tuple[int, ...]]:
    """The message, and the reads flipped to recover it; (None, ()) when no
    candidate's checksum holds.

    Candidates are tried with 0 flips, then 1, up to ``max_flips``, choosing
    flips among the read positions in ``order`` (all reads by default; pass
    them least sure first, or only the least sure few)."""
    n = len(reads)
    z = keystream(key, entry, n)
    positions = list(range(n)) if order is None else list(order)
    for w in range(max_flips + 1):
        for flips in combinations(positions, w):
            trial = list(reads)
            for j in flips:
                trial[j] ^= 1
            payload = [r ^ b for r, b in zip(trial, z)]
            message, tag = payload[: n - c], payload[n - c :]
            if c == 0 or tag == checksum(key, entry, message, c):
                return message, flips
    return None, ()


def candidates(window: int, max_flips: int) -> int:
    """How many candidates a decoder tries at most: the chance of accepting a
    wrong message is at most this times 2^-c."""
    return sum(comb(window, w) for w in range(max_flips + 1))
