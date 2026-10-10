"""Reader / writer for the Event Stream (.es) v2 binary format.

The VL dataset used by ETTCM ships as `.es` files (neuromorphic-paris format).

File layout
-----------
bytes 0-11  : ASCII "Event Stream"
bytes 12-14 : version major, minor, patch  (we support major == 2)
byte  15    : stream type  (1 = DVS, 2 = ATIS)
bytes 16-19 : width (uint16 LE), height (uint16 LE)
bytes 20-   : event bytes, decoded by a small state machine.

DVS event = 5 bytes:  [t(7 bits) | polarity(1 bit)] [x lo] [x hi] [y lo] [y hi]
  0xFF in the idle state = overflow  -> t += 127 us
  0xFE in the idle state = reset     -> ignored
ATIS event = 5 bytes: [t(6 bits) | polarity | is_tc] [x lo] [x hi] [y lo] [y hi]
  0b111111nn in the idle state = overflow -> t += 63 * nn  (nn == 0 is a reset)
`t` is always the time *delta* since the previous event, in microseconds.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

MAGIC = b"Event Stream"
TYPE_DVS = 1
TYPE_ATIS = 2


@dataclass
class Events:
    """Structure-of-arrays event container (sorted by time)."""

    t: np.ndarray  # int64, microseconds
    x: np.ndarray  # int32
    y: np.ndarray  # int32
    p: np.ndarray  # uint8, 1 = brightness increase (ON), 0 = decrease (OFF)
    width: int
    height: int

    def __len__(self):
        return self.t.shape[0]

    def slice(self, start, stop):
        return Events(self.t[start:stop], self.x[start:stop], self.y[start:stop],
                      self.p[start:stop], self.width, self.height)


@njit(cache=True)
def _decode_dvs(data, start):
    n_max = (data.shape[0] - start) // 5 + 1
    t_out = np.empty(n_max, np.int64)
    x_out = np.empty(n_max, np.int32)
    y_out = np.empty(n_max, np.int32)
    p_out = np.empty(n_max, np.uint8)
    n = 0
    t = np.int64(0)
    i = start
    end = data.shape[0]
    while i < end:
        b = data[i]
        if b == 0xFF:          # overflow
            t += 127
            i += 1
        elif b == 0xFE:        # reset byte
            i += 1
        else:
            if i + 4 >= end:   # truncated last event
                break
            t += b >> 1
            t_out[n] = t
            p_out[n] = b & 1
            x_out[n] = data[i + 1] | (np.int32(data[i + 2]) << 8)
            y_out[n] = data[i + 3] | (np.int32(data[i + 4]) << 8)
            n += 1
            i += 5
    return t_out[:n], x_out[:n], y_out[:n], p_out[:n]


@njit(cache=True)
def _decode_atis(data, start):
    """Decode ATIS stream, keeping only DVS (change-detection) events."""
    n_max = (data.shape[0] - start) // 5 + 1
    t_out = np.empty(n_max, np.int64)
    x_out = np.empty(n_max, np.int32)
    y_out = np.empty(n_max, np.int32)
    p_out = np.empty(n_max, np.uint8)
    n = 0
    t = np.int64(0)
    i = start
    end = data.shape[0]
    while i < end:
        b = data[i]
        if (b & 0xFC) == 0xFC:  # overflow (or reset when low bits == 0)
            t += 63 * (b & 0x03)
            i += 1
        else:
            if i + 4 >= end:
                break
            t += b >> 2
            is_tc = b & 1
            if is_tc == 0:
                t_out[n] = t
                p_out[n] = (b >> 1) & 1
                x_out[n] = data[i + 1] | (np.int32(data[i + 2]) << 8)
                y_out[n] = data[i + 3] | (np.int32(data[i + 4]) << 8)
                n += 1
            i += 5
    return t_out[:n], x_out[:n], y_out[:n], p_out[:n]


def read_es(path):
    """Read a DVS or ATIS `.es` file into an `Events` container."""
    data = np.fromfile(path, dtype=np.uint8)
    if data[:12].tobytes() != MAGIC:
        raise ValueError(f"{path}: not an Event Stream file")
    major = int(data[12])
    if major != 2:
        raise ValueError(f"{path}: Event Stream v{major} not supported (need v2)")
    stream_type = int(data[15])
    width = int(data[16]) | (int(data[17]) << 8)
    height = int(data[18]) | (int(data[19]) << 8)
    if stream_type == TYPE_DVS:
        t, x, y, p = _decode_dvs(data, 20)
    elif stream_type == TYPE_ATIS:
        t, x, y, p = _decode_atis(data, 20)
    else:
        raise ValueError(f"{path}: stream type {stream_type} not supported")
    return Events(t, x, y, p, width, height)


@njit(cache=True)
def _encode_dvs(t, x, y, p, out):
    k = 0
    t_prev = np.int64(0)
    for i in range(t.shape[0]):
        dt = t[i] - t_prev
        while dt >= 127:
            out[k] = 0xFF
            k += 1
            dt -= 127
        out[k] = (dt << 1) | (p[i] & 1)
        out[k + 1] = x[i] & 0xFF
        out[k + 2] = (x[i] >> 8) & 0xFF
        out[k + 3] = y[i] & 0xFF
        out[k + 4] = (y[i] >> 8) & 0xFF
        k += 5
        t_prev = t[i]
    return k


def write_es(path, events):
    """Write a DVS `.es` file (used for synthetic data and tests)."""
    t = np.asarray(events.t, np.int64)
    if t.size and (np.any(np.diff(t) < 0) or t[0] < 0):
        raise ValueError("timestamps must be non-negative and sorted")
    n_overflow = int(np.sum(np.diff(np.concatenate(([0], t))) // 127)) if t.size else 0
    out = np.empty(5 * t.size + n_overflow + 1, np.uint8)
    k = _encode_dvs(t, np.asarray(events.x, np.int64), np.asarray(events.y, np.int64),
                    np.asarray(events.p, np.int64), out)
    header = bytearray(MAGIC) + bytes([2, 0, 0, TYPE_DVS])
    header += int(events.width).to_bytes(2, "little") + int(events.height).to_bytes(2, "little")
    with open(path, "wb") as f:
        f.write(header)
        f.write(out[:k].tobytes())
