"""Read DSEC images, HDF5 event intervals, and DSEC-Detection annotations."""
from pathlib import Path
import numpy as np


class EventWindow:
    def __init__(self, path):
        import h5py
        try:
            import hdf5plugin  # Register the official DSEC compression filters.
        except ImportError:
            pass
        self.file = h5py.File(path, 'r')
        self.events = self.file['events']
        self.offset = int(self.file['t_offset'][()]) if 't_offset' in self.file else 0
        self.ms = self.file['ms_to_idx'][:].astype(np.int64)
        self.count = len(self.events['t'])

    def read(self, start_us, end_us):
        """Read [start_us, end_us); returned t uses the HDF5-relative clock."""
        start, end = int(start_us) - self.offset, int(end_us) - self.offset
        if end <= start:
            raise ValueError('Non-positive event interval')
        lo_ms = max(start // 1000, 0)
        hi_ms = max((end + 999) // 1000, 0)
        lo = int(self.ms[lo_ms]) if lo_ms < len(self.ms) else self.count
        hi = int(self.ms[hi_ms]) if hi_ms < len(self.ms) else self.count
        t = self.events['t'][lo:hi].astype(np.int64)
        a, b = np.searchsorted(t, [start, end], side='left')
        return tuple(self.events[k][lo + int(a):lo + int(b)]
                     for k in ['x', 'y', 'p']) + (t[a:b],)

    def close(self):
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def image_clock(sequence):
    sequence = Path(sequence)
    timestamps = np.loadtxt(sequence / 'images/timestamps.txt', dtype=np.int64, ndmin=1)
    images = sorted((sequence / 'images/left/distorted').glob('*.png'))
    if len(images) != len(timestamps) or not images or np.any(np.diff(timestamps) <= 0):
        raise ValueError(f'Image clock mismatch: {sequence}')
    if [int(path.stem) for path in images] != list(range(len(timestamps))):
        raise ValueError('Image indices are not the full contiguous sequence')
    return images, timestamps


def load_annotations(path):
    """Load the official structured NPY annotations, preserving all fields."""
    values = np.load(path, allow_pickle=False)
    required = {'t', 'x', 'y', 'w', 'h', 'class_id', 'track_id'}
    if not required.issubset(values.dtype.names or ()):
        raise ValueError('Unexpected DSEC-Detection annotation schema')
    return values
