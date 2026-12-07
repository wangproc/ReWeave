# DSEC data import

Dataset sources: [DSEC](https://dsec.ifi.uzh.ch/) and
[DSEC-Detection](https://github.com/uzh-rpg/dsec-det).
The dataset metadata and official split are in `configs/dsec/`.

Install the event-file readers:

```bash
pip install h5py hdf5plugin
```

Import a downloaded sequence using its left-image archive, left-event archive,
image timestamps, and DSEC-Detection annotation file:

```bash
python tools/import_dsec_data.py \
  --image-archive /path/to/test_left_images_distorted.zip \
  --event-archive /path/to/thun_01_a_events_left.zip \
  --timestamp-file /path/to/thun_01_a_image_timestamps.txt \
  --annotations /path/to/thun_01_a/object_detections/left/tracks.npy \
  --sequence thun_01_a \
  --output-root datasets/DSEC
```

`--annotations` is optional. When the image archive contains the sequence's
`images/timestamps.txt`, the importer reads it directly.

The imported sequence contains `images/left/distorted/`,
`images/timestamps.txt`, `events/left/events.h5`, `seqinfo.ini`, and the supplied
`object_detections/left/tracks.npy`.

`tools/dsec_io.py` provides image-clock validation, time-window reads from the
official event HDF5 format, and structured annotation loading.
