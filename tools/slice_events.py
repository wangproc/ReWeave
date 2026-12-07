#!/usr/bin/env python3
"""Slice raw events into windows between consecutive APS frames."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-frames", type=int)
    parser.add_argument("--backend", choices=("dv", "aedat", "text"), default="dv")
    parser.add_argument(
        "--frame-step",
        type=int,
        default=0,
        help=(
            "raw APS stride; 0 uses a count-only estimate and is unsafe when the "
            "recording extends beyond the released clip. Prefer an explicit value "
            "matched to the released APS frames"
        ),
    )
    parser.add_argument("--frame-offset", type=int, default=0)
    parser.add_argument("--frame-stream-id", type=int)
    parser.add_argument("--event-stream-id", type=int)
    parser.add_argument(
        "--text-frame-period-us",
        type=int,
        default=25_000,
        help="APS period for t,x,y,p text recordings (FEMOT text exports use 25 ms)",
    )
    parser.add_argument("--no-compress", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def select_stream(streams: dict, stream_type: str, requested: int | None) -> int:
    available = [int(stream_id) for stream_id, info in streams.items() if info["type"] == stream_type]
    if requested is not None:
        if requested not in available:
            raise ValueError(f"stream {requested} is not an available {stream_type} stream: {available}")
        return requested
    if len(available) != 1:
        raise ValueError(
            f"expected one {stream_type} stream, found {available}; select one explicitly"
        )
    return available[0]


def subsample_frame_timestamps(
    raw: np.ndarray,
    path: Path,
    frame_step: int,
    frame_offset: int,
    expected_frames: int | None,
) -> tuple[np.ndarray, int]:
    raw = np.asarray(raw, dtype=np.uint64)
    if frame_offset < 0 or frame_step < 0:
        raise ValueError("frame_step and frame_offset must be non-negative")
    if frame_step == 0:
        if expected_frames is None or expected_frames < 1:
            raise ValueError("automatic frame_step requires a positive --expected-frames")
        available = max(int(raw.size) - frame_offset, 0)
        frame_step = max(int(round(available / expected_frames)), 1)
        if available >= expected_frames * frame_step + frame_step:
            raise ValueError(
                "count-only frame-step inference is ambiguous because the raw recording "
                "extends beyond the selected clip; recover an explicit step with "
                "matching the released APS frames to the raw recording"
            )
    selected = raw[frame_offset::frame_step]
    if expected_frames is not None:
        if selected.size < expected_frames:
            raise ValueError(
                f"subsampled AEDAT4 has {selected.size} frames, fewer than expected {expected_frames}"
            )
        selected = selected[:expected_frames]
    if selected.size < 2:
        raise ValueError(f"{path} contains fewer than two APS frames")
    if np.any(selected[1:] <= selected[:-1]):
        bad = (np.flatnonzero(selected[1:] <= selected[:-1]) + 1).tolist()
        raise ValueError(f"{path} selected frame timestamps are not strictly increasing at {bad[:10]}")
    return selected, frame_step


def read_frame_timestamps_aedat(
    path: Path,
    requested_stream: int | None,
    frame_step: int,
    frame_offset: int,
    expected_frames: int | None,
) -> tuple[np.ndarray, dict, int, int, int]:
    import aedat

    decoder = aedat.Decoder(path)
    streams = decoder.id_to_stream()
    frame_stream = select_stream(streams, "frame", requested_stream)
    timestamps = []
    for packet in decoder:
        if "frame" in packet and int(packet["stream_id"]) == frame_stream:
            timestamps.append(int(packet["frame"]["t"]))
    decoder = None
    raw = np.asarray(timestamps, dtype=np.uint64)
    selected, actual_step = subsample_frame_timestamps(
        raw, path, frame_step, frame_offset, expected_frames
    )
    return selected, streams, frame_stream, int(raw.size), actual_step


def read_frame_timestamps_dv(
    path: Path,
    frame_step: int,
    frame_offset: int,
    expected_frames: int | None,
) -> tuple[np.ndarray, dict, str, int, int]:
    import dv_processing as dv

    reader = dv.io.MonoCameraRecording(str(path))
    timestamps = []
    while reader.isRunning():
        frame = reader.getNextFrame()
        if frame is not None:
            timestamps.append(int(frame.timestamp))
    raw = np.asarray(timestamps, dtype=np.uint64)
    selected, actual_step = subsample_frame_timestamps(
        raw, path, frame_step, frame_offset, expected_frames
    )
    streams = {
        "frames": {"type": "frame"},
        "events": {"type": "events"},
    }
    return selected, streams, "frames", int(raw.size), actual_step


def read_frame_timestamps_text(
    path: Path,
    expected_frames: int | None,
    frame_period_us: int,
) -> tuple[np.ndarray, dict, str, int, int]:
    if expected_frames is None or expected_frames < 2:
        raise ValueError("text backend requires --expected-frames >= 2")
    if frame_period_us <= 0:
        raise ValueError("--text-frame-period-us must be positive")
    timestamps = np.arange(expected_frames, dtype=np.uint64) * np.uint64(frame_period_us)
    streams = {
        "synthetic_frames": {"type": "frame", "period_us": frame_period_us},
        "events": {"type": "events", "columns": ["t", "x", "y", "p"]},
    }
    return timestamps, streams, "synthetic_frames", expected_frames, 1


def canonical_events(events: np.ndarray, backend: str) -> np.ndarray:
    source = np.asarray(events)
    names = source.dtype.names or ()
    timestamp_key = next(
        (key for key in ("t", "timestamp") if key in names), None
    )
    polarity_key = next(
        (key for key in ("on", "polarity", "p") if key in names), None
    )
    if timestamp_key is None or polarity_key is None or not {"x", "y"} <= set(names):
        raise ValueError(
            f"unsupported {backend} event dtype fields: {names}"
        )
    output = np.empty(
        source.size,
        dtype=[("t", np.uint64), ("x", np.uint16), ("y", np.uint16), ("on", np.bool_)],
    )
    output["t"] = source[timestamp_key]
    output["x"] = source["x"]
    output["y"] = source["y"]
    output["on"] = source[polarity_key]
    return output


def event_packets(path: Path, backend: str, event_stream: int | str):
    if backend == "aedat":
        import aedat

        decoder = aedat.Decoder(path)
        for packet in decoder:
            if (
                "events" in packet
                and int(packet["stream_id"]) == event_stream
                and len(packet["events"]) > 0
            ):
                yield canonical_events(packet["events"], backend)
        return

    if backend == "text":
        dtype = [("t", np.uint64), ("x", np.uint16), ("y", np.uint16), ("on", np.bool_)]
        chunk_size = 250_000
        columns: list[list[int]] = [[], [], [], []]
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                values = line.split()
                if not values:
                    continue
                if len(values) != 4:
                    raise ValueError(f"{path}:{line_number}: expected t x y p")
                try:
                    timestamp, x, y, polarity = (int(value) for value in values)
                except ValueError as error:
                    raise ValueError(f"{path}:{line_number}: non-integer event") from error
                if timestamp < 0 or not (0 <= x <= 65535) or not (0 <= y <= 65535):
                    raise ValueError(f"{path}:{line_number}: event value is out of range")
                if polarity not in (0, 1):
                    raise ValueError(f"{path}:{line_number}: polarity must be 0 or 1")
                for column, value in zip(columns, (timestamp, x, y, polarity)):
                    column.append(value)
                if len(columns[0]) >= chunk_size:
                    events = np.empty(len(columns[0]), dtype=dtype)
                    for key, values_chunk in zip(("t", "x", "y", "on"), columns):
                        events[key] = values_chunk
                    yield events
                    columns = [[], [], [], []]
        if columns[0]:
            events = np.empty(len(columns[0]), dtype=dtype)
            for key, values_chunk in zip(("t", "x", "y", "on"), columns):
                events[key] = values_chunk
            yield events
        return

    import dv_processing as dv

    reader = dv.io.MonoCameraRecording(str(path))
    while reader.isRunning():
        store = reader.getNextEventBatch()
        if store is not None and not store.isEmpty():
            yield canonical_events(store.numpy(), backend)


def save_window(
    output_dir: Path,
    destination_index: int,
    frame_timestamps: np.ndarray,
    chunks: list[np.ndarray],
    compressed: bool,
    overwrite: bool,
) -> int:
    if destination_index < 1 or destination_index >= len(frame_timestamps):
        raise ValueError(f"invalid destination frame index {destination_index}")
    output = output_dir / f"{destination_index + 1:06d}.npz"
    if output.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite {output}; pass --overwrite explicitly")
    if chunks:
        events = np.concatenate(chunks)
        x = events["x"].astype(np.uint16, copy=False)
        y = events["y"].astype(np.uint16, copy=False)
        t = events["t"].astype(np.uint64, copy=False)
        p = np.where(events["on"], 1, -1).astype(np.int8, copy=False)
    else:
        x = np.empty(0, dtype=np.uint16)
        y = np.empty(0, dtype=np.uint16)
        t = np.empty(0, dtype=np.uint64)
        p = np.empty(0, dtype=np.int8)
    save = np.savez_compressed if compressed else np.savez
    save(
        output,
        x=x,
        y=y,
        t=t,
        p=p,
        t0=frame_timestamps[destination_index - 1],
        t1=frame_timestamps[destination_index],
    )
    return int(t.size)


def main() -> None:
    args = parse_args()
    source = args.input.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.backend == "aedat":
        frame_timestamps, streams, frame_stream, raw_frame_count, actual_frame_step = read_frame_timestamps_aedat(
            source,
            args.frame_stream_id,
            args.frame_step,
            args.frame_offset,
            args.expected_frames,
        )
        event_stream: int | str = select_stream(streams, "events", args.event_stream_id)
    elif args.backend == "dv":
        if args.frame_stream_id is not None or args.event_stream_id is not None:
            raise ValueError("explicit numeric stream IDs are only supported by the aedat backend")
        frame_timestamps, streams, frame_stream, raw_frame_count, actual_frame_step = read_frame_timestamps_dv(
            source,
            args.frame_step,
            args.frame_offset,
            args.expected_frames,
        )
        event_stream = "events"
    else:
        if args.frame_stream_id is not None or args.event_stream_id is not None:
            raise ValueError("explicit stream IDs are not supported by the text backend")
        if args.frame_step not in (0, 1) or args.frame_offset != 0:
            raise ValueError("text backend uses its explicit APS period; frame step/offset are unsupported")
        frame_timestamps, streams, frame_stream, raw_frame_count, actual_frame_step = read_frame_timestamps_text(
            source,
            args.expected_frames,
            args.text_frame_period_us,
        )
        event_stream = "events"
    current_bin = 1
    chunks: list[np.ndarray] = []
    event_count = 0
    windows = []
    last_event_timestamp = -1
    for events in event_packets(source, args.backend, event_stream):
        if int(events["t"][0]) < last_event_timestamp:
            raise ValueError("event packets are not ordered by timestamp")
        last_event_timestamp = int(events["t"][-1])
        bins = np.searchsorted(frame_timestamps, events["t"], side="left")
        for event_bin in np.unique(bins):
            event_bin = int(event_bin)
            if event_bin == 0 or event_bin >= len(frame_timestamps):
                continue
            if event_bin < current_bin:
                raise ValueError("event window order moved backwards")
            while current_bin < event_bin:
                count = save_window(
                    output_dir,
                    current_bin,
                    frame_timestamps,
                    chunks,
                    not args.no_compress,
                    args.overwrite,
                )
                windows.append(count)
                event_count += count
                chunks = []
                current_bin += 1
            chunks.append(events[bins == event_bin].copy())
    while current_bin < len(frame_timestamps):
        count = save_window(
            output_dir,
            current_bin,
            frame_timestamps,
            chunks,
            not args.no_compress,
            args.overwrite,
        )
        windows.append(count)
        event_count += count
        chunks = []
        current_bin += 1
    manifest = {
        "source": str(source),
        "backend": args.backend,
        "streams": streams,
        "frame_stream_id": frame_stream,
        "event_stream_id": event_stream,
        "raw_frames": raw_frame_count,
        "frames": int(len(frame_timestamps)),
        "frame_step": actual_frame_step,
        "frame_offset": args.frame_offset,
        "windows": len(windows),
        "events": event_count,
        "empty_windows": sum(count == 0 for count in windows),
        "min_events": min(windows, default=0),
        "max_events": max(windows, default=0),
        "median_events": float(np.median(windows)) if windows else 0.0,
        "compressed": not args.no_compress,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
