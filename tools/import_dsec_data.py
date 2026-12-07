"""Import downloaded DSEC left images/events and optional annotations."""
import argparse
from pathlib import Path
import re
import shutil
import zipfile

import numpy as np
from PIL import Image

from dsec_io import image_clock, load_annotations


def extract_member(archive, member, target):
    info = archive.getinfo(member)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.stat().st_size != info.file_size:
            raise IOError(f'Existing partial extraction: {target}')
        return
    with archive.open(info) as source, target.open('xb') as output:
        shutil.copyfileobj(source, output, 4 * 1024 ** 2)
    if target.stat().st_size != info.file_size:
        raise IOError(f'Extraction size mismatch: {target}')


def copy_file(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with Path(source).open('rb') as src, target.open('xb') as dst:
        shutil.copyfileobj(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-archive', type=Path, required=True)
    parser.add_argument('--event-archive', type=Path, required=True)
    parser.add_argument('--timestamp-file', type=Path)
    parser.add_argument('--annotations', type=Path)
    parser.add_argument('--sequence', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    if re.fullmatch(r'[A-Za-z0-9_]+', args.sequence) is None:
        raise ValueError('Invalid sequence name')
    root = args.output_root.resolve() / args.sequence
    with zipfile.ZipFile(args.image_archive) as archive:
        prefix = f'/{args.sequence}/images/left/distorted/'
        images = [name for name in archive.namelist()
                  if prefix in '/' + name and name.endswith('.png')]
        if not images:
            raise ValueError(f'No left images for {args.sequence}')
        for name in images:
            extract_member(archive, name, root / 'images/left/distorted' / Path(name).name)
        clock = root / 'images/timestamps.txt'
        if args.timestamp_file:
            copy_file(args.timestamp_file, clock)
        else:
            suffix = f'/{args.sequence}/images/timestamps.txt'
            members = [name for name in archive.namelist() if ('/' + name).endswith(suffix)]
            if len(members) != 1:
                raise ValueError('Provide the downloaded image clock with --timestamp-file')
            extract_member(archive, members[0], clock)
    with zipfile.ZipFile(args.event_archive) as archive:
        members = [name for name in archive.namelist()
                   if name.endswith('events.h5') and '/right/' not in '/' + name]
        if len(members) > 1:
            members = [name for name in members if f'/{args.sequence}/' in '/' + name]
        if len(members) != 1:
            raise ValueError('The event archive must identify one left event stream')
        extract_member(archive, members[0], root / 'events/left/events.h5')
    if args.annotations:
        load_annotations(args.annotations)
        copy_file(args.annotations, root / 'object_detections/left/tracks.npy')
    images, timestamps = image_clock(root)
    with Image.open(images[0]) as image:
        width, height = image.size
    rate = 1e6 / float(np.median(np.diff(timestamps))) if len(timestamps) > 1 else 0
    (root / 'seqinfo.ini').write_text(
        '[Sequence]\n' + f'name={args.sequence}\nimDir=images/left/distorted\n'
        + f'frameRate={rate:g}\nseqLength={len(images)}\nimWidth={width}\nimHeight={height}\nimExt=.png\n',
        encoding='utf-8')
    print(f'Imported {args.sequence}: {len(images)} image/event timestamps at {root}')


if __name__ == '__main__':
    main()
