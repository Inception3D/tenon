"""
Stitch training snapshot images into progress videos.

During training, ``BasicTrainer.snapshot`` writes one image per *key* per *step* to::

    {output_dir}/samples/{suffix}/{key}_{suffix}.jpg

where ``suffix`` is ``init`` -> ``step0005000`` -> ... -> ``final`` and ``key`` is one of
``gt``, ``gt_part``, ``pred_part``, ``rec``, ``rec2``. Collecting a single key across all
suffixes (in training order) and encoding them as video frames gives a "progress movie"
that shows how e.g. ``pred_part`` converges toward ``gt_part`` over training.

Usage (standalone)::

    # one video per key found under the run's samples dir
    python trellis2/trainers/snapshot_video.py results/<run>/samples

    # only pred_part, faster, with step labels burned in
    python trellis2/trainers/snapshot_video.py results/<run>/samples --keys pred_part --fps 6

    # side-by-side comparison video (gt_part | pred_part)
    python trellis2/trainers/snapshot_video.py results/<run>/samples --compare gt_part pred_part

Usage (from code, e.g. at the end of the training loop)::

    from .snapshot_video import make_all_progress_videos
    make_all_progress_videos(os.path.join(self.output_dir, 'samples'))
"""

import os
import re
import glob
import argparse

import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont


# --------------------------------------------------------------------------------------
# Frame collection / ordering
# --------------------------------------------------------------------------------------
def _suffix_order(suffix: str):
    """Sort key that puts ``init`` first, numeric steps in ascending order, ``final`` last."""
    if suffix == 'init':
        return (0, -1)
    if suffix == 'final':
        return (2, 0)
    m = re.search(r'(\d+)', suffix)  # matches 'step0005000' and 'resume_step0005000'
    if m is not None:
        return (1, int(m.group(1)))
    return (1, float('inf'))  # unknown named suffix -> after numbered steps, before final


def discover_keys(samples_dir: str):
    """Return the sorted set of snapshot keys present under ``samples_dir``.

    A key is the ``{key}`` part of a ``{key}_{suffix}.jpg`` file, where the enclosing
    directory is named ``{suffix}``.
    """
    keys = set()
    for entry in os.scandir(samples_dir):
        if not entry.is_dir():
            continue
        suffix = entry.name
        tail = f'_{suffix}.jpg'
        for fname in os.listdir(entry.path):
            if fname.endswith(tail) and len(fname) > len(tail):
                keys.add(fname[: -len(tail)])
    return sorted(keys)


def collect_frames(samples_dir: str, key: str):
    """Collect ``(suffix, path)`` frames for ``key``, ordered init -> steps -> final."""
    frames = []
    for entry in os.scandir(samples_dir):
        if not entry.is_dir():
            continue
        suffix = entry.name
        path = os.path.join(entry.path, f'{key}_{suffix}.jpg')
        if os.path.isfile(path):
            frames.append((suffix, path))
    frames.sort(key=lambda t: _suffix_order(t[0]))
    return frames


# --------------------------------------------------------------------------------------
# Image helpers
# --------------------------------------------------------------------------------------
def _load_rgb(path: str, size=None) -> np.ndarray:
    img = Image.open(path).convert('RGB')
    if size is not None and img.size != size:
        img = img.resize(size, Image.BILINEAR)
    return np.asarray(img)


def _draw_label(arr: np.ndarray, text: str) -> np.ndarray:
    """Burn ``text`` into the top-left of an RGB frame (white glyphs, black outline)."""
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    scale = max(1, img.size[0] // 512)  # ~2 at 1024px
    try:
        font = ImageFont.truetype('DejaVuSans-Bold.ttf', 16 * scale)
    except OSError:
        font = ImageFont.load_default()
    x, y = 8 * scale, 6 * scale
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            draw.text((x + dx, y + dy), text, font=font, fill=(0, 0, 0))
    draw.text((x, y), text, font=font, fill=(255, 255, 255))
    return np.asarray(img)


def _write_video(frames, output_path: str, fps: float, frame_repeat: int = 1):
    """Encode a list of equal-size RGB uint8 arrays to an mp4 via ffmpeg (libx264/yuv420p)."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    writer = imageio.get_writer(
        output_path,
        fps=fps,
        codec='libx264',
        format='FFMPEG',
        macro_block_size=16,   # auto-pad to /16 so libx264 is happy with any resolution
        pixelformat='yuv420p',  # broadest player compatibility
        output_params=['-crf', '18'],
    )
    try:
        for arr in frames:
            for _ in range(max(1, frame_repeat)):
                writer.append_data(arr)
    finally:
        writer.close()
    return output_path


# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
def make_progress_video(
    samples_dir: str,
    key: str,
    output_path: str = None,
    fps: float = 4.0,
    label: bool = True,
    frame_repeat: int = 1,
):
    """Build ``{key}.mp4`` from every ``{key}_*`` snapshot, ordered by training step.

    Returns the output path, or ``None`` if no frames were found for ``key``.
    """
    frames_meta = collect_frames(samples_dir, key)
    if not frames_meta:
        return None
    if output_path is None:
        output_path = os.path.join(samples_dir, 'videos', f'{key}.mp4')

    size = Image.open(frames_meta[0][1]).convert('RGB').size  # (W, H) of first frame
    frames = []
    for suffix, path in frames_meta:
        arr = _load_rgb(path, size=size)
        if label:
            arr = _draw_label(arr, suffix)
        frames.append(arr)
    return _write_video(frames, output_path, fps=fps, frame_repeat=frame_repeat)


def make_all_progress_videos(
    samples_dir: str,
    keys=None,
    out_dir: str = None,
    fps: float = 4.0,
    label: bool = True,
    frame_repeat: int = 1,
):
    """Make one progress video per key. ``keys=None`` auto-discovers them.

    Returns a ``{key: output_path}`` dict (only keys that produced a video).
    """
    if keys is None:
        keys = discover_keys(samples_dir)
    if out_dir is None:
        out_dir = os.path.join(samples_dir, 'videos')
    made = {}
    for key in keys:
        out = make_progress_video(
            samples_dir, key,
            output_path=os.path.join(out_dir, f'{key}.mp4'),
            fps=fps, label=label, frame_repeat=frame_repeat,
        )
        if out is not None:
            made[key] = out
    return made


def make_comparison_video(
    samples_dir: str,
    keys,
    output_path: str = None,
    fps: float = 4.0,
    label: bool = True,
    frame_repeat: int = 1,
):
    """Horizontally stack several keys into one frame per step (e.g. gt_part | pred_part).

    Frames are aligned by suffix; a step is only included if *all* requested keys have it.
    Returns the output path, or ``None`` if no common frames were found.
    """
    per_key = {k: dict(collect_frames(samples_dir, k)) for k in keys}
    common = set.intersection(*[set(v.keys()) for v in per_key.values()]) if per_key else set()
    ordered = sorted(common, key=_suffix_order)
    if not ordered:
        return None
    if output_path is None:
        output_path = os.path.join(samples_dir, 'videos', f'compare_{"_vs_".join(keys)}.mp4')

    # common per-tile size = size of the first key's first frame
    ref_size = Image.open(per_key[keys[0]][ordered[0]]).convert('RGB').size
    frames = []
    for suffix in ordered:
        tiles = [_load_rgb(per_key[k][suffix], size=ref_size) for k in keys]
        arr = np.concatenate(tiles, axis=1)
        if label:
            arr = _draw_label(arr, f'{suffix}   [{" | ".join(keys)}]')
        frames.append(arr)
    return _write_video(frames, output_path, fps=fps, frame_repeat=frame_repeat)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def _main():
    ap = argparse.ArgumentParser(description='Stitch training snapshot images into progress videos.')
    ap.add_argument('samples_dir', help="A run's samples dir, e.g. results/<run>/samples")
    ap.add_argument('--keys', nargs='*', default=None,
                    help='Keys to render (default: auto-discover, e.g. gt gt_part pred_part rec rec2)')
    ap.add_argument('--compare', nargs='*', default=None,
                    help='Instead of per-key videos, stack these keys side-by-side into one video')
    ap.add_argument('--out_dir', default=None, help='Output dir (default: <samples_dir>/videos)')
    ap.add_argument('--fps', type=float, default=4.0, help='Frames (snapshots) per second')
    ap.add_argument('--frame_repeat', type=int, default=1, help='Repeat each frame N times (slower playback)')
    ap.add_argument('--no_label', action='store_true', help='Do not burn the step label into frames')
    args = ap.parse_args()

    if not os.path.isdir(args.samples_dir):
        raise SystemExit(f'Not a directory: {args.samples_dir}')

    if args.compare:
        out = make_comparison_video(
            args.samples_dir, args.compare,
            output_path=(os.path.join(args.out_dir, f'compare_{"_vs_".join(args.compare)}.mp4')
                         if args.out_dir else None),
            fps=args.fps, label=not args.no_label, frame_repeat=args.frame_repeat,
        )
        print(f'Wrote {out}' if out else f'No common frames for keys: {args.compare}')
        return

    made = make_all_progress_videos(
        args.samples_dir, keys=args.keys, out_dir=args.out_dir,
        fps=args.fps, label=not args.no_label, frame_repeat=args.frame_repeat,
    )
    if not made:
        print(f'No snapshot frames found under {args.samples_dir}')
    for key, path in made.items():
        n = len(collect_frames(args.samples_dir, key))
        print(f'  {key:10s} -> {path}  ({n} frames)')


if __name__ == '__main__':
    _main()
