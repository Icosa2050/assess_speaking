"""Create the Finder layout for a Vostavo install DMG without Finder automation."""
from __future__ import annotations

import binascii
from pathlib import Path
import re
import struct
import sys
import zlib


ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 640, 300


def light_theme_color(token: str) -> tuple[int, int, int]:
    css = (ROOT / 'frontend/public/palettes.css').read_text()
    root = re.search(r'(?m)^\s*:root\s*(?:,[^{]+)?\{([^}]*)\}', css)
    if not root:
        raise RuntimeError('Missing default light palette')
    match = re.search(rf'(?m)^\s*{re.escape(token)}:\s*#([0-9a-fA-F]{{6}});', root.group(1))
    if not match:
        raise RuntimeError(f'Missing light theme color: {token}')
    return tuple(bytes.fromhex(match.group(1)))


def write_background(path: Path, *, scale: int = 1) -> None:
    """Write a deterministic, anti-aliased arrow at 1x or Retina resolution."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack('!I', len(data)) + kind + data
                + struct.pack('!I', binascii.crc32(kind + data) & 0xFFFFFFFF))

    if scale not in (1, 2):
        raise ValueError('DMG background scale must be 1x or 2x')
    brand = light_theme_color('--color-brand')
    canvas = light_theme_color('--color-canvas')
    width, height = WIDTH * scale, HEIGHT * scale
    rows = bytearray()
    samples = 4
    for y in range(height):
        rows.append(0)  # PNG filter: none
        for x in range(width):
            if not (234 * scale <= x <= 423 * scale and 87 * scale <= y <= 153 * scale):
                rows.extend(canvas)
                continue
            covered = 0
            for sy in range(samples):
                py = (y + (sy + 0.5) / samples) / scale
                for sx in range(samples):
                    px = (x + (sx + 0.5) / samples) / scale
                    stem = 235 <= px <= 382 and 112 <= py <= 128
                    head = 378 <= px <= 422 and abs(py - 120) <= (422 - px) * (32 / 44)
                    covered += stem or head
            fraction = covered / (samples * samples)
            rows.extend(round(base + (accent - base) * fraction)
                        for base, accent in zip(canvas, brand))
    image = (b'\x89PNG\r\n\x1a\n'
             + chunk(b'IHDR', struct.pack('!IIBBBBB', width, height, 8, 2, 0, 0, 0))
             + chunk(b'IDAT', zlib.compress(bytes(rows), level=9))
             + chunk(b'IEND', b''))
    path.write_bytes(image)


def layout_settings(bundle: Path, background: Path) -> dict:
    return {
        'format': 'UDZO',
        'files': [str(bundle)],
        'symlinks': {'Applications': '/Applications'},
        'background': str(background),
        'hide': ['.background.tiff'],
        'window_rect': ((100, 100), (WIDTH, HEIGHT)),
        'default_view': 'icon-view',
        'icon_locations': {'Vostavo.app': (150, 120), 'Applications': (490, 120)},
        'icon_size': 96,
        'text_size': 14,
        'show_toolbar': False,
        'show_sidebar': False,
        'show_status_bar': False,
        'show_pathbar': False,
        'show_tab_view': False,
    }


def main(stage: Path, artifact: Path) -> None:
    import dmgbuild

    background = artifact.parent / 'dmg-background.png'
    write_background(background)
    write_background(background.with_name('dmg-background@2x.png'), scale=2)
    dmgbuild.build_dmg(str(artifact), 'Vostavo',
                       settings=layout_settings(stage / 'Vostavo.app', background))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: create_dmg.py STAGE ARTIFACT')
    main(Path(sys.argv[1]), Path(sys.argv[2]))
