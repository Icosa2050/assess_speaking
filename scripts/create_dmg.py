"""Create the Finder layout for a Vostavo install DMG without Finder automation."""
from __future__ import annotations

import binascii
from pathlib import Path
import struct
import sys
import zlib


WIDTH, HEIGHT = 640, 300


def write_background(path: Path) -> None:
    """Write a deterministic PNG with a language-neutral arrow between the icons."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack('!I', len(data)) + kind + data
                + struct.pack('!I', binascii.crc32(kind + data) & 0xFFFFFFFF))

    rows = bytearray()
    for y in range(HEIGHT):
        rows.append(0)  # PNG filter: none
        for x in range(WIDTH):
            stem = 235 <= x <= 382 and 112 <= y <= 128
            head = 378 <= x <= 422 and abs(y - 120) <= (422 - x) * 0.8
            rows.extend((45, 114, 191) if stem or head else (247, 249, 252))
    image = (b'\x89PNG\r\n\x1a\n'
             + chunk(b'IHDR', struct.pack('!IIBBBBB', WIDTH, HEIGHT, 8, 2, 0, 0, 0))
             + chunk(b'IDAT', zlib.compress(bytes(rows), level=9))
             + chunk(b'IEND', b''))
    path.write_bytes(image)


def layout_settings(bundle: Path, background: Path) -> dict:
    return {
        'format': 'UDZO',
        'files': [str(bundle)],
        'symlinks': {'Applications': '/Applications'},
        'background': str(background),
        'hide': ['.background.png'],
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
    dmgbuild.build_dmg(str(artifact), 'Vostavo',
                       settings=layout_settings(stage / 'Vostavo.app', background))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: create_dmg.py STAGE ARTIFACT')
    main(Path(sys.argv[1]), Path(sys.argv[2]))
