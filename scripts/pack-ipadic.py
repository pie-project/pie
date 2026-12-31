#!/usr/bin/env python3
"""Packs mecab-ipadic's CSVs and its connection matrix into the file
`drivers/kana` reads: `pack-ipadic.py <mecab-ipadic folder> <out>`.

Deflated, little-endian: the counts of surfaces, entries and context ids (u32);
each surface's bytes shared with the one before it, its bytes past those and its
entries (u8 each); each entry's left id, right id (u16), cost (i16) and its
reading's kana (u8); the matrix by right id, then left (i16); the bytes the
surfaces, sorted, don't share (UTF-8); and the readings, a byte a kana from
U+3041 on: none for a surface without kanji; then of each entry how it is said
(u8: 0 as it is read, 1 so but for its long vowels, 2 otherwise; and 4 more
where it is said as one with the word before it), the lengths of what 2 says
(u8), and its kana."""
import pathlib
import re
import struct
import sys
import zlib

folder, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
HIRAGANA = {k: k - 0x60 for k in range(0x30A1, 0x30F7)}


def kanji(text):
    return any("一" <= c <= "鿿" or c == "々" for c in text)


def long(kana):
    return re.sub("(?<=[おこそとのほもよろごぞどぼぽょをぉうくすつぬふむゆるぐずづぶぷゅぅ])う", "ー", kana)


def alike(kana):
    return kana.translate(str.maketrans("をづぢ", "おずじ"))


def said(cells):
    if len(cells) < 13:
        return 0, ""
    surface, pos, kind, form = cells[0], cells[4], cells[5], cells[8]
    joins = (pos, form) == ("助動詞", "特殊・タ") and surface in ("た", "だ", "たら", "だら")
    joins |= (pos, kind) == ("助詞", "接続助詞") and surface in ("て", "で", "ちゃ", "ば")
    flag = 4 if joins else 0
    read, own = cells[11].translate(HIRAGANA), cells[12].translate(HIRAGANA)
    if alike(own) == alike(read) or any(not "\u3041" <= c <= "\u30ff" for c in own):
        return flag, ""
    if alike(own) == alike(long(read)):
        return flag | 1, ""
    return flag | 2, own


words = {}
for path in sorted(folder.glob("*.csv")):
    for line in path.read_text("euc-jp").splitlines():
        cells = line.split(",")
        surface, left, right, cost = cells[:4]
        reading = cells[11] if len(cells) > 11 and kanji(surface) else ""
        reading = reading.translate(HIRAGANA)
        # (what is no kana is no reading: the word stays as it is written)
        if any(not "\u3041" <= c <= "\u30ff" for c in reading):
            reading = ""
        entry = (int(left), int(right), int(cost), reading, *said(cells))
        words.setdefault(surface.encode(), set()).add(entry)

rows = (folder / "matrix.def").read_text().split("\n")
ids = int(rows[0].split()[0])
matrix = [0] * (ids * ids)
for row in rows[1:]:
    if row:
        right, left, cost = map(int, row.split())
        matrix[right * ids + left] = cost

text, readings, sayings = bytearray(), bytearray(), bytearray()
hows, lengths = bytearray(), bytearray()
surfaces, entries, before = [], [], b""
for surface in sorted(words):
    shared = 0
    while shared < min(len(surface), len(before)) and surface[shared] == before[shared]:
        shared += 1
    text += surface[shared:]
    held = sorted(words[surface])
    surfaces.append((shared, len(surface) - shared, len(held)))
    for left, right, cost, reading, how, own in held:
        hows.append(how)
        if own:
            lengths.append(len(own))
            sayings += bytes(ord(c) - 0x3041 for c in own)
        kana = bytes(ord(c) - 0x3041 for c in reading)
        readings += kana
        entries.append((left, right, cost, len(kana)))
    before = surface


def column(kind, rows, at):
    return struct.pack("<%d%s" % (len(rows), kind), *(row[at] for row in rows))


out.write_bytes(
    zlib.compress(
        struct.pack("<3I", len(surfaces), len(entries), ids)
        + b"".join(column("B", surfaces, at) for at in range(3))
        + column("H", entries, 0)
        + column("H", entries, 1)
        + column("h", entries, 2)
        + column("B", entries, 3)
        + struct.pack("<%dh" % len(matrix), *matrix)
        + text
        + readings
        + hows
        + lengths
        + sayings,
        9,
    )
)
