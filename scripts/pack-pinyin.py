#!/usr/bin/env python3
"""Packs jieba's dictionary and its model of the words it does not hold, and
pypinyin's readings, into the file `drivers/pinyin` reads:
`pack-pinyin.py <dict.txt> <hmm.model> <pinyin_dict.json> <phrases_dict.json> <out>`.

Deflated, little-endian: the counts of words, phrases, syllables, characters and
characters of the model (u32); the words, then the phrases, each list sorted: a
word's bytes shared with the one before it and its bytes past those (u8 each),
and the bytes not shared; each word's count (7 bits a byte, the last under 128);
the model: the four states' first and passing costs, its characters (u16) and
their four costs each (f32); the syllables, a line each ("zhong1"); each
character (u32) and its syllable (u16); and of each phrase the syllables read
otherwise than its characters are (u8, 0 where none is), then those (u16)."""
import json
import re
import struct
import sys
import unicodedata
import zlib

MARKS = {"̄": 1, "́": 2, "̌": 3, "̀": 4}


def numbered(syllable):
    """`zhōng` as `zhong1`, a `ü` as `v`."""
    tone = ""
    out = ""
    for c in unicodedata.normalize("NFD", syllable):
        if c in MARKS:
            tone = str(MARKS[c])
        elif c == "̈":
            out = out[:-1] + "v"
        else:
            out += c
    return unicodedata.normalize("NFC", out) + tone


def fronted(words):
    shared, own, text, last = bytearray(), bytearray(), bytearray(), b""
    for word in words:
        n = 0
        while n < min(len(last), len(word)) and last[n] == word[n]:
            n += 1
        shared.append(n)
        own.append(len(word) - n)
        text += word[n:]
        last = word
    return bytes(shared + own + text)


def counted(n):
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def main(words_at, model_at, chars_at, phrases_at, out_at):
    counts = {}
    for line in open(words_at, encoding="utf-8"):
        word, count = line.split()[:2]
        counts[word.encode()] = int(count)
    words = sorted(w for w, count in counts.items() if count > 0)

    lines = [line.strip() for line in open(model_at, encoding="utf-8")]
    lines = [line for line in lines if line and not line.startswith("#")]
    costs = [float(x) for line in lines[:5] for x in line.split()]
    emits = {}
    for state, line in enumerate(lines[5:9]):
        for char, cost in re.findall(r"(.):(-?[\d.e+-]+)", line):
            emits.setdefault(ord(char), [-1e20] * 4)[state] = float(cost)
    least = lambda x: max(x, -1e20)
    model = struct.pack("<20f", *map(least, costs))
    model += b"".join(struct.pack("<H", c) for c in sorted(emits))
    model += b"".join(struct.pack("<4f", *map(least, emits[c])) for c in sorted(emits))

    syllables = {}
    syllable = lambda s: syllables.setdefault(numbered(s), len(syllables))
    chars = {int(c): syllable(s.split(",")[0]) for c, s in json.load(open(chars_at)).items()}
    phrases = {p.encode(): [syllable(r[0]) for r in rs] for p, rs in json.load(open(phrases_at)).items()}
    held = sorted(phrases)
    lengths, reads = bytearray(), b""
    for phrase in held:
        read = phrases[phrase]
        same = read == [chars.get(ord(c)) for c in phrase.decode()]
        lengths.append(0 if same else len(read))
        reads += b"" if same else struct.pack("<%dH" % len(read), *read)

    packed = struct.pack("<5I", len(words), len(held), len(syllables), len(chars), len(emits))
    packed += fronted(words) + b"".join(counted(counts[w]) for w in words) + fronted(held)
    packed += model + "".join(s + "\n" for s in syllables).encode()
    packed += b"".join(struct.pack("<I", c) for c in sorted(chars))
    packed += b"".join(struct.pack("<H", chars[c]) for c in sorted(chars))
    packed += bytes(lengths) + reads
    open(out_at, "wb").write(zlib.compress(packed, 9))


main(*sys.argv[1:])
