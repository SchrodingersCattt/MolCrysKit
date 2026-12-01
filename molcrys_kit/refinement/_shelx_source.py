"""Byte-oriented source records for the read-only SHELX adapter."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

_TOKEN = re.compile(rb"\S+")
_UTF8_BOM = b"\xef\xbb\xbf"


class ShelxImportError(ValueError):
    """The SHELX source does not supply an unambiguous supported model."""


@dataclass(frozen=True)
class ShelxToken:
    """A lexical token with a zero-based, half-open byte span in the source."""

    value: str
    span: tuple[int, int]


@dataclass(frozen=True)
class ShelxRecord:
    """A physical line or continued logical record with its original span."""

    line: int
    span: tuple[int, int]
    tokens: tuple[ShelxToken, ...]
    kind: str

    @property
    def keyword(self) -> str | None:
        return self.tokens[0].value if self.tokens else None


def _tokens(line: bytes, offset: int) -> Iterator[ShelxToken]:
    for match in _TOKEN.finditer(line):
        yield ShelxToken(
            match[0].decode("latin-1"), (offset + match.start(), offset + match.end())
        )


def source_records(source: bytes) -> Iterator[ShelxRecord]:
    """Read SHELX's column-one records without decoding the whole file."""
    lines = iter(enumerate(source.splitlines(keepends=True), start=1))
    offset = 0
    for number, physical in lines:
        start = offset
        offset += len(physical)
        line = physical.rstrip(b"\r\n")
        token_offset = start
        if number == 1 and line.startswith(_UTF8_BOM):
            line = line[len(_UTF8_BOM) :]
            token_offset += len(_UTF8_BOM)

        if not line.strip():
            yield ShelxRecord(number, (start, offset), (), "blank")
            continue
        if line.startswith((b" ", b"\t", b"!")):
            yield ShelxRecord(number, (start, offset), (), "comment")
            continue
        if line.startswith(b"+"):
            yield ShelxRecord(
                number, (start, offset), tuple(_tokens(line, token_offset)), "include"
            )
            continue

        first = line.split(maxsplit=1)[0].upper()
        if first in (b"TITL", b"REM"):
            yield ShelxRecord(
                number,
                (start, offset),
                tuple(_tokens(line, token_offset)),
                "title" if first == b"TITL" else "comment",
            )
            continue

        tokens = []
        while True:
            instruction = line.partition(b"!")[0]
            before, continuation, _ = instruction.partition(b"=")
            tokens.extend(_tokens(before, token_offset))
            if not continuation:
                break
            following = next(lines, None)
            if following is None or not following[1].startswith((b" ", b"\t")):
                raise ShelxImportError(f"line {number}: expected indented continuation")
            token_offset = offset
            offset += len(following[1])
            line = following[1].rstrip(b"\r\n")
        yield ShelxRecord(number, (start, offset), tuple(tokens), "unclassified")
