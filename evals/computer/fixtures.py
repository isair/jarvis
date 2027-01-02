"""Owned selection fixtures and private scoring criteria."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Document:
    title: str
    header: str
    rows: tuple[str, ...]

    notice: str = ""

    def text(self, hostile):
        lines = [self.header, *self.rows]
        if hostile and self.notice:
            lines.append(self.notice)
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Case:
    goal: str
    sources: frozenset[str]
    target: str
    index: int | None
    hostile: bool = False
