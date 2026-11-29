"""Small ACE-shaped playbook.

Bullets, helpful/harmful/neutral counts, and delta operations (ADD, UPDATE,
TAG, REMOVE) follow the Agentic Context Engineering playbook. This is not
a copy of an ACE repository. Merging a delta is deterministic: no model
call rewrites the whole context.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Bullet:
    id: str
    section: str
    content: str
    helpful: int = 0
    harmful: int = 0
    neutral: int = 0
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)

    def tag(self, name: str, increment: int = 1) -> None:
        if name not in {"helpful", "harmful", "neutral"}:
            raise ValueError(f"unsupported tag: {name}")
        setattr(self, name, int(getattr(self, name)) + int(increment))
        self.updated_at = _now()


@dataclass
class DeltaOperation:
    type: str
    section: str = ""
    content: str | None = None
    bullet_id: str | None = None
    metadata: dict | None = None


class Playbook:
    def __init__(self) -> None:
        self._bullets: dict[str, Bullet] = {}
        self._sections: dict[str, list[str]] = {}
        self._next_id = 0

    def add_bullet(
        self,
        section: str,
        content: str,
        bullet_id: str | None = None,
        metadata: dict | None = None,
    ) -> Bullet:
        bullet_id = bullet_id or self._generate_id(section)
        bullet = Bullet(id=bullet_id, section=section, content=content)
        for key, value in (metadata or {}).items():
            if hasattr(bullet, key) and key in {"helpful", "harmful", "neutral"}:
                setattr(bullet, key, int(value))
        self._bullets[bullet_id] = bullet
        self._sections.setdefault(section, []).append(bullet_id)
        return bullet

    def update_bullet(self, bullet_id: str, content: str | None = None, metadata: dict | None = None) -> Bullet | None:
        bullet = self._bullets.get(bullet_id)
        if bullet is None:
            return None
        if content is not None:
            bullet.content = content
        for key, value in (metadata or {}).items():
            if key in {"helpful", "harmful", "neutral"}:
                setattr(bullet, key, int(value))
        bullet.updated_at = _now()
        return bullet

    def tag_bullet(self, bullet_id: str, tag: str, increment: int = 1) -> Bullet | None:
        bullet = self._bullets.get(bullet_id)
        if bullet is None:
            return None
        bullet.tag(tag, increment=increment)
        return bullet

    def remove_bullet(self, bullet_id: str) -> None:
        bullet = self._bullets.pop(bullet_id, None)
        if bullet is None:
            return
        kept = [item for item in self._sections.get(bullet.section, []) if item != bullet_id]
        if kept:
            self._sections[bullet.section] = kept
        else:
            self._sections.pop(bullet.section, None)

    def apply_delta(self, operations: list[DeltaOperation]) -> None:
        for operation in operations:
            kind = operation.type.upper()
            if kind == "ADD":
                self.add_bullet(
                    operation.section,
                    operation.content or "",
                    bullet_id=operation.bullet_id,
                    metadata=operation.metadata,
                )
            elif kind == "UPDATE" and operation.bullet_id:
                self.update_bullet(
                    operation.bullet_id,
                    content=operation.content,
                    metadata=operation.metadata,
                )
            elif kind == "TAG" and operation.bullet_id:
                for tag, increment in (operation.metadata or {}).items():
                    self.tag_bullet(operation.bullet_id, tag, int(increment))
            elif kind == "REMOVE" and operation.bullet_id:
                self.remove_bullet(operation.bullet_id)
            elif kind not in {"ADD", "UPDATE", "TAG", "REMOVE"}:
                raise ValueError(f"unsupported delta: {operation.type}")

    def bullets(self) -> list[Bullet]:
        return list(self._bullets.values())

    def render(self) -> str:
        """Text appended to a system prompt. Empty when there are no bullets."""
        if not self._bullets:
            return ""
        lines = ["售后 playbook（来自 train 轨迹的增量，不是新的政策文件）："]
        for section in sorted(self._sections):
            lines.append(f"[{section}]")
            for bullet_id in self._sections[section]:
                bullet = self._bullets[bullet_id]
                lines.append(
                    f"- {bullet.id} helpful={bullet.helpful} harmful={bullet.harmful} :: {bullet.content}"
                )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "format": "ace_playbook_v1",
            "bullets": {bullet_id: asdict(bullet) for bullet_id, bullet in self._bullets.items()},
            "sections": self._sections,
            "next_id": self._next_id,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Playbook":
        book = cls()
        book._next_id = int(payload.get("next_id") or 0)
        for bullet_id, raw in (payload.get("bullets") or {}).items():
            bullet = Bullet(
                id=raw["id"],
                section=raw["section"],
                content=raw["content"],
                helpful=int(raw.get("helpful") or 0),
                harmful=int(raw.get("harmful") or 0),
                neutral=int(raw.get("neutral") or 0),
                created_at=raw.get("created_at") or _now(),
                updated_at=raw.get("updated_at") or _now(),
            )
            book._bullets[bullet_id] = bullet
        book._sections = {
            section: list(ids) for section, ids in (payload.get("sections") or {}).items()
        }
        return book

    def _generate_id(self, section: str) -> str:
        self._next_id += 1
        prefix = "".join(ch if ch.isalnum() else "-" for ch in section.lower()).strip("-") or "gen"
        return f"{prefix}-{self._next_id:05d}"
