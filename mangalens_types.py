from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class CaptureBounds:
    x: int
    y: int
    width: int
    height: int

    def as_bbox(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    def as_mss_monitor(self) -> dict[str, int]:
        return {
            "left": self.x,
            "top": self.y,
            "width": self.width,
            "height": self.height,
        }

    def label(self) -> str:
        return f"x={self.x}, y={self.y}, w={self.width}, h={self.height}"

    def scaled(self, scale_x: float, scale_y: float) -> "CaptureBounds":
        return CaptureBounds(
            x=int(round(self.x * scale_x)),
            y=int(round(self.y * scale_y)),
            width=max(1, int(round(self.width * scale_x))),
            height=max(1, int(round(self.height * scale_y))),
        )


@dataclass(slots=True)
class TextStyle:
    bg_color: str = "#ffffff"
    text_color: str = "#000000"
    alignment: str = "center"
    padding: int = 6
    opacity: float = 0.96
    font_family: str = "Segoe UI"


@dataclass(slots=True)
class TextRegion:
    source_text: str
    translation: str
    x: int
    y: int
    width: int
    height: int
    kind: str = "speech_bubble"
    alignment: str = "center"
    source_language: str = "unknown"
    confidence: float = 0.0
    style: TextStyle = field(default_factory=TextStyle)

    def key(self, grid: int = 12) -> str:
        snap_x = (self.x // grid) * grid
        snap_y = (self.y // grid) * grid
        snap_w = max(grid, (self.width // grid) * grid)
        snap_h = max(grid, (self.height // grid) * grid)
        anchor = (self.translation or self.source_text).strip().lower()[:40]
        return f"{snap_x}:{snap_y}:{snap_w}:{snap_h}:{anchor}"

    def with_offset(self, dx: int, dy: int) -> "TextRegion":
        return TextRegion(
            source_text=self.source_text,
            translation=self.translation,
            x=self.x + dx,
            y=self.y + dy,
            width=self.width,
            height=self.height,
            kind=self.kind,
            alignment=self.alignment,
            source_language=self.source_language,
            confidence=self.confidence,
            style=self.style,
        )

    def with_style(self, style: TextStyle) -> "TextRegion":
        return TextRegion(
            source_text=self.source_text,
            translation=self.translation,
            x=self.x,
            y=self.y,
            width=self.width,
            height=self.height,
            kind=self.kind,
            alignment=self.alignment,
            source_language=self.source_language,
            confidence=self.confidence,
            style=style,
        )

    def scaled(self, scale_x: float, scale_y: float) -> "TextRegion":
        scaled_padding = max(2, int(round(self.style.padding * min(scale_x, scale_y))))
        return TextRegion(
            source_text=self.source_text,
            translation=self.translation,
            x=int(round(self.x * scale_x)),
            y=int(round(self.y * scale_y)),
            width=max(1, int(round(self.width * scale_x))),
            height=max(1, int(round(self.height * scale_y))),
            kind=self.kind,
            alignment=self.alignment,
            source_language=self.source_language,
            confidence=self.confidence,
            style=TextStyle(
                bg_color=self.style.bg_color,
                text_color=self.style.text_color,
                alignment=self.style.alignment,
                padding=scaled_padding,
                opacity=self.style.opacity,
                font_family=self.style.font_family,
            ),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "source_text": self.source_text,
            "translation": self.translation,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "kind": self.kind,
            "alignment": self.alignment,
            "source_language": self.source_language,
            "confidence": self.confidence,
            "style": {
                "bg_color": self.style.bg_color,
                "text_color": self.style.text_color,
                "alignment": self.style.alignment,
                "padding": self.style.padding,
                "opacity": self.style.opacity,
                "font_family": self.style.font_family,
            },
        }
