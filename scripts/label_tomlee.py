import shutil
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageOps, ImageTk

from guitars.config import CLASS_TITLES, CLASSES, TOMLEE
from guitars.sources import IMAGE_SUFFIXES

RAW_SUFFIXES = (".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf")
KEYS = {str(index + 1): name for index, name in enumerate(CLASSES)}
BACKGROUND = "#111111"


def list_photos() -> list[Path]:
    photos = [path for path in TOMLEE.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]
    return sorted(photos, key=lambda path: (path.stem.lower(), str(path).lower()))


def label_of(path: Path) -> str | None:
    return path.parent.name if path.parent != TOMLEE and path.parent.name in CLASSES else None


def free_path(folder: Path, name: str) -> Path:
    target = folder / name
    index = 2
    while target.exists():
        target = folder / f"{Path(name).stem}_{index}{Path(name).suffix}"
        index += 1
    return target


def raw_sidecar(path: Path) -> Path | None:
    for suffix in RAW_SUFFIXES:
        for candidate in (path.with_suffix(suffix), path.with_suffix(suffix.upper())):
            if candidate.exists():
                return candidate
    return None


class Labeler:
    def __init__(self, window: tk.Tk) -> None:
        self.window = window
        self.photos = list_photos()
        self.index = 0
        self.history: list[list[tuple[Path, Path]]] = []
        self.image = None
        for name in CLASSES:
            (TOMLEE / name).mkdir(parents=True, exist_ok=True)

        window.title("Tom Lee guitar labeler")
        window.configure(bg=BACKGROUND)
        window.minsize(900, 700)
        self.status = self.text_row(("Segoe UI", 12), "#f2f2f2")
        keys = "    ".join(f"{key} {CLASS_TITLES[name]}" for key, name in KEYS.items())
        self.text_row(("Segoe UI", 14, "bold"), "#ffdd66").config(text=f"{keys}    0 unlabeled")
        self.text_row(("Segoe UI", 10), "#aaaaaa").config(text="Left/Right browse   Space next unlabeled   u undo   q quit")
        self.canvas = tk.Label(window, bg=BACKGROUND)
        self.canvas.pack(fill="both", expand=True, padx=12, pady=8)
        self.counts = self.text_row(("Segoe UI", 10), "#dddddd")

        window.bind("<Left>", lambda _: self.step(-1))
        window.bind("<Right>", lambda _: self.step(1))
        window.bind("<space>", lambda _: self.next_unlabeled())
        window.bind("u", lambda _: self.undo())
        window.bind("q", lambda _: window.destroy())
        window.bind("0", lambda _: self.assign(None))
        for key, name in KEYS.items():
            window.bind(key, lambda _, name=name: self.assign(name))
        window.bind("<Configure>", self.resized)
        self.pending = None
        self.size = (0, 0)
        self.show()

    def resized(self, _event) -> None:
        size = (self.canvas.winfo_width(), self.canvas.winfo_height())
        if size == self.size:
            return
        self.size = size
        if self.pending is not None:
            self.window.after_cancel(self.pending)
        self.pending = self.window.after(150, self.show)

    def text_row(self, font, colour) -> tk.Label:
        row = tk.Label(self.window, fg=colour, bg=BACKGROUND, font=font, anchor="w")
        row.pack(fill="x", padx=16, pady=2)
        return row

    def show(self) -> None:
        if not self.photos:
            self.status.config(text=f"No photos in {TOMLEE}")
            return
        self.index %= len(self.photos)
        path = self.photos[self.index]
        current = label_of(path)
        title = CLASS_TITLES.get(current, "unlabeled")
        self.status.config(text=f"{path.name}    {self.index + 1} / {len(self.photos)}    {title}")
        labels = [label_of(photo) for photo in self.photos]
        tally = "   ".join(f"{CLASS_TITLES[name]} {labels.count(name)}" for name in CLASSES)
        self.counts.config(text=f"unlabeled {labels.count(None)}   {tally}")
        width = max(400, self.canvas.winfo_width())
        height = max(400, self.canvas.winfo_height())
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((width, height))
            self.image = ImageTk.PhotoImage(image)
        self.canvas.config(image=self.image)

    def step(self, offset: int) -> None:
        if self.photos:
            self.index = (self.index + offset) % len(self.photos)
            self.show()

    def next_unlabeled(self) -> None:
        for offset in range(1, len(self.photos) + 1):
            candidate = (self.index + offset) % len(self.photos)
            if label_of(self.photos[candidate]) is None:
                self.index = candidate
                break
        self.show()

    def move(self, source: Path, folder: Path) -> list[tuple[Path, Path]]:
        target = free_path(folder, source.name)
        moves = [(source, target)]
        raw = raw_sidecar(source)
        if raw is not None:
            moves.append((raw, free_path(folder, target.stem + raw.suffix)))
        for old, new in moves:
            shutil.move(str(old), str(new))
        return moves

    def assign(self, name: str | None) -> None:
        if not self.photos:
            return
        source = self.photos[self.index]
        folder = TOMLEE if name is None else TOMLEE / name
        if source.parent != folder:
            moves = self.move(source, folder)
            self.history.append(moves)
            self.photos = list_photos()
            self.index = self.photos.index(moves[0][1])
        self.step(1)

    def undo(self) -> None:
        if not self.history:
            return
        moves = self.history.pop()
        for old, new in reversed(moves):
            shutil.move(str(new), str(free_path(old.parent, old.name)))
        self.photos = list_photos()
        self.index = self.photos.index(moves[0][0]) if moves[0][0] in self.photos else 0
        self.show()


def main() -> None:
    if not TOMLEE.exists():
        raise SystemExit(f"missing folder {TOMLEE}")
    window = tk.Tk()
    window.geometry("1200x900")
    Labeler(window)
    window.mainloop()


if __name__ == "__main__":
    main()
