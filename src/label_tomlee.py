"""Label Tomlee_dataset photos into class folders with arrow keys and 1-6.

Run from the project root (double-click label_tomlee.bat, or):

    py -3.11 src/label_tomlee.py

Keys
    Left / Right   previous / next photo (all photos, including labeled ones)
    1              Stratocaster
    2              Telecaster
    3              Les Paul
    4              SG
    5              Superstrat
    6              Offset
    0              move back to the unlabeled pool
    Space          skip to the next unlabeled photo
    u              undo the last move
    q              quit

Class folders are created inside data/raw/Tomlee_dataset/. A matching .CR2 is
moved with its JPEG when both exist.
"""

from __future__ import annotations

import shutil
import tkinter as tk
from pathlib import Path

try:
    from PIL import Image, ImageOps, ImageTk
except ImportError as error:
    raise SystemExit(
        "Pillow is required. From the project folder run:\n"
        "  py -3.11 src\\label_tomlee.py\n"
        "or double-click label_tomlee.bat"
    ) from error

ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "Tomlee_dataset"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
RAW_SUFFIXES = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf"}

CLASSES = [
    ("1", "stratocaster", "Stratocaster"),
    ("2", "telecaster", "Telecaster"),
    ("3", "les_paul", "Les Paul"),
    ("4", "sg", "SG"),
    ("5", "superstrat", "Superstrat"),
    ("6", "offset", "Offset"),
]
CLASS_BY_KEY = {key: folder for key, folder, _ in CLASSES}
FOLDER_TO_LABEL = {folder: label for _, folder, label in CLASSES}


def list_images() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            files.append(path)
    files.sort(key=lambda p: (p.stem.lower(), str(p).lower()))
    return files


def class_of(path: Path) -> str | None:
    parent = path.parent.name
    if path.parent == ROOT:
        return None
    if parent in FOLDER_TO_LABEL:
        return parent
    return None


def unique_dest(folder: Path, name: str) -> Path:
    dest = folder / name
    if not dest.exists():
        return dest
    stem = Path(name).stem
    suffix = Path(name).suffix
    index = 2
    while True:
        candidate = folder / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def sidecar_raw(path: Path) -> Path | None:
    for suffix in RAW_SUFFIXES:
        raw = path.with_suffix(suffix)
        if raw.exists():
            return raw
        raw = path.with_suffix(suffix.upper())
        if raw.exists():
            return raw
    return None


class Labeler:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Tom Lee guitar labeler  —  1 Stratocaster  2 Telecaster  3 Les Paul  4 SG  5 Superstrat  6 Offset")
        self.root.configure(bg="#111111")
        self.root.minsize(900, 700)

        for _, folder, _ in CLASSES:
            (ROOT / folder).mkdir(parents=True, exist_ok=True)

        self.paths = list_images()
        self.index = 0
        self.photo: ImageTk.PhotoImage | None = None
        self.history: list[list[tuple[Path, Path]]] = []
        self._last_size = (0, 0)

        self.status = tk.Label(
            root,
            text="",
            fg="#f2f2f2",
            bg="#111111",
            font=("Segoe UI", 12),
            anchor="w",
            justify="left",
        )
        self.status.pack(fill="x", padx=16, pady=(12, 4))

        self.keymap = tk.Label(
            root,
            text="1 Stratocaster    2 Telecaster    3 Les Paul    4 SG    5 Superstrat    6 Offset    0 unlabeled",
            fg="#ffdd66",
            bg="#111111",
            font=("Segoe UI", 14, "bold"),
            anchor="w",
        )
        self.keymap.pack(fill="x", padx=16, pady=(0, 2))

        self.hint = tk.Label(
            root,
            text="← → go through every photo, including ones already in a class folder. Press 1-6 to correct. Space jumps to unlabeled. u undo. q quit",
            fg="#aaaaaa",
            bg="#111111",
            font=("Segoe UI", 10),
            anchor="w",
        )
        self.hint.pack(fill="x", padx=16, pady=(0, 8))

        self.canvas = tk.Label(root, bg="#111111")
        self.canvas.pack(fill="both", expand=True, padx=12, pady=8)

        controls = tk.Frame(root, bg="#111111")
        controls.pack(fill="x", padx=12, pady=(0, 8))

        for text, command, width in (
            ("← Prev", self.prev_image, 10),
            ("Next →", self.next_image, 10),
            ("Skip unlabeled", self.skip_unlabeled, 16),
            ("Undo", self.undo, 8),
        ):
            tk.Button(controls, text=text, command=command, width=width, takefocus=0).pack(
                side="left", padx=4
            )

        keys = tk.Frame(root, bg="#111111")
        keys.pack(fill="x", padx=12, pady=(0, 6))
        for key, folder, label in CLASSES:
            tk.Button(
                keys,
                text=f"{key}  {label}",
                command=lambda f=folder: self.assign(f),
                width=16,
                takefocus=0,
            ).pack(side="left", padx=4, pady=4)

        extra = tk.Frame(root, bg="#111111")
        extra.pack(fill="x", padx=12, pady=(0, 12))
        tk.Button(
            extra, text="0  Unlabeled", command=lambda: self.assign(None), width=16, takefocus=0
        ).pack(side="left", padx=4)

        self.counts = tk.Label(
            extra,
            text="",
            fg="#dddddd",
            bg="#111111",
            font=("Segoe UI", 10),
            anchor="w",
        )
        self.counts.pack(side="left", padx=16)

        root.bind("<Left>", lambda _e: self.prev_image())
        root.bind("<Right>", lambda _e: self.next_image())
        root.bind("<space>", lambda _e: self.skip_unlabeled())
        root.bind("u", lambda _e: self.undo())
        root.bind("U", lambda _e: self.undo())
        root.bind("q", lambda _e: root.destroy())
        root.bind("Q", lambda _e: root.destroy())
        root.bind("0", lambda _e: self.assign(None))
        for key, folder, _ in CLASSES:
            root.bind(key, lambda _e, f=folder: self.assign(f))
            root.bind(f"<KP_{key}>", lambda _e, f=folder: self.assign(f))
        root.bind("<Configure>", self._on_resize)

        self._resize_job: str | None = None
        self.show()
        self.root.focus_force()

    def _first_unlabeled(self) -> int:
        for index, path in enumerate(self.paths):
            if class_of(path) is None:
                return index
        return 0

    def _on_resize(self, _event: tk.Event) -> None:
        size = (self.canvas.winfo_width(), self.canvas.winfo_height())
        if size == self._last_size:
            return
        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(120, self.show)

    def class_counts(self) -> dict[str, int]:
        counts = {folder: 0 for _, folder, _ in CLASSES}
        unlabeled = 0
        for path in self.paths:
            label = class_of(path)
            if label is None:
                unlabeled += 1
            elif label in counts:
                counts[label] += 1
        counts["unlabeled"] = unlabeled
        return counts

    def show(self) -> None:
        self._resize_job = None
        self._last_size = (self.canvas.winfo_width(), self.canvas.winfo_height())
        if not self.paths:
            self.status.config(text="No JPEG files found in Tomlee_dataset.")
            self.canvas.config(image="", text="No images")
            return

        self.index = max(0, min(self.index, len(self.paths) - 1))
        path = self.paths[self.index]
        current = class_of(path)
        current_name = FOLDER_TO_LABEL.get(current, "unlabeled") if current else "unlabeled"
        counts = self.class_counts()
        location = "unlabeled pool" if current is None else f"folder: {current}"
        self.status.config(
            text=f"{path.name}    {self.index + 1} / {len(self.paths)}    currently {current_name}    {location}"
        )
        self.counts.config(
            text=(
                f"unlabeled {counts['unlabeled']}   "
                + "   ".join(f"{label} {counts[folder]}" for _, folder, label in CLASSES)
            )
        )

        max_w = max(400, self.canvas.winfo_width() or 1000)
        max_h = max(400, self.canvas.winfo_height() or 700)
        try:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image)
                image = image.convert("RGB")
                image.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
                self.photo = ImageTk.PhotoImage(image)
            self.canvas.config(image=self.photo, text="")
        except Exception as error:
            self.photo = None
            self.canvas.config(image="", text=f"Could not open {path.name}\n{error}")

    def prev_image(self) -> None:
        if self.paths:
            self.index = (self.index - 1) % len(self.paths)
            self.show()

    def next_image(self) -> None:
        if self.paths:
            self.index = (self.index + 1) % len(self.paths)
            self.show()

    def skip_unlabeled(self) -> None:
        if not self.paths:
            return
        start = self.index
        for step in range(1, len(self.paths) + 1):
            candidate = (start + step) % len(self.paths)
            if class_of(self.paths[candidate]) is None:
                self.index = candidate
                self.show()
                return
        self.next_image()

    def assign(self, folder: str | None) -> None:
        if not self.paths:
            return
        src = self.paths[self.index]
        dest_dir = ROOT if folder is None else ROOT / folder
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = unique_dest(dest_dir, src.name)
        if dest.resolve() != src.resolve():
            moved = self._move_with_raw(src, dest)
            self.paths[self.index] = dest
            self.history.append(moved)
            self.paths.sort(key=lambda p: (p.stem.lower(), str(p).lower()))
            current = dest
        else:
            current = src
        try:
            self.index = self.paths.index(current)
        except ValueError:
            self.paths = list_images()
            self.index = self.paths.index(current) if current in self.paths else 0
        self.index = (self.index + 1) % len(self.paths)
        self.show()

    def _move_with_raw(self, src: Path, dest: Path) -> list[tuple[Path, Path]]:
        moved: list[tuple[Path, Path]] = []
        raw = sidecar_raw(src)
        shutil.move(str(src), str(dest))
        moved.append((src, dest))
        if raw is not None:
            raw_dest = dest.with_suffix(raw.suffix)
            if raw_dest.exists():
                raw_dest = unique_dest(dest.parent, raw.name)
            shutil.move(str(raw), str(raw_dest))
            moved.append((raw, raw_dest))
        return moved

    def undo(self) -> None:
        if not self.history:
            return
        batch = self.history.pop()
        restored: Path | None = None
        for src, dest in reversed(batch):
            target = unique_dest(src.parent, src.name)
            if dest.exists():
                shutil.move(str(dest), str(target))
            if target.suffix.lower() in IMAGE_SUFFIXES:
                restored = target
        self.paths = list_images()
        if restored is not None and restored in self.paths:
            self.index = self.paths.index(restored)
        else:
            self.index = self._first_unlabeled()
        self.show()


def main() -> None:
    if not ROOT.exists():
        raise SystemExit(f"Missing folder: {ROOT}")
    window = tk.Tk()
    window.geometry("1200x900")
    Labeler(window)
    window.mainloop()


if __name__ == "__main__":
    main()
