"""Local manual mask editor. Source images remain untouched."""

import json
import sys
import tkinter as tk
from datetime import UTC, datetime
from pathlib import Path
from tkinter import filedialog

from PIL import ImageTk

from food_assistant.v41.inventory import canonical, official
from food_assistant.v41.masks import FOOD, PALETTE, save_manual
from food_assistant.v41.segmentation import load_manual


def edit(cfg: dict, key: str, author: str) -> None:
    """Draw polygons in EXIF-corrected coordinates for an official train image."""
    if key not in official(cfg)[0]:
        raise ValueError("Train only")
    image = canonical((Path(cfg["raw"]) / "images" / f"{key}.jpg").read_bytes())
    window = tk.Tk()
    window.title(key)
    photo = ImageTk.PhotoImage(image)
    canvas = tk.Canvas(window, width=image.width, height=image.height, highlightthickness=0)
    canvas.pack()
    label = tk.IntVar(value=FOOD)
    rings = []
    points = []
    status = tk.StringVar(value="Click vertices, then close polygon")

    def redraw():
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=photo)
        for kind, vertices in rings:
            canvas.create_polygon(
                vertices, outline=PALETTE[kind], fill=PALETTE[kind], stipple="gray25"
            )
        if len(points) > 1:
            canvas.create_line(points, fill="white", width=2)
        for x, y in points:
            canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill="white")

    def add(event):
        points.append((event.x, event.y))
        redraw()

    def close():
        if len(set(points)) >= 3:
            rings.append((label.get(), points.copy()))
            points.clear()
            redraw()

    def undo():
        if points or rings:
            (points or rings).pop()
            redraw()

    def save():
        if points:
            status.set("Close the polygon first")
            return
        dest = Path(cfg["output"]) / "manual" / key / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        try:
            save_manual(dest, key, image.size, rings, author)
            status.set(f"Saved {dest.name}")
        except ValueError as error:
            status.set(str(error))

    def reload():
        selected = filedialog.askopenfilename(
            title="Reload annotation", filetypes=[("JSON", "*.json")]
        )
        if not selected:
            return
        try:
            restored = load_manual(Path(selected).parent, key, image.size)
            rings[:] = restored
            points.clear()
            redraw()
            status.set("Reloaded verified annotation")
        except (ValueError, OSError, KeyError) as error:
            status.set(str(error))

    canvas.bind("<Button-1>", add)
    for code, name in zip(
        PALETTE, ["Background", "Target", "Other", "Plate", "Ignore"], strict=True
    ):
        tk.Radiobutton(window, text=name, variable=label, value=code).pack(anchor="w")
    for title, handler in [
        ("Close polygon", close),
        ("Undo", undo),
        ("Save draft", save),
        ("Reload", reload),
    ]:
        tk.Button(window, text=title, command=handler).pack()
    tk.Label(window, textvariable=status).pack()
    redraw()
    window.mainloop()


if __name__ == "__main__":
    edit(json.loads(Path("configs/v41/local.json").read_text()), *sys.argv[1:])
