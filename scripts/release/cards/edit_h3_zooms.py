"""
Visual editor of the zoom regions of the Steppe H3 -> FLUX.2 comparison cards (h3_zooms.json, read by
make_h3_comparisons.py). One box per image; its shape is fixed by the card layout (tile aspect ratio).

Mouse: drag the box to move it (or click anywhere to center it there), drag a corner or use the wheel to resize it.
Keys: Left / Right or 1-9 switch the image, + / - resize, Ctrl+S saves, r renders the full card preview.
The panel shows the four tiles of the card live.

Run: python scripts/release/cards/edit_h3_zooms.py [--input-directory ../comfyui_results_h3] [--zooms-file ...]
"""

import argparse
import tkinter
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox

import make_h3_comparisons as comparisons
from make_h3_comparisons import ComparisonCard
from PIL import Image, ImageTk

BACKGROUND = "#0b0c0e"
PANEL = "#16181c"
TEXT = "#eae8e3"
MUTED = "#80868f"
ACCENT = "#e9a94b"
HANDLE_RADIUS = 7
PREVIEW_TILE_WIDTH = 330
MINIMUM_ZOOM_WIDTH = 24.0
WHEEL_STEP = 1.05


@dataclass
class Drag:
    """mode: "move" (anchor = center minus mouse) or "resize" (anchor = fixed opposite corner)"""

    mode: str
    anchor: tuple[float, float]
    sign: tuple[float, float] = (1.0, 1.0)


class ZoomEditor:
    def __init__(self, root: tkinter.Tk, cards: list[ComparisonCard], input_directory: Path, zooms_file: Path) -> None:
        self.root = root
        self.cards = cards
        self.input_directory = input_directory
        self.zooms_file = zooms_file
        self.card_index = 0
        self.drag: Drag | None = None
        self.dirty = False
        self.images: dict[str, dict[str, Image.Image]] = {}
        self.display_height = min(root.winfo_screenheight() - 140, 1150)
        self.scale = 1.0
        self.photo: ImageTk.PhotoImage | None = None
        self.preview_photos: list[ImageTk.PhotoImage] = []
        self.render_photo: ImageTk.PhotoImage | None = None
        self.build_interface()
        self.load_card()

    @property
    def card(self) -> ComparisonCard:
        return self.cards[self.card_index]

    def card_images(self) -> dict[str, Image.Image]:
        letter = self.card.letter
        if letter not in self.images:
            self.root.configure(cursor="watch")
            self.root.update_idletasks()
            self.images[letter] = comparisons.load_versions(self.input_directory, self.card)
            self.root.configure(cursor="")
        return self.images[letter]

    def full_image(self) -> Image.Image:
        return self.card_images()[comparisons.OURS]

    def layout(self) -> comparisons.CardLayout:
        return comparisons.card_layout(self.card.zoom, self.full_image().size)

    def build_interface(self) -> None:
        self.root.configure(background=BACKGROUND)
        self.canvas = tkinter.Canvas(self.root, background=BACKGROUND, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", padx=10, pady=10)
        panel = tkinter.Frame(self.root, background=BACKGROUND)
        panel.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)

        image_row = tkinter.Frame(panel, background=BACKGROUND)
        image_row.pack(anchor="w")
        self.image_buttons = []
        for index, card_spec in enumerate(self.cards):
            button = tkinter.Button(
                image_row, text=card_spec.letter, width=3, command=lambda index=index: self.switch_card(index)
            )
            button.pack(side="left", padx=2)
            self.image_buttons.append(button)
        for text, command in (
            ("smaller", lambda: self.resize(1 / WHEEL_STEP)),
            ("larger", lambda: self.resize(WHEEL_STEP)),
            ("render card", self.render_card),
            ("save", self.save),
        ):
            tkinter.Button(image_row, text=text, command=command).pack(side="left", padx=(8, 2))

        self.info = tkinter.Label(
            panel, background=BACKGROUND, foreground=TEXT, justify="left", anchor="w", font=("monospace", 10)
        )
        self.info.pack(anchor="w", pady=(10, 6), fill="x")
        grid = tkinter.Frame(panel, background=BACKGROUND)
        grid.pack(anchor="w")
        self.preview_captions = []
        self.preview_labels = []
        for index in range(4):
            cell = tkinter.Frame(grid, background=BACKGROUND)
            cell.grid(row=index // 2, column=index % 2, padx=(0, 8), pady=(0, 8), sticky="nw")
            caption = tkinter.Label(cell, background=BACKGROUND, foreground=MUTED)
            caption.pack(anchor="w")
            label = tkinter.Label(cell, background=PANEL)
            label.pack()
            self.preview_captions.append(caption)
            self.preview_labels.append(label)
        tkinter.Label(
            panel,
            text=(
                "drag box: move · click outside: center there · drag corner / wheel / +-: resize\n"
                "←/→ or 1-9: image · r: render card · Ctrl+S: save"
            ),
            background=BACKGROUND,
            foreground=MUTED,
            justify="left",
        ).pack(anchor="w", side="bottom")

        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<MouseWheel>", lambda event: self.resize(WHEEL_STEP ** (-1 if event.delta > 0 else 1)))
        self.canvas.bind("<Button-4>", lambda event: self.resize(1 / WHEEL_STEP))
        self.canvas.bind("<Button-5>", lambda event: self.resize(WHEEL_STEP))
        self.root.bind("<Left>", lambda event: self.switch_card(self.card_index - 1))
        self.root.bind("<Right>", lambda event: self.switch_card(self.card_index + 1))
        for number in range(1, min(len(self.cards), 9) + 1):
            self.root.bind(str(number), lambda event, index=number - 1: self.switch_card(index))
        for key in ("<plus>", "<equal>", "<KP_Add>"):
            self.root.bind(key, lambda event: self.resize(WHEEL_STEP))
        for key in ("<minus>", "<KP_Subtract>"):
            self.root.bind(key, lambda event: self.resize(1 / WHEEL_STEP))
        self.root.bind("r", lambda event: self.render_card())
        self.root.bind("<Control-s>", lambda event: self.save())
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def load_card(self) -> None:
        full = self.full_image()
        self.scale = self.display_height / full.height
        shown = full.resize((round(full.width * self.scale), self.display_height), Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(shown)
        self.canvas.configure(width=shown.width, height=shown.height)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        for index, button in enumerate(self.image_buttons):
            button.configure(relief="sunken" if index == self.card_index else "raised")
        for caption, version in zip(self.preview_captions, self.card.versions, strict=True):
            caption.configure(text=version.label, foreground=ACCENT if version.suffix == comparisons.OURS else MUTED)
        self.redraw()
        self.update_preview()

    def switch_card(self, index: int) -> None:
        self.card_index = index % len(self.cards)
        self.load_card()

    def canvas_box(self) -> tuple[float, ...]:
        return tuple(value * self.scale for value in self.layout().box)

    def redraw(self) -> None:
        self.canvas.delete("box")
        left, top, right, bottom = self.canvas_box()
        self.canvas.create_rectangle(left, top, right, bottom, outline=BACKGROUND, width=5, tags="box")
        self.canvas.create_rectangle(left, top, right, bottom, outline=ACCENT, width=2.5, tags="box")
        for corner_x, corner_y in ((left, top), (right, top), (left, bottom), (right, bottom)):
            self.canvas.create_rectangle(
                corner_x - HANDLE_RADIUS,
                corner_y - HANDLE_RADIUS,
                corner_x + HANDLE_RADIUS,
                corner_y + HANDLE_RADIUS,
                fill=TEXT,
                outline=BACKGROUND,
                tags="box",
            )
        layout = self.layout()
        box_left, box_top, box_right, box_bottom = layout.box
        self.info.configure(
            text=(
                f"{self.card.letter} {self.card.name} · {self.card.source} {'photo' if self.card.photo else 'generated'}\n"
                f"center ({(box_left + box_right) / 2:6.1f}, {(box_top + box_bottom) / 2:6.1f})  "
                f"size {box_right - box_left:5.1f}×{box_bottom - box_top:5.1f} px  "
                f"display {layout.tile_width / (box_right - box_left):.2f}× on the card"
            )
        )
        self.root.title(f"Steppe H3 zooms · {self.card.letter} {self.card.name}{' *' if self.dirty else ''}")

    def update_preview(self) -> None:
        layout = self.layout()
        size = (PREVIEW_TILE_WIDTH, round(PREVIEW_TILE_WIDTH * layout.tile_height / layout.tile_width))
        images = self.card_images()
        self.preview_photos = []
        for label, version in zip(self.preview_labels, self.card.versions, strict=True):
            photo = ImageTk.PhotoImage(comparisons.crop_tile(images[version.suffix], layout.box, size))
            self.preview_photos.append(photo)
            label.configure(image=photo)

    def store_shown_center(self) -> None:
        """keeps the stored center equal to the shown (shifted inside the image) box"""
        left, top, right, bottom = self.layout().box
        self.card.zoom.center = ((left + right) / 2, (top + bottom) / 2)
        self.card.zoom.width = right - left

    def changed(self, preview: bool = False) -> None:
        self.store_shown_center()
        self.dirty = True
        self.redraw()
        if preview:
            self.update_preview()

    def on_press(self, event: tkinter.Event) -> None:
        left, top, right, bottom = self.canvas_box()
        mouse = (event.x / self.scale, event.y / self.scale)
        for corner_x, sign_x in ((left, -1.0), (right, 1.0)):
            for corner_y, sign_y in ((top, -1.0), (bottom, 1.0)):
                if abs(event.x - corner_x) <= HANDLE_RADIUS + 3 and abs(event.y - corner_y) <= HANDLE_RADIUS + 3:
                    anchor = (
                        (right if sign_x < 0 else left) / self.scale,
                        (bottom if sign_y < 0 else top) / self.scale,
                    )
                    self.drag = Drag("resize", anchor, (sign_x, sign_y))
                    return
        if not (left <= event.x <= right and top <= event.y <= bottom):
            self.card.zoom.center = mouse
            self.changed()
        center = self.card.zoom.center
        self.drag = Drag("move", (center[0] - mouse[0], center[1] - mouse[1]))

    def on_motion(self, event: tkinter.Event) -> None:
        if self.drag is None:
            return
        mouse_x, mouse_y = event.x / self.scale, event.y / self.scale
        zoom = self.card.zoom
        if self.drag.mode == "move":
            zoom.center = (mouse_x + self.drag.anchor[0], mouse_y + self.drag.anchor[1])
        else:
            layout = self.layout()
            aspect = layout.tile_height / layout.tile_width
            anchor_x, anchor_y = self.drag.anchor
            width = max(abs(mouse_x - anchor_x), abs(mouse_y - anchor_y) / aspect, MINIMUM_ZOOM_WIDTH)
            zoom.width = width
            zoom.center = (
                anchor_x + self.drag.sign[0] * width / 2,
                anchor_y + self.drag.sign[1] * width * aspect / 2,
            )
        self.changed()

    def on_release(self, event: tkinter.Event) -> None:
        self.drag = None
        self.update_preview()

    def resize(self, multiplier: float) -> None:
        self.card.zoom.width = max(self.card.zoom.width * multiplier, MINIMUM_ZOOM_WIDTH)
        self.changed(preview=True)

    def save(self) -> None:
        comparisons.save_cards(self.cards, self.zooms_file)
        self.dirty = False
        self.redraw()

    def render_card(self) -> None:
        self.root.configure(cursor="watch")
        self.root.update_idletasks()
        image = comparisons.build(self.card, self.card_images())
        self.root.configure(cursor="")
        window = tkinter.Toplevel(self.root, background=BACKGROUND)
        window.title(f"card preview · {self.card.name} (not saved)")
        width = min(self.root.winfo_screenwidth() - 80, image.width)
        shown = image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
        self.render_photo = ImageTk.PhotoImage(shown)
        tkinter.Label(window, image=self.render_photo, background=BACKGROUND).pack()
        window.bind("<Escape>", lambda event: window.destroy())

    def on_close(self) -> None:
        if self.dirty:
            answer = messagebox.askyesnocancel("Unsaved changes", "Save the zooms before closing?")
            if answer is None:
                return
            if answer:
                self.save()
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-directory", type=Path, default=comparisons.DEFAULT_INPUT_DIRECTORY)
    parser.add_argument("--zooms-file", type=Path, default=comparisons.ZOOMS_FILE)
    arguments = parser.parse_args()
    root = tkinter.Tk()
    ZoomEditor(root, comparisons.load_cards(arguments.zooms_file), arguments.input_directory, arguments.zooms_file)
    root.mainloop()


if __name__ == "__main__":
    main()
