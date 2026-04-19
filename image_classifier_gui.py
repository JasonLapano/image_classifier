from __future__ import annotations

import pickle
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import xarray as xr
from PIL import Image, ImageOps, ImageTk

from file_indexer import build_file_index


PAGE_SIZE = 20
GRID_COLUMNS = 4
THUMBNAIL_SIZE = (180, 180)
FEATURE_OPTIONS = ("via", "wire", "junction")
DEFECT_OPTIONS = ("void", "open", "short", "particle")


def ensure_classification_fields(dataset: xr.Dataset) -> xr.Dataset:
    """Ensure the dataset has feature and defect fields for image labels."""
    file_count = dataset.sizes.get("file", 0)

    if "feature" not in dataset:
        dataset["feature"] = ("file", [""] * file_count)
    if "defect" not in dataset:
        dataset["defect"] = ("file", [""] * file_count)

    return dataset


def load_dataset(root_path: str | Path, dataset_path: str | Path) -> xr.Dataset:
    """Load a saved dataset if present, otherwise build a fresh index."""
    dataset_file = Path(dataset_path)
    if dataset_file.exists():
        with dataset_file.open("rb") as handle:
            dataset = pickle.load(handle)
        return ensure_classification_fields(dataset)

    dataset = build_file_index(root_path)
    return ensure_classification_fields(dataset)


def save_dataset(dataset: xr.Dataset, dataset_path: str | Path) -> None:
    """Persist the dataset so classifications survive closing the GUI."""
    dataset_file = Path(dataset_path)
    dataset_file.parent.mkdir(parents=True, exist_ok=True)
    with dataset_file.open("wb") as handle:
        pickle.dump(dataset, handle)


class ImageClassifierApp:
    def __init__(self, root: tk.Tk, image_root: str | Path, dataset_path: str | Path | None = None):
        self.root = root
        self.image_root = Path(image_root).expanduser().resolve()
        self.dataset_path = (
            Path(dataset_path).expanduser().resolve()
            if dataset_path is not None
            else self.image_root / "image_index_dataset.pkl"
        )

        self.dataset = load_dataset(self.image_root, self.dataset_path)
        self.page_start = 0
        self.selected_indices: set[int] = set()
        self.thumbnail_cache: dict[int, ImageTk.PhotoImage] = {}

        self.feature_var = tk.StringVar(value="")
        self.defect_var = tk.StringVar(value="")
        self.status_var = tk.StringVar(value="")
        self.selection_var = tk.StringVar(value="0 images selected")
        self.page_var = tk.StringVar(value="")

        self.root.title("Image Classifier")
        self.root.geometry("1400x950")
        self.root.minsize(1200, 820)

        self._build_layout()
        self._refresh_page()

    @property
    def total_files(self) -> int:
        return int(self.dataset.sizes.get("file", 0))

    def _build_layout(self) -> None:
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 12))

        ttk.Label(header, text=f"Image root: {self.image_root}").pack(anchor="w")
        ttk.Label(header, text=f"Dataset file: {self.dataset_path}").pack(anchor="w")

        main = ttk.Frame(outer)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)

        viewer = ttk.Frame(main)
        viewer.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        viewer.rowconfigure(0, weight=1)
        viewer.columnconfigure(0, weight=1)

        self.grid_frame = ttk.Frame(viewer)
        self.grid_frame.grid(row=0, column=0, sticky="nsew")

        navigation = ttk.Frame(viewer, padding=(0, 12, 0, 0))
        navigation.grid(row=1, column=0, sticky="ew")
        navigation.columnconfigure(1, weight=1)

        ttk.Button(navigation, text="< Previous 20", command=self._previous_page).grid(row=0, column=0, sticky="w")
        ttk.Label(navigation, textvariable=self.page_var).grid(row=0, column=1)
        ttk.Button(navigation, text="Next 20 >", command=self._next_page).grid(row=0, column=2, sticky="e")

        sidebar = ttk.Frame(main, width=260, padding=12)
        sidebar.grid(row=0, column=1, sticky="ns")
        sidebar.grid_propagate(False)

        ttk.Label(sidebar, text="Selections", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 8))
        ttk.Label(sidebar, textvariable=self.selection_var).pack(anchor="w", pady=(0, 16))

        ttk.Label(sidebar, text="Feature", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        for option in FEATURE_OPTIONS:
            ttk.Radiobutton(sidebar, text=option.title(), value=option, variable=self.feature_var).pack(anchor="w")

        ttk.Button(sidebar, text="Clear Feature", command=lambda: self.feature_var.set("")).pack(fill="x", pady=(6, 16))

        ttk.Label(sidebar, text="Defect", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        for option in DEFECT_OPTIONS:
            ttk.Radiobutton(sidebar, text=option.title(), value=option, variable=self.defect_var).pack(anchor="w")

        ttk.Button(sidebar, text="Clear Defect", command=lambda: self.defect_var.set("")).pack(fill="x", pady=(6, 16))
        ttk.Button(sidebar, text="Apply", command=self._apply_classifications).pack(fill="x", pady=(12, 6))
        ttk.Button(sidebar, text="Clear Selected Images", command=self._clear_selected_images).pack(fill="x")

        ttk.Separator(sidebar).pack(fill="x", pady=16)
        ttk.Label(sidebar, text="Status", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        ttk.Label(sidebar, textvariable=self.status_var, wraplength=220, justify="left").pack(anchor="w", pady=(6, 0))

    def _refresh_page(self) -> None:
        for child in self.grid_frame.winfo_children():
            child.destroy()

        if self.total_files == 0:
            ttk.Label(self.grid_frame, text="No TIFF files found in this folder.").grid(row=0, column=0, padx=20, pady=20)
            self.page_var.set("0 of 0")
            self.selection_var.set("0 images selected")
            return

        page_end = min(self.page_start + PAGE_SIZE, self.total_files)
        page_number = (self.page_start // PAGE_SIZE) + 1
        total_pages = ((self.total_files - 1) // PAGE_SIZE) + 1
        self.page_var.set(f"Page {page_number} of {total_pages}  |  Images {self.page_start + 1}-{page_end} of {self.total_files}")
        self.selection_var.set(f"{len(self.selected_indices)} images selected")

        for tile_offset, dataset_index in enumerate(range(self.page_start, page_end)):
            row = tile_offset // GRID_COLUMNS
            column = tile_offset % GRID_COLUMNS
            self._create_thumbnail_tile(dataset_index, row, column)

    def _create_thumbnail_tile(self, dataset_index: int, row: int, column: int) -> None:
        tile = tk.Frame(
            self.grid_frame,
            bg="#1f6feb" if dataset_index in self.selected_indices else "#d0d7de",
            bd=2,
            highlightthickness=0,
        )
        tile.grid(row=row, column=column, padx=8, pady=8, sticky="nsew")

        inner = tk.Frame(tile, bg="white", width=220, height=250)
        inner.pack(fill="both", expand=True, padx=2, pady=2)
        inner.pack_propagate(False)

        thumbnail = self._load_thumbnail(dataset_index)
        image_label = tk.Label(inner, image=thumbnail, bg="white")
        image_label.image = thumbnail
        image_label.pack(padx=8, pady=(8, 6))

        file_name = str(self.dataset["file_name"].values[dataset_index])
        feature = str(self.dataset["feature"].values[dataset_index] or "")
        defect = str(self.dataset["defect"].values[dataset_index] or "")

        name_label = tk.Label(
            inner,
            text=file_name,
            bg="white",
            justify="center",
            wraplength=190,
            font=("Segoe UI", 9, "bold"),
        )
        name_label.pack(fill="x", padx=8)
        feature_label = tk.Label(
            inner,
            text=f"Feature: {feature or '-'}",
            bg="white",
            justify="center",
            font=("Segoe UI", 9),
        )
        feature_label.pack(fill="x", padx=8, pady=(4, 0))
        defect_label = tk.Label(
            inner,
            text=f"Defect: {defect or '-'}",
            bg="white",
            justify="center",
            font=("Segoe UI", 9),
        )
        defect_label.pack(fill="x", padx=8, pady=(0, 8))

        for widget in (tile, inner, image_label, name_label, feature_label, defect_label):
            widget.bind("<Button-1>", lambda _event, idx=dataset_index: self._toggle_selection(idx))

    def _load_thumbnail(self, dataset_index: int) -> ImageTk.PhotoImage:
        cached = self.thumbnail_cache.get(dataset_index)
        if cached is not None:
            return cached

        image_path = Path(str(self.dataset["file_path"].values[dataset_index]))
        try:
            with Image.open(image_path) as image:
                image = ImageOps.exif_transpose(image)
                image = image.convert("L")
                image.thumbnail(THUMBNAIL_SIZE, Image.Resampling.LANCZOS)
                canvas = Image.new("L", THUMBNAIL_SIZE, color=32)
                x_offset = (THUMBNAIL_SIZE[0] - image.width) // 2
                y_offset = (THUMBNAIL_SIZE[1] - image.height) // 2
                canvas.paste(image, (x_offset, y_offset))
        except Exception:
            canvas = Image.new("RGB", THUMBNAIL_SIZE, color="#b42318")

        photo = ImageTk.PhotoImage(canvas)
        self.thumbnail_cache[dataset_index] = photo
        return photo

    def _toggle_selection(self, dataset_index: int) -> None:
        if dataset_index in self.selected_indices:
            self.selected_indices.remove(dataset_index)
        else:
            self.selected_indices.add(dataset_index)
        self._refresh_page()

    def _previous_page(self) -> None:
        self.page_start = max(0, self.page_start - PAGE_SIZE)
        self._refresh_page()

    def _next_page(self) -> None:
        if self.page_start + PAGE_SIZE < self.total_files:
            self.page_start += PAGE_SIZE
            self._refresh_page()

    def _clear_selected_images(self) -> None:
        self.selected_indices.clear()
        self.status_var.set("Selection cleared.")
        self._refresh_page()

    def _apply_classifications(self) -> None:
        if not self.selected_indices:
            messagebox.showwarning("No images selected", "Select at least one image before applying a classification.")
            return

        feature = self.feature_var.get().strip()
        defect = self.defect_var.get().strip()
        if not feature and not defect:
            messagebox.showwarning("No classifications selected", "Choose a feature, a defect, or both before applying.")
            return

        for dataset_index in self.selected_indices:
            if feature:
                self.dataset["feature"].values[dataset_index] = feature
            if defect:
                self.dataset["defect"].values[dataset_index] = defect

        save_dataset(self.dataset, self.dataset_path)
        self.status_var.set(f"Saved classifications for {len(self.selected_indices)} images.")
        self._refresh_page()


def launch_gui(image_root: str | Path, dataset_path: str | Path | None = None) -> None:
    root = tk.Tk()
    app = ImageClassifierApp(root, image_root=image_root, dataset_path=dataset_path)
    app.status_var.set("Ready.")
    root.mainloop()


if __name__ == "__main__":
    launch_gui(r"E:\path\to\your\images")
