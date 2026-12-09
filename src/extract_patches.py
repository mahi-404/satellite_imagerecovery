"""
Extract Center Spatial Patches from Sentinel-2 GeoTIFF Bands
===========================================================
Crops a square spatial window from full-resolution Sentinel-2 GeoTIFF files
(e.g., 10980x10980) and writes LZW-compressed patches with updated georeferencing.
"""

import argparse
from pathlib import Path
import rasterio
from rasterio.windows import Window

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BANDS = ["B02", "B03", "B04", "B08"]


def extract_patches(input_dir: Path, output_dir: Path, patch_size: int = 500) -> None:
    """Extract center patch_size x patch_size windows for each Sentinel-2 band."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for band in BANDS:
        src_path = input_dir / f"{band}.tif"
        out_path = output_dir / f"{band}.tif"
        if not src_path.exists():
            raise FileNotFoundError(f"Input GeoTIFF not found: {src_path}")

        with rasterio.open(src_path) as src:
            row = max(0, (src.height - patch_size) // 2)
            col = max(0, (src.width - patch_size) // 2)

            window = Window(col, row, patch_size, patch_size)
            data = src.read(window=window)

            profile = src.profile.copy()
            profile.update(
                height=patch_size,
                width=patch_size,
                transform=rasterio.windows.transform(window, src.transform),
                compress="lzw",
            )

            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(data)

        print(f"Saved: {out_path}")

    print("All four patches extracted.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract center patches from full-scene Sentinel-2 GeoTIFFs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT,
        help="Directory containing full-resolution B02.tif, B03.tif, B04.tif, B08.tif.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "dataset",
        help="Destination directory for cropped GeoTIFF patches.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=500,
        help="Width and height (in pixels) of extracted square patches.",
    )
    args = parser.parse_args()
    extract_patches(args.input_dir, args.output_dir, args.patch_size)


if __name__ == "__main__":
    main()
