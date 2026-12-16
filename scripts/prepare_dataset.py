"""Prepare image pairs according to Section 1.2 of the CSC14120 Final Project specification.

Supports two modes:
1. Single-pair mode (legacy compatible):
   python scripts/prepare_dataset.py --left data/input/indoor/left.jpg --right data/input/indoor/right.jpg --out-dir data/input_resized

2. Batch structured dataset mode (recommended for Final Project):
   python scripts/prepare_dataset.py --prepare-all

Structured folders under data/input/:
- indoor/      : Site 1 - Indoor scene (left.jpg, right.jpg)
- outdoor/     : Site 2 - Outdoor scene (left.jpg, right.jpg)
- night/       : Site 3 - Night scene / Team's choice (left.jpg, right.jpg)
- challenging/ : Drop-in folder for failure-analysis pair (left.jpg, right.jpg)
  (Optional: provided/ if 1.jpg & 2.jpg are present)
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageOps


RESOLUTIONS: Dict[str, Tuple[int, int]] = {
    "small": (1280, 720),
    "medium": (1920, 1080),
    "large": (3840, 2160),
}

PAIR_SLOTS: List[Dict[str, str]] = [
    {
        "id": "indoor",
        "title_vi": "Địa điểm 1 - Trong nhà (Indoor)",
        "category": "standard",
        "guide": "Place your Indoor overlapping photos here as left.jpg and right.jpg (30-50% overlap, rotate camera in place).",
    },
    {
        "id": "outdoor",
        "title_vi": "Địa điểm 2 - Ngoài trời (Outdoor)",
        "category": "standard",
        "guide": "Place your Outdoor overlapping photos here as left.jpg and right.jpg (30-50% overlap, rotate camera in place).",
    },
    {
        "id": "night",
        "title_vi": "Địa điểm 3 - Cảnh đêm (Night River Skyline)",
        "category": "standard",
        "guide": "Place your Night overlapping photos here as left.jpg and right.jpg (30-50% overlap, rotate camera in place).",
    },
    {
        "id": "challenging",
        "title_vi": "Cặp ảnh thử thách / Phân tích lỗi (Challenging / Failure Pair)",
        "category": "challenging",
        "guide": "Place your Challenging / Failure-analysis pair here as left.jpg and right.jpg (e.g., low texture wall/sky, repetitive windows/tiles, moving people, or strong sideways parallax).",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_16_9_preserve_width(img: Image.Image) -> Image.Image:
    """Ensure 16:9 aspect ratio while ALWAYS preserving 100% of the horizontal width.

    - Taller than 16:9 (e.g., 3:4, 4:3): center-crop top/bottom, keeping full width.
    - Wider than 16:9: pad top/bottom equally instead of cropping left/right overlap.
    """
    w, h = img.size
    target_ratio = 16.0 / 9.0
    current_ratio = w / float(h)

    if abs(current_ratio - target_ratio) < 1e-3:
        return img

    new_h = int(round(w / target_ratio))
    if current_ratio < target_ratio:
        top = max(0, (h - new_h) // 2)
        return img.crop((0, top, w, top + new_h))
    else:
        canvas = Image.new("RGB", (w, new_h), (0, 0, 0))
        top = max(0, (new_h - h) // 2)
        canvas.paste(img, (0, top))
        return canvas


def find_pair_files(folder: Path) -> Optional[Tuple[Path, Path]]:
    """Locate (left, right) image files inside a pair folder."""
    candidates = [
        ("left.jpg", "right.jpg"),
        ("left.jpeg", "right.jpeg"),
        ("left.png", "right.png"),
        ("1.jpg", "2.jpg"),
        ("1.png", "2.png"),
    ]
    for la, rb in candidates:
        pa, pb = folder / la, folder / rb
        if pa.exists() and pb.exists():
            return pa, pb
    return None


def prepare_pair(
    left_path: Path,
    right_path: Path,
    out_base_dir: Path,
    standardize_names: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Generate Small, Medium, and Large 16:9 image pairs preserving full horizontal width."""
    img_a = fit_16_9_preserve_width(ImageOps.exif_transpose(Image.open(left_path)).convert("RGB"))
    img_b = fit_16_9_preserve_width(ImageOps.exif_transpose(Image.open(right_path)).convert("RGB"))

    out_info: Dict[str, Dict[str, object]] = {}
    name_a = "left.jpg" if standardize_names else left_path.name
    name_b = "right.jpg" if standardize_names else right_path.name

    for res_name, (tw, th) in RESOLUTIONS.items():
        sub_dir = out_base_dir / res_name
        sub_dir.mkdir(parents=True, exist_ok=True)
        res_a = img_a.resize((tw, th), Image.Resampling.LANCZOS)
        res_b = img_b.resize((tw, th), Image.Resampling.LANCZOS)
        out_a = sub_dir / name_a
        out_b = sub_dir / name_b
        res_a.save(out_a, format="JPEG", quality=95)
        res_b.save(out_b, format="JPEG", quality=95)
        out_info[res_name] = {
            "width": tw,
            "height": th,
            "left": out_a.as_posix(),
            "right": out_b.as_posix(),
        }
        print(f"  [{res_name.upper():<6}] Saved {tw}x{th} -> {out_a.as_posix()} , {out_b.as_posix()}")

    return out_info


def bootstrap_structured_folders(input_root: Path) -> List[Dict[str, str]]:
    """Ensure structured folders exist and handle optional provided/ and challenging/ placeholder."""
    input_root.mkdir(parents=True, exist_ok=True)

    active_slots = list(PAIR_SLOTS)
    # Support optional provided/ if present or if 1.jpg & 2.jpg exist at root
    prov_dir = input_root / "provided"
    if (input_root / "1.jpg").exists() and (input_root / "2.jpg").exists() and find_pair_files(prov_dir) is None:
        prov_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(input_root / "1.jpg", prov_dir / "left.jpg")
        shutil.copy2(input_root / "2.jpg", prov_dir / "right.jpg")
    if find_pair_files(prov_dir) is not None:
        active_slots.insert(0, {
            "id": "provided",
            "title_vi": "Bộ ảnh chuẩn đề bài (Provided Pair)",
            "category": "provided",
            "guide": "Provided reference benchmark pair.",
        })

    for slot in active_slots:
        slot_dir = input_root / slot["id"]
        slot_dir.mkdir(parents=True, exist_ok=True)
        readme_path = slot_dir / "README.txt"
        if not readme_path.exists():
            readme_path.write_text(
                f"Folder: {slot['id']} ({slot['title_vi']})\n{slot['guide']}\n",
                encoding="utf-8",
            )

    # Support user folder named either 'challenging/' or 'challenge/'
    chal_dir = input_root / "challenging"
    if find_pair_files(chal_dir) is None and find_pair_files(input_root / "challenge") is not None:
        chal_dir = input_root / "challenge"
        for slot in active_slots:
            if slot["id"] == "challenging":
                slot["source_folder"] = "challenge"
                break

    # Create clearly marked placeholder challenging pair ONLY if user has not dropped one in yet
    marker_path = chal_dir / "placeholder_marker.json"
    existing_chal = find_pair_files(chal_dir)

    if existing_chal is not None and marker_path.exists():
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            if (
                sha256_file(existing_chal[0]) != marker.get("left_sha256")
                or sha256_file(existing_chal[1]) != marker.get("right_sha256")
            ):
                marker_path.unlink()
                print("[INFO] Detected user-provided challenging photos; removed placeholder marker.")
        except Exception:
            pass
    elif existing_chal is None:
        # Pick any available standard pair as source for non-overlapping low-texture placeholder crop
        seed_pair = None
        for slot in active_slots:
            if slot["category"] == "challenging":
                continue
            p = find_pair_files(input_root / slot["id"])
            if p is not None:
                seed_pair = p
                break
        if seed_pair is not None:
            im_a = Image.open(seed_pair[0]).convert("RGB")
            im_b = Image.open(seed_pair[1]).convert("RGB")
            wa, ha = im_a.size
            wb, hb = im_b.size
            crop_a = im_a.crop((0, 0, int(wa * 0.40), int(ha * 0.40)))
            crop_b = im_b.crop((int(wb * 0.60), 0, wb, int(hb * 0.40)))
            out_la = chal_dir / "left.jpg"
            out_rb = chal_dir / "right.jpg"
            crop_a.save(out_la, format="JPEG", quality=92)
            crop_b.save(out_rb, format="JPEG", quality=92)
            marker_path.write_text(
                json.dumps(
                    {
                        "is_placeholder": True,
                        "note": "Placeholder low-texture/non-overlapping crop for failure analysis test. Replace left.jpg and right.jpg with your own challenging pair before final submission.",
                        "left_sha256": sha256_file(out_la),
                        "right_sha256": sha256_file(out_rb),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print("[INFO] Generated labeled [PLACEHOLDER] challenging pair in data/input/challenging/.")

    return active_slots


def prepare_all_datasets(input_root: Path, out_root: Path) -> None:
    active_slots = bootstrap_structured_folders(input_root)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest_pairs = []
    for slot in active_slots:
        pid = slot["id"]
        slot_dir = input_root / slot.get("source_folder", pid)
        pair_files = find_pair_files(slot_dir)
        is_placeholder = (slot_dir / "placeholder_marker.json").exists()

        if pair_files is None:
            print(f"[SKIP] {pid:<15} : No left.jpg/right.jpg found yet in {slot_dir.as_posix()}")
            manifest_pairs.append(
                {
                    "id": pid,
                    "title_vi": slot["title_vi"],
                    "category": slot["category"],
                    "available": False,
                    "is_placeholder": False,
                    "resolutions": {},
                }
            )
            continue

        tag = " [PLACEHOLDER]" if is_placeholder else ""
        print(f"[PREP] {pid:<15}{tag} : {pair_files[0].as_posix()} + {pair_files[1].as_posix()}")
        res_map = prepare_pair(pair_files[0], pair_files[1], out_root / pid, standardize_names=True)

        manifest_pairs.append(
            {
                "id": pid,
                "title_vi": slot["title_vi"] + (" [PLACEHOLDER - Cần thay ảnh tự chụp]" if is_placeholder else ""),
                "category": slot["category"],
                "available": True,
                "is_placeholder": is_placeholder,
                "source_left": pair_files[0].as_posix(),
                "source_right": pair_files[1].as_posix(),
                "resolutions": res_map,
            }
        )

    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(
        json.dumps({"resolutions": RESOLUTIONS, "pairs": manifest_pairs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved dataset manifest to {manifest_path.as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crop image pairs to 16:9 and resize to Small/Medium/Large benchmark sets."
    )
    parser.add_argument("--prepare-all", action="store_true", help="Discover and prepare all structured pairs in data/input/")
    parser.add_argument("--input-root", default="data/input", help="Root input directory for --prepare-all")
    parser.add_argument("--left", default="data/input/indoor/left.jpg", help="Left input image (single-pair mode)")
    parser.add_argument("--right", default="data/input/indoor/right.jpg", help="Right input image (single-pair mode)")
    parser.add_argument("--out-dir", default="data/input_resized", help="Output base directory for resized sets")
    args = parser.parse_args()

    if args.prepare_all:
        prepare_all_datasets(Path(args.input_root), Path(args.out_dir))
    else:
        prepare_pair(Path(args.left), Path(args.right), Path(args.out_dir), standardize_names=False)


if __name__ == "__main__":
    main()
