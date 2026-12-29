import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = BASE_DIR / "data" / "feedback_dataset.json"

RELEVANT_IMAGE_LABELS = (
    "Main product",
    "Secondary product",
    "Product gallery",
    "Technical image",
    "Dimensions",
    "Alternate angle",
    "Accessories",
)

IRRELEVANT_IMAGE_LABELS = (
    "Promotional banner",
    "Store logo",
    "Icon",
    "Recommended product",
    "Irrelevant",
)

MIN_SAMPLES_PER_CLASS = 5


def _empty_dataset() -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "images": [],
        "specifications": [],
    }


def _file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _spec_hash(source_url: str, name: str, value: str) -> str:
    raw = f"{source_url.strip().lower()}|{name.strip().lower()}|{value.strip().lower()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _to_stored_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(BASE_DIR).as_posix()
    except ValueError:
        return str(resolved)


def resolve_stored_path(stored_path: str) -> Path:
    p = Path(stored_path)
    if p.is_absolute():
        return p
    return BASE_DIR / p


def load_dataset(dataset_path: str | Path = DEFAULT_DATASET_PATH) -> dict[str, Any]:
    """Încarcă dataset-ul local de feedback sau returnează unul gol dacă nu există."""
    path = Path(dataset_path)
    if not path.exists():
        return _empty_dataset()

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Structură JSON invalidă (se aștepta un obiect).")
        data.setdefault("version", 1)
        data.setdefault("updated_at", datetime.now().isoformat(timespec="seconds"))
        data.setdefault("images", [])
        data.setdefault("specifications", [])
        return data
    except Exception as exc:
        backup_path = path.with_suffix(
            f".corrupted_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        try:
            shutil.copy2(path, backup_path)
            print(
                f"[AVERTISMENT] Dataset-ul de feedback era corupt ({exc}). "
                f"Copie de siguranță salvată în: {backup_path}"
            )
        except Exception:
            print(f"[AVERTISMENT] Nu s-a putut citi dataset-ul de feedback: {exc}")
        return _empty_dataset()


def save_dataset(
    dataset: dict[str, Any],
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
) -> Path:
    """Salvează dataset-ul atomic (fișier temporar + înlocuire) în format UTF-8."""
    path = Path(dataset_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset["updated_at"] = datetime.now().isoformat(timespec="seconds")

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(dataset, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(path)
    return path


def record_image_feedback(
    image_path: str | Path,
    is_relevant: bool,
    label: str | None = None,
    product_name: str = "",
    source_url: str = "",
    predicted_label: str = "",
    predicted_score: float | None = None,
    note: str = "",
    copy_to_dataset: bool = True,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    images_dir: str | Path | None = None,
) -> dict[str, Any]:
    """
    Salvează sau actualizează eticheta manuală pentru o imagine.
    Nu declanșează antrenare automată; datele sunt folosite ulterior de model_trainer.py.
    """
    src = Path(image_path)
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Imaginea nu a fost găsită: {src}")

    img_hash = _file_sha256(src)
    final_label = (label or "").strip()
    if not final_label:
        final_label = "Product gallery" if is_relevant else "Irrelevant"

    stored_path = _to_stored_path(src)
    if copy_to_dataset:
        target_dir = (
            Path(images_dir)
            if images_dir is not None
            else Path(dataset_path).parent / "feedback_images"
        )
        target_dir.mkdir(parents=True, exist_ok=True)
        ext = src.suffix.lower() or ".jpg"
        dst = target_dir / f"{img_hash[:16]}{ext}"
        if src.resolve() != dst.resolve() and not dst.exists():
            shutil.copy2(src, dst)
        stored_path = _to_stored_path(dst)

    entry: dict[str, Any] = {
        "id": img_hash[:16],
        "sha256": img_hash,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "product_name": product_name.strip(),
        "source_url": source_url.strip(),
        "image_path": stored_path,
        "original_path": _to_stored_path(src),
        "is_relevant": bool(is_relevant),
        "label": final_label,
        "predicted_label": predicted_label.strip(),
        "predicted_score": round(float(predicted_score), 4) if predicted_score is not None else None,
        "note": note.strip(),
    }

    dataset = load_dataset(dataset_path)
    images = dataset["images"]
    for idx, existing in enumerate(images):
        if existing.get("sha256") == img_hash:
            images[idx] = entry
            save_dataset(dataset, dataset_path)
            return entry

    images.append(entry)
    save_dataset(dataset, dataset_path)
    return entry


def record_spec_feedback(
    name: str,
    value: str,
    is_correct: bool,
    category: str = "General",
    source: str = "HTML",
    confidence: str = "",
    corrected_value: str = "",
    product_name: str = "",
    source_url: str = "",
    note: str = "",
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
) -> dict[str, Any]:
    """Salvează sau actualizează verificarea manuală pentru o specificație extrasă."""
    clean_name = name.strip()
    clean_value = value.strip()
    if not clean_name:
        raise ValueError("Numele specificației nu poate fi gol.")

    entry_id = _spec_hash(source_url, clean_name, clean_value)
    entry: dict[str, Any] = {
        "id": entry_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "product_name": product_name.strip(),
        "source_url": source_url.strip(),
        "category": category.strip() or "General",
        "name": clean_name,
        "value": clean_value,
        "source": source.strip() or "HTML",
        "confidence": confidence.strip(),
        "is_correct": bool(is_correct),
        "corrected_value": corrected_value.strip(),
        "note": note.strip(),
    }

    dataset = load_dataset(dataset_path)
    specs = dataset["specifications"]
    for idx, existing in enumerate(specs):
        if existing.get("id") == entry_id:
            specs[idx] = entry
            save_dataset(dataset, dataset_path)
            return entry

    specs.append(entry)
    save_dataset(dataset, dataset_path)
    return entry


def get_image_feedback(
    only_existing_files: bool = True,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
) -> list[dict[str, Any]]:
    """Returnează intrările de feedback pentru imagini (opțional filtrate pe fișiere existente)."""
    dataset = load_dataset(dataset_path)
    items: list[dict[str, Any]] = []
    for entry in dataset["images"]:
        resolved = resolve_stored_path(entry.get("image_path", ""))
        if only_existing_files and not resolved.exists():
            continue
        item = dict(entry)
        item["resolved_path"] = str(resolved)
        items.append(item)
    return items


def get_spec_feedback(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
) -> list[dict[str, Any]]:
    """Returnează toate intrările de feedback pentru specificații."""
    return list(load_dataset(dataset_path)["specifications"])


def remove_feedback_entry(
    kind: str,
    entry_id: str,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
) -> bool:
    """Șterge o intrare din dataset ('images' sau 'specifications') după ID."""
    if kind not in ("images", "specifications"):
        raise ValueError("Parametrul 'kind' trebuie să fie 'images' sau 'specifications'.")

    dataset = load_dataset(dataset_path)
    before = len(dataset[kind])
    dataset[kind] = [item for item in dataset[kind] if item.get("id") != entry_id]
    if len(dataset[kind]) < before:
        save_dataset(dataset, dataset_path)
        return True
    return False


def get_feedback_stats(dataset_path: str | Path = DEFAULT_DATASET_PATH) -> dict[str, Any]:
    """Calculează statistici despre feedback-ul colectat și disponibilitatea pentru antrenare."""
    dataset = load_dataset(dataset_path)
    images = dataset["images"]
    specs = dataset["specifications"]

    img_relevant = sum(1 for x in images if x.get("is_relevant"))
    img_irrelevant = len(images) - img_relevant
    img_labels: dict[str, int] = {}
    for x in images:
        lbl = x.get("label", "Unknown")
        img_labels[lbl] = img_labels.get(lbl, 0) + 1

    spec_correct = sum(1 for x in specs if x.get("is_correct"))
    spec_incorrect = len(specs) - spec_correct
    spec_sources: dict[str, int] = {}
    for x in specs:
        src = x.get("source", "Unknown")
        spec_sources[src] = spec_sources.get(src, 0) + 1

    ready = img_relevant >= MIN_SAMPLES_PER_CLASS and img_irrelevant >= MIN_SAMPLES_PER_CLASS

    return {
        "dataset_path": str(Path(dataset_path)),
        "images_total": len(images),
        "images_relevant": img_relevant,
        "images_irrelevant": img_irrelevant,
        "images_by_label": img_labels,
        "specs_total": len(specs),
        "specs_correct": spec_correct,
        "specs_incorrect": spec_incorrect,
        "specs_by_source": spec_sources,
        "ready_for_training": ready,
        "min_per_class": MIN_SAMPLES_PER_CLASS,
    }


def _run_self_test() -> None:
    """Test izolat (folosește un folder temporar și îl șterge la final)."""
    tmp_dir = BASE_DIR / "data" / "_test_feedback"
    tmp_dataset = tmp_dir / "feedback_dataset.json"
    tmp_img_a = tmp_dir / "sample_product.bin"
    tmp_img_b = tmp_dir / "sample_logo.bin"

    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_img_a.write_bytes(b"fake-image-product-bytes")
        tmp_img_b.write_bytes(b"fake-image-logo-bytes")

        record_image_feedback(
            tmp_img_a,
            is_relevant=True,
            label="Main product",
            product_name="Test Laptop",
            source_url="https://example.com/laptop",
            predicted_label="Product gallery",
            predicted_score=0.91,
            dataset_path=tmp_dataset,
        )
        # Re-etichetare pentru același fișier -> trebuie să actualizeze, nu să dubleze
        record_image_feedback(
            tmp_img_a,
            is_relevant=True,
            label="Main product",
            product_name="Test Laptop",
            source_url="https://example.com/laptop",
            predicted_label="Main product",
            predicted_score=0.98,
            dataset_path=tmp_dataset,
        )
        record_image_feedback(
            tmp_img_b,
            is_relevant=False,
            label="Store logo",
            product_name="Test Laptop",
            source_url="https://example.com/laptop",
            dataset_path=tmp_dataset,
        )
        record_spec_feedback(
            name="RAM",
            value="16 GB DDR5",
            is_correct=True,
            category="Memorie",
            source="HTML Table",
            source_url="https://example.com/laptop",
            dataset_path=tmp_dataset,
        )
        record_spec_feedback(
            name="Greutate",
            value="99 kg",
            is_correct=False,
            corrected_value="2.1 kg",
            category="Dimensiuni",
            source="OCR",
            source_url="https://example.com/laptop",
            dataset_path=tmp_dataset,
        )

        stats = get_feedback_stats(tmp_dataset)
        assert stats["images_total"] == 2, f"Așteptat 2 imagini, primit {stats['images_total']}"
        assert stats["specs_total"] == 2, f"Așteptat 2 specificații, primit {stats['specs_total']}"
        assert len(get_image_feedback(only_existing_files=True, dataset_path=tmp_dataset)) == 2
        print("[OK] feedback_manager self-test reusit!")
        print("Statistici:", json.dumps(stats, indent=2, ensure_ascii=False))
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    _run_self_test()