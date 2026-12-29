import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from modules.ml.feedback_manager import (
    DEFAULT_DATASET_PATH,
    MIN_SAMPLES_PER_CLASS,
    get_feedback_stats,
    get_image_feedback,
    record_image_feedback,
)

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = BASE_DIR / "data" / "models"
DEFAULT_MODEL_PATH = DEFAULT_MODELS_DIR / "image_relevance_clf.joblib"

EmbeddingExtractor = Callable[
    [list[str | Path], int],
    tuple[list[Path], np.ndarray, list[dict[str, Any]]],
]


def _get_clip_config() -> tuple[str, str, Path]:
    """Importă lazy constantele CLIP din image_classifier pentru a păstra sincronizarea."""
    from modules.ml.image_classifier import (
        CLIP_MODEL_NAME,
        CLIP_PRETRAINED,
        DEFAULT_TRAINED_MODEL_PATH,
    )

    return CLIP_MODEL_NAME, CLIP_PRETRAINED, DEFAULT_TRAINED_MODEL_PATH


def get_model_info(
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Returnează starea modelului antrenat local și metadatele sale, fără a rula antrenare."""
    path = Path(model_path)
    meta_path = path.with_suffix(".meta.json")
    info: dict[str, Any] = {
        "model_path": str(path),
        "meta_path": str(meta_path),
        "exists": path.exists(),
        "compatible": None,
        "metadata": None,
    }
    if not path.exists():
        return info

    metadata: dict[str, Any] | None = None
    if meta_path.exists():
        try:
            loaded_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded_meta, dict):
                metadata = loaded_meta
        except Exception:
            metadata = None

    if metadata is None:
        try:
            bundle = joblib.load(path)
            if isinstance(bundle, dict):
                metadata = {
                    k: v for k, v in bundle.items() if k not in ("classifier", "sample_ids")
                }
        except Exception as exc:
            info["error"] = f"Nu s-a putut citi modelul salvat: {exc}"
            return info

    clip_name, clip_pretrained, _ = _get_clip_config()
    info["metadata"] = metadata
    info["compatible"] = (
        metadata.get("clip_model_name") == clip_name
        and metadata.get("clip_pretrained") == clip_pretrained
    )
    return info


def get_training_status(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    """Combină statisticile feedback-ului cu starea modelului curent."""
    return {
        "feedback": get_feedback_stats(dataset_path),
        "model": get_model_info(model_path),
    }


def _save_bundle_atomic(
    bundle: dict[str, Any],
    model_path: Path,
) -> tuple[Path, Path]:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = model_path.with_suffix(".meta.json")

    if model_path.exists():
        backup_path = model_path.with_suffix(".prev.joblib")
        try:
            shutil.copy2(model_path, backup_path)
        except Exception:
            pass

    tmp_model = model_path.with_suffix(model_path.suffix + ".tmp")
    joblib.dump(bundle, tmp_model)
    tmp_model.replace(model_path)

    meta_payload = {
        k: v for k, v in bundle.items() if k != "classifier"
    }
    tmp_meta = meta_path.with_suffix(meta_path.suffix + ".tmp")
    tmp_meta.write_text(
        json.dumps(meta_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_meta.replace(meta_path)
    return model_path, meta_path


def train_relevance_model(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    min_per_class: int = MIN_SAMPLES_PER_CLASS,
    batch_size: int = 16,
    c_value: float = 2.0,
    embedding_extractor: EmbeddingExtractor | None = None,
) -> dict[str, Any]:
    """
    Antrenează un clasificator LogisticRegression peste embedding-urile CLIP ViT-B-32
    pe baza imaginilor etichetate manual în feedback_dataset.json.
    """
    entries = get_image_feedback(only_existing_files=True, dataset_path=dataset_path)
    raw_pos = sum(1 for e in entries if e.get("is_relevant"))
    raw_neg = len(entries) - raw_pos

    if raw_pos < min_per_class or raw_neg < min_per_class:
        return {
            "trained": False,
            "reason": (
                f"Feedback insuficient pentru antrenare: {raw_pos} relevante și "
                f"{raw_neg} irelevante (minim necesar: {min_per_class} din fiecare clasă)."
            ),
            "n_relevant": raw_pos,
            "n_irrelevant": raw_neg,
            "min_per_class": min_per_class,
        }

    clip_name, clip_pretrained, _ = _get_clip_config()
    if embedding_extractor is None:
        from modules.ml.image_classifier import extract_image_embeddings_batch

        extractor = extract_image_embeddings_batch
    else:
        extractor = embedding_extractor

    path_to_entry: dict[str, dict[str, Any]] = {}
    ordered_paths: list[str] = []
    for entry in entries:
        resolved = str(Path(entry["resolved_path"]).resolve())
        if resolved not in path_to_entry:
            path_to_entry[resolved] = entry
            ordered_paths.append(resolved)

    valid_paths, embeddings, extract_errors = extractor(ordered_paths, batch_size)
    if not valid_paths or embeddings.size == 0:
        return {
            "trained": False,
            "reason": "Nu s-au putut calcula embedding-uri valide pentru imaginile din dataset.",
            "errors": extract_errors,
        }

    labels: list[int] = []
    label_counts: dict[str, int] = {}
    sample_ids: list[str] = []
    kept_indices: list[int] = []

    for idx, p in enumerate(valid_paths):
        entry = path_to_entry.get(str(p.resolve()))
        if entry is None:
            continue
        kept_indices.append(idx)
        labels.append(1 if entry.get("is_relevant") else 0)
        cat = str(entry.get("label", "Unknown"))
        label_counts[cat] = label_counts.get(cat, 0) + 1
        sample_ids.append(str(entry.get("id", "")))

    X = embeddings[kept_indices].astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    if n_pos < min_per_class or n_neg < min_per_class:
        return {
            "trained": False,
            "reason": (
                f"După eliminarea fișierelor invalide au rămas doar {n_pos} relevante "
                f"și {n_neg} irelevante (minim necesar: {min_per_class} din fiecare clasă)."
            ),
            "n_relevant": n_pos,
            "n_irrelevant": n_neg,
            "skipped_errors": len(extract_errors),
        }

    # Validare încrucișată stratificată (out-of-fold)
    n_splits = min(5, n_pos, n_neg)
    metrics: dict[str, Any] = {
        "cv_folds": int(n_splits),
        "cv_accuracy": None,
        "cv_precision": None,
        "cv_recall": None,
        "cv_f1": None,
    }
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_clf = LogisticRegression(
            C=c_value,
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )
        oof_preds = cross_val_predict(cv_clf, X, y, cv=skf, method="predict")
        metrics["cv_accuracy"] = round(float(accuracy_score(y, oof_preds)), 4)
        metrics["cv_precision"] = round(float(precision_score(y, oof_preds, zero_division=0)), 4)
        metrics["cv_recall"] = round(float(recall_score(y, oof_preds, zero_division=0)), 4)
        metrics["cv_f1"] = round(float(f1_score(y, oof_preds, zero_division=0)), 4)

    # Antrenare finală pe toate exemplele validate
    clf = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )
    clf.fit(X, y)

    train_preds = clf.predict(X)
    metrics["train_accuracy"] = round(float(accuracy_score(y, train_preds)), 4)
    metrics["train_f1"] = round(float(f1_score(y, train_preds, zero_division=0)), 4)

    bundle: dict[str, Any] = {
        "version": 1,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "clip_model_name": clip_name,
        "clip_pretrained": clip_pretrained,
        "classifier_type": "LogisticRegression",
        "c_value": float(c_value),
        "classifier": clf,
        "classes": [int(c) for c in clf.classes_],
        "embedding_dim": int(X.shape[1]),
        "n_samples": int(len(y)),
        "n_relevant": n_pos,
        "n_irrelevant": n_neg,
        "cv_folds": int(n_splits),
        "metrics": metrics,
        "label_distribution": label_counts,
        "dataset_path": str(Path(dataset_path)),
        "sample_ids": sample_ids,
    }

    saved_model, saved_meta = _save_bundle_atomic(bundle, Path(model_path))

    return {
        "trained": True,
        "model_path": str(saved_model),
        "meta_path": str(saved_meta),
        "n_samples": int(len(y)),
        "n_relevant": n_pos,
        "n_irrelevant": n_neg,
        "skipped_errors": len(extract_errors),
        "metrics": metrics,
        "label_distribution": label_counts,
    }


def _run_self_test() -> None:
    """Test izolat fără descărcare/rulare CLIP: verifică antrenarea, salvarea și încărcarea în image_classifier."""
    tmp_dir = BASE_DIR / "data" / "_test_trainer"
    tmp_dataset = tmp_dir / "feedback_dataset.json"
    tmp_model = tmp_dir / "image_relevance_clf.joblib"

    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        rel_files: set[str] = set()

        for i in range(6):
            p_rel = tmp_dir / f"rel_{i}.bin"
            p_rel.write_bytes(f"relevant-bytes-{i}".encode("utf-8"))
            entry = record_image_feedback(
                p_rel,
                is_relevant=True,
                label="Main product" if i < 3 else "Dimensions",
                product_name="Test Product",
                dataset_path=tmp_dataset,
            )
            rel_files.add(str((tmp_dir / "feedback_images" / f"{entry['id']}.bin").resolve()))

            p_irr = tmp_dir / f"irr_{i}.bin"
            p_irr.write_bytes(f"irrelevant-bytes-{i}".encode("utf-8"))
            record_image_feedback(
                p_irr,
                is_relevant=False,
                label="Promotional banner" if i < 3 else "Store logo",
                product_name="Test Product",
                dataset_path=tmp_dataset,
            )

        # 1. Verificare prag minim (trebuie să refuze dacă cere 10 per clasă)
        not_ready = train_relevance_model(
            dataset_path=tmp_dataset,
            model_path=tmp_model,
            min_per_class=10,
        )
        assert not_ready["trained"] is False, "Trebuia să refuze antrenarea sub prag."

        # 2. Extractor sintetic (512-dim, L2-normalizat) separat liniar pentru verificare rapidă
        rng = np.random.default_rng(42)

        def fake_extractor(
            image_paths: list[str | Path],
            batch_size: int = 16,
        ) -> tuple[list[Path], np.ndarray, list[dict[str, Any]]]:
            paths_out: list[Path] = []
            vecs: list[np.ndarray] = []
            for p_raw in image_paths:
                p = Path(p_raw)
                v = rng.normal(0.0, 0.08, size=512).astype(np.float32)
                v[0] += 1.0 if str(p.resolve()) in rel_files else -1.0
                v /= np.linalg.norm(v)
                paths_out.append(p)
                vecs.append(v)
            return paths_out, np.vstack(vecs), []

        train_res = train_relevance_model(
            dataset_path=tmp_dataset,
            model_path=tmp_model,
            min_per_class=5,
            embedding_extractor=fake_extractor,
        )
        assert train_res["trained"] is True, f"Antrenarea a eșuat: {train_res}"
        assert tmp_model.exists() and Path(train_res["meta_path"]).exists()
        assert train_res["metrics"]["cv_accuracy"] >= 0.9

        # 3. Verificare compatibilitate directă cu loader-ul din image_classifier.py
        from modules.ml.image_classifier import _load_trained_classifier

        loaded = _load_trained_classifier(tmp_model)
        assert loaded is not None, "image_classifier nu a putut încărca modelul antrenat."
        assert 1 in list(loaded["classifier"].classes_)

        info = get_model_info(tmp_model)
        assert info["exists"] is True and info["compatible"] is True

        print("[OK] model_trainer self-test reusit!")
        print(json.dumps(train_res, indent=2, ensure_ascii=False))
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Antrenează clasificatorul local de relevanță peste embedding-urile OpenCLIP."
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Afișează statisticile de feedback și starea modelului local antrenat.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Antrenează modelul pe baza data/feedback_dataset.json.",
    )
    parser.add_argument(
        "--min-per-class",
        type=int,
        default=MIN_SAMPLES_PER_CLASS,
        help="Numărul minim de imagini per clasă (relevante / irelevante).",
    )
    args = parser.parse_args()

    if args.status:
        print(json.dumps(get_training_status(), indent=2, ensure_ascii=False))
        return

    if args.train:
        result = train_relevance_model(min_per_class=args.min_per_class)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    _run_self_test()


if __name__ == "__main__":
    main()