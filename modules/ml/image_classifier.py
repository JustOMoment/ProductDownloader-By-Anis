import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import open_clip
import torch
from PIL import Image, ImageDraw

from modules.ml.feedback_manager import (
    IRRELEVANT_IMAGE_LABELS,
    RELEVANT_IMAGE_LABELS,
)

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_TRAINED_MODEL_PATH = BASE_DIR / "data" / "models" / "image_relevance_clf.joblib"

CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"

CATEGORY_PROMPTS: dict[str, list[str]] = {
    "Main product": [
        "a clean studio packshot photo of a single product isolated on a solid white background",
        "the primary hero e-commerce photograph of a retail product centered on white",
        "a crisp front view studio photograph of a product for an online store listing",
    ],
    "Secondary product": [
        "a lifestyle photograph showing a product being used in a real environment",
        "a close-up detail photo of a product surface, ports, buttons, or material texture",
        "an in-context e-commerce photo of a product placed on a desk, table, or room setting",
    ],
    "Product gallery": [
        "an additional e-commerce product gallery photograph showing product packaging or box",
        "a product displayed together with its retail box or packaging contents",
        "a catalog photo of a product shown in a variant view or kit presentation",
    ],
    "Technical image": [
        "a technical infographic graphic showing product specifications, charts, and icons",
        "a hardware feature diagram explaining internal components with labels and text",
        "a specification table or performance comparison chart graphic for a product",
    ],
    "Dimensions": [
        "a technical drawing with dimension arrows and size measurements in mm or cm",
        "a product outline blueprint showing width, height, depth, and thickness labels",
        "an annotated measurement diagram illustrating the physical dimensions of an item",
    ],
    "Alternate angle": [
        "a side view, rear view, or back panel studio photo of a product on a white background",
        "a top-down or angled perspective photograph of a product showing another side",
        "the back or profile view of a product taken for an e-commerce gallery",
    ],
    "Accessories": [
        "a flat-lay photo of included product accessories, cables, charger, or adapters",
        "spare parts, replacement heads, manual, and accessories included inside a product box",
        "small accessory items laid out neatly on a plain background",
    ],
    "Promotional banner": [
        "a wide promotional marketing banner advertisement with bold sale text and discount badge",
        "an e-commerce advertising graphic announcing a special offer, campaign, or discount",
        "a colorful commercial banner with promotional slogans and call-to-action elements",
    ],
    "Store logo": [
        "a minimalist company logo, brand emblem, or wordmark graphic on a plain background",
        "a retail store brand logo mark with simple vector shapes and typography",
        "a corporate identity emblem or trademark icon",
    ],
    "Icon": [
        "a tiny flat vector user interface icon, pictogram, or simple black-and-white symbol",
        "a small payment badge, shipping icon, warranty seal, or checkmark symbol",
        "a simple minimalist web icon on a solid background",
    ],
    "Recommended product": [
        "a screenshot or collage grid showing multiple different products with prices and titles",
        "a website product listing card featuring buy buttons, star ratings, and price tags",
        "an unrelated product recommendation banner displaying several retail items",
    ],
    "Irrelevant": [
        "an unrelated random photograph not showing a retail product",
        "an abstract decorative background pattern, solid blank frame, or texture",
        "a blurry unreadable image or plain text document page without product visuals",
    ],
}

ALL_LABELS: list[str] = list(RELEVANT_IMAGE_LABELS) + list(IRRELEVANT_IMAGE_LABELS)
RELEVANT_SET = set(RELEVANT_IMAGE_LABELS)
OCR_LABELS = {"Technical image", "Dimensions"}

_CLIP_CACHE: dict[str, Any] = {}
_TRAINED_MODEL_CACHE: dict[str, Any] = {"mtime": None, "path": None, "bundle": None}


def _get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_image_rgb(image_path: str | Path) -> Image.Image:
    """Deschide imaginea și aplatizează transparența pe fundal alb #FFFFFF."""
    with Image.open(image_path) as img:
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.getchannel("A"))
            return background
        return img.convert("RGB")


def _get_clip_bundle(
    model_name: str = CLIP_MODEL_NAME,
    pretrained: str = CLIP_PRETRAINED,
) -> dict[str, Any]:
    """Încarcă OpenCLIP o singură dată pe proces și precalculează vectorii text pentru categorii."""
    cache_key = f"{model_name}::{pretrained}"
    if cache_key in _CLIP_CACHE:
        return _CLIP_CACHE[cache_key]

    device = _get_device()
    print(
        f"[ML] Încarc modelul OpenCLIP {model_name} ({pretrained}) pe {device}...",
        flush=True,
    )
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
    )
    model = model.to(device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(model_name)

    text_features_list = []
    with torch.no_grad():
        for label in ALL_LABELS:
            prompts = CATEGORY_PROMPTS[label]
            tokens = tokenizer(prompts).to(device)
            feats = model.encode_text(tokens).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            mean_feat = feats.mean(dim=0, keepdim=True)
            mean_feat = mean_feat / mean_feat.norm(dim=-1, keepdim=True)
            text_features_list.append(mean_feat)

    text_matrix = torch.cat(text_features_list, dim=0)  # [num_labels, dim]

    bundle = {
        "model_name": model_name,
        "pretrained": pretrained,
        "device": device,
        "model": model,
        "preprocess": preprocess,
        "tokenizer": tokenizer,
        "text_matrix": text_matrix,
    }
    _CLIP_CACHE[cache_key] = bundle
    return bundle


def _load_trained_classifier(
    model_path: str | Path = DEFAULT_TRAINED_MODEL_PATH,
    expected_model_name: str = CLIP_MODEL_NAME,
    expected_pretrained: str = CLIP_PRETRAINED,
) -> dict[str, Any] | None:
    """Încarcă clasificatorul antrenat local din model_trainer.py, dacă există și e compatibil."""
    path = Path(model_path)
    if not path.exists():
        return None

    mtime = path.stat().st_mtime
    if (
        _TRAINED_MODEL_CACHE["path"] == str(path)
        and _TRAINED_MODEL_CACHE["mtime"] == mtime
    ):
        return _TRAINED_MODEL_CACHE["bundle"]

    try:
        bundle = joblib.load(path)
        if not isinstance(bundle, dict) or "classifier" not in bundle:
            return None
        if (
            bundle.get("clip_model_name") != expected_model_name
            or bundle.get("clip_pretrained") != expected_pretrained
        ):
            print(
                "[AVERTISMENT] Modelul local antrenat nu corespunde versiunii CLIP curente; "
                "folosesc clasificarea zero-shot.",
                flush=True,
            )
            return None
        _TRAINED_MODEL_CACHE["path"] = str(path)
        _TRAINED_MODEL_CACHE["mtime"] = mtime
        _TRAINED_MODEL_CACHE["bundle"] = bundle
        return bundle
    except Exception as exc:
        print(f"[AVERTISMENT] Nu s-a putut încărca modelul antrenat: {exc}", flush=True)
        return None


def extract_image_embeddings_batch(
    image_paths: list[str | Path],
    batch_size: int = 16,
) -> tuple[list[Path], np.ndarray, list[dict[str, Any]]]:
    """
    Calculează embedding-urile L2-normalizate (dim=512) pentru un lot de imagini.
    Returnează: (căi_valide, matrice_embeddings [N, D], erori).
    """
    bundle = _get_clip_bundle()
    model = bundle["model"]
    preprocess = bundle["preprocess"]
    device = bundle["device"]

    valid_paths: list[Path] = []
    tensors: list[torch.Tensor] = []
    errors: list[dict[str, Any]] = []

    for p in image_paths:
        path = Path(p)
        try:
            rgb = _load_image_rgb(path)
            tensors.append(preprocess(rgb))
            valid_paths.append(path)
        except Exception as exc:
            errors.append({"image_path": str(path), "error": str(exc)})

    if not tensors:
        return [], np.empty((0, 0), dtype=np.float32), errors

    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[i : i + batch_size]).to(device)
            feats = model.encode_image(batch).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            chunks.append(feats.cpu().numpy())

    embeddings = np.vstack(chunks).astype(np.float32)
    return valid_paths, embeddings, errors


def extract_image_embedding(image_path: str | Path) -> np.ndarray:
    """Calculează embedding-ul L2-normalizat pentru o singură imagine."""
    valid_paths, embeddings, errors = extract_image_embeddings_batch([image_path])
    if not valid_paths:
        msg = errors[0]["error"] if errors else "Eroare necunoscută la citirea imaginii."
        raise ValueError(msg)
    return embeddings[0]


def _encode_product_title(title: str) -> np.ndarray | None:
    clean = (title or "").strip()
    if not clean:
        return None
    bundle = _get_clip_bundle()
    device = bundle["device"]
    prompts = [f"a product photo of {clean[:120]}", clean[:120]]
    with torch.no_grad():
        tokens = bundle["tokenizer"](prompts).to(device)
        feats = bundle["model"].encode_text(tokens).float()
        feats = feats / feats.norm(dim=-1, keepdim=True)
        mean_feat = feats.mean(dim=0)
        mean_feat = mean_feat / mean_feat.norm()
        return mean_feat.cpu().numpy().astype(np.float32)


def _aspect_hint(path: Path) -> dict[str, Any]:
    try:
        with Image.open(path) as img:
            w, h = img.size
    except Exception:
        return {"width": 0, "height": 0, "aspect_ratio": 0.0, "is_banner_shape": False}
    ratio = round(w / h, 2) if h else 0.0
    is_banner = (ratio >= 2.8 and h <= 450) or (ratio <= 0.35 and w <= 450)
    return {
        "width": w,
        "height": h,
        "aspect_ratio": ratio,
        "is_banner_shape": is_banner,
    }


def classify_images(
    image_paths: list[str | Path],
    product_title: str = "",
    relevance_threshold: float = 0.50,
    ocr_prob_threshold: float = 0.22,
    use_trained_model: bool = True,
    trained_model_path: str | Path = DEFAULT_TRAINED_MODEL_PATH,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """
    Clasifică un lot de imagini de produs folosind OpenCLIP zero-shot și, dacă există,
    modelul antrenat local pe baza feedback-ului manual.
    """
    if not image_paths:
        return []

    bundle = _get_clip_bundle()
    text_matrix_np = bundle["text_matrix"].cpu().numpy()  # [num_labels, dim]

    valid_paths, embeddings, errors = extract_image_embeddings_batch(
        image_paths,
        batch_size=batch_size,
    )

    error_map = {e["image_path"]: e["error"] for e in errors}
    results_by_path: dict[str, dict[str, Any]] = {}

    for path_str, err_msg in error_map.items():
        results_by_path[path_str] = {
            "image_path": path_str,
            "filename": Path(path_str).name,
            "label": "Irrelevant",
            "is_relevant": False,
            "relevance_score": 0.0,
            "confidence": 0.0,
            "needs_ocr": False,
            "ocr_probability": 0.0,
            "title_similarity": None,
            "decision_source": "error",
            "top_scores": [],
            "width": 0,
            "height": 0,
            "aspect_ratio": 0.0,
            "error": err_msg,
        }

    if valid_paths:
        logits = 100.0 * (embeddings @ text_matrix_np.T)
        logits_shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits_shifted)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

        title_vec = _encode_product_title(product_title)
        title_sims = (embeddings @ title_vec) if title_vec is not None else None

        trained_bundle = (
            _load_trained_classifier(trained_model_path)
            if use_trained_model
            else None
        )
        trained_probs = None
        if trained_bundle is not None:
            clf = trained_bundle["classifier"]
            classes = list(clf.classes_)
            if 1 in classes:
                pos_idx = classes.index(1)
                trained_probs = clf.predict_proba(embeddings)[:, pos_idx]

        rel_indices = [i for i, lbl in enumerate(ALL_LABELS) if lbl in RELEVANT_SET]
        ocr_indices = [i for i, lbl in enumerate(ALL_LABELS) if lbl in OCR_LABELS]

        for idx, path in enumerate(valid_paths):
            row_probs = probs[idx]
            sorted_idx = np.argsort(row_probs)[::-1]
            top_idx = int(sorted_idx[0])
            predicted_label = ALL_LABELS[top_idx]
            top_conf = float(row_probs[top_idx])

            zero_shot_rel = float(np.sum(row_probs[rel_indices]))
            ocr_prob = float(np.sum(row_probs[ocr_indices]))

            if trained_probs is not None:
                trained_rel = float(trained_probs[idx])
                # Combinare conservatoare: 60% model antrenat + 40% zero-shot
                final_rel = 0.60 * trained_rel + 0.40 * zero_shot_rel
                decision_source = "hybrid_trained"
            else:
                trained_rel = None
                final_rel = zero_shot_rel
                decision_source = "zero_shot"

            meta = _aspect_hint(path)
            is_relevant = final_rel >= relevance_threshold
            if meta["is_banner_shape"] and predicted_label == "Promotional banner":
                is_relevant = False

            top_scores = [
                {"label": ALL_LABELS[int(i)], "score": round(float(row_probs[int(i)]), 4)}
                for i in sorted_idx[:3]
            ]

            results_by_path[str(path)] = {
                "image_path": str(path),
                "filename": path.name,
                "label": predicted_label,
                "is_relevant": bool(is_relevant),
                "relevance_score": round(final_rel, 4),
                "zero_shot_relevance": round(zero_shot_rel, 4),
                "trained_relevance": round(trained_rel, 4) if trained_rel is not None else None,
                "confidence": round(top_conf, 4),
                "needs_ocr": bool(
                    predicted_label in OCR_LABELS or ocr_prob >= ocr_prob_threshold
                ),
                "ocr_probability": round(ocr_prob, 4),
                "title_similarity": round(float(title_sims[idx]), 4) if title_sims is not None else None,
                "decision_source": decision_source,
                "top_scores": top_scores,
                "width": meta["width"],
                "height": meta["height"],
                "aspect_ratio": meta["aspect_ratio"],
                "error": None,
            }

    return [results_by_path[str(Path(p))] for p in image_paths]


def classify_image(
    image_path: str | Path,
    product_title: str = "",
    relevance_threshold: float = 0.50,
    use_trained_model: bool = True,
) -> dict[str, Any]:
    """Clasifică o singură imagine."""
    return classify_images(
        [image_path],
        product_title=product_title,
        relevance_threshold=relevance_threshold,
        use_trained_model=use_trained_model,
    )[0]


def _run_self_test() -> None:
    """Test rapid: descarcă/încarcă OpenCLIP și clasifică imagini sintetice (sau un folder real)."""
    if len(sys.argv) > 1:
        target = Path(sys.argv[1].strip('"').strip("'"))
        if target.is_dir():
            paths = sorted(
                p for p in target.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".avif")
            )
        elif target.is_file():
            paths = [target]
        else:
            print(f"[EROARE] Calea nu există: {target}")
            return
        results = classify_images(paths, product_title=target.name)
        for r in results:
            print(
                f"  {r['filename']} -> {r['label']} | rel={r['relevance_score']:.2f} "
                f"| keep={r['is_relevant']} | ocr={r['needs_ocr']} | top={r['top_scores']}"
            )
        return

    tmp_dir = BASE_DIR / "data" / "_test_clip"
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        # 1. Simulare packshot produs pe fundal alb
        prod_img = Image.new("RGB", (600, 600), (255, 255, 255))
        d = ImageDraw.Draw(prod_img)
        d.rectangle([160, 140, 440, 340], fill=(40, 44, 52), outline=(20, 20, 20), width=4)
        d.polygon([(110, 420), (490, 420), (440, 345), (160, 345)], fill=(140, 145, 155))
        p_prod = tmp_dir / "packshot.png"
        prod_img.save(p_prod)

        # 2. Simulare banner promoțional lat
        banner_img = Image.new("RGB", (1000, 220), (220, 30, 30))
        d2 = ImageDraw.Draw(banner_img)
        d2.rectangle([20, 20, 980, 200], outline=(255, 220, 0), width=8)
        d2.text((340, 95), "MEGA SALE -50% OFFER", fill=(255, 255, 255))
        p_banner = tmp_dir / "banner.png"
        banner_img.save(p_banner)

        results = classify_images([p_prod, p_banner], product_title="Gaming Laptop")
        emb = extract_image_embedding(p_prod)
        print(f"[OK] OpenCLIP incarcat | embedding shape: {emb.shape}")
        for r in results:
            print(
                f"  {r['filename']} -> {r['label']} | rel={r['relevance_score']:.2f} "
                f"| keep={r['is_relevant']} | ocr={r['needs_ocr']} | src={r['decision_source']}"
            )
            print(f"     top_3: {r['top_scores']}")
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    _run_self_test()