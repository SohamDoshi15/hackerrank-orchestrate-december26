from __future__ import annotations

import re
from pathlib import Path

from loader import DEFAULT_DATASET_DIR
from models import CaseBundle, CreativeAsset


_VISUAL_TRIGGER_RE = re.compile(
    r"\b(phone shot|cup|still|image|photo|opening shot|opening scene|frame|visual|shown|color|background|shirt|bottle|screenshot|timestamp)\b",
    re.IGNORECASE,
)

MAX_INLINE_MEDIA_BYTES = 15 * 1024 * 1024


def needs_media_inspection(bundle: CaseBundle) -> bool:
    """Trigger multimodal inspection only when question/brief asks about visual/audio details not in ad_copy."""
    text = f"{bundle.request.question}\n{bundle.brief.raw_markdown}"
    return bool(_VISUAL_TRIGGER_RE.search(text))


def select_authorized_media_assets(
    bundle: CaseBundle,
    dataset_dir: Path | str = DEFAULT_DATASET_DIR,
    max_assets: int = 4,
) -> list[CreativeAsset]:
    """Resolve media paths strictly from authorized bundle.ads; never accept LLM-supplied paths."""
    if not needs_media_inspection(bundle):
        return []

    base = Path(dataset_dir)
    # Prioritize campaign ads that actually ran in bundle.deliveries, then remaining campaign ads
    delivered_ads = {d.ad_id for d in bundle.deliveries}
    ordered_ads = sorted(
        bundle.ads,
        key=lambda a: (0 if a.ad_source == "campaign" else 1, 0 if a.ad_id in delivered_ads else 1, a.ad_id),
    )

    assets: list[CreativeAsset] = []
    for ad in ordered_ads:
        if len(assets) >= max_assets:
            break
        resolved = base / ad.media_path
        ext = resolved.suffix.lower()
        mtype = "image" if ext in {".jpg", ".jpeg", ".png"} else "video" if ext == ".mp4" else "other"
        exists = resolved.exists() and resolved.is_file() and resolved.stat().st_size <= MAX_INLINE_MEDIA_BYTES
        if exists and mtype in {"image", "video"}:
            assets.append(
                CreativeAsset(
                    ad_id=ad.ad_id,
                    media_path=ad.media_path,
                    resolved_path=str(resolved),
                    media_type=mtype,  # type: ignore[arg-type]
                    exists=True,
                )
            )
    return assets
