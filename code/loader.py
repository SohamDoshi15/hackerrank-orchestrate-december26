from __future__ import annotations

import csv
import math
import sqlite3
from pathlib import Path
from typing import Iterable

from models import (
    ABTestRecord,
    AdLimitSnapshot,
    AdRecord,
    CampaignBrief,
    CaseBundle,
    CreativeAsset,
    DeliveryRecord,
    OutcomeSnapshot,
    RequestRecord,
    ScopeRecord,
    SecondarySnapshot,
    VideoSegmentMetric,
)


DEFAULT_DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"


def _opt_float(val: str | None) -> float | None:
    if val is None or val == "" or str(val).lower() == "nan":
        return None
    f = float(val)
    return None if math.isnan(f) else f


class DatasetLoader:
    """Deterministic, read-only loader enforcing as_of cutoffs and case isolation."""

    def __init__(self, dataset_dir: Path | str = DEFAULT_DATASET_DIR) -> None:
        self.dataset_dir = Path(dataset_dir)
        self._brief_index: dict[str, Path] | None = None

    def _connect(self, db_name: str) -> sqlite3.Connection:
        db_path = self.dataset_dir / db_name
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con

    def load_request(
        self,
        case_id: str,
        csv_filename: str = "marketing_requests.csv",
    ) -> RequestRecord:
        csv_path = self.dataset_dir / csv_filename
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row["case_id"] == case_id:
                    return RequestRecord(
                        case_id=row["case_id"],
                        campaign_id=row["campaign_id"],
                        question=row["question"],
                        as_of=row["as_of"],
                        decision_deadline=row["decision_deadline"],
                        budget_usd=float(row["budget_usd"]),
                        objective=row["objective"],  # type: ignore[arg-type]
                        success_event=row["success_event"],
                        outcome_value_usd=_opt_float(row.get("outcome_value_usd")),
                        incentive_cost_usd=_opt_float(row.get("incentive_cost_usd")),
                        secondary_metric=row["secondary_metric"],
                        secondary_operator=row["secondary_operator"],  # type: ignore[arg-type]
                        secondary_limit_pct=float(row["secondary_limit_pct"]),
                    )
        raise KeyError(f"case_id '{case_id}' not found in {csv_path}")

    def load_all_requests(
        self,
        csv_filename: str = "marketing_requests.csv",
    ) -> list[RequestRecord]:
        csv_path = self.dataset_dir / csv_filename
        records: list[RequestRecord] = []
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(
                    RequestRecord(
                        case_id=row["case_id"],
                        campaign_id=row["campaign_id"],
                        question=row["question"],
                        as_of=row["as_of"],
                        decision_deadline=row["decision_deadline"],
                        budget_usd=float(row["budget_usd"]),
                        objective=row["objective"],  # type: ignore[arg-type]
                        success_event=row["success_event"],
                        outcome_value_usd=_opt_float(row.get("outcome_value_usd")),
                        incentive_cost_usd=_opt_float(row.get("incentive_cost_usd")),
                        secondary_metric=row["secondary_metric"],
                        secondary_operator=row["secondary_operator"],  # type: ignore[arg-type]
                        secondary_limit_pct=float(row["secondary_limit_pct"]),
                    )
                )
        return records

    def load_campaign_brief(self, campaign_id: str) -> CampaignBrief:
        if self._brief_index is None:
            self._brief_index = {}
            briefs_dir = self.dataset_dir / "campaign_briefs"
            for md_file in sorted(briefs_dir.glob("*.md")):
                text = md_file.read_text(encoding="utf-8")
                for line in text.splitlines():
                    if "Campaign ID" in line and "`" in line:
                        cid = line.split("`")[1].strip()
                        self._brief_index[cid] = md_file
                        break

        if campaign_id not in self._brief_index:
            raise KeyError(f"campaign_id '{campaign_id}' brief not found")

        path = self._brief_index[campaign_id]
        text = path.read_text(encoding="utf-8")
        first_line = text.splitlines()[0].lstrip("# ").strip() if text else campaign_id
        return CampaignBrief(
            campaign_id=campaign_id,
            title=first_line,
            raw_markdown=text,
            file_path=str(path),
        )

    def load_campaign_ads(
        self,
        campaign_id: str,
        include_peers: bool = True,
    ) -> list[AdRecord]:
        with self._connect("ads.sqlite") as con:
            if include_peers:
                rows = con.execute(
                    "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                    (campaign_id,),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM ads WHERE campaign_id = ? AND ad_source = 'campaign' ORDER BY ad_id",
                    (campaign_id,),
                ).fetchall()
        return [AdRecord(**dict(r)) for r in rows]

    def load_case_scopes(
        self,
        case_id: str,
        include_peer_scopes: bool = False,
    ) -> list[ScopeRecord]:
        with self._connect("case_scopes.sqlite") as con:
            if include_peer_scopes:
                rows = con.execute(
                    "SELECT * FROM case_scopes WHERE case_id = ? OR case_id IS NULL ORDER BY scope_id",
                    (case_id,),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                    (case_id,),
                ).fetchall()
        return [ScopeRecord(**dict(r)) for r in rows]

    def load_delivery_records(
        self,
        case_id: str,
        as_of: str,
    ) -> list[DeliveryRecord]:
        scopes = self.load_case_scopes(case_id, include_peer_scopes=False)
        scope_ids = [s.scope_id for s in scopes]
        if not scope_ids:
            return []
        placeholders = ",".join("?" for _ in scope_ids)
        with self._connect("delivery_report.sqlite") as con:
            rows = con.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({placeholders})
                  AND delivery_date <= ?
                ORDER BY delivery_id
                """,
                (*scope_ids, as_of),
            ).fetchall()
        return [DeliveryRecord(**dict(r)) for r in rows]

    def load_outcome_reports(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
        success_event: str | None = None,
    ) -> dict[str, OutcomeSnapshot]:
        dids = list(delivery_ids)
        if not dids:
            return {}
        placeholders = ",".join("?" for _ in dids)
        query = f"""
            SELECT * FROM outcome_reports
            WHERE delivery_id IN ({placeholders})
              AND stage = 'outcome'
              AND reported_on <= ?
        """
        params: list[str] = [*dids, as_of]
        if success_event is not None:
            query += " AND event = ?"
            params.append(success_event)
        query += " ORDER BY delivery_id ASC, reported_on DESC, report_id DESC"

        with self._connect("outcome_reports.sqlite") as con:
            rows = con.execute(query, params).fetchall()

        latest: dict[str, OutcomeSnapshot] = {}
        for r in rows:
            did = r["delivery_id"]
            if did not in latest:
                latest[did] = OutcomeSnapshot(**dict(r))
        return latest

    def load_secondary_reports(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
        metric_name: str | None = None,
    ) -> dict[str, SecondarySnapshot]:
        dids = list(delivery_ids)
        if not dids:
            return {}
        placeholders = ",".join("?" for _ in dids)
        query = f"""
            SELECT * FROM secondary_reports
            WHERE delivery_id IN ({placeholders})
              AND reported_on <= ?
        """
        params: list[str] = [*dids, as_of]
        if metric_name is not None:
            query += " AND metric = ?"
            params.append(metric_name)
        query += " ORDER BY delivery_id ASC, reported_on DESC, report_id DESC"

        with self._connect("secondary_reports.sqlite") as con:
            rows = con.execute(query, params).fetchall()

        latest: dict[str, SecondarySnapshot] = {}
        for r in rows:
            did = r["delivery_id"]
            if did not in latest:
                latest[did] = SecondarySnapshot(**dict(r))
        return latest

    def load_ad_limits(
        self,
        scope_ids: Iterable[str],
        as_of: str,
    ) -> dict[tuple[str, str], AdLimitSnapshot]:
        sids = list(scope_ids)
        if not sids:
            return {}
        placeholders = ",".join("?" for _ in sids)
        with self._connect("ad_limits.sqlite") as con:
            rows = con.execute(
                f"""
                SELECT * FROM ad_limits
                WHERE scope_id IN ({placeholders})
                  AND reported_on <= ?
                  AND effective_on <= ?
                ORDER BY scope_id ASC, ad_id ASC, effective_on DESC, reported_on DESC, limit_id DESC
                """,
                (*sids, as_of, as_of),
            ).fetchall()

        latest: dict[tuple[str, str], AdLimitSnapshot] = {}
        for r in rows:
            key = (r["scope_id"], r["ad_id"])
            if key not in latest:
                latest[key] = AdLimitSnapshot(**dict(r))
        return latest

    def load_ab_tests(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
    ) -> list[ABTestRecord]:
        dids = list(delivery_ids)
        if not dids:
            return []
        placeholders = ",".join("?" for _ in dids)
        with self._connect("ab_tests.sqlite") as con:
            rows = con.execute(
                f"""
                SELECT * FROM ab_tests
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY comparison_id, arm_id, delivery_id
                """,
                (*dids, as_of),
            ).fetchall()
        return [ABTestRecord(**dict(r)) for r in rows]

    def load_video_metrics(
        self,
        delivery_ids: Iterable[str],
        as_of: str,
    ) -> list[VideoSegmentMetric]:
        dids = list(delivery_ids)
        if not dids:
            return []
        placeholders = ",".join("?" for _ in dids)
        with self._connect("video_segment_metrics.sqlite") as con:
            rows = con.execute(
                f"""
                SELECT * FROM video_segment_metrics
                WHERE delivery_id IN ({placeholders})
                  AND reported_on <= ?
                ORDER BY delivery_id, segment_start_ms
                """,
                (*dids, as_of),
            ).fetchall()
        return [VideoSegmentMetric(**dict(r)) for r in rows]

    def load_creative_details(self, ad_id: str) -> CreativeAsset:
        with self._connect("ads.sqlite") as con:
            row = con.execute("SELECT * FROM ads WHERE ad_id = ?", (ad_id,)).fetchone()
        if row is None:
            raise KeyError(f"ad_id '{ad_id}' not found")
        media_path = row["media_path"]
        resolved = self.dataset_dir / media_path
        ext = resolved.suffix.lower()
        media_type = "image" if ext in {".jpg", ".jpeg", ".png"} else "video" if ext == ".mp4" else "other"
        return CreativeAsset(
            ad_id=ad_id,
            media_path=media_path,
            resolved_path=str(resolved),
            media_type=media_type,  # type: ignore[arg-type]
            exists=resolved.exists(),
        )

    def load_case_bundle(
        self,
        case_id: str,
        csv_filename: str = "marketing_requests.csv",
    ) -> CaseBundle:
        req = self.load_request(case_id, csv_filename=csv_filename)
        brief = self.load_campaign_brief(req.campaign_id)
        ads = self.load_campaign_ads(req.campaign_id, include_peers=True)
        scopes = self.load_case_scopes(case_id, include_peer_scopes=False)
        deliveries = self.load_delivery_records(case_id, req.as_of)
        dids = [d.delivery_id for d in deliveries]
        sids = [s.scope_id for s in scopes]
        outcomes = self.load_outcome_reports(dids, req.as_of, success_event=req.success_event)
        secondary = self.load_secondary_reports(dids, req.as_of, metric_name=req.secondary_metric)
        ad_limits = self.load_ad_limits(sids, req.as_of)
        ab_tests = self.load_ab_tests(dids, req.as_of)
        video_metrics = self.load_video_metrics(dids, req.as_of)
        return CaseBundle(
            request=req,
            brief=brief,
            ads=ads,
            scopes=scopes,
            deliveries=deliveries,
            outcomes=outcomes,
            secondary_reports=secondary,
            ad_limits=ad_limits,
            ab_tests=ab_tests,
            video_metrics=video_metrics,
        )
