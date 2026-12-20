"""Freeze a traceable retrospective cohort without changing collection sources.

The time target is constructed from final state and final update time. Neither
the first physical exit nor intake-time feature availability is verified.
All source rows survive in the private master; eligibility is a separate flag.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


SCHEMA_VERSION = "lifecycle-v1"
ACTIVE = {"보호중", "공고중"}
TERMINAL = {f"종료({name})": name for name in
            ["입양", "자연사", "안락사", "반환", "기증", "방사"]}
OUTCOME_PATTERN = r"입양|반환|폐사|안락사|자연사|기증|방사"
PHONE = re.compile(r"(?<!\d)(?:\+82[- .]?)?0?\d{1,3}[- .]?\d{3,4}[- .]?\d{4}(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
LONG_ID = re.compile(r"(?<!\d)\d{10,}(?!\d)")
PERSON_LABEL = re.compile(r"(?:담당자|보호자|신고자|소유자|성명|연락처|전화번호)\s*[:：]?\s*[^,;\n]{1,40}")
ADDRESS = re.compile(r"[가-힣]{2,}(?:로|길)\s*\d+(?:[- ]\d+)?(?:\s*\d+동\s*\d+호)?")
WEIGHT_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
WEIGHT_FORMAT = re.compile(rf"^\s*({WEIGHT_NUMBER})\s*(?:\(\s*kg\s*\)|kg)?\s*$", re.I)
REQUIRED = {"desertionNo", "happenDt", "updTm", "processState", "upKindNm",
            "kindNm", "colorCd", "sexCd", "neuterYn", "age", "weight", "orgNm", "careNm"}
CUTOFFS = {"train": "2024-01-01", "validation": "2025-01-01",
           "final_fit": "2025-01-01", "calibration": "2025-07-01"}
SOURCE_INPUT_FIELDS = ["upKindNm", "kindNm", "colorCd", "sexCd", "neuterYn",
                       "age", "weight", "orgNm", "careNm", "specialMark"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sanitize_text(value: str) -> tuple[str, bool]:
    """Rule-based private analysis copy, not certification of anonymization."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    original = text
    for pattern, replacement in [(URL, " [URL] "), (EMAIL, " [EMAIL] "),
                                 (PHONE, " [PHONE] "), (LONG_ID, " [ID] "),
                                 (PERSON_LABEL, " [CONTACT] "), (ADDRESS, " [ADDRESS] ")]:
        text = pattern.sub(replacement, text)
    redacted = text != original
    return re.sub(r"\s+", " ", text).strip(), redacted


def weight_values(series: pd.Series) -> pd.DataFrame:
    strings = series.fillna("").astype(str).str.strip()
    token_count = strings.str.findall(WEIGHT_NUMBER).str.len()
    extracted = strings.str.extract(WEIGHT_FORMAT, expand=False)
    numeric = pd.to_numeric(extracted, errors="coerce")
    return pd.DataFrame({
        "weight_kg": numeric.where(numeric.between(.05, 80)),
        "weight_ambiguous": token_count.gt(1),
        "weight_format_invalid": extracted.isna() & token_count.le(1),
        "weight_out_of_range": numeric.notna() & ~numeric.between(.05, 80),
    }, index=series.index)


def held_agency(care_id: str) -> bool:
    key = "gyeot-lifecycle-v1|" + care_id
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 5 == 0


def build_episodes(source: pd.DataFrame, collected: str, observed_at: str,
                   *, bulk_factor: float = 5.) -> tuple[pd.DataFrame, dict]:
    missing = REQUIRED - set(source.columns)
    if missing:
        raise ValueError("Missing required fields: " + ", ".join(sorted(missing)))
    d = source.fillna("").astype("string").reset_index(drop=True)
    ids = d.desertionNo.str.strip()
    if ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Episode IDs must be nonempty and unique; resolve source conflicts first")
    stop = pd.Timestamp(collected).normalize()
    if pd.isna(stop):
        raise ValueError("Invalid collection day")
    intake = pd.to_datetime(d.happenDt, format="%Y%m%d", errors="coerce")
    update = pd.to_datetime(d.updTm, format="mixed", errors="coerce").dt.normalize()
    counts = update.value_counts()
    threshold = float(counts.median() * bulk_factor) if len(counts) else float("inf")
    bulk_dates = counts[counts > threshold].index
    bulk = update.isin(bulk_dates)
    state = d.processState.str.strip()
    active = state.isin(ACTIVE)
    known = active | state.isin(TERMINAL)
    outcome = state.map(TERMINAL).where(~active, "보호중").fillna("unknown")
    end = update.where(~active, stop).where(known)
    raw_days = (end - intake).dt.days.astype(float)
    invalid_time = intake.isna() | end.isna() | raw_days.lt(0) | end.gt(stop) | intake.gt(stop)
    # Same-day records have day resolution; 0.5 is an explicit likelihood convention.
    duration = raw_days.mask(raw_days.eq(0), .5).where(~invalid_time)
    birth = pd.to_numeric(d.age.str.extract(r"(?<!\d)((?:19|20)\d{2})(?!\d)", expand=False), errors="coerce")
    raw_age = intake.dt.year - birth
    future_age = raw_age.lt(0)
    age_invalid = raw_age.lt(0) | raw_age.gt(40)
    raw_under60 = d.age.str.contains("60일미만", regex=False).astype(float)
    w = weight_values(d.weight)
    region = d.orgNm.str.strip().str.split().str[0].fillna("")
    code = d.get("careRegNo", pd.Series("", index=d.index, dtype="string")).str.strip()
    valid_code = code.str.fullmatch(r"\d+", na=False)
    fallback = ["name:" + hashlib.sha256((str(r) + "|" + str(n)).encode()).hexdigest()[:20]
                for r, n in zip(region, d.careNm)]
    care_id = pd.Series(np.where(valid_code, "code:" + code, fallback), index=d.index, dtype="string")
    clean = d.get("specialMark", pd.Series("", index=d.index, dtype="string")).map(sanitize_text)
    clean_text = clean.map(lambda x: x[0])
    text_outcome = clean_text.str.contains(OUTCOME_PATTERN, regex=True)
    reasons = pd.Series("", index=d.index, dtype="string")
    flags = {"unsupported_species": ~d.upKindNm.isin(["개", "고양이"]),
             "unknown_state": ~known, "invalid_time": invalid_time,
             "bulk_update_time": bulk}
    for label, mask in flags.items():
        reasons = reasons + np.where(mask, label + ";", "")
    reasons = reasons.str.rstrip(";")
    label_source = pd.Series(np.where(active, "administrative_censor", "update_time_proxy"), index=d.index)
    label_source = label_source.where(known & ~invalid_time, "unknown")
    out = pd.DataFrame({
        "animal_id": ids, "intake_time": intake, "end_time": end,
        "outcome_type": outcome, "animal_type": d.upKindNm, "breed": d.kindNm.str.strip(),
        "color": d.colorCd.str.strip(), "sex": d.sexCd.str.strip(), "neuter": d.neuterYn.str.strip(),
        "age_years": raw_age.where(~age_invalid), "under_60d": raw_under60.where(~age_invalid),
        "weight_kg": w.weight_kg, "sido": region, "care_name": d.careNm.str.strip(),
        "special_mark": clean_text, "duration_days": duration,
        "adopted": outcome.eq("입양").astype(float).where(known),
        "care_id": care_id, "care_code_fallback": ~valid_code,
        "primary_eligible": reasons.eq(""), "exclusion_reason": reasons,
        "label_source": label_source, "observed_at": observed_at,
        "physical_event_date_verified": False, "first_event_verified": False,
        "intake_feature_version_verified": False,
        "raw_age": d.age, "raw_weight": d.weight, "raw_update_time": d.updTm,
        "raw_process_state": state, "raw_duration_days": raw_days,
        "raw_under_60d": raw_under60, "birth_year_missing": birth.isna(),
        "age_invalid_future": future_age, "age_out_of_range": raw_age.gt(40),
        "weight_ambiguous": w.weight_ambiguous,
        "weight_format_invalid": w.weight_format_invalid,
        "weight_out_of_range": w.weight_out_of_range,
        "bulk_update": bulk, "same_day_proxy": raw_days.eq(0),
        "special_mark_clean": clean_text, "text_available": clean_text.ne(""),
        "text_outcome_flag": text_outcome,
        "text_privacy_redacted": clean.map(lambda x: x[1]),
        "text_privacy_review_required": clean_text.ne(""),
        "text_initial_prediction_eligible": False,
    })
    out = out.sort_values(["intake_time", "animal_id"], kind="stable").reset_index(drop=True)
    metadata = {"bulk_factor": bulk_factor, "bulk_day_threshold": threshold,
                "bulk_days": {str(day.date()): int(counts.loc[day]) for day in bulk_dates},
                "bulk_rule_scope": "Retrospective quality screen on full frozen snapshot, not learned input",
                "collection_day_kst": str(stop.date()), "observed_at": observed_at}
    return out, metadata


def make_splits(episodes: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    d = episodes
    date = pd.to_datetime(d.intake_time)
    eligible = d.primary_eligible.astype(bool)
    held = d.care_id.map(held_agency)
    split = pd.Series("unused", index=d.index, dtype="string")
    windows = {"train": ("2023-01-01", "2024-01-01"),
               "validation": ("2024-01-01", "2024-07-01"),
               "calibration": ("2024-07-01", "2025-01-01")}
    for name, (begin, end) in windows.items():
        split.loc[eligible & ~held & date.ge(begin) & date.lt(end)] = name
    fit_ids = set(d.loc[split.isin(["train", "validation"]), "care_id"])
    cal_ids = set(d.loc[split.eq("calibration"), "care_id"])
    test = eligible & date.ge("2025-07-01") & date.lt("2025-10-01")
    split.loc[test & held] = "test_heldout"
    split.loc[test & ~held & d.care_id.isin(fit_ids)] = "test_seen"
    split.loc[test & ~held & ~d.care_id.isin(fit_ids) & d.care_id.isin(cal_ids)] = "test_calibration_only"
    split.loc[test & ~held & ~d.care_id.isin(fit_ids | cal_ids)] = "test_unseen_other"
    split.loc[~eligible] = "excluded"
    manifest = d[["animal_id", "care_id", "primary_eligible", "exclusion_reason"]].copy()
    manifest["split"] = split
    manifest["heldout_agency_assignment"] = held
    # These checks enforce actual training exposure, not only hash assignment.
    if not set(d.loc[split.eq("test_seen"), "care_id"]) <= fit_ids:
        raise AssertionError("Seen test contains agencies absent from final fit")
    if set(d.loc[split.isin(["test_heldout", "test_unseen_other"]), "care_id"]) & (fit_ids | cal_ids):
        raise AssertionError("Unseen test overlaps development agencies")
    audit = {"policy": "lifecycle-v1 code hash modulo 5; same code never crosses heldout assignment",
             "agency_identity_caveat": "Current registry code; historical code continuity unverified",
             "test_reuse_caveat": "Historical cohorts previously examined; not fresh prospective validation",
             "counts": {str(k): int(v) for k, v in split.value_counts().items()},
             "agencies": {str(k): int(v) for k, v in manifest.groupby("split").care_id.nunique().items()},
             "seen_absent_from_final_fit": 0, "unseen_overlapping_development": 0,
             "windows": windows, "test_window": ["2025-07-01", "2025-10-01"],
             "cutoffs": {**CUTOFFS, "test": str(pd.Timestamp(d.observed_at.iloc[0]).tz_convert("Asia/Seoul").date())}}
    return manifest, audit


def compare_sources(old_path: Path | None, source: pd.DataFrame) -> dict:
    if old_path is None:
        return {"compared": False}
    old = pd.read_csv(old_path, dtype="string", keep_default_na=False)
    if old.desertionNo.duplicated().any():
        raise ValueError("Prior structured source contains duplicate IDs")
    a = old.set_index("desertionNo")
    b = source.set_index("desertionNo")
    common = a.index.intersection(b.index)
    counts = {}
    for field in sorted(set(a.columns) & set(b.columns) - {"snapshot_observed_start", "snapshot_observed_end"}):
        counts[field] = int(a.loc[common, field].ne(b.loc[common, field]).sum())
    return {"compared": True, "source": str(old_path), "sha256": sha256(old_path),
            "matched_ids": len(common), "prior_only_ids": len(a.index.difference(b.index)),
            "notice_only_ids": len(b.index.difference(a.index)), "changed_fields": counts,
            "value_selection": "All model candidate values come from completed latest notice snapshot; no silent coalescing"}


def field_audit(source: pd.DataFrame) -> pd.DataFrame:
    input_candidates = set(SOURCE_INPUT_FIELDS)
    labels = {"processState", "updTm", "endReason"}
    rows = []
    for field in source.columns:
        s = source[field].fillna("").astype(str)
        missing = s.str.strip().eq("")
        role = "candidate_retrospective_input" if field in input_candidates else "audit_or_link_only"
        if field in labels:
            role = "label_or_audit_only"
        if field == "careRegNo":
            role = "agency_split_only"
        if field.startswith(("adptn", "srvc")):
            role = "shared_guidance_excluded"
        if field in {"careTel", "careOwnerNm", "careAddr", "rfidCd", "happenPlace"}:
            role = "private_audit_only_excluded"
        if field.startswith("popfile"):
            role = "image_reference_only"
        rows.append({"field": field, "rows": len(s), "missing_or_whitespace": int(missing.sum()),
                     "missing_fraction": float(missing.mean()), "distinct_including_blank": int(s.nunique()),
                     "role": role, "intake_version_verified": False})
    return pd.DataFrame(rows)


def collection_audits(source_path: Path) -> dict:
    """Copy aggregate upstream evidence, never source identifiers or free text."""
    allowed = {
        "duplicate_audit.json": ["api_total", "raw_rows_observed", "unique_ids",
                                 "duplicate_ids_count", "duplicate_rows",
                                 "duplicate_rows_removed", "conflicts_found", "policy"],
        "link_audit.json": ["matched_records", "source_records", "missing_records",
                            "extra_report_records", "source_sha256", "note"],
        "validation.json": ["checked_at", "raw_pages", "raw_rows", "unique_all_records",
                            "report_records", "api_field_count", "source_values_preserved",
                            "source_file_unchanged", "all_source_ids_matched",
                            "csv_ids_equal_raw_report_ids", "important_nonempty_counts_verified",
                            "photo_link_records"],
    }
    result = {}
    for filename, keys in allowed.items():
        path = source_path.parent / filename
        if path.exists():
            value = json.loads(path.read_text())
            result[filename] = {"sha256": sha256(path),
                                **{key: value[key] for key in keys if key in value}}
    return result


def photo_progress(directory: Path | None, output: Path, episodes: pd.DataFrame,
                   splits: pd.DataFrame) -> dict:
    if directory is None:
        return {"checked": False, "used_for_nonimage_training": False}
    manifest = directory / "photos" / "manifest.jsonl"
    snapshot = directory / "snapshot.json"
    if not manifest.exists() or not snapshot.exists():
        return {"checked": False, "used_for_nonimage_training": False, "reason": "no photo manifest"}
    digest = sha256(snapshot)
    ids = set(episodes.animal_id)
    latest, incomplete_tail = {}, 0
    with manifest.open("rb") as stream:
        for raw in stream:
            try:
                row = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                if not raw.endswith(b"\n"):
                    incomplete_tail = len(raw)
                    break
                raise ValueError("Invalid complete photo manifest line") from None
            if row.get("snapshot_sha256") == digest and str(row.get("animal_id")) in ids:
                key = (str(row["animal_id"]), row.get("source_field", ""), row.get("source_url", ""))
                latest[key] = row
    columns = ["animal_id", "source_field", "source_url", "status", "path", "sha256", "bytes",
               "snapshot_sha256", "snapshot_observed_start", "snapshot_observed_end",
               "download_started_at", "download_finished_at", "error"]
    rows = pd.DataFrame(latest.values()).reindex(columns=columns)
    rows.to_csv(output / "photo_manifest_at_freeze.csv.gz", index=False)
    downloaded = rows[rows.status.eq("downloaded")].copy()
    covered_ids = set(downloaded.animal_id)
    coverage = splits[["animal_id", "split"]].copy()
    coverage["has_downloaded_image"] = coverage.animal_id.isin(covered_ids)
    coverage = coverage.merge(episodes[["animal_id", "intake_time"]], on="animal_id", validate="one_to_one")
    coverage["intake_year"] = pd.to_datetime(coverage.intake_time).dt.year
    def coverage_table(column):
        grouped = coverage.groupby(column).agg(total=("animal_id", "size"), downloaded=("has_downloaded_image", "sum"))
        grouped["fraction"] = grouped.downloaded / grouped.total
        return grouped.reset_index().to_dict("records")
    image_groups = downloaded[["animal_id", "sha256"]].drop_duplicates().merge(
        splits[["animal_id", "split"]], on="animal_id", validate="many_to_one")
    substantive = image_groups[~image_groups.split.isin(["unused", "excluded"])]
    cross_split = substantive.groupby("sha256").split.nunique().gt(1)
    stats = rows.status.value_counts().to_dict() if len(rows) else {}
    policy_path = directory / "photos" / "run_summary.json"
    policy = json.loads(policy_path.read_text()) if policy_path.exists() else {}
    return {"checked": True, "used_for_nonimage_training": False, "manifest_records": len(rows),
            "statuses": {str(k): int(v) for k, v in stats.items()},
            "unfinished_tail_bytes_ignored": incomplete_tail, "snapshot_sha256": digest,
            "photos_per_animal": policy.get("photos_per_animal"),
            "execution_state": policy.get("execution_state", "unknown"),
            "coverage_by_split": coverage_table("split"), "coverage_by_intake_year": coverage_table("intake_year"),
            "downloaded_unique_content_hashes": int(downloaded.sha256.nunique()),
            "exact_image_hashes_crossing_model_splits": int(cross_split.sum()),
            "coverage_note": "Point-in-time manifest only. Missing manifest row means unprocessed, not absence of a photo.",
            "input_time_note": "Download success/missingness is not certified as available at historical prediction time"}


def run(args) -> dict:
    source_path, summary_path = Path(args.notices), Path(args.summary)
    source_hash = sha256(source_path)
    summary = json.loads(summary_path.read_text())
    meta = summary["metadata"]
    if meta.get("complete") is not True:
        raise ValueError("A completed notice collection is required")
    recorded = summary.get("files", {}).get(source_path.name, {}).get("sha256")
    if recorded and recorded != source_hash:
        raise ValueError("Notice CSV differs from completed collection manifest")
    source = pd.read_csv(source_path, dtype="string", keep_default_na=False)
    if len(source) != summary.get("report_records"):
        raise ValueError("Notice CSV count differs from completed report population")
    observed_at = meta["observed_end"]
    collected = str(pd.Timestamp(observed_at).tz_convert("Asia/Seoul").date())
    episodes, cleaning = build_episodes(source, collected, observed_at)
    splits, split_audit = make_splits(episodes)
    previous = compare_sources(Path(args.prior) if args.prior else None, source)
    output, results = Path(args.output), Path(args.results)
    output.mkdir(parents=True, exist_ok=False)
    results.mkdir(parents=True, exist_ok=True)
    for filename in ["data_audit.json", "feature_audit.csv", "DATA_AUDIT.md"]:
        if (results / filename).exists():
            raise FileExistsError("Audit output already exists: " + str(results / filename))
    episodes.to_csv(output / "episodes.csv.gz", index=False)
    splits.to_csv(output / "split_manifest.csv.gz", index=False)
    photo = photo_progress(Path(args.photos) if args.photos else None, output, episodes, splits)
    fields = field_audit(source)
    fields.to_csv(results / "feature_audit.csv", index=False)
    flags = ["age_invalid_future", "birth_year_missing", "age_out_of_range", "weight_ambiguous",
             "weight_format_invalid", "weight_out_of_range", "bulk_update", "same_day_proxy",
             "text_outcome_flag", "text_privacy_redacted", "text_available", "care_code_fallback"]
    counts = {f: int(episodes[f].sum()) for f in flags}
    region = episodes.assign(excluded=~episodes.primary_eligible).groupby("sido").agg(
        total=("animal_id", "size"), excluded=("excluded", "sum"))
    region["excluded_fraction"] = region.excluded / region.total
    code_names = source.groupby("careRegNo").careNm.nunique() if "careRegNo" in source else pd.Series(dtype=float)
    name_codes = source.groupby("careNm").careRegNo.nunique() if "careRegNo" in source else pd.Series(dtype=float)
    outcomes = pd.crosstab(episodes.outcome_type, episodes.primary_eligible)
    audit = {"schema_version": SCHEMA_VERSION,
             "created_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
             "source": {"csv": str(source_path), "sha256": source_hash, "summary": str(summary_path),
                        "summary_sha256": sha256(summary_path),
                        "observed_start": meta["observed_start"], "observed_end": observed_at,
                        "query": meta["query"], "provider_count_difference": meta.get("provider_count_difference"),
                        "completeness_method": meta.get("completeness_method")},
             "population": {"source_rows": len(source), "master_rows": len(episodes),
                            "primary_eligible": int(episodes.primary_eligible.sum()),
                            "primary_excluded": int((~episodes.primary_eligible).sum()),
                            "unique_episode_ids": int(episodes.animal_id.nunique()),
                            "species": episodes.animal_type.value_counts().to_dict()},
             "quality_flags": counts, "exclusion_reasons": episodes.exclusion_reason.value_counts().to_dict(),
             "region_exclusions": region.reset_index().to_dict("records"),
             "outcomes_by_eligibility": {str(k): {str(s): int(n) for s, n in v.items()} for k, v in outcomes.to_dict().items()},
             "agency_audit": {"unique_current_ids": int(episodes.care_id.nunique()),
                              "code_to_multiple_names": int(code_names.gt(1).sum()),
                              "name_to_multiple_codes": int(name_codes.gt(1).sum()),
                              "historical_registry_continuity_verified": False},
             "cleaning": cleaning, "split": split_audit, "prior_source_comparison": previous,
             "upstream_collection_audits": collection_audits(source_path),
             "photos_at_freeze": photo,
             "input_provenance": {"selected_source": "latest completed full notice CSV",
                                  "structured_fields": SOURCE_INPUT_FIELDS,
                                  "agency_split_field": "careRegNo",
                                  "multimodal_join_key": "desertionNo == animal_id; one episode, not verified lifetime animal identity",
                                  "physical_event_date_verified": False, "first_event_verified": False,
                                  "intake_feature_version_verified": False,
                                  "text_policy": "Private rule-redacted narrative; outcome keyword flag preserved, not a certified baseline-time feature",
                                  "privacy_policy": "No contact columns copied; rule redaction does not certify free text anonymous; no free text in public artifacts"},
             "files": {name: {"sha256": sha256(output / name), "bytes": (output / name).stat().st_size}
                       for name in ["episodes.csv.gz", "split_manifest.csv.gz"]},
             "limitations": ["Final state and final update time define a retrospective proxy target, not verified actual exit dates",
                             "Final state is not verified first exit; reopening and correction history unavailable",
                             "Historical features and text may follow the outcome; chronological row splitting does not repair this",
                             "Excluding mass-update records changes regional composition",
                             "Current registry-code grouping does not establish lifetime animal identity or historical agency continuity",
                             "Prior test cohorts were examined; new collection is not an independent prospective evaluation"]}
    if sha256(source_path) != source_hash:
        raise RuntimeError("Collection input changed during freezing")
    (output / "dataset_manifest.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False))
    (results / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False))
    lines = ["# 데이터 생애주기 감사", "", f"고정 관측 종료: {observed_at}.", "",
             "이 버전은 최종 상태와 최종 수정일로 만든 후향적 대리 타깃이다. 실제 입양일·첫 종료·초기 입력 버전은 검증되지 않았다.", "",
             f"원본 {len(source):,}행을 전부 보존했다. 주 시간 분석 적격 {int(episodes.primary_eligible.sum()):,}행, 제외 {int((~episodes.primary_eligible).sum()):,}행이다.", "",
             "## 품질 표시", "", "| 항목 | 건수 |", "|---|---:|"]
    lines += [f"| {key} | {value:,} |" for key, value in counts.items()]
    lines += ["", "## 고정 분할", "", "| 구분 | 행 | 기관 코드 |", "|---|---:|---:|"]
    lines += [f"| {name} | {n:,} | {split_audit['agencies'][name]:,} |" for name, n in split_audit["counts"].items()]
    lines += ["", "기존 기관은 최종 학습에서 실제 등장한 코드로만 정의한다. 보정에서만 등장한 기관과 완전 미관측 기관을 구별한다.",
              "기관 코드는 현재 관측본이며 과거 변경 이력은 확인되지 않았다. 이미 열어 본 과거 평가 기간을 재사용하므로 독립 외부 검증으로 부르지 않는다.",
              "", "## 보존과 개인정보", "", "정제 전 연령·체중·수정시각과 오류·제외 사유는 비공개 master에 남는다. 잘못된 연령을 0세로 바꾸지 않았다. 복수 숫자·해석 불명 체중은 결측 처리했다.",
              "설명문은 연락처·URL·긴 식별번호·주소/담당자 표기 패턴을 정제했지만 개인정보 제거를 보증하지 않는다. 원문·정제 문장·이미지 연결 목록은 공개 보고서에 포함하지 않는다.",
              "", "사진 다운로드는 중단하거나 수정하지 않았다. 현재 사진 성공·실패 정보는 감사 전용이며 이미지 제외 모델의 입력으로 쓰지 않는다.",
              "", "## 지역별 제외", "", "| 지역 | 전체 | 제외 | 제외율 |", "|---|---:|---:|---:|"]
    lines += [f"| {r.sido} | {r.total:,} | {r.excluded:,} | {r.excluded_fraction:.1%} |" for r in region.reset_index().itertuples()]
    lines += ["", "위 제외는 일괄 수정 의심 등에 따른 시간 정답 적격성 판단이며, 해당 지역의 동물 자료가 원본에서 제거된 것은 아니다.", ""]
    (results / "DATA_AUDIT.md").write_text("\n".join(lines))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notices", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--prior")
    parser.add_argument("--photos")
    parser.add_argument("--output", required=True)
    parser.add_argument("--results", required=True)
    audit = run(parser.parse_args())
    print(json.dumps({"population": audit["population"], "split": audit["split"]["counts"],
                      "quality_flags": audit["quality_flags"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
