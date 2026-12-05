"""Strict identity joins, deterministic cleaning, and politician-disjoint speech splits."""

import csv
import hashlib
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import yaml

from .common import empty_output, read_json, read_rows, sha256, write_json, write_rows

CHAMBERS = {"H": "House", "S": "Senate"}
PARTIES = {"D": "100", "R": "200", "I": "328"}
CLEANING_VERSION = 1


def norm(value):
    value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", value.lower())


def clean_text(text, speaker=""):
    # Stanford already removes its speaker demarcations. These rules also support new input.
    text = re.sub(
        r"(?im)^\s*(?:speaker|author|party|politician|congress|chamber|"
        r"state|district|date|bioguide(?:_id)?|icpsr)\s*[:=].*$",
        " ",
        text,
    )
    text = re.sub(r"(?im)^\s*(?:speech|remarks)\s+(?:by|of)\s+[^\n]+$", " ", text)
    text = re.sub(r"[\[(]\s*[DRI]\s*[-–]\s*[A-Z]{2}(?:[- ]\d+)?\s*[\])]", " ", text)
    text = text.strip()
    if speaker:
        text = re.sub(
            r"^" + re.escape(speaker) + r"(?=[\s.:'—-]|$)[\s.:'—-]*", "", text, flags=re.I
        )
    # Repeated headers, but never arbitrary names elsewhere in the speech.
    header = (
        r"^(?:(?:Mr|Mrs|Ms|Dr)\.\s*(?:[A-Z][A-Z'’\-]*"
        r"(?:\s+[A-Z][A-Z'’\-]*)*(?:\s+of\s+[A-Za-z ]+)?|Speaker|President)"
        r"|The\s+(?:SPEAKER|PRESIDING OFFICER)(?:\s+pro tempore)?)\s*[.:—-]+\s*"
    )
    for _ in range(3):
        text = re.sub(header, "", text)
    return re.sub(r"\s+", " ", text).strip()


def text_hash(text):
    canonical = " ".join(re.findall(r"\w+", text.casefold()))
    return hashlib.sha256(canonical.encode()).hexdigest()


def pipe_rows(path):
    # The published speech file contains Latin-1 bytes; metadata is ASCII-compatible.
    with open(path, encoding="latin-1", newline="") as f:
        if Path(path).name.startswith("speeches_"):
            if f.readline().strip() != "speech_id|speech":
                raise ValueError("Unexpected speech file header")
            for n, line in enumerate(f, 2):
                # Literal pipe characters in speech content are not extra metadata columns.
                parts = line.rstrip("\r\n").split("|", 1)
                if len(parts) != 2 or not parts[0].isdigit():
                    raise ValueError(f"Malformed speech record at {path}:{n}")
                yield {"speech_id": parts[0], "speech": parts[1]}
            return
        reader = csv.DictReader(f, delimiter="|", quoting=csv.QUOTE_NONE)
        for n, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Malformed delimited record at {path}:{n}")
            yield row


def unique(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        if not key or key in result:
            raise ValueError(f"Missing or duplicate {field}: {key}")
        result[key] = row
    return result


def natural_key(first, last, chamber, state, district, gender):
    return norm(first), norm(last), chamber, state, str(district), gender


def identity_index(raw, start, end):
    index = defaultdict(dict)
    people = {}
    for kind in ("current", "historical"):
        with open(raw / f"legislators-{kind}.yaml") as f:
            records = yaml.load(f, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
        for person in records:
            bio = person["id"]["bioguide"]
            if bio in people:
                raise ValueError(f"Duplicate Bioguide in identity snapshot: {bio}")
            people[bio] = person
            for term in person["terms"]:
                if str(term["start"]) >= end or str(term["end"]) <= start:
                    continue
                chamber = {"rep": "H", "sen": "S"}[term["type"]]
                key = natural_key(
                    person["name"]["first"],
                    person["name"]["last"],
                    chamber,
                    term["state"],
                    term.get("district", ""),
                    person["bio"]["gender"],
                )
                index[key][bio] = person
    return index


def deduplicate(rows):
    by_hash = defaultdict(list)
    for row in rows:
        by_hash[text_hash(row["text"])].append(row)
    retained, exclusions = [], Counter()
    for group in by_hash.values():
        if len({r["politician_id"] for r in group}) > 1:
            exclusions["shared_text_across_politicians"] += len(group)
        else:
            retained.append(min(group, key=lambda r: r["speech_id"]))
            exclusions["repeat_text_same_politician"] += len(group) - 1
    return sorted(retained, key=lambda r: r["speech_id"]), dict(exclusions)


def assign_splits(rows, seed=42, val_fraction=0.15, test_fraction=0.15):
    if val_fraction <= 0 or test_fraction <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError("Require positive validation/test fractions summing to less than one")
    people = sorted({r["politician_id"] for r in rows})
    if len(people) < 20:
        raise ValueError("At least 20 politicians required")
    random.Random(seed).shuffle(people)
    nv, nt = max(1, round(len(people) * val_fraction)), max(1, round(len(people) * test_fraction))
    mapping = {
        p: "val" if i < nv else "test" if i < nv + nt else "train" for i, p in enumerate(people)
    }
    return {
        name: [r for r in rows if mapping[r["politician_id"]] == name]
        for name in ("train", "val", "test")
    }


def validate_splits(splits):
    owners, hashes, ids, labels = {}, {}, set(), {}
    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"Empty split: {split}")
        for r in rows:
            person, sid, target = r["politician_id"], r["speech_id"], r["target"]
            if not math.isfinite(target) or not -1 <= target <= 1:
                raise ValueError("Missing or out-of-range ideology label")
            if not r["text"] or clean_text(r["text"]) != r["text"]:
                raise ValueError("Empty or uncleaned model text")
            if person in owners and owners[person] != split:
                raise ValueError("Politician leakage across splits")
            if person in labels and labels[person] != target:
                raise ValueError("Inconsistent labels for politician within this Congress")
            h = text_hash(r["text"])
            if sid in ids or h in hashes:
                raise ValueError("Duplicate speech ID or normalized text")
            owners[person], labels[person], hashes[h] = split, target, split
            ids.add(sid)
    return {
        name: {
            "speeches": len(rows),
            "politicians": len({r["politician_id"] for r in rows}),
            "chambers": dict(Counter(r["chamber"] for r in rows)),
            "parties_metadata_only": dict(Counter(r["party"] for r in rows)),
        }
        for name, rows in splits.items()
    }


def prepare(raw_dir="data/raw", output="data/processed/congress114", seed=42, min_words=50):
    if min_words < 1:
        raise ValueError("min_words must be positive")
    raw = Path(raw_dir)
    source = read_json(raw / "sources.json")
    from .download import verify_source_lock

    verify_source_lock(source)
    congress = source["congress"]
    if congress != 114:
        raise ValueError("Starter identity/date checks are verified for Congress 114 only")
    for name, record in source["files"].items():
        if sha256(raw / name) != record["sha256"]:
            raise ValueError(f"Raw data changed: {name}")
    out = empty_output(output)
    speakers = unique(pipe_rows(raw / f"{congress}_SpeakerMap.txt"), "speech_id")
    descriptions = unique(pipe_rows(raw / f"descr_{congress}.txt"), "speech_id")
    speeches = unique(pipe_rows(raw / f"speeches_{congress}.txt"), "speech_id")
    if speeches.keys() != descriptions.keys() or not speakers.keys() <= speeches.keys():
        raise ValueError("Speech/description/map keys disagree")
    start, end = "2015-01-03", "2017-01-03"
    identities = identity_index(raw, start, end)
    with open(raw / "members.csv") as f:
        members = list(csv.DictReader(f))
    votes = {}
    for m in members:
        if int(m["congress"]) != congress:
            raise ValueError("Voteview Congress mismatch")
        if m["chamber"] not in CHAMBERS.values():
            continue
        k = m["bioguide_id"], m["chamber"]
        if not k[0] or k in votes:
            raise ValueError(f"Missing/duplicate Voteview identity: {k}")
        votes[k] = m
    profiles = {}
    for r in speakers.values():
        sid = r["speakerid"]
        profile = {k: v for k, v in r.items() if k != "speech_id"}
        if sid in profiles and profiles[sid] != profile:
            raise ValueError(f"Inconsistent Stanford speaker profile: {sid}")
        profiles[sid] = profile
    crosswalk, excluded_speakers = {}, []
    for sid, r in sorted(profiles.items()):
        if r["nonvoting"] == "nonvoting":
            excluded_speakers.append({"speakerid": sid, "reason": "nonvoting_no_rollcall_label"})
            continue
        if r["nonvoting"] != "voting" or r["chamber"] not in CHAMBERS:
            raise ValueError("Unexpected voting/chamber flag")
        key = natural_key(
            r["firstname"], r["lastname"], r["chamber"], r["state"], r["district"], r["gender"]
        )
        candidates = identities.get(key, {})
        if len(candidates) != 1:
            excluded_speakers.append(
                {
                    "speakerid": sid,
                    "reason": "missing_or_ambiguous_identity",
                    "candidates": sorted(candidates),
                }
            )
            continue
        bio, person = next(iter(candidates.items()))
        m = votes.get((bio, CHAMBERS[r["chamber"]]))
        if m is None or not m["nominate_dim1"]:
            excluded_speakers.append(
                {"speakerid": sid, "bioguide": bio, "reason": "missing_voteview_label"}
            )
            continue
        target = float(m["nominate_dim1"])
        if not math.isfinite(target) or not -1 <= target <= 1:
            raise ValueError("Invalid Voteview label")
        # Party is an independent consistency check, never a source of target values.
        if m["state_abbrev"] != r["state"] or m["party_code"] != PARTIES.get(r["party"]):
            raise ValueError(f"State/party disagreement across sources for {bio}")
        if r["chamber"] == "H" and int(m["district_code"]) != int(r["district"]):
            # At-large districts are coded 0 by congress-legislators and 1 by Voteview.
            if (int(r["district"]), int(m["district_code"])) != (0, 1):
                raise ValueError(f"District disagreement for {bio}")
        crosswalk[sid] = {
            "politician_id": bio,
            "target": target,
            "icpsr": m["icpsr"],
            "name": person["name"],
            "terms": person["terms"],
            "match": "exact_normalized_natural_key_then_bioguide",
        }
    eligible = sum(p["nonvoting"] == "voting" for p in profiles.values())
    report = {
        "raw_speeches": len(speeches),
        "stanford_mapped_speeches": len(speakers),
        "unmapped_upstream_speeches": len(speeches) - len(speakers),
        "stanford_speaker_profiles": len(profiles),
        "eligible_voting_profiles": eligible,
        "matched_voting_profiles": len(crosswalk),
        "excluded_speakers": excluded_speakers,
        "identity_coverage": len(crosswalk) / eligible,
        "exclusions": Counter(),
        "inconsistent_records": [],
    }
    write_json(out / "join_report.json", report)
    if report["identity_coverage"] < 0.99:
        raise ValueError("Less than 99% of voting profiles matched; see join_report.json")
    retained, labelled = [], 0

    def reject(sid, reason):
        report["exclusions"][reason] += 1
        report["inconsistent_records"].append({"speech_id": sid, "reason": reason})

    for sid, speech in speeches.items():
        if sid not in speakers:
            continue
        r, d = speakers[sid], descriptions[sid]
        match = crosswalk.get(r["speakerid"])
        if match is None:
            report["exclusions"]["unlabelled_speaker_speeches"] += 1
            continue
        labelled += 1
        if d["chamber"] != r["chamber"]:
            reject(sid, "speech_map_chamber_disagreement")
            continue
        day = date.fromisoformat(f"{d['date'][:4]}-{d['date'][4:6]}-{d['date'][6:]}").isoformat()
        if not start <= day < end:
            reject(sid, "speech_date_outside_congress")
            continue
        terms = [
            t
            for t in match["terms"]
            if t["type"] == ("rep" if r["chamber"] == "H" else "sen")
            and str(t["start"]) <= day <= str(t["end"])
            and t["state"] == r["state"]
        ]
        if not terms:
            reject(sid, "speech_outside_service_dates")
            continue
        if abs(len(speech["speech"]) - int(d["char_count"])) > 2:
            reject(sid, "speech_length_description_mismatch")
            continue
        text = clean_text(speech["speech"], d["speaker"])
        if len(text.split()) < min_words:
            report["exclusions"]["short_speech"] += 1
            continue
        retained.append(
            {
                "speech_id": sid,
                "politician_id": match["politician_id"],
                "target": match["target"],
                "text": text,
                "date": day,
                "chamber": r["chamber"],
                "party": r["party"],
            }
        )
    report["labelled_mapped_speeches"] = labelled
    if len(report["inconsistent_records"]) / labelled > 0.01:
        write_json(out / "join_report.json", report)
        raise ValueError("More than 1% of labelled speeches inconsistent; preparation stopped")
    report["speech_label_coverage_among_voting_mapped"] = labelled / sum(
        profiles[r["speakerid"]]["nonvoting"] == "voting" for r in speakers.values()
    )
    if report["speech_label_coverage_among_voting_mapped"] < 0.99:
        write_json(out / "join_report.json", report)
        raise ValueError("Less than 99% of mapped voting speeches have real labels")
    retained, duplicates = deduplicate(retained)
    report["exclusions"].update(duplicates)
    splits = assign_splits(retained, seed)
    report["splits"] = validate_splits(splits)
    report["checks_passed"] = [
        "unique_raw_keys",
        "speech_metadata_key_equality",
        "consistent_speaker_profiles",
        "unique_natural_key",
        "unique_voteview_bioguide_chamber",
        "state_party_district_agreement",
        "valid_service_dates",
        "speech_length_consistency",
        "finite_real_labels",
        "no_politician_overlap",
        "no_normalized_text_overlap",
    ]
    report["retained_speeches"] = len(retained)
    write_json(out / "join_report.json", report)
    write_json(out / "speaker_crosswalk.json", crosswalk)
    for name, rows in splits.items():
        write_rows(out / f"{name}.jsonl", rows)
    manifest = {
        "schema_version": 1,
        "task": "speaker-derived ideology regression",
        "target": "Voteview nominate_dim1",
        "congress": congress,
        "seed": seed,
        "min_words": min_words,
        "cleaning_version": CLEANING_VERSION,
        "split_method": "seeded Bioguide shuffle 70/15/15; before chunking",
        "provenance": source,
        "join_report": report,
        "files": {f"{n}.jsonl": sha256(out / f"{n}.jsonl") for n in splits},
    }
    write_json(out / "manifest.json", manifest)
    return report


def load_splits(data_dir, names=("train", "val")):
    root = Path(data_dir)
    manifest = read_json(root / "manifest.json")
    splits = {}
    for name in names:
        path = root / f"{name}.jsonl"
        if sha256(path) != manifest["files"][path.name]:
            raise ValueError(f"Prepared split checksum mismatch: {name}")
        splits[name] = read_rows(path)
    validate_splits(splits)
    return splits, manifest


def check_data(data_dir):
    splits, manifest = load_splits(data_dir, ("train", "val", "test"))
    return {
        "checks": "passed",
        "splits": validate_splits(splits),
        "manifest_sha256": sha256(Path(data_dir) / "manifest.json"),
        "join_report": manifest["join_report"],
    }
