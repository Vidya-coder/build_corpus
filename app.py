import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


app = FastAPI()


ALLOWED_CHANNELS = None

OBJECT_CODES = {
    "URI_INVALID",
    "GENERATION_INVALID",
    "GENERATION_MISMATCH",
    "CRC32C_INVALID",
    "CRC32C_MISMATCH",
    "SCHEMA_INVALID",
    "JSONL_INVALID",
}

ROW_CODES = {
    "DUPLICATE",
    "POLICY_INVALID",
    "OUT_OF_WINDOW",
    "TRAIN_CONTAMINATION",
}

GEN_RE = re.compile(r"^[0-9]+$")
CRC_RE = re.compile(r"^[0-9a-f]{8}$")

# gs://bucket/object
URI_RE = re.compile(r"^gs://[^/]+/.+$")

SAFE_INT_MAX = 9007199254740991


def result(safe=True, reason="SAFE"):
    return {"safe": safe, "reason": reason}


def utf8_key(value):
    if value is None:
        return b""
    return str(value).encode("utf-8")


def sorted_codes(codes):
    return sorted(set(codes), key=lambda x: x.encode("utf-8"))


# ------------------------------------------------------------
# CRC32C
# ------------------------------------------------------------

CRC32C_TABLE = []


def _make_crc32c_table():
    table = []
    poly = 0x82F63B78

    for i in range(256):
        crc = i
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ poly
            else:
                crc >>= 1
        table.append(crc)

    return table


CRC32C_TABLE = _make_crc32c_table()


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF

    for byte in data:
        crc = CRC32C_TABLE[(crc ^ byte) & 0xFF] ^ (crc >> 8)

    return crc ^ 0xFFFFFFFF


def crc32c_hex(data: bytes) -> str:
    return f"{crc32c(data):08x}"


# ------------------------------------------------------------
# Unicode / canonicalization
# ------------------------------------------------------------

def canonical_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    value = value.lower()
    value = "".join(" " if ch.isspace() else ch for ch in value)
    value = re.sub(r" +", " ", value)
    return value.strip()


# ------------------------------------------------------------
# Timestamp
# ------------------------------------------------------------

TIME_RE = re.compile(
    r"^"
    r"\d{4}-\d{2}-\d{2}"
    r"T"
    r"\d{2}:\d{2}:\d{2}"
    r"(?:\.\d{1,3})?"
    r"(?:Z|[+-]\d{2}:\d{2})"
    r"$"
)


def parse_time(value):
    if not isinstance(value, str):
        return None

    if not TIME_RE.fullmatch(value):
        return None

    try:
        if value.endswith("Z"):
            dt = datetime.fromisoformat(value[:-1] + "+00:00")
        else:
            dt = datetime.fromisoformat(value)

        offset = dt.utcoffset()

        if offset is None:
            return None

        total_seconds = abs(offset.total_seconds())

        if total_seconds > 14 * 3600:
            return None

        if total_seconds == 14 * 3600:
            # ±14:00 only
            if offset.total_seconds() % 3600 != 0:
                return None

        dt = dt.astimezone(timezone.utc)

        # datetime only supports microseconds. Input is max 3 digits.
        ms = dt.microsecond // 1000

        return dt.replace(
            microsecond=ms * 1000
        )

    except (ValueError, OverflowError):
        return None


def canonical_time(value):
    dt = parse_time(value)

    if dt is None:
        return None

    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


# ------------------------------------------------------------
# URL / object validation
# ------------------------------------------------------------

def valid_generation(value):
    return isinstance(value, str) and bool(GEN_RE.fullmatch(value))


def valid_crc(value):
    return isinstance(value, str) and bool(CRC_RE.fullmatch(value))


# ------------------------------------------------------------
# JSONL
# ------------------------------------------------------------

REQUIRED_ROW_KEYS = {
    "id",
    "entity",
    "eventTime",
    "revision",
    "text",
}


def validate_row(row):
    if not isinstance(row, dict):
        return False

    if set(row.keys()) != REQUIRED_ROW_KEYS:
        return False

    for field in ("id", "entity", "eventTime", "text"):
        if not isinstance(row[field], str):
            return False

    revision = row["revision"]

    if isinstance(revision, bool):
        return False

    if not isinstance(revision, int):
        return False

    if revision < 0 or revision > SAFE_INT_MAX:
        return False

    if parse_time(row["eventTime"]) is None:
        return False

    return True


def parse_jsonl(content):
    if not isinstance(content, str):
        return None, "SCHEMA_INVALID"

    if content == "":
        return None, "SCHEMA_INVALID"

    rows = []

    # Blank lines ignored.
    for line in content.splitlines():
        if not line.strip():
            continue

        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return None, "JSONL_INVALID"

        if not validate_row(obj):
            return None, "SCHEMA_INVALID"

        rows.append(obj)

    if not rows:
        return None, "SCHEMA_INVALID"

    return rows, None


# ------------------------------------------------------------
# Policy
# ------------------------------------------------------------

def valid_policy(policy):
    if not isinstance(policy, dict):
        return False, None, None, None

    min_time = parse_time(policy.get("minTime"))
    max_time = parse_time(policy.get("maxTime"))

    threshold = policy.get("contaminationThreshold")

    if min_time is None or max_time is None:
        return False, None, None, None

    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        return False, None, None, None

    if not math.isfinite(float(threshold)):
        return False, None, None, None

    if not (0 <= float(threshold) <= 1):
        return False, None, None, None

    if min_time > max_time:
        return False, None, None, None

    return True, min_time, max_time, float(threshold)


# ------------------------------------------------------------
# Word set for contamination
# ------------------------------------------------------------

def word_set(text):
    words = set()
    current = []

    for ch in text.lower():
        if unicodedata.category(ch)[0] in ("L", "N"):
            current.append(ch)
        else:
            if current:
                words.add("".join(current))
                current = []

    if current:
        words.add("".join(current))

    return words


def jaccard(a, b):
    if not a and not b:
        return 1.0

    union = a | b

    if not union:
        return 1.0

    return len(a & b) / len(union)


# ------------------------------------------------------------
# Split
# ------------------------------------------------------------

def split_for_entity(entity):
    digest = hashlib.sha256(entity.encode("utf-8")).digest()
    bucket = digest[0] % 10

    if bucket <= 5:
        return "train"

    if bucket <= 7:
        return "validation"

    return "test"


# ------------------------------------------------------------
# Deterministic compact JSON
# ------------------------------------------------------------

def compact_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def row_json(row):
    # Exact key order required by the question.
    ordered = {
        "id": row["id"],
        "entity": row["entity"],
        "eventTime": row["eventTime"],
        "revision": row["revision"],
        "text": row["text"],
    }

    return compact_json(ordered)


def digest_rows(rows):
    data = b"".join(
        (row_json(row) + "\n").encode("utf-8")
        for row in rows
    )

    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------
# Main processing
# ------------------------------------------------------------

def process(payload):
    policy = payload.get("policy")
    objects = payload.get("objects")

    policy_ok, min_time, max_time, threshold = valid_policy(policy)

    rejected_objects = []
    rejected_rows = []
    valid_objects = []

    # --------------------------------------------------------
    # Validate every source object independently.
    # --------------------------------------------------------

    for obj in objects:
        if not isinstance(obj, dict):
            obj = {}

        uri = obj.get("uri") if isinstance(obj.get("uri"), str) else None
        codes = []

        supplied_uri = obj.get("uri")

        if not isinstance(supplied_uri, str) or not URI_RE.fullmatch(supplied_uri):
            codes.append("URI_INVALID")

        generation = obj.get("generation")
        fetched_generation = obj.get("fetchedGeneration")

        gen_valid = valid_generation(generation)
        fetched_valid = valid_generation(fetched_generation)

        if not gen_valid or not fetched_valid:
            codes.append("GENERATION_INVALID")

        if gen_valid and fetched_valid and generation != fetched_generation:
            codes.append("GENERATION_MISMATCH")

        crc = obj.get("crc32c")
        crc_valid = valid_crc(crc)

        if not crc_valid:
            codes.append("CRC32C_INVALID")

        content = obj.get("content")

        # Only check CRC mismatch when content is a string
        # and CRC syntax is valid.
        if isinstance(content, str) and crc_valid:
            actual_crc = crc32c_hex(content.encode("utf-8"))
            if actual_crc != crc:
                codes.append("CRC32C_MISMATCH")

        if obj.get("schemaId") != "training-v1":
            codes.append("SCHEMA_INVALID")

        rows = None

        if not isinstance(content, str):
            codes.append("SCHEMA_INVALID")
        else:
            parsed, error = parse_jsonl(content)

            if error:
                codes.append(error)
            else:
                rows = parsed

        codes = sorted_codes(codes)

        if codes:
            rejected_objects.append({
                "uri": supplied_uri if isinstance(supplied_uri, str) else None,
                "reasonCodes": codes,
            })
            continue

        valid_objects.append({
            "uri": uri,
            "generation": generation,
            "crc32c": crc,
            "schemaId": obj.get("schemaId"),
            "rows": rows,
        })

    # --------------------------------------------------------
    # Canonicalize all valid rows.
    # --------------------------------------------------------

    canonical_rows = []

    for obj in valid_objects:
        for raw in obj["rows"]:
            row = {
                "id": raw["id"],
                "entity": canonical_text(raw["entity"]),
                "eventTime": canonical_time(raw["eventTime"]),
                "revision": raw["revision"],
                "text": canonical_text(raw["text"]),
            }

            row["_source_uri"] = obj["uri"]
            canonical_rows.append(row)

    # --------------------------------------------------------
    # Deduplicate.
    # --------------------------------------------------------

    groups = {}

    for row in canonical_rows:
        key = (
            row["entity"],
            row["eventTime"],
            row["text"],
        )
        groups.setdefault(key, []).append(row)

    retained = []

    for group in groups.values():
        # Highest revision first, then UTF-8 smallest ID.
        winner = sorted(
            group,
            key=lambda r: (
                -r["revision"],
                utf8_key(r["id"]),
            ),
        )[0]

        retained.append(winner)

        for loser in group:
            if loser is winner:
                continue

            rejected_rows.append({
                "id": loser["id"],
                "reasonCodes": ["DUPLICATE"],
            })

    # --------------------------------------------------------
    # Policy + window.
    # --------------------------------------------------------

    policy_valid = policy_ok

    if not policy_valid:
        for row in retained:
            rejected_rows.append({
                "id": row["id"],
                "reasonCodes": ["POLICY_INVALID"],
            })

        retained = []

    else:
        kept_after_window = []

        for row in retained:
            dt = parse_time(row["eventTime"])

            if dt < min_time or dt > max_time:
                rejected_rows.append({
                    "id": row["id"],
                    "reasonCodes": ["OUT_OF_WINDOW"],
                })
            else:
                kept_after_window.append(row)

        retained = kept_after_window

    # --------------------------------------------------------
    # Split.
    # --------------------------------------------------------

    splits = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for row in retained:
        split = split_for_entity(row["entity"])
        splits[split].append(row)

    # --------------------------------------------------------
    # Contamination.
    # --------------------------------------------------------

    train_words = [
        word_set(row["text"])
        for row in splits["train"]
    ]

    for split_name in ("validation", "test"):
        final_rows = []

        for row in splits[split_name]:
            words = word_set(row["text"])

            contaminated = False

            for train_word_set in train_words:
                if jaccard(words, train_word_set) >= threshold:
                    contaminated = True
                    break

            if contaminated:
                rejected_rows.append({
                    "id": row["id"],
                    "reasonCodes": ["TRAIN_CONTAMINATION"],
                })
            else:
                final_rows.append(row)

        splits[split_name] = final_rows

    # --------------------------------------------------------
    # Sort split rows.
    # --------------------------------------------------------

    for split_name in splits:
        splits[split_name].sort(
            key=lambda r: (
                utf8_key(r["id"]),
                utf8_key(row_json(r)),
            )
        )

    # --------------------------------------------------------
    # Remove internal fields before output.
    # --------------------------------------------------------

    clean_splits = {}

    for split_name in ("train", "validation", "test"):
        clean_splits[split_name] = [
            {
                "id": row["id"],
                "entity": row["entity"],
                "eventTime": row["eventTime"],
                "revision": row["revision"],
                "text": row["text"],
            }
            for row in splits[split_name]
        ]

    # --------------------------------------------------------
    # Sort rejected rows and merge same ID reason codes.
    # --------------------------------------------------------

    merged_rejected = {}

    for item in rejected_rows:
        rid = item["id"]

        if rid not in merged_rejected:
            merged_rejected[rid] = set()

        merged_rejected[rid].update(item["reasonCodes"])

    rejected_rows_final = [
        {
            "id": rid,
            "reasonCodes": sorted_codes(codes),
        }
        for rid, codes in merged_rejected.items()
    ]

    rejected_rows_final.sort(
        key=lambda x: (
            utf8_key(x["id"]),
            utf8_key(compact_json(x)),
        )
    )

    # --------------------------------------------------------
    # Sort rejected objects.
    # --------------------------------------------------------

    rejected_objects.sort(
        key=lambda x: (
            utf8_key(x["uri"]),
            utf8_key(compact_json(x)),
        )
    )

    # --------------------------------------------------------
    # Lineage.
    # --------------------------------------------------------

    lineage = [
        {
            "uri": obj["uri"],
            "generation": obj["generation"],
            "crc32c": obj["crc32c"],
            "schemaId": obj["schemaId"],
        }
        for obj in valid_objects
    ]

    lineage.sort(
        key=lambda x: (
            utf8_key(x["uri"]),
            utf8_key(compact_json(x)),
        )
    )

    # --------------------------------------------------------
    # Digests.
    # --------------------------------------------------------

    digests = {
        "train": digest_rows(clean_splits["train"]),
        "validation": digest_rows(clean_splits["validation"]),
        "test": digest_rows(clean_splits["test"]),
    }

    return {
        "splits": clean_splits,
        "rejectedObjects": rejected_objects,
        "rejectedRows": rejected_rows_final,
        "digests": digests,
        "lineage": lineage,
    }


# ------------------------------------------------------------
# HTTP endpoint
# ------------------------------------------------------------

@app.post("/build-corpus")
async def build_corpus(request: Request):
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if "policy" not in payload or not isinstance(payload.get("objects"), list):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    try:
        return JSONResponse(
            status_code=200,
            content=process(payload),
        )
    except Exception:
        # Keep the public endpoint from turning an unexpected
        # malformed probe into a 500.
        return JSONResponse(
            status_code=500,
            content={"error": "INTERNAL_ERROR"},
        )


@app.get("/health")
async def health():
    return {"status": "ok"}
