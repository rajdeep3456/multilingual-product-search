"""Acquisition, cleaning and query-level splitting for ESCI."""
import hashlib
import json
import random
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

GAINS = {"E": 3, "S": 2, "C": 1, "I": 0}
BINARY = {"E", "S"}
LOCALES = {"us": "en", "es": "es", "jp": "ja"}
FILES = {part: f"shopping_queries_dataset_{part}.parquet" for part in ("examples", "products")}
SOURCE = "https://media.githubusercontent.com/media/amazon-science/esci-data/{revision}/shopping_queries_dataset/"


def normalize(value: object) -> str:
    return " ".join(unicodedata.normalize("NFC", str(value or "")).split())


def tokens(text: str) -> list[str]:
    """Keep combining marks and expose Japanese characters to lexical rankers."""
    words = []
    current = ""
    for char in normalize(text).casefold():
        name = unicodedata.name(char, "")
        if any(script in name for script in ("CJK", "HIRAGANA", "KATAKANA")):
            if current:
                words.append(current)
                current = ""
            words.append(char)
        elif char.isalnum() or (current and unicodedata.category(char).startswith("M")):
            current += char
        elif current:
            words.append(current)
            current = ""
    if current:
        words.append(current)
    return words


def identify(text: str, locale: str = "", documented: str = "") -> str:
    if documented in {"hi", "hinglish"}:
        return documented
    if re.search(r"[\u3040-\u30ff\u3400-\u9fff]", text):
        return "ja"
    if re.search(r"[\u0900-\u097f]", text):
        return "hi"
    return LOCALES.get(locale, "und")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary = Path(out.name)
    try:
        with out:
            json.dump(value, out, ensure_ascii=False, indent=2)
            out.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def acquire(raw: Path, revision: str) -> dict:
    import pyarrow.parquet as pq

    raw.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for part, name in FILES.items():
        path = raw / name
        temporary = path.with_suffix(".part")
        # GitHub's raw endpoint sometimes leaves a Git LFS pointer in a manual download.
        is_pointer = path.exists() and path.stat().st_size < 256 and path.read_bytes().startswith(b"version https://git-lfs")
        if not path.exists() or is_pointer:
            offset = temporary.stat().st_size if temporary.exists() else 0
            request = Request(SOURCE.format(revision=revision) + name,
                              headers={"Range": f"bytes={offset}-"} if offset else {})
            with urlopen(request, timeout=90) as response:
                append = response.status == 206
                if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise ValueError(f"Unexpected resume range for {name}")
                with temporary.open("ab" if append else "wb") as out:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
            pq.ParquetFile(temporary)
            temporary.replace(path)
        schema = set(pq.ParquetFile(path).schema.names)
        required = {"product_id", "product_locale"}
        required |= {"query", "esci_label", "small_version"} if part == "examples" else {"product_title"}
        if not required <= schema:
            raise ValueError(f"{path} missing columns {required - schema}")
        with path.open("rb") as handle:
            hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    return hashes


def clean(products, examples) -> dict:
    catalog = {}
    stats = Counter()
    conflicts = set()
    judgments = defaultdict(set)
    queries = {}
    for row in products:
        locale, asin = normalize(row.get("product_locale")), normalize(row.get("product_id"))
        title = normalize(row.get("product_title"))
        description = normalize(row.get("product_description"))
        if locale not in LOCALES or not asin or not (title or description):
            stats["invalid_products"] += 1
            continue
        pid = f"{locale}:{asin}"
        record = {"id": pid, "locale": locale, "title": title or description, "description": description,
                  "text": " ".join(dict.fromkeys(filter(None, (title, normalize(row.get("product_brand")), description))))}
        if pid in catalog:
            stats["duplicate_product_ids"] += 1
            if record == catalog[pid]:
                continue
            stats["conflicting_product_attributes"] += 1
            record = max((record, catalog[pid]), key=lambda p: (len(p["text"]), p["text"], p["title"], p["description"]))
        catalog[pid] = record
    for row in examples:
        query, locale = normalize(row.get("query")), normalize(row.get("product_locale"))
        pid = f"{locale}:{normalize(row.get('product_id'))}"
        label = normalize(row.get("esci_label")).upper()
        if not any(char.isalnum() for char in query) or pid not in catalog or label not in GAINS:
            stats["invalid_examples"] += 1
            continue
        key = (locale, query.casefold())
        pair = (key, pid)
        if label in judgments[pair]:
            stats["duplicate_examples"] += 1
        judgments[pair].add(label)
        if len(judgments[pair]) > 1:
            conflicts.add(pair)
        queries.setdefault(key, {"id": hashlib.sha256(repr(key).encode()).hexdigest()[:24], "query": query,
                                 "language": identify(query, locale), "locale": locale,
                                 "origin": "original", "qrels": {}})
    for (key, pid), labels in sorted(judgments.items()):
        if len(labels) == 1:
            queries[key]["qrels"][pid] = next(iter(labels))
    stats["conflicting_pairs"] = len(conflicts)
    rows = [queries[key] for key in sorted(queries) if queries[key]["qrels"]]
    stats["products"] = len(catalog)
    stats["missing_descriptions"] = sum(not p["description"] for p in catalog.values())
    return {"products": [catalog[pid] for pid in sorted(catalog)], "queries": rows,
            "conflicts": [{"query_id": queries[key]["id"], "product_id": pid,
                           "labels": sorted(judgments[(key, pid)])} for key, pid in sorted(conflicts)],
            "statistics": dict(stats)}


def split_queries(rows: list[dict], seed: int, reserved: set[str] | None = None) -> None:
    groups = sorted({normalize(q["query"]).casefold() for q in rows})
    reserved = (reserved or set()).intersection(groups)
    groups = [group for group in groups if group not in reserved]
    if len(groups) < 3:
        raise ValueError("Need at least three distinct query groups")
    random.Random(seed).shuffle(groups)
    holdout = max(1, round(len(groups) * 0.15))
    assignments = {group: ("test" if i < holdout else "validation" if i < 2 * holdout else "train")
                   for i, group in enumerate(groups)}
    for row in rows:
        key = normalize(row["query"]).casefold()
        row["split"] = "test" if key in reserved else assignments[key]


def add_translations(rows: list[dict], translations: list[dict]) -> dict:
    """Use only reviewed translations with matching English source text."""
    english = {normalize(row["query"]).casefold(): row for row in rows if row["language"] == "en"}
    used_ids = {row["id"] for row in rows}
    seen = {normalize(row["query"]).casefold() for row in rows}
    counts = Counter()
    for entry in translations:
        source = english.get(normalize(entry["source_query"]).casefold())
        query = normalize(entry["query"])
        if (entry["language"] not in {"hi", "hinglish"} or not tokens(query) or not entry.get("method")
                or entry.get("review_status") not in {"author_checked", "human_approved", "unreviewed"}
                or entry["id"] in used_ids):
            raise ValueError(f"Invalid translation record {entry['id']}")
        used_ids.add(entry["id"])
        if entry["review_status"] == "unreviewed":
            counts["unreviewed"] += 1
            continue
        if source is None or source["split"] != "test":
            counts["no_held_out_source"] += 1
            continue
        if query.casefold() in seen:
            counts["duplicate_text"] += 1
            continue
        seen.add(query.casefold())
        rows.append({**source, **entry, "query": query, "origin": "derived", "source_id": source["id"],
                     "source_query": source["query"], "split": "test", "qrels": source["qrels"],
                     "locale": source["locale"]})
        counts["included"] += 1
    return dict(counts)


def prepare(raw: Path, output: Path, translations: Path, seed: int, revision: str) -> dict:
    import pyarrow.parquet as pq

    hashes = acquire(raw, revision)
    examples = pq.ParquetFile(raw / FILES["examples"])

    def task_examples():
        columns = ["query", "product_locale", "product_id", "esci_label", "small_version"]
        for batch in examples.iter_batches(batch_size=32_768, columns=columns):
            yield from (row for row in batch.to_pylist() if row["small_version"] == 1)

    referenced = {(row["product_locale"], row["product_id"]) for row in task_examples()}
    products = pq.ParquetFile(raw / FILES["products"])

    def task_products():
        columns = ["product_locale", "product_id", "product_title", "product_description", "product_brand"]
        columns = [column for column in columns if column in products.schema.names]
        for batch in products.iter_batches(batch_size=16_384, columns=columns):
            yield from (row for row in batch.to_pylist() if (row["product_locale"], row["product_id"]) in referenced)

    data = clean(task_products(), task_examples())
    variants = read_json(translations)
    reserved = {normalize(entry["source_query"]).casefold() for entry in variants
                if entry["review_status"] != "unreviewed"}
    split_queries(data["queries"], seed, reserved)
    translation_stats = add_translations(data["queries"], variants)
    data["statistics"].update({
        "seed": seed, "requested_source_revision": revision, "source_sha256": hashes,
        "translations": translation_stats,
        "languages": dict(Counter(q["language"] for q in data["queries"])),
        "original_languages": dict(Counter(q["language"] for q in data["queries"] if q["origin"] == "original")),
        "derived_languages": dict(Counter(q["language"] for q in data["queries"] if q["origin"] == "derived")),
        "splits": dict(Counter(q["split"] for q in data["queries"])),
        "labels": dict(Counter(label for q in data["queries"] if q["origin"] == "original"
                               for label in q["qrels"].values())),
    })
    write_json(output, data)
    return data
