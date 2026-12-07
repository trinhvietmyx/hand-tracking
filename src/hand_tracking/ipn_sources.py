"""Official IPN HandS sources and checksum-pinned acquisition."""

from hashlib import file_digest
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

SOURCE_PAGE = "https://github.com/GibranBenitez/IPN-hand/blob/master/README_HandS.md"
PAPER_DOI = "https://doi.org/10.3390/app15116321"
SOURCES = {
    "IPN_HandS_annotations.zip": {
        "id": "1HybcqZqnNKZGgJJXCMjj6tLFbpsNP_a1",
        "sha256": "520dfbf3d52ecab6535d8841bba55e94d6b512596ed1cff4505d2c1345bcbaec",
        "published_sha256": "4686a2ebf70a6036166c261bc6992d050cfba08c3b18edcdd460b3fa9f30ec71",
    },
    "IPN_HandS_landmarks_GT.zip": {
        "id": "1pbCWxfzGZyexHe89lZtGgnHWfa958XJv",
        "sha256": "493bf53638d5b1477e28f05c41884f0cabdcb7b84f20d68f3d5d94e0b46fad4d",
        "published_sha256": "493bf53638d5b1477e28f05c41884f0cabdcb7b84f20d68f3d5d94e0b46fad4d",
    },
}
MPHANDS_SOURCE = {
    "filename": "IPN_HandS_landmarks_MPHands.zip",
    "id": "1Y-3_MUHJ6OYpv-BNof5vYDRR4YNgrGQ2",
    "sha256": "e511bb2b902207b82a296190daadc30a057f3abc16f628579542d2b1274ce598",
    "published_sha256": "e511bb2b902207b82a296190daadc30a057f3abc16f628579542d2b1274ce598",
}
_ARCHIVE_DIRS = {
    "IPN_HandS_annotations.zip": "annotations",
    "IPN_HandS_landmarks_GT.zip": "landmarks/ground_truth",
    MPHANDS_SOURCE["filename"]: "landmarks/mediapipe_hands",
}


def source_archive(raw_dir: Path, name: str) -> Path:
    """Locate a release archive in a structured or older raw dataset directory."""
    raw_dir = Path(raw_dir)
    path = raw_dir / _ARCHIVE_DIRS[name] / name
    previous = raw_dir / "downloads" / name
    if not path.exists() and previous.is_file():
        return previous
    return path


def checksum(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_sources(raw_dir: Path) -> dict:
    result = {}
    for name, source in SOURCES.items():
        actual = checksum(source_archive(raw_dir, name))
        if actual != source["sha256"]:
            raise ValueError(f"Unrecognized IPN HandS archive checksum for {name}: {actual}")
        result[name] = {
            "sha256": actual,
            "published_sha256": source["published_sha256"],
            "matches_published": actual == source["published_sha256"],
            "url": f"https://drive.google.com/file/d/{source['id']}/view",
        }
    return result


def verify_mediapipe_hands(raw_dir: Path) -> dict:
    path = source_archive(raw_dir, MPHANDS_SOURCE["filename"])
    actual = checksum(path)
    if actual != MPHANDS_SOURCE["sha256"]:
        raise ValueError(f"Unrecognized IPN HandS archive checksum for {MPHANDS_SOURCE['filename']}: {actual}")
    return {
        "sha256": actual,
        "published_sha256": MPHANDS_SOURCE["published_sha256"],
        "matches_published": actual == MPHANDS_SOURCE["published_sha256"],
        "url": f"https://drive.google.com/file/d/{MPHANDS_SOURCE['id']}/view",
    }


def download_sources(raw_dir: Path, *, include_mediapipe: bool = False) -> dict:
    sources = dict(SOURCES)
    if include_mediapipe:
        sources[MPHANDS_SOURCE["filename"]] = MPHANDS_SOURCE
    for name, source in sources.items():
        target = source_archive(raw_dir, name)
        if target.exists():
            if checksum(target) != source["sha256"]:
                raise ValueError(f"Existing archive has an unrecognized checksum: {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://drive.usercontent.google.com/download?id={source['id']}&export=download&confirm=t"
        temporary_path = None
        try:
            with urlopen(url, timeout=120) as response, NamedTemporaryFile(
                dir=target.parent, suffix=".partial", delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                while block := response.read(1024 * 1024):
                    temporary.write(block)
            if checksum(temporary_path) != source["sha256"]:
                raise ValueError(f"Download checksum mismatch for {name}. Check the official source.")
            with ZipFile(temporary_path) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"Damaged ZIP file: {name}")
            temporary_path.replace(target)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    provenance = verify_sources(raw_dir)
    if include_mediapipe:
        provenance[MPHANDS_SOURCE["filename"]] = verify_mediapipe_hands(raw_dir)
    (raw_dir / "sources.json").write_text(
        json.dumps({"source_page": SOURCE_PAGE, "license": "CC-BY-4.0",
                    "archives": provenance}, indent=2) + "\n", encoding="utf-8"
    )
    return provenance
