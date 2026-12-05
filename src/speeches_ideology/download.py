"""Published inputs only. Select ZIP members using HTTP ranges, verifying CRC and SHA256."""

import io
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .common import read_json, sha256, write_json

STANFORD = "https://stacks.stanford.edu/file/druid:md374tz9962/"
LEGISLATORS_REV = "1473ea983d5538c25f5d315626445ab038d8141b"
MODEL_REV = "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"
MODEL_SPECS = {
    "distilroberta-base": {
        "repository": "distilbert/distilroberta-base",
        "revision": MODEL_REV,
        "vocabulary": ["vocab.json", "merges.txt"],
    },
    "bert-base-uncased": {
        "repository": "google-bert/bert-base-uncased",
        "revision": "86b5e0934494bd15c9632b12f734a8a67f723594",
        "vocabulary": ["vocab.txt"],
    },
}


def verify_source_lock(manifest):
    lock = read_json(Path(__file__).parent / "resources" / "sources.lock.json")
    if manifest["congress"] != lock["congress"]:
        raise ValueError("Congress differs from the verified source lock")
    if set(manifest["files"]) != set(lock["files"]):
        raise ValueError("Source files differ from the verified source lock")
    for name, record in manifest["files"].items():
        if record["sha256"] != lock["files"][name]["sha256"]:
            raise ValueError(
                f"Published source changed: {name}. Preserve the original snapshot; "
                "a new source version needs a separate data/model experiment."
            )


def request(url, **kwargs):
    return urllib.request.urlopen(
        urllib.request.Request(
            url,
            headers={"User-Agent": "speeches-ideology/0.1 research", **kwargs.pop("headers", {})},
            **kwargs,
        ),
        timeout=180,
    )


class RangeReader(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        with request(url, method="HEAD") as r:
            self.size = int(r.headers["Content-Length"])
            self.etag = r.headers.get("ETag")
            self.last_modified = r.headers.get("Last-Modified")

    def seek(self, offset, whence=0):
        self.pos = (
            offset if whence == 0 else (self.pos + offset if whence == 1 else self.size + offset)
        )
        if self.pos < 0:
            raise ValueError("Negative ZIP offset")
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        size = min(size if size >= 0 else self.size - self.pos, self.size - self.pos)
        if size <= 0:
            return b""
        end = self.pos + size - 1
        with request(self.url, headers={"Range": f"bytes={self.pos}-{end}"}) as r:
            if r.status != 206 or not r.headers.get("Content-Range", "").startswith(
                f"bytes {self.pos}-{end}/"
            ):
                raise RuntimeError(
                    "Server did not honor byte range; refusing full archive download"
                )
            if self.etag and r.headers.get("ETag") != self.etag:
                raise RuntimeError("Archive changed during download")
            data = r.read()
        if len(data) != size:
            raise RuntimeError("Incomplete range download")
        self.pos += size
        return data


def download(output="data/raw", congress=114):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "sources.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        verify_source_lock(manifest)
        if manifest["congress"] != congress:
            raise ValueError("Use a separate raw directory for another Congress")
        for name, record in manifest["files"].items():
            if sha256(out / name) != record["sha256"]:
                raise ValueError(f"Raw checksum mismatch: {name}")
        return manifest
    manifest = {
        "congress": congress,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "files": {},
        "stanford_license": "ODC-By 1.0",
        "legislators_revision": LEGISLATORS_REV,
    }

    def save(name, data, url, **extra):
        temp = out / (name + ".part")
        temp.write_bytes(data)
        temp.replace(out / name)
        manifest["files"][name] = {
            "url": url,
            "sha256": sha256(out / name),
            "bytes": len(data),
            **extra,
        }
        print(f"Downloaded {name}: {len(data):,} bytes", flush=True)

    archive = STANFORD + "hein-daily.zip"
    remote = RangeReader(archive)
    manifest["archive"] = {
        "url": archive,
        "bytes": remote.size,
        "etag": remote.etag,
        "last_modified": remote.last_modified,
    }
    with zipfile.ZipFile(remote) as z:
        for name in (
            f"{congress}_SpeakerMap.txt",
            f"descr_{congress}.txt",
            f"speeches_{congress}.txt",
        ):
            member = "hein-daily/" + name
            info = z.getinfo(member)
            # ZipFile.read verifies CRC before returning uncompressed bytes.
            save(name, z.read(member), archive, member=member, crc32=info.CRC)
    urls = {
        "members.csv": f"https://voteview.com/static/data/out/members/HS{congress}_members.csv",
        "codebook.pdf": STANFORD + "codebook_v4.pdf",
        "LICENSE-stanford.pdf": STANFORD
        + "Open%20Data%20Commons%20Attribution%20License%20(ODC-By)%20v1.0.pdf",
    }
    for kind in ("current", "historical"):
        name = f"legislators-{kind}.yaml"
        urls[name] = (
            "https://raw.githubusercontent.com/unitedstates/congress-legislators/"
            f"{LEGISLATORS_REV}/{name}"
        )
    for name, url in urls.items():
        with request(url) as r:
            save(name, r.read(), url)
    verify_source_lock(manifest)
    write_json(manifest_path, manifest)
    return manifest


def download_model(output=None, model="distilroberta-base"):
    from huggingface_hub import snapshot_download

    if model not in MODEL_SPECS:
        raise ValueError(f"Unknown pretrained model: {model}")
    spec = MODEL_SPECS[model]
    out = Path(output) if output is not None else Path("pretrained") / model
    required = {"config.json", "model.safetensors", "tokenizer.json", *spec["vocabulary"]}
    source = out / "source.json"
    if source.exists():
        meta = read_json(source)
        if meta["repository"] != spec["repository"] or meta["revision"] != spec["revision"]:
            raise ValueError("Output contains another pretrained model; choose a new directory")
        if not required <= meta["files"].keys():
            raise ValueError("Required pretrained weights or tokenizer files missing from manifest")
        for name, digest in meta["files"].items():
            if sha256(out / name) != digest:
                raise ValueError(f"Pretrained checksum mismatch: {name}")
        return meta
    repo, revision = spec["repository"], spec["revision"]
    # Pin the resolved commit, never execute remote code, prefer safetensors.
    snapshot_download(
        repo,
        revision=revision,
        local_dir=out,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "vocab.json",
            "vocab.txt",
            "merges.txt",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "README.md",
            "LICENSE",
        ],
    )
    files = {p.name: sha256(p) for p in out.iterdir() if p.is_file()}
    if not required <= files.keys():
        raise RuntimeError("Required safe pretrained weights or tokenizer files missing")
    meta = {"repository": repo, "revision": revision, "files": files, "fine_tuned": False}
    write_json(source, meta)
    return meta
