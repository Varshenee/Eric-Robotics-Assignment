"""Read selected members of public ROADWork archives over HTTPS byte ranges."""

import argparse
import io
import re
import struct
import tempfile
import urllib.request
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROADWORK = "https://huggingface.co/datasets/anuragxel/roadwork-dataset/resolve/main"


def request(url, start=None, end=None):
    headers = {"User-Agent": "road-object-perception/1.0"}
    if start is not None:
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as response:
                if start is not None:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or (int(match[1]), int(match[2])) != (start, end):
                        raise OSError("Archive server returned an unexpected byte range")
                    data = response.read()
                    if len(data) != end - start + 1:
                        raise OSError("Short byte range")
                    return data, int(match[3])
                return response.read(), None
        except OSError:
            if attempt == 2:
                raise


def write_download(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temporary = Path(folder) / path.name
        temporary.write_bytes(data)
        temporary.replace(path)


class RemoteZipFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        _, self.length = request(url, 0, 0)
        self.position = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.length}[whence]
        self.position = origin + offset
        if self.position < 0:
            raise OSError("Cannot seek before the start of the archive")
        return self.position

    def read(self, size=-1):
        end = self.length if size < 0 else min(self.position + size, self.length)
        if end <= self.position:
            return b""
        data, _ = request(self.url, self.position, end - 1)
        self.position = end
        return data


def fetch_entry(url, info, target):
    if target.is_file() and target.stat().st_size == info.file_size:
        if zlib.crc32(target.read_bytes()) == info.CRC:
            return
    start = info.header_offset
    # Most entries have a short filename and extra field. Fetch one range in that case.
    archive_length = info._end_offset
    prefetched, _ = request(url, start, min(archive_length, start + info.compress_size + 4096) - 1)
    if prefetched[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid local ZIP header: {info.filename}")
    name_size, extra_size = struct.unpack_from("<HH", prefetched, 26)
    offset = 30 + name_size + extra_size
    if offset + info.compress_size > len(prefetched):
        payload, _ = request(url, start + offset, start + offset + info.compress_size - 1)
    else:
        payload = prefetched[offset:offset + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        payload = zlib.decompress(payload, wbits=-15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"Unsupported ZIP compression for {info.filename}")
    if len(payload) != info.file_size or zlib.crc32(payload) != info.CRC:
        raise ValueError(f"Archive checksum mismatch: {info.filename}")
    write_download(target, payload)


def fetch_archive(args):
    url = f"{ROADWORK}/{args.archive}"
    with zipfile.ZipFile(RemoteZipFile(url)) as archive:
        infos = [info for info in archive.infolist() if not info.is_dir()]
        if args.list:
            for info in infos:
                print(info.filename)
            return
        counts = Counter(Path(info.filename).name for info in infos)
        members = {Path(info.filename).name: info for info in infos
                   if counts[Path(info.filename).name] == 1}
        members.update({info.filename: info for info in infos})
        names = list(dict.fromkeys(Path(args.members).read_text(encoding="utf-8-sig").splitlines()))
        missing = sorted(set(names) - members.keys())
        if missing:
            raise ValueError(f"Use exact archive members or unique basenames. Unmatched: {missing[:5]}")
        if len({Path(name).name for name in names}) != len(names):
            raise ValueError("Selected members have conflicting destination filenames")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for index, _ in enumerate(
                pool.map(lambda name: fetch_entry(url, members[name], args.output / Path(name).name), names), 1,
            ):
                if index % 25 == 0 or index == len(names):
                    print(f"Verified {index}/{len(names)} archive files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default="images.zip",
                        choices=("images.zip", "annotations.zip", "discovered_subsets_with_annotations.zip"))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--members")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1 or (not args.list and (not args.members or not args.output)):
        parser.error("Specify --list or provide --members and --output")
    fetch_archive(args)


if __name__ == "__main__":
    main()
