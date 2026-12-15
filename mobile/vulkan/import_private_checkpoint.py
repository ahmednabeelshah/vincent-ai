"""Import the exact private checkpoint ZIP from the owner's authenticated browser.
No network, credentials, arbitrary extraction, pickle or overwrite.
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from private_checkpoint import inventory, unique, V10_MANIFEST, V10_BYTES

def import_archive(archive,dest,expected=V10_MANIFEST,expected_bytes=V10_BYTES):
    archive,dest=Path(archive),Path(dest)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("Destination already exists; preserve it")
    dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    if shutil.disk_usage(dest.parent).free<expected_bytes+128*1024**2:
        raise RuntimeError("Insufficient free storage")
    with zipfile.ZipFile(archive) as z:
        entries={}
        prefixes=set()
        if len(z.infolist())>256:raise ValueError("Too many archive members")
        for item in z.infolist():
            p=PurePosixPath(item.filename)
            if p.is_absolute() or ".." in p.parts or "\\" in item.filename:
                raise ValueError("Unsafe archive path")
            mode=(item.external_attr>>16)&0xffff
            if stat.S_IFMT(mode) not in (0,stat.S_IFREG,stat.S_IFDIR):
                raise ValueError("Unsupported archive member type")
            if item.is_dir():continue
            if len(p.parts)>2 or p.name in ("",".","..") or item.flag_bits&1:
                raise ValueError("Unsupported archive layout")
            if p.name in entries:raise ValueError("Duplicate archive member")
            prefixes.add(tuple(p.parts[:-1]));entries[p.name]=item
        if len(prefixes)!=1:raise ValueError("Mixed archive directories")
        def small(name):
            item=entries[name]
            if item.file_size>8*1024**2:raise ValueError("Oversized metadata")
            return z.read(item)
        manifest_bytes=small("provenance_manifest.json")
        if hashlib.sha256(manifest_bytes).hexdigest()!=expected:
            raise ValueError("Wrong checkpoint manifest")
        manifest=json.loads(manifest_bytes,object_pairs_hook=unique)
        marker=json.loads(small("VINCent_COMPLETE.json"),object_pairs_hook=unique)
        files={**manifest["shard_sha256"],"config.json":manifest["config_sha256"],
               "model.safetensors.index.json":manifest["index_sha256"],
               "tokenizer.json":manifest["tokenizer_file_sha256"],"provenance_manifest.json":expected}
        if (marker.get("files")!=files or marker.get("manifest_sha256")!=expected
            or marker.get("status")!="PRIVATE_CHECKPOINT_READBACK_VERIFIED"
            or marker.get("public_distribution") is not False
            or set(entries)!=set(files)|{"VINCent_COMPLETE.json"}):
            raise ValueError("Unexpected private archive inventory")
        if sum(entries[n].file_size for n in files)!=expected_bytes:
            raise ValueError("Unexpected checkpoint byte count")
        if marker.get("bytes")!=expected_bytes:raise ValueError("Marker byte count mismatch")
        temp=Path(tempfile.mkdtemp(prefix=".v10-import-",dir=dest.parent))
        try:
            for name,checksum in files.items():
                if PurePosixPath(name).name!=name or name in ("",".",".."):
                    raise ValueError("Invalid manifest member")
                size=entries[name].file_size
                h=hashlib.sha256();read=0
                with z.open(entries[name]) as src,(temp/name).open("xb") as dst:
                    os.chmod(temp/name,0o600)
                    while chunk:=src.read(1024**2):
                        read+=len(chunk)
                        if read>size:raise ValueError("Archive size mismatch")
                        h.update(chunk);dst.write(chunk)
                if read!=size or h.hexdigest()!=checksum:
                    raise ValueError("Archive member checksum mismatch")
            (temp/"VINCent_COMPLETE.json").write_bytes(small("VINCent_COMPLETE.json"))
            os.chmod(temp/"VINCent_COMPLETE.json",0o600)
            info,_,_=inventory(temp,expected,expected_bytes)
            if dest.exists() or dest.is_symlink():raise FileExistsError("Destination appeared")
            temp.rename(dest)
            return info
        finally:
            if temp.exists():shutil.rmtree(temp)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("--dest",type=Path,default=Path.home()/".local/share/vincent/private/v10")
    args=p.parse_args()
    result=import_archive(args.archive,args.dest)
    print(json.dumps({"status":"PRIVATE_V10_IMPORT_VERIFIED","checkpoint":result,"location":str(args.dest)},indent=2))
if __name__=="__main__":main()
