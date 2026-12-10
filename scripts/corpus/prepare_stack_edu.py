import argparse
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pyarrow as pa
from transformers import AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--data-root", type=Path, required=True)
root = parser.parse_args().data_root.resolve()
work=root/"manifests/stack-edu-sample-v1"
work.mkdir(parents=True, exist_ok=True)
source_revision="eeec5caac5cc3758a18f1d3ba4416837a9ba814c"
raw=root/"raw/stack-edu"
cache_dir=root/"cache/pretrain/token-shards-v1/stack-edu"
raw.mkdir(parents=True,exist_ok=True)
cache_dir.mkdir(parents=True,exist_ok=True)
accepted={"MIT","Apache-2.0","BSD-2-Clause","BSD-3-Clause","ISC","CC0-1.0","Unlicense"}
offsets=(0,100,1000,10000,50000,100000,200000,400000)
schema=pa.schema([("id",pa.string()),("repo",pa.string()),("path",pa.string()),
                  ("license",pa.list_(pa.string())),("sha256",pa.binary()),
                  ("input_ids",pa.list_(pa.uint16()))])
tokpath=root/"prepared/tokenizer-v1"
tokenizer=AutoTokenizer.from_pretrained(tokpath,local_files_only=True)
tok_hash=hashlib.sha256((tokpath/"tokenizer.json").read_bytes()).hexdigest()


def order_rows(language,offset):
    url="https://datasets-server.huggingface.co/rows?"+urlencode(
        dict(dataset="HuggingFaceTB/stack-edu",config=language,split="train",offset=offset,length=100)
    )
    with urlopen(url,timeout=25) as response:
        result=json.load(response)
    for record in result["rows"]:
        item=record["row"]
        item["viewer_row"]=record["row_idx"]
        item["selector_url"]=url
        yield item


def fetch_content(item):
    blob=item["blob_id"]
    url=f"https://softwareheritage.s3.amazonaws.com/content/{blob}"
    try:
        with urlopen(url,timeout=15) as response:
            data=gzip.decompress(response.read(200_000))
        if len(data)>64_000:
            return None
        digest=hashlib.sha1(data).hexdigest()
        git_digest=hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
        if blob not in (digest,git_digest):
            return None
        return dict(item,text=data.decode("utf-8"),url=url,sha256=hashlib.sha256(data).hexdigest())
    except (OSError,UnicodeError,ValueError,EOFError):
        return None


def prepare(language,suffixes):
    from collections import Counter
    from concurrent.futures import as_completed
    repo_counts=Counter()
    seen=set()
    with ThreadPoolExecutor(4) as pool:
        pages=[pool.submit(lambda o: list(order_rows(language,o)), offset) for offset in offsets]
        candidates=[]
        for offset,page in zip(offsets,pages,strict=True):
            try:
                candidates.extend(page.result())
            except (OSError,ValueError) as exc:
                print("PAGE_ERROR",language,offset,str(exc),flush=True)
        shortlisted=[]
        for row in candidates:
            licenses=set(row["detected_licenses"] or ())
            if (not licenses or not licenses<=accepted or row.get("license_type")!="permissive"
                or row.get("int_score",0)<4 or not 100<=row.get("length_bytes",0)<=64_000
                or not row["path"].endswith(suffixes) or row["blob_id"] in seen
                or repo_counts[row["repo_name"]]>=2):
                continue
            if any(part in ("vendor","node_modules","dist","generated") for part in row["path"].split("/")):
                continue
            shortlisted.append(row)
            seen.add(row["blob_id"])
            repo_counts[row["repo_name"]]+=1
        files=[]
        for option in range(0,len(shortlisted),16):
            fetched=list(pool.map(fetch_content,shortlisted[option:option+16]))
            files.extend(f for f in fetched if f is not None)
            if len(files)>=24:
                break
    files=files[:24]
    if not files:
        raise SystemExit(f"no valid source blobs for {language}")
    name=language.lower()
    rawpath=raw/(name+".jsonl")
    staged=rawpath.with_suffix(".jsonl.tmp")
    with staged.open("w") as output:
        for row in files:
            output.write(json.dumps(row,ensure_ascii=False)+"\n")
    staged.replace(rawpath)
    encoded=tokenizer([row["text"] for row in files],add_special_tokens=False,
                      split_special_tokens=True,verbose=False)["input_ids"]
    table=pa.RecordBatch.from_pylist([
        dict(id=row["blob_id"],repo=row["repo_name"],path=row["path"],
             license=row["detected_licenses"],sha256=bytes.fromhex(row["sha256"]),input_ids=ids)
        for row,ids in zip(files,encoded,strict=True)
    ],schema=schema)
    out=cache_dir/(name+".arrow")
    staged=out.with_suffix(".arrow.tmp")
    with pa.ipc.new_stream(staged,schema) as writer:
        writer.write_batch(table)
    staged.replace(out)
    stats=dict(dataset="HuggingFaceTB/stack-edu",observed_revision=source_revision,
               candidate_selector="public Dataset Viewer rows; exact content verified by blob ID",
               language=language,files=len(files),repositories=len({r["repo_name"] for r in files}),
               tokens=sum(map(len,encoded)),tokenizer_sha256=tok_hash)
    (work/(name+".json")).write_text(json.dumps(stats,indent=2)+"\n")
    print("READY",language,stats,flush=True)


for language,suffixes in (("SQL",(".sql",)),("TypeScript",(".ts",".tsx",".mts",".cts"))):
    prepare(language,suffixes)
