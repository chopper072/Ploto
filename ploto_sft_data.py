#!/usr/bin/env python3
"""Build a balanced multilingual PLOTO instruction corpus from Aya plus Arabic dialogue data."""
import argparse, json, math, re
from pathlib import Path
from collections import Counter, defaultdict

AYA = "CohereLabs/aya_dataset"
ALGERIAN_URL = "https://huggingface.co/datasets/CohereLabs/aya_collection_language_split/resolve/main/algerian_arabic/train-00000-of-00001.parquet"
SMOL = "AdaMLLab/smolkalam-arabic-conversational-sft"
SMOL_CONFIG = "smoltalk_smollm3_everyday_conversations_no_think"
# Include common global languages and documented Arabic varieties; Aya's other
# language codes are accepted automatically rather than being restricted here.
PRIORITY_CODES = {"arb","arq","arz","apc","ars","ary","acm","acq","ajp","eng","fra","spa","deu","por","ita","rus","zho","jpn","kor","hin","tur","urd","ind","vie","tha","ben","swh","nld","pol","ukr","pes","heb","ell","swe","dan","fin","nor","ron","hun","ces"}
def clean(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()
def pair(row, source):
    if not isinstance(row, dict): return None
    code = clean(row.get("language_code") or row.get("language")).lower()
    question = clean(row.get("inputs") or row.get("instruction") or row.get("prompt"))
    answer = clean(row.get("targets") or row.get("response") or row.get("output"))
    if not code or len(question) < 3 or len(answer) < 3 or question.casefold() == answer.casefold(): return None
    return {"instruction":question,"response":answer,"language_code":code,"source":source}
def normalize_record(record, allowed_codes=("arb", "ary", "arq")):
    item = pair(record, clean(record.get("_source") or AYA) if isinstance(record, dict) else AYA)
    if item is None or item["language_code"] not in set(allowed_codes):
        return None
    return {"instruction": item["instruction"], "response": item["response"],
            "language_code": item["language_code"], "source": item["source"]}

def prepare_examples(records, max_examples=12000, allowed_codes=("arb", "ary", "arq")):
    result, seen = [], set()
    for row in records:
        item = normalize_record(row, allowed_codes)
        if item is None: continue
        key = item["instruction"].casefold()
        if key in seen: continue
        seen.add(key); result.append(item)
        if len(result) >= max(1, int(max_examples)): break
    return result

def write_jsonl(examples, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for item in examples: stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    return path

def conversation_pairs(rows, limit):
    count=0
    for row in rows:
        history=[]
        for msg in row.get("messages",[]) if isinstance(row,dict) else []:
            if not isinstance(msg,dict): continue
            role=clean(msg.get("role")).lower(); content=clean(msg.get("content"))
            if role=="assistant" and content and any(r=="user" for r,_ in history):
                prompt="\n".join(("المستخدم" if r=="user" else "PLOTO")+": "+v for r,v in history[-6:])+"\nPLOTO:"
                yield {"instruction":"multi-turn conversation","prompt":prompt,"response":content,"language_code":"arb","source":SMOL+"/"+SMOL_CONFIG}
                count+=1
                if count>=limit:return
            if role in ("user","assistant") and content: history.append((role,content))
# Backward-compatible public helper name used by the unit tests.
def iter_conversation_pairs(records, max_examples=2000):
    yield from conversation_pairs(records, max_examples)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--output",default="artifacts/ploto_multilingual_sft.jsonl")
    ap.add_argument("--max-examples",type=int,default=30000)
    ap.add_argument("--per-language-cap",type=int,default=600)
    args=ap.parse_args()
    from datasets import load_dataset
    cap=max(50,args.per_language_cap)
    buckets=defaultdict(list); seen=defaultdict(set); discovered=set()
    print("Streaming Aya multilingual corpus; balancing by language code.")
    stream=load_dataset(AYA,split="train",streaming=True)
    for index,row in enumerate(stream):
        item=pair(row,AYA)
        if item:
            code=item["language_code"]; discovered.add(code)
            key=item["instruction"].casefold()
            if len(buckets[code])<cap and key not in seen[code]:
                seen[code].add(key); buckets[code].append(item)
        if index and index%25000==0:
            print("Scanned",index,"rows; language codes:",len(discovered),"examples:",sum(map(len,buckets.values())))
        if len(discovered)>=60 and all(len(buckets[c])>=cap for c in discovered): break
        if index>=600000: break
    # Add separately sourced Algerian examples; retain provenance and dialect code.
    try:
        rows=load_dataset("parquet",data_files={"train":ALGERIAN_URL},split="train",streaming=True)
        for row in rows:
            item=pair({**row,"language_code":"arq"}, "Aya Collection Algerian Arabic")
            if item and len(buckets["arq"])<cap and item["instruction"].casefold() not in seen["arq"]:
                seen["arq"].add(item["instruction"].casefold()); buckets["arq"].append(item)
    except Exception as exc: print("Algerian supplemental source unavailable:",type(exc).__name__,str(exc)[:180])
    examples=[]
    # Round-robin across language buckets so early/high-resource languages do not dominate.
    codes=sorted(buckets, key=lambda c:(c not in PRIORITY_CODES,c))
    cursor=0
    while len(examples)<args.max_examples and any(buckets[c] for c in codes):
        code=codes[cursor%len(codes)]; cursor+=1
        if buckets[code]: examples.append(buckets[code].pop())
    try:
        smol=load_dataset(SMOL,SMOL_CONFIG,split="train",streaming=True)
        extra=list(conversation_pairs(smol,min(2000,args.max_examples//10)))
        examples.extend(extra)
    except Exception as exc: print("SmolKalam unavailable:",type(exc).__name__,str(exc)[:180])
    # Deduplicate prompt/answer pairs and write a streaming-friendly JSONL file.
    unique=[]; keys=set()
    for item in examples:
        key=(item.get("prompt") or item["instruction"]).casefold()
        if key not in keys: keys.add(key); unique.append(item)
    if len(unique)<100: raise RuntimeError("Insufficient multilingual SFT data: "+str(len(unique)))
    out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8") as f:
        for item in unique: f.write(json.dumps(item,ensure_ascii=False)+"\n")
    counts=Counter(x["language_code"] for x in unique)
    report={"status":"prepared","dataset":AYA,"supplemental_sources":["Aya Collection Algerian Arabic",SMOL+"/"+SMOL_CONFIG],"examples":len(unique),"language_count":len(counts),"language_counts":dict(sorted(counts.items())),"priority_codes_present":sorted(PRIORITY_CODES & set(counts)),"output":str(out),"balancing":"round-robin across discovered Aya language codes, capped per language","note":"Coverage depends on the actual language codes and examples exposed by the source dataset; this is not proof of fluency in every world language."}
    out.with_name("ploto_multilingual_sft_data_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
