"""Download a bounded Nectar subset from Hugging Face's dataset-viewer API."""
import argparse
import hashlib
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from .common import ROOT


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--train-size',type=int,default=512)
    parser.add_argument('--test-size',type=int,default=64)
    parser.add_argument('--output',type=Path,default=ROOT/'training_data/nectar_subset.json')
    args=parser.parse_args()
    records=[]; seen=set(); offset=0
    while len(records)<args.train_size+args.test_size:
        query=urllib.parse.urlencode({'dataset':'berkeley-nest/Nectar','config':'default','split':'train',
                                     'offset':offset,'length':100})
        url='https://datasets-server.huggingface.co/rows?'+query
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url,timeout=90) as response: payload=json.load(response)
                break
            except Exception:
                if attempt==3: raise
                time.sleep(2)
        if not payload['rows']: raise RuntimeError('Dataset exhausted')
        for entry in payload['rows']:
            row=entry['row']
            if row.get('turns')!=1 or not row.get('good_natured',True): continue
            match=re.fullmatch(r'\s*Human:\s*(.*?)\s*Assistant:\s*',row['prompt'],re.S)
            if not match: continue
            question=match.group(1).strip()
            if not 10<=len(question)<=350 or question in seen: continue
            answer=min(row['answers'],key=lambda x:x['rank'])['answer'].strip()
            if not answer: continue
            seen.add(question)
            records.append({'question':question,'answer':answer,'row_idx':entry['row_idx']})
        offset+=100
        print(f'Collected {len(records)} eligible examples from {offset} rows',flush=True)
    random.Random(42).shuffle(records)
    records=records[:args.train_size+args.test_size]
    payload={'source':'berkeley-nest/Nectar','source_endpoint':'https://datasets-server.huggingface.co/rows',
             'seed':42,'rows_scanned':offset,'selection':'single-turn, good_natured, prompt 10-350 characters; lowest-rank answer',
             'train':records[:args.train_size],'test':records[args.train_size:]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2))
    print('Saved',args.output,'SHA256',hashlib.sha256(args.output.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__': main()
