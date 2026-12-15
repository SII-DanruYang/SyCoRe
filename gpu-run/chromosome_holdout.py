"""Hold out physical rice chromosomes when predicting paired duplicate retention in grasses."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

SCHEMA='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
PATTERNS=(re.compile(r'LOC_Os(\d{2})g\d+(?:\.\d+)?$'),re.compile(r'Pl(\d{2})g\d+(?:\.\d+)?$'))


def observed_pillars(path):
    with ZipFile(path) as f:
        strings=[''.join(x.itertext()) for x in ET.fromstring(f.read('xl/sharedStrings.xml'))]
        with f.open('xl/worksheets/sheet1.xml') as stream:
            for _, row in ET.iterparse(stream, events=('end',)):
                if row.tag != SCHEMA+'row':
                    continue
                number=int(row.get('r'))
                if number>2:
                    first=['']*8
                    for cell in row:
                        col=cell.get('r','').rstrip('0123456789')
                        if len(col)!=1 or col > 'H':
                            continue
                        value=cell.findtext(SCHEMA+'v','')
                        first[ord(col)-65]=strings[int(value)] if cell.get('t')=='s' else value
                    assert all(v and (v=='NONE' or v[-1].isdigit()) for v in first), number
                    yield tuple(tuple(g for g in first[j:j+2] if g!='NONE') for j in range(0,8,2))
                row.clear()


def chromosome(gene, pattern):
    match=pattern.fullmatch(gene)
    return int(match[1]) if match else None


def matrix(records, anchor, target):
    included=[]
    for genes in records:
        locations={chromosome(g,PATTERNS[anchor]) for g in genes[anchor]}
        if not locations or None in locations:
            continue
        truth=int(len(genes[target])==2)
        features=tuple(len(genes[i]) for i in range(4) if i!=target)
        included.append((min(locations),locations,features,truth))
    return included


def score(train, tests):
    baseline=(sum(row[-1] for row in train)+1)/(len(train)+2)
    cell=defaultdict(list)
    for row in train:
        cell[row[2]].append(row[-1])
    y=np.asarray([row[-1] for row in tests],dtype=float)
    predict=[]
    for row in tests:
        train_labels=cell[row[2]]
        predict.append((sum(train_labels)+4*baseline)/(len(train_labels)+4))
    pred=np.asarray(predict)
    return dict(pillars=len(y),retained=int(y.sum()),training_pillars=len(train),
                baseline_probability=baseline,brier=float(np.mean((y-pred)**2)),
                baseline_brier=float(np.mean((y-baseline)**2)))


def holdout(records, anchor, target):
    eligible=matrix(records,anchor,target)
    runs=[]
    for chrom in sorted({r[0] for r in eligible}):
        training=[row for row in eligible if chrom not in row[1]]
        test=[row for row in eligible if row[0]==chrom]
        assert all(chrom not in row[1] for row in training)
        runs.append(dict(chromosome=chrom,**score(training,test)))
    n=sum(row['pillars'] for row in runs)
    return dict(anchored_pillars=n,duplicates=sum(row['retained'] for row in runs),
                brier=sum(r['brier']*r['pillars'] for r in runs)/n,
                baseline_brier=sum(r['baseline_brier']*r['pillars'] for r in runs)/n,chromosomes=runs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workbook',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    data=list(observed_pillars(args.workbook))
    assert len(data)==4843
    results={'source_sha256':sha256(args.workbook.read_bytes()).hexdigest(),'pillars':len(data),
             'model':'smoothed cross-species copy-count cells, 4 prior pseudo-observations',
             'holdout':'one anchored physical chromosome out of all fit rows; pair anchors use lower ID',
             'spicata_heldout_rice':holdout(data,0,3), 'pharus_heldout_rice':holdout(data,0,1),
             'spicata_heldout_pharus':holdout(data,1,3)}
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    print({key: {k:v for k,v in results[key].items() if k!='chromosomes'}
           for key in ('spicata_heldout_rice','pharus_heldout_rice','spicata_heldout_pharus')})


if __name__=='__main__':
    main()
