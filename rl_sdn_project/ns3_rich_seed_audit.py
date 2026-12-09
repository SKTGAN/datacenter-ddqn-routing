"""Inventory pre-existing experiment seed metadata before the rich protocol."""
import json
from pathlib import Path


KEYS={'seed','trace_seed','simulation_seed','training_trace_seeds','validation_trace_seeds',
      'test_trace_seeds','validation_seeds','test_seeds','traffic_seeds','test_seed'}


def scan(value,path=''):
    hits=[]
    if isinstance(value,dict):
        for key,item in value.items():
            keypath=f'{path}.{key}' if path else key
            if key in KEYS:
                values=item if isinstance(item,list) else [item]
                found=sorted({entry for entry in values if isinstance(entry,int) and not isinstance(entry,bool) and 9000<=entry<13000})
                if found:hits.append(dict(key=keypath,seeds=found))
            if isinstance(item,(dict,list)):hits+=scan(item,keypath)
    elif isinstance(value,list):
        for index,item in enumerate(value):
            if isinstance(item,(dict,list)):hits+=scan(item,f'{path}[{index}]')
    return hits


def main():
    root=Path(__file__).resolve().parent/'results'
    output=root/'ns3_rich_preflight'
    output.mkdir(exist_ok=True)
    matches=[];checked=0;errors=[]
    paths=sorted(set(root.rglob('protocol.json'))|set(root.rglob('summary.json')))
    for path in paths:
        if 'ns3_rich' in str(path):continue
        try:value=json.loads(path.read_text(encoding='utf-8'))
        except Exception as error:
            errors.append(dict(path=str(path.relative_to(root)),error=str(error)))
            continue
        checked+=1
        hits=scan(value)
        if hits:matches.append(dict(path=str(path.relative_to(root)),
            apparent_domain='ns3_packet' if any(word in str(path).lower() for word in ['ns3','prolet']) else 'other_domain',hits=hits))
    result=dict(scope='Existing protocol.json and summary.json metadata; rich preflight/run directories excluded. Detects recorded generator seeds 9000..12999, not numerical payload/port fields.',
        files_checked=checked,parse_errors=errors,matches=matches,
        same_packet_domain_matches=[row for row in matches if row['apparent_domain']=='ns3_packet'])
    (output/'seed_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
