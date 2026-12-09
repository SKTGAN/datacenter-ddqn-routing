"""Replay actual successful actuation timestamps against logged history inputs."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    checked=post_move=simultaneous_skipped=successful=0
    max_error=0.
    for path in args.directory.rglob('decisions.jsonl'):
        if path.parent.name!='joint_ddqn':continue
        acts=[json.loads(line) for line in (path.parent/'actuations.jsonl').read_text().splitlines() if line]
        done=[row for row in acts if row['applied']]
        successful+=len(done)
        for line in path.read_text().splitlines():
            row=json.loads(line)
            if row['pending']:assert not row['candidates']
            for candidate in row['candidates']:
                if candidate['action'] is None:continue
                fid=candidate['action'][0]
                if any(event['fid']==fid and event['time_ns']==row['time_ns'] for event in done):
                    simultaneous_skipped+=1
                    continue
                earlier=[event['time_ns'] for event in done if event['fid']==fid and event['time_ns']<row['time_ns']]
                elapsed=(row['time_ns']-max(earlier))/1e6 if earlier else 30.
                expected=min(1.,elapsed/30.)
                error=abs(candidate['features'][20]-expected)
                max_error=max(max_error,error)
                assert error<1e-10,(path,row['time_ns'],fid,error)
                if earlier:
                    post_move+=1
                    assert elapsed>=3.-1e-9,(path,row['time_ns'],fid,elapsed)
                checked+=1
    result=dict(passed=True,checked_candidate_histories=checked,
        candidates_after_successful_move=post_move,successful_actuations=successful,
        simultaneous_application_observation_skipped=simultaneous_skipped,max_abs_feature_error=max_error,
        scope='Feature20 must use actual successful apply time; pending has no voluntary menu; >=3ms actual-apply cooldown. Same-timestamp event order deliberately excluded.')
    (args.directory/'actuation_age_check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
