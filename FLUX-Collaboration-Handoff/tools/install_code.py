"""Copy the exact archived code into an existing handoff workspace; never overwrite differences."""
import argparse
from pathlib import Path
import shutil


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workspace',type=Path,required=True);args=parser.parse_args()
    bundle=Path(__file__).resolve().parents[1];workspace=args.workspace.resolve();workspace.mkdir(parents=True,exist_ok=True)
    if not (workspace/'batch-20/run-config.json').is_file():
        raise SystemExit('Extract the original FLUX-Replay-60-Handoff.tar.gz into this workspace first (batch-20 is required).')
    mappings=[]
    for path in (bundle/'reproduce/base').rglob('*'):
        if path.is_file():mappings.append((path,workspace/path.relative_to(bundle/'reproduce/base')))
    for folder in ('FLUX-Extension-1','FLUX-Extension-2','FLUX-Extension-3','FLUX-Quality-Kit'):
        for path in (bundle/'reproduce'/folder).rglob('*'):
            if path.is_file():mappings.append((path,workspace/folder/path.relative_to(bundle/'reproduce'/folder)))
    conflicts=[str(target) for source,target in mappings if target.exists() and target.read_bytes()!=source.read_bytes()]
    if conflicts:raise SystemExit('Existing files differ; no files written:\n'+'\n'.join(conflicts))
    for source,target in mappings:
        if not target.exists():target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    print('CODE_READY',workspace,'files',len(mappings))


if __name__=='__main__':main()
