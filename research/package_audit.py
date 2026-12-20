"""Record local provenance and privacy flags without exposing matched text."""
import hashlib,json,platform
from pathlib import Path
import pandas as pd

def main():
    out=Path('metadata');out.mkdir(exist_ok=True)
    data=Path('data/episodes_kr.csv.gz');df=pd.read_csv(data)
    text=df.special_mark.fillna('')
    privacy={'rows':len(df),'free_text_nonempty':int(text.ne('').sum()),
             'phone_pattern_flagged_rows':int(text.str.contains(r'(?<!\d)0\d{1,2}[- .]?\d{3,4}[- .]?\d{4}(?!\d)',regex=True).sum()),
             'email_pattern_flagged_rows':int(text.str.contains(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',regex=True).sum()),
             'interpretation':'Screening flags only. No matched text is published. Full privacy review and redaction remain required.'}
    (out/'privacy_screen.json').write_text(json.dumps(privacy,ensure_ascii=False,indent=2))
    pd.DataFrame({'field':df.columns,'missing':df.isna().sum().values,'missing_fraction':df.isna().mean().values}).to_csv(out/'missingness.csv',index=False)
    files=[data,*sorted(Path('research').glob('*.py')),*sorted(Path('tests/research').glob('*.py')),Path('requirements-research.txt')]
    files.extend(Path(p) for p in ['src/features_kr.py','src/models.py','src/prepare_kr.py',
                                  'tests/check_cox.py','web/model.js','web/app.js','web/data/model.json'])
    for folder in ['results/benchmark_v2','results/benchmark_v2_late','results/benchmark_v2_unseen']:
        files.extend(p for p in Path(folder).glob('*') if p.is_file())
    manifest={'schema':'gyeot-provenance-v1','created_date':'2026-12-20','dataset_version':'existing-proxy-v1',
        'protocol_version':'2.0-proxy','python':platform.python_version(),
        'source_url':'https://www.data.go.kr/data/15098931/openapi.do',
        'source_license_observed':'Official portal: 이용허락범위 제한 없음, checked 2026-12-20; third-party media rights not verified',
        'release_status':'Research prototype; not a certified prospective dataset or submission-ready release',
        'files':{str(p):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files}}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(privacy);print('Provenance files:',len(files))

if __name__=='__main__':main()
