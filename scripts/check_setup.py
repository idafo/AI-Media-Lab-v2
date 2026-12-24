import shutil, tomllib, json
from pathlib import Path
r=Path(__file__).resolve().parents[1]
c=tomllib.loads((r/'.codex/config.toml').read_text(encoding='utf-8'))
roles={k:v for k,v in c['agents'].items() if isinstance(v,dict)}
for k,v in roles.items():
    assert tomllib.loads((r/'.codex'/v['config_file']).read_text(encoding='utf-8'))['developer_instructions']
print('TOML OK:',len(roles),'roles')
print('Index:',len(json.loads((r/'knowledge/index.json').read_text())['entries']))
for name in ['ffmpeg','ffprobe','blender','node','npm','git']:
    print(name,shutil.which(name) or 'NOT FOUND on PATH')
