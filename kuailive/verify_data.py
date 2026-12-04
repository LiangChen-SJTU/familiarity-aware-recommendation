import hashlib,json
from pathlib import Path
def verify_arrays(folder,part):
    expected=json.loads((Path(__file__).parent/'input_arrays.json').read_text())[part]
    for name,digest in expected.items():
        with (Path(folder)/name).open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==digest, name
