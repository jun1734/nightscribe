"""근무 시간에 계속 켜 두고, 내 목소리가 들리는 대화만 저장하는 녹음기예요."""

import os
from pathlib import Path

SAMPLE_RATE = 16000

# iCloud가 동기화하는 데스크탑·문서 폴더와 공개 저장소를 모두 피한 자리예요.
HOME = Path(os.environ.get("NIGHTSCRIBE_HOME") or Path.home() / "Nightscribe")
RECORDINGS = HOME / "recordings"
