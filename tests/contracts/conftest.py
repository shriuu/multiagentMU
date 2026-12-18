import pytest

from app.contracts import Transcript

SAMPLE = """\
[0] counsellor: Hello, thanks for calling about the MBA programme.
[1] parent: Fees kitni hai? Hum ghar pe puchna padega.
[2] student: Mera budget 15 lakh hai, fees zyada nahi honi chahiye.
[3] counsellor: We have loan options. {unclear}
[4] student: I want to start next intake.
"""


@pytest.fixture
def transcript() -> Transcript:
    return Transcript.from_text("call_001", SAMPLE)
