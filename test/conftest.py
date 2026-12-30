import pytest


@pytest.fixture
def configs():
    """Build eight distinct configurations from the SGEMM dataset."""
    base = dict(MWG=16, NWG=16, KWG=16, MDIMC=8, NDIMC=8,
                MDIMA=8, NDIMB=8, KWI=2, VWM=1, VWN=1, STRM=0)
    return [
        dict(base, STRN=strn, SA=sa, SB=sb)
        for strn in (0, 1)
        for sa in (0, 1)
        for sb in (0, 1)
    ]
