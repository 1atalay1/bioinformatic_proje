import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(scope="session")
def li():
    from grnfm.data import datasets as D
    return D.build_boolode("LI", 0, 400)


@pytest.fixture(scope="session")
def hsc():
    from grnfm.data import datasets as D
    return D.build_boolode("HSC", 0, 300)
