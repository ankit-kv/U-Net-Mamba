import pandas as pd
import pytest

from unet_mamba.data import parse_mgd_filename, validate_patient_independence


def test_filename_parser():
    result = parse_mgd_filename("DMI_OD_LOWER_REFLECTED_IR_00000001.png")
    assert result == {"eye": "OD", "eyelid": "LOWER", "patient_id": "00000001"}


def test_filename_parser_with_image_index():
    result = parse_mgd_filename("DMI_OS_LOWER_REFLECTED_IR_00000002_001.JPG")
    assert result == {
        "eye": "OS",
        "eyelid": "LOWER",
        "patient_id": "00000002",
        "image_index": "001",
    }


def test_patient_overlap_is_rejected():
    frame = pd.DataFrame({"patient_id": ["1", "1"], "split": ["train", "test"]})
    with pytest.raises(ValueError, match="leakage"):
        validate_patient_independence(frame)


def test_patient_independent_split_is_accepted():
    frame = pd.DataFrame({"patient_id": ["1", "2", "3"], "split": ["train", "val", "test"]})
    validate_patient_independence(frame)

