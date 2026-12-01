import io
import math

import pytest

from scripts.dataset import RESERVED_ROOMS, make_folds, read_labels, speech_targets


def test_single_speaker_supports_other_sounds_and_excludes_ambiguous_bearings():
    labels = b"0,9,0,0,0,110\n1,0,1,45,2,80\n1,9,0,-15,0,94\n2,1,1,7,0,80\n2,1,2,9,0,86\n"
    assert speech_targets(io.BytesIO(labels)) == {1: (1, math.pi / 4)}
    # Frames 0 and 1 also hold a non-speech event; frame 2 holds two talkers only.
    assert read_labels(io.BytesIO(labels)) == ({1: (1, math.pi / 4)}, {0, 1})


def records():
    return [{"recording": f"{room}_{i}", "room": room, "site": "tau", "audio_member": "a",
             "video_member": "v", "label_member": "l", "n_single_speech_frames": 20}
            for room in ("room4", "room6", "room9", *RESERVED_ROOMS) for i in range(5)]


def test_outer_rooms_and_inner_recordings_are_disjoint_and_order_independent():
    rows = records()
    rows[0]["n_single_speech_frames"] = 0
    cfg = {"stage": "formal", "split_seed": 11}
    folds = make_folds(rows, cfg)
    assert folds == make_folds(list(reversed(rows)), cfg)
    assert set(folds) == {"room4", "room6", "room9"}
    for room, fold in folds.items():
        all_ids = sum(fold.values(), [])
        assert len(set(all_ids)) == len(all_ids)
        assert "room4_0" not in all_ids
        assert all(r.split("_")[0] == room for r in fold["test"])
        assert all(not r.startswith(room + "_") for part in ("train", "val", "cal") for r in fold[part])


def test_dev_rehearsal_rotates_only_the_reserved_rooms():
    rows = records()
    dev = make_folds(rows, {"stage": "dev", "split_seed": 11})
    formal = make_folds(rows, {"stage": "formal", "split_seed": 11})
    assert set(dev) == set(RESERVED_ROOMS)
    used = {rec.split("_")[0] for fold in dev.values() for part in fold.values() for rec in part}
    assert used == set(RESERVED_ROOMS)
    assert not used & {rec.split("_")[0] for fold in formal.values() for part in fold.values() for rec in part}
    for room, fold in dev.items():
        assert {r.split("_")[0] for r in fold["test"]} == {room}
        assert {r.split("_")[0] for r in fold["train"]} == set(RESERVED_ROOMS) - {room}
        assert len(fold["val"]) == len(fold["cal"]) == 2


def test_refuse_duplicate_original_recording_in_pilot():
    cfg = {"stage": "pilot", "pilot_room": "room15", "pilot_split": {
        "train": ["room2_1", "room8_1"], "val": ["room2_1", "room8_2"],
        "cal": ["room2_2", "room8_3"], "test": ["room15_1"]}}
    with pytest.raises(ValueError, match="Repeated"):
        make_folds(records(), cfg)
