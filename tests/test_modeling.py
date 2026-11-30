"""
Tests for collation. These exist because of a bug that produced no error,
no warning, and a completely plausible loss curve.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.modeling import (assert_positions_are_correct, mask_prompt_labels,  # noqa: E402
                          padded_batch)


def test_loss_is_masked_to_the_target_only():
    ids, labels = mask_prompt_labels([10, 11, 12], [20, 21])
    assert ids == [10, 11, 12, 20, 21]
    assert labels == [-100, -100, -100, 20, 21]
    assert sum(x != -100 for x in labels) == 2


def test_right_padding_keeps_real_tokens_at_position_zero():
    """
    The regression test for the padding bug. With right padding every
    sequence starts at index 0, so a model computing position_ids =
    arange(len) assigns correct rotary positions to every real token.
    """
    b = padded_batch([[1, 2, 3], [4, 5]], [[1, 2, 3], [4, 5]], pad_id=0)
    assert b["input_ids"].tolist() == [[1, 2, 3], [4, 5, 0]]
    assert b["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert b["labels"].tolist() == [[1, 2, 3], [4, 5, -100]]
    assert_positions_are_correct(b)          # must not raise


def test_left_padding_is_rejected_for_training():
    """
    Left padding shifts real tokens by a per-example offset. The model sees
    wrong positions during training while generate() computes them correctly
    from the mask, so the two disagree - and nothing reports it.
    """
    b = padded_batch([[1, 2, 3], [4, 5]], [[1, 2, 3], [4, 5]],
                     pad_id=0, side="left")
    assert b["input_ids"].tolist() == [[1, 2, 3], [0, 4, 5]]
    with pytest.raises(AssertionError, match="left padding detected"):
        assert_positions_are_correct(b)


def test_padding_mask_and_labels_stay_aligned():
    seqs = [[1, 2, 3, 4], [5], [6, 7]]
    labs = [[-100, -100, 3, 4], [-100], [-100, 7]]
    for side in ("right", "left"):
        b = padded_batch(seqs, labs, pad_id=99, side=side)
        ids, att, lab = (b[k].tolist() for k in
                         ("input_ids", "attention_mask", "labels"))
        for i in range(len(seqs)):
            # a padded slot must be masked out AND ignored by the loss
            for j in range(len(ids[i])):
                if att[i][j] == 0:
                    assert ids[i][j] == 99 and lab[i][j] == -100
            assert sum(att[i]) == len(seqs[i])


def test_padding_side_is_validated():
    with pytest.raises(ValueError):
        padded_batch([[1]], [[1]], pad_id=0, side="middle")
