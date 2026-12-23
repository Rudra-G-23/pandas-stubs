from __future__ import annotations

from typing import assert_type

import numpy as np
import pandas as pd
import pytest

from tests import (
    TYPE_CHECKING_INVALID_USAGE,
    check,
)
from tests._typing import np_ndarray_bool
from tests._typing import np_1darray_bool


@pytest.fixture
def left() -> pd.Index[int]:
    """Left operand"""
    lo = pd.Index([1, 2, 3])
    return check(assert_type(lo, "pd.Index[int]"), pd.Index, np.integer)


def test_relops_py_scalar(left: pd.Index[int]) -> None:
    # GH 265
    scalar = 2

    check(assert_type(left < scalar, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= scalar, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > scalar, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= scalar, np_1darray_bool), np_1darray_bool)

    check(assert_type(scalar < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(scalar <= left, np_1darray_bool), np_1darray_bool)
    check(assert_type(scalar > left, np_1darray_bool), np_1darray_bool)
    check(assert_type(scalar >= left, np_1darray_bool), np_1darray_bool)


def test_relops_pd_index(left: pd.Index[int]) -> None:
    other = left.copy()

    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)


def test_relops_list_int(left: pd.Index[int]) -> None:
    other = [2, 2, 2]
    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(other < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other <= left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other > left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other >= left, np_1darray_bool), np_1darray_bool)


def test_relops_list_float(left: pd.Index[int]) -> None:
    other = [2.0, 2.0, 2.0]
    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(other < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other <= left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other > left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other >= left, np_1darray_bool), np_1darray_bool)


def test_relops_array_int(left: pd.Index[int]) -> None:
    other = np.array([2, 2, 2], np.int64)
    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(other < left, np_ndarray_bool), np_ndarray_bool)
    check(assert_type(other <= left, np_ndarray_bool), np_ndarray_bool)
    check(assert_type(other > left, np_ndarray_bool), np_ndarray_bool)
    check(assert_type(other >= left, np_ndarray_bool), np_ndarray_bool)


def test_relops_array_float(left: pd.Index[int]) -> None:
    other = np.array([2.0, 2.0, 2.0], np.float64)
    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(other < left, np_ndarray_bool), np_ndarray_bool)
    check(assert_type(other <= left, np_ndarray_bool), np_ndarray_bool)
    check(assert_type(other > left, np_ndarray_bool), np_ndarray_bool)
    check(assert_type(other >= left, np_ndarray_bool), np_ndarray_bool)


def test_relops_float_scalar(left: pd.Index[int]) -> None:
    other = 2.5
    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(other < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other <= left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other > left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other >= left, np_1darray_bool), np_1darray_bool)


def test_relops_numpy_scalar(left: pd.Index[int]) -> None:
    other = np.int64(2)
    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)


def test_relops_float_index(left: pd.Index[int]) -> None:
    other = pd.Index([2.0, 2.0, 2.0])
    check(assert_type(left < other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left <= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left > other, np_1darray_bool), np_1darray_bool)
    check(assert_type(left >= other, np_1darray_bool), np_1darray_bool)
    check(assert_type(other < left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other <= left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other > left, np_1darray_bool), np_1darray_bool)
    check(assert_type(other >= left, np_1darray_bool), np_1darray_bool)


def test_relops_invalid_str_scalar(left: pd.Index[int]) -> None:
    other = "x"
    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left < other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1 = other < left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _2 = left <= other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _3 = other <= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _4 = left > other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _5 = other > left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _6 = left >= other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _7 = other >= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_relops_invalid_str_list(left: pd.Index[int]) -> None:
    other = ["x", "y", "z"]
    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left < other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1 = other < left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _2 = left <= other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _3 = other <= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _4 = left > other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _5 = other > left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _6 = left >= other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _7 = other >= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]


def test_relops_invalid_str_index(left: pd.Index[int]) -> None:
    other = pd.Index(["x", "y", "z"])
    if TYPE_CHECKING_INVALID_USAGE:
        _0 = left < other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _1 = other < left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _2 = left <= other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _3 = other <= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _4 = left > other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _5 = other > left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _6 = left >= other  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
        _7 = other >= left  # type: ignore[operator] # pyright: ignore[reportOperatorIssue,reportUnknownVariableType] # pyrefly: ignore[unsupported-operation] # ty: ignore[unsupported-operator]
