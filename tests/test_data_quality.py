from PIL import Image

from src.data.quality import (
    check_coordinates,
    check_image_file,
    check_text_post,
    find_exact_duplicates,
)


def test_check_image_file_valid(tmp_path):
    p = tmp_path / "good.jpg"
    Image.new("RGB", (10, 10), color=(255, 0, 0)).save(p)
    result = check_image_file(p)
    assert result["corrupted"] is False
    assert result["width"] == 10 and result["height"] == 10


def test_check_image_file_corrupted(tmp_path):
    p = tmp_path / "bad.jpg"
    p.write_bytes(b"not actually a jpeg file")
    result = check_image_file(p)
    assert result["corrupted"] is True


def test_find_exact_duplicates(tmp_path):
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    c = tmp_path / "c.jpg"
    Image.new("RGB", (10, 10), color=(1, 2, 3)).save(a)
    Image.new("RGB", (10, 10), color=(1, 2, 3)).save(b)  # identical bytes to a
    Image.new("RGB", (10, 10), color=(9, 9, 9)).save(c)
    dups = find_exact_duplicates([a, b, c])
    assert len(dups) == 1
    members = list(dups.values())[0]
    assert len(members) == 2


def test_find_exact_duplicates_none(tmp_path):
    a = tmp_path / "a.jpg"
    b = tmp_path / "b.jpg"
    Image.new("RGB", (10, 10), color=(1, 2, 3)).save(a)
    Image.new("RGB", (10, 10), color=(9, 9, 9)).save(b)
    assert find_exact_duplicates([a, b]) == {}


def test_check_text_post_empty():
    r = check_text_post("   ")
    assert r["valid"] is False and "empty" in r["issues"]


def test_check_text_post_too_short():
    r = check_text_post("hi", min_length=3)
    assert r["valid"] is False and "too_short" in r["issues"]


def test_check_text_post_valid():
    r = check_text_post("this is a real post")
    assert r["valid"] is True


def test_check_coordinates_missing():
    r = check_coordinates(None, None)
    assert r["valid"] is False and "missing" in r["issues"]


def test_check_coordinates_out_of_range():
    r = check_coordinates(999, 0)
    assert r["valid"] is False and "invalid_latitude" in r["issues"]


def test_check_coordinates_null_island():
    r = check_coordinates(0, 0)
    assert r["valid"] is False and "null_island" in r["issues"]


def test_check_coordinates_valid():
    r = check_coordinates(35.19, -111.65)
    assert r["valid"] is True
