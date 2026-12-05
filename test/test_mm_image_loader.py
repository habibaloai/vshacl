import pytest

from pyshacl.constraints.multimodal.image_loader import ImageLoadError, load_image


@pytest.fixture
def pillow():
    return pytest.importorskip("PIL.Image")


@pytest.mark.parametrize("use_localhost", [False, True])
def test_load_image_returns_decoded_rgb(tmp_path, pillow, use_localhost):
    path = tmp_path / "Brücke #1.png"
    with pillow.new("RGBA", (2, 3), (10, 20, 30, 128)) as source:
        source.save(path)
    image_iri = path.as_uri()
    if use_localhost:
        image_iri = image_iri.replace("file://", "file://localhost", 1)

    with load_image(image_iri) as result:
        path.unlink()
        assert result.mode == "RGB"
        assert result.size == (2, 3)
        assert result.getpixel((1, 2)) == (10, 20, 30)


def test_load_image_rejects_missing_file(tmp_path, pillow):
    image_iri = (tmp_path / "missing.png").as_uri()

    with pytest.raises(ImageLoadError, match="Could not load image") as error:
        load_image(image_iri)

    assert image_iri in str(error.value)
    assert isinstance(error.value.__cause__, FileNotFoundError)


def test_load_image_rejects_corrupt_file(tmp_path, pillow):
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"this is not an image")

    with pytest.raises(ImageLoadError, match="Could not load image"):
        load_image(path.as_uri())


def test_load_image_rejects_truncated_pixels(tmp_path, pillow):
    path = tmp_path / "truncated.jpg"
    with pillow.new("RGB", (10, 10)) as image:
        image.save(path)
    path.write_bytes(path.read_bytes()[:-2])

    # Pillow can identify the file before it notices the missing bytes.
    with pillow.open(path) as image:
        assert image.size == (10, 10)
    with pytest.raises(ImageLoadError, match="Could not load image"):
        load_image(path.as_uri())


@pytest.mark.parametrize(
    ("image_iri", "message"),
    [
        ("https://example.org/bridge.jpg", "Expected a local file: image IRI"),
        ("bridge.jpg", "Expected a local file: image IRI"),
        ("file://other-host/bridge.jpg", "must refer to the local machine"),
        ("file:////other-host/share/bridge.jpg", "must identify an absolute local path"),
        ("file:///%2Fother-host/share/bridge.jpg", "must identify an absolute local path"),
        ("file:bridge.jpg", "must identify an absolute local path"),
        ("file://", "must identify an absolute local path"),
        ("file:///bridge.jpg?size=large", "cannot contain a query or fragment"),
        ("file:///bridge.jpg#preview", "cannot contain a query or fragment"),
        ("file://[invalid/bridge.jpg", "Invalid image IRI"),
    ],
)
def test_load_image_rejects_unsupported_or_malformed_iris(image_iri, message):
    with pytest.raises(ImageLoadError, match=message):
        load_image(image_iri)
