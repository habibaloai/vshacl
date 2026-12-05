from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from urllib.request import url2pathname

if TYPE_CHECKING:
    from PIL.Image import Image as PILImage


class ImageLoadError(RuntimeError):
    """The supplied image IRI could not be loaded."""


def load_image(image_iri: str) -> "PILImage":
    """Load an image from a local file IRI and return it as a decoded RGB image."""
    try:
        iri = urlsplit(image_iri)
    except ValueError as error:
        raise ImageLoadError(f"Invalid image IRI {image_iri!r}: {error}") from error

    if iri.scheme != "file":
        raise ImageLoadError(f"Expected a local file: image IRI, got {image_iri!r}.")
    if iri.netloc.lower() not in ("", "localhost"):
        raise ImageLoadError(f"Image IRI must refer to the local machine: {image_iri!r}.")
    if "?" in image_iri or "#" in image_iri:
        raise ImageLoadError(f"Image IRI cannot contain a query or fragment: {image_iri!r}.")

    if not iri.path.startswith("/") or iri.path.startswith("//"):
        raise ImageLoadError(f"Image IRI must identify an absolute local path: {image_iri!r}.")

    try:
        local_path = url2pathname(iri.path)
    except (OSError, ValueError) as error:
        raise ImageLoadError(f"Invalid file path in image IRI {image_iri!r}: {error}") from error

    path = Path(local_path)
    if not path.is_absolute() or local_path.startswith("//") or path.drive.startswith("\\\\"):
        raise ImageLoadError(f"Image IRI must identify an absolute local path: {image_iri!r}.")

    from PIL import Image  # Pillow is optional for ordinary SHACL validation.

    try:
        with path.open("rb") as source, Image.open(source) as image:
            return image.convert("RGB")
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as error:
        raise ImageLoadError(f"Could not load image {image_iri!r}: {error}") from error
