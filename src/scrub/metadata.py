"""Strip EXIF/GPS and other embedded metadata from images."""

from __future__ import annotations

from PIL import Image
from PIL.ExifTags import GPSTAGS, TAGS

# Pillow .info keys that are metadata rather than pixel/encoding essentials.
# Keys NOT listed here (e.g. "transparency", "gamma", "dpi") affect rendering
# and are preserved.
_METADATA_INFO_KEYS = {
    "exif",
    "icc_profile",
    "comment",
    "comments",
    "xmp",
    "XML:com.adobe.xmp",
    "photoshop",
    "Description",
    "Author",
    "Copyright",
    "Software",
    "Title",
}


def list_metadata_fields(image: Image.Image) -> list[str]:
    """Human-readable names of every metadata field present on the image."""
    fields: list[str] = []

    exif = image.getexif()
    for tag_id, _value in exif.items():
        fields.append(f"EXIF:{TAGS.get(tag_id, hex(tag_id))}")
    # GPS data lives in a sub-IFD that getexif() does not iterate by default.
    gps_ifd = exif.get_ifd(0x8825)
    for tag_id, _value in gps_ifd.items():
        fields.append(f"GPS:{GPSTAGS.get(tag_id, hex(tag_id))}")

    for key in image.info:
        if key == "exif":
            continue  # already itemized above
        if key in _METADATA_INFO_KEYS:
            fields.append(f"{image.format or 'INFO'}:{key}")

    # PNG textual chunks (tEXt/iTXt) land directly in .info under their own
    # keyword; report any string-valued key we did not classify.
    if image.format == "PNG":
        for key, value in image.info.items():
            if key not in _METADATA_INFO_KEYS and isinstance(value, str):
                fields.append(f"PNG:{key}")

    return fields


def strip_metadata(image: Image.Image) -> Image.Image:
    """Return a copy of the image with only pixel data. No EXIF, GPS, ICC,
    XMP, or textual chunks survive.

    Rebuilding from raw pixels (rather than deleting known fields) guarantees
    nothing unrecognized slips through.
    """
    clean = Image.frombytes(image.mode, image.size, image.tobytes())
    if image.palette is not None:
        clean.putpalette(image.palette)
    return clean
