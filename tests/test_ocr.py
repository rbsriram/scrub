from conftest import render_text_image, requires_cv2, requires_tesseract

from scrub.ocr import _adaptive_threshold, extract_text


@requires_tesseract
def test_extracts_text_with_word_boxes():
    image = render_text_image(["Email: john.smith@example.com"])
    result = extract_text(image)

    assert "john.smith@example.com" in result.text
    assert result.words, "expected at least one word"

    # Char spans must map exactly back into the joined text.
    for word in result.words:
        assert result.text[word.start : word.end] == word.text

    # Boxes must lie inside the image.
    for word in result.words:
        assert 0 <= word.left < image.width
        assert 0 <= word.top < image.height
        assert word.width > 0 and word.height > 0


@requires_tesseract
def test_blank_image_yields_empty_result():
    from PIL import Image

    result = extract_text(Image.new("RGB", (200, 100), "white"))
    assert result.text == ""
    assert result.words == []


@requires_cv2
def test_adaptive_threshold_returns_binary_image():
    from PIL import Image, ImageOps

    gray = ImageOps.grayscale(render_text_image(["Hello World"]))
    out = _adaptive_threshold(gray)
    assert out.size == gray.size
    # Adaptive thresholding yields a (near) two-tone image.
    assert len(set(out.getdata())) <= 4
