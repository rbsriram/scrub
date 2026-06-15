import threading
import urllib.request
from http.server import HTTPServer

from conftest import requires_model, requires_tesseract
from PIL import Image

from scrub import ui


def test_parse_multipart_files_and_fields():
    boundary = b"BOUND"
    body = (
        b'--BOUND\r\nContent-Disposition: form-data; name="files"; '
        b'filename="a.png"\r\nContent-Type: image/png\r\n\r\nRAWBYTES\r\n'
        b'--BOUND\r\nContent-Disposition: form-data; name="cat"\r\n\r\nname\r\n'
        b"--BOUND--\r\n"
    )
    fields, files = ui._parse_multipart(body, boundary)
    assert files == [("a.png", b"RAWBYTES")]
    assert fields["cat"] == ["name"]


def test_page_has_drop_zone_and_categories():
    page = ui._page()
    assert "Drop files here" in page
    assert page.count('name="cat"') == len(ui.CATEGORIES)


def test_page_lists_outputs_with_download_links():
    page = ui._page("", ["doc_safe.pdf"])
    assert "/download/doc_safe.pdf" in page
    assert "Redacted 1 file" in page


def test_server_serves_page():
    server = HTTPServer(("127.0.0.1", 0), ui._Handler)
    thread = threading.Thread(target=server.handle_request)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/"
        body = urllib.request.urlopen(url, timeout=5).read().decode()
    finally:
        thread.join(timeout=5)
        server.server_close()
    assert "Drop in images or PDFs" in body


@requires_tesseract
@requires_model
def test_scrub_files_produces_downloadable_output(tmp_path):
    from conftest import PII_LINES, render_text_image

    buf = tmp_path / "sample.png"
    render_text_image(PII_LINES).save(buf)
    outputs, _err = ui._scrub_files([("sample.png", buf.read_bytes())], set())
    assert outputs == ["sample_safe.png"]
    out_file = ui._OUT / "sample_safe.png"
    assert out_file.is_file()
    assert Image.open(out_file).size[0] > 0
    out_file.unlink()
