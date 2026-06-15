"""Guard test: a full scrub run must work with socket creation disabled.

Runs in a subprocess so the network ban is in place before any library
(spaCy, Presidio, Tesseract) is even imported, proving the whole pipeline,
including model loading, makes no network calls.
"""

import subprocess
import sys
from pathlib import Path

from conftest import PII_LINES, make_exif, render_text_image, requires_model, requires_tesseract

pytestmark = [requires_tesseract, requires_model]

GUARD_SCRIPT = """
import socket

class NetworkBanned(Exception):
    pass

# Stays a class so `import ssl` (class SSLSocket(socket)) keeps working,
# but any attempt to actually create a socket raises.
class GuardedSocket(socket.socket):
    def __init__(self, *args, **kwargs):
        raise NetworkBanned("network egress attempted: socket created")

def _banned(*args, **kwargs):
    raise NetworkBanned("network egress attempted")

socket.socket = GuardedSocket
socket.create_connection = _banned
socket.getaddrinfo = _banned

import sys
from scrub.cli import main

sys.exit(main([sys.argv[1]]))
"""


def test_full_pipeline_with_sockets_disabled(tmp_path: Path):
    image_path = tmp_path / "pii.jpg"
    render_text_image(PII_LINES).save(image_path, exif=make_exif())

    proc = subprocess.run(
        [sys.executable, "-c", GUARD_SCRIPT, str(image_path)],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    assert "NetworkBanned" not in proc.stderr
    assert "EMAIL_ADDRESS" in proc.stdout
    assert (tmp_path / "pii_safe.jpg").exists()
