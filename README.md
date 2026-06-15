# scrub

**hand it a document, get it back with your private stuff blacked out.**

scrub takes an image or a PDF, finds what is sensitive (names, addresses, dates
of birth, ID numbers, faces, QR codes), and draws solid black boxes over it. It
runs entirely on your machine. Nothing is uploaded, ever. There is a test in the
suite that runs a full scrub with the network turned off, just to keep me honest.

## Why I built this

We all end up sending copies of our IDs to strangers. A delivery, a landlord, a
sim card, some form. That document has your face, your date of birth, your
address, and a number that unlocks half your identity, and it is about to go out
over WhatsApp or email.

The usual advice is "blur it" or "use some app." Blurring can be reversed, and
most apps upload your passport to who knows where. So I built the thing I
wanted: hand it the document, it works out what is sensitive, blacks it out for
real (solid boxes, never blur), and keeps the file on your machine.

It can only black out what it can read, so it is not magic. But for a clean scan
it gets the name, the date of birth, the number, the address, the photo, and the
QR in one go, and when it cannot read a page it says so instead of giving you a
false sense of safety.

## What it blacks out

- **Names, addresses, and dates of birth.** On IDs it reads the key-value
  layout (Name, D.O.B, Address, S/D/W of) and covers the value next to each.
- **ID numbers, built in:** US (SSN, passport, driver's license, ITIN), India
  (Aadhaar with checksum, PAN), and UAE (Emirates ID). Missing yours? Teach it
  from a couple of examples.
- **Faces and photos**, and **QR codes and barcodes**, including dense ones that
  most readers choke on.
- **Emails, phone numbers, cards, bank and IBAN numbers.**
- **All metadata.** EXIF, GPS, ICC, XMP, the lot, stripped by rebuilding the
  image from raw pixels so nothing unknown sneaks through.

Redaction is destructive on purpose. The black boxes replace the pixels, so the
original text cannot be pulled back out of the saved file.

## Install

Python 3.10 to 3.12.

```sh
pip install "scrub-image[pdf,vision]"
```

scrub leans on two small system tools:

| | OCR (required) | QR reading (for the vision extra) |
| --- | --- | --- |
| macOS | `brew install tesseract` | `brew install zbar` |
| Debian/Ubuntu | `apt-get install tesseract-ocr` | `apt-get install libzbar0` |

And the name model. The small one works out of the box; the large one is far
more accurate and used automatically when present, so grab it:

```sh
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_lg
```

## Use it

The friendly way, a tiny local page where you drop files and download the
redacted copies:

```sh
scrub --ui
```

Or the command line:

```sh
scrub passport.jpg              # -> passport_safe.jpg
scrub ./docs/                   # every image and PDF in a folder
scrub form.pdf                  # a PDF gives back a redacted PDF, all pages
scrub id.jpg --review           # show what it found, confirm before saving
```

The original is never touched. Output lands next to it as `<name>_safe.<ext>`.

### Keep some things visible

By default scrub covers everything it can. Drop a `scrub.config` next to your
files to keep a category visible:

```
name    = on
address = off      # keep addresses
dob     = on
```

Categories: `name`, `address`, `dob`, `id`, `email`, `phone`, `bank`, `face`,
`qr`. The `--ui` has the same switches as checkboxes.

### Teach it a new ID format

```sh
scrub --learn "Membership Number" --examples 12345678,87654321 --context "membership,member no"
```

It learns the shape from your examples. A distinctive format (letters, dashes, a
fixed prefix) matches on its own; a plain run of digits needs a label word so it
does not black out every number on the page.

## What it cannot do (please read)

scrub blacks out what OCR can read, and no more. So:

- A blurry, glare-heavy, or badly crumpled scan will leak whatever the OCR
  cannot make out. When a page reads as nearly empty, scrub warns you and you
  should redact it by hand.
- It reads English only.
- Faces are detected frontally. A side-on or half-hidden face can slip by.
- Handwriting and signatures are not touched.

Always look at the `*_safe` file before you share it. For IDs, use `--review`.

## License

MIT. See [LICENSE](LICENSE). Do what you like with it.
