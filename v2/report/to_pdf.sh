#!/bin/zsh
# docx -> pdf with headless LibreOffice.
# Headless LibreOffice on this Mac only sees fonts inside its own bundle, so Malgun Gothic (shipped with
# Microsoft Word) is copied into the bundle's font folder for the duration of the conversion and removed again.
cd "$(dirname "$0")"
SRC="/Applications/Microsoft Word.app/Contents/Resources/DFonts"
DST="/Applications/LibreOffice.app/Contents/Resources/fonts/truetype"
trap 'rm -f "$DST/malgun.ttf" "$DST/malgunbd.ttf"' EXIT
cp "$SRC/malgun.ttf" "$SRC/malgunbd.ttf" "$DST/" || exit 1
soffice --headless --convert-to pdf --outdir . GroupProjectReport_2026_Final.docx >/dev/null 2>&1
pdffonts GroupProjectReport_2026_Final.pdf | awk 'NR>2{print $1}' | sed 's/^[A-Z]*+//' | sort -u | tr '\n' ' '; echo
pdfinfo GroupProjectReport_2026_Final.pdf | grep Pages
