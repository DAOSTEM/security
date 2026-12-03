"""
QR CODE DEMO  -  make a QR code, then read it back
==================================================
A QR code stores text (a website, WiFi info, a printer's ID...) as black and white squares.
  - The 3 big squares in the corners tell the scanner where the code is and which way is up.
  - The other squares are the data, plus extra "error correction" data,
    so the code still works even if part of it is dirty or covered.
  - More text = more squares. The smallest QR code is 21 x 21 squares.

Run:    python3 qr_demo.py
Needs:  pip install opencv-python
"""

import cv2

# ---------- 1. MAKE a QR code ----------
text = input("Type the text or website to put in the QR code: ") or "https://daostem.com"

encoder = cv2.QRCodeEncoder.create()
qr = encoder.encode(text)                      # a tiny picture: 1 pixel = 1 square
print("QR code size:", qr.shape[0], "x", qr.shape[1], "squares")

# Make every square 10 x 10 pixels so it is big enough to scan.
# INTER_NEAREST keeps the edges sharp (no blurry gray pixels).
big = cv2.resize(qr, None, fx=10, fy=10, interpolation=cv2.INTER_NEAREST)

# Add a white border ("quiet zone"). Scanners need it to find the code.
big = cv2.copyMakeBorder(big, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)

cv2.imwrite("my_qr.png", big)
print("Saved my_qr.png  -  try scanning it with your phone camera!")


# ---------- 2. READ it back ----------
detector = cv2.QRCodeDetector()
decoded, points, _ = detector.detectAndDecode(big)
print("Read back from the picture:", decoded)
print("Match!" if decoded == text else "Did not match.")


# ---------- 3. EXPERIMENT: cover part of the code ----------
# Draw a white box over about 10% of the code and see if it can still be read.
damaged = big.copy()
h, w = damaged.shape
cv2.rectangle(damaged, (w // 2, h // 2), (w // 2 + w // 8, h // 2 + h // 8), 255, -1)
cv2.imwrite("my_qr_damaged.png", damaged)
decoded2, _, _ = detector.detectAndDecode(damaged)
print("Damaged code reads as:", decoded2 if decoded2 else "(could not read)")
print("Try making the white box bigger. When does it stop working? Why?")
