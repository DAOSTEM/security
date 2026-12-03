"""
VEIN TEST  -  turn on the infrared light, take a picture, look for veins
=========================================================================
Why it works:
  Hemoglobin in blood absorbs 850 nm infrared light. Skin and fat let it pass.
  So under IR light, veins look DARK and the rest of the hand looks BRIGHT.
  A normal camera blocks IR with a filter. A NoIR camera has no filter, so it sees it.

The window shows 3 pictures side by side:
  1. RAW       - grayscale picture from the camera
  2. ENHANCED  - CLAHE contrast boost (veins become easier to see)
  3. VEINS     - adaptive threshold (dark lines turned into black and white)

Keys:   s = save the 3 pictures     f / g = focus nearer / farther
        e / r = exposure up / down  a = auto exposure     q = quit

Run:    python3 vein_test.py
Needs:  sudo apt install python3-opencv   (picamera2 and gpiozero come with Raspberry Pi OS)
"""

import time
import cv2
import numpy as np
from picamera2 import Picamera2
from libcamera import controls


# =====================================================================
# SETTINGS - change these to match your setup
# =====================================================================
USE_GPIO = True     # True: the program turns the IR light on/off through GPIO17
                    # False: the light is wired straight to 5V (always on)
LED_PIN = 17        # GPIO17 = physical pin 11

FOCUS_CM = 10       # distance from the lens to the hand/finger, in cm
                    # Camera Module 3 can focus as close as about 10 cm

SIZE = (640, 480)


# =====================================================================
# STEP 1: TURN ON THE INFRARED LIGHT
# =====================================================================
ir_light = None
if USE_GPIO:
    from gpiozero import LED
    ir_light = LED(LED_PIN)
    ir_light.on()
    print("IR light ON (GPIO", LED_PIN, ")")
    # Safety: 850 nm light is almost invisible, so your eyes won't blink.
    # Never look straight into the LEDs.


# =====================================================================
# STEP 2: START THE CAMERA
# =====================================================================
picam = Picamera2()
config = picam.create_preview_configuration(main={"size": SIZE, "format": "RGB888"})
picam.configure(config)
picam.start()

# Manual focus. LensPosition is in "dioptres" = 1 / distance in meters.
# 10 cm = 0.10 m  ->  1 / 0.10 = 10
def set_focus(cm):
    picam.set_controls({"AfMode": controls.AfModeEnum.Manual, "LensPosition": 100.0 / cm})

set_focus(FOCUS_CM)
exposure_us = None          # None = automatic exposure
time.sleep(1)               # give the camera a moment to adjust


# =====================================================================
# STEP 3: MAKE THE VEINS EASIER TO SEE
# =====================================================================
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

def process(frame):
    # NoIR pictures look pink/purple in color. For veins we only need brightness.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # CLAHE = "Contrast Limited Adaptive Histogram Equalization"
    # It boosts contrast in small tiles, so faint dark veins stand out.
    enhanced = clahe.apply(gray)

    # Blur a little to remove grainy noise, then mark pixels that are
    # darker than their neighborhood. Veins are darker than the skin around them.
    blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
    veins = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 21, 4)
    # Remove tiny specks so mostly the line shapes remain
    veins = cv2.morphologyEx(veins, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return gray, enhanced, veins


def label(img, text):
    out = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.putText(out, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


# =====================================================================
# STEP 4: LIVE PREVIEW LOOP
# =====================================================================
print("Keys: s=save  f/g=focus  e/r=exposure  a=auto exposure  q=quit")
try:
    while True:
        frame = picam.capture_array()
        gray, enhanced, veins = process(frame)

        info = f"focus {FOCUS_CM}cm  exposure {'auto' if exposure_us is None else str(exposure_us) + 'us'}"
        view = np.hstack([label(gray, "1 RAW"), label(enhanced, "2 ENHANCED"), label(veins, "3 VEINS")])
        cv2.putText(view, info, (10, SIZE[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Vein test", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

        elif key == ord("s"):
            stamp = time.strftime("%Y%m%d-%H%M%S")
            cv2.imwrite(f"vein_{stamp}_1raw.png", gray)
            cv2.imwrite(f"vein_{stamp}_2enhanced.png", enhanced)
            cv2.imwrite(f"vein_{stamp}_3veins.png", veins)
            print("Saved vein_" + stamp + "_*.png")

        elif key == ord("f"):                       # nearer
            FOCUS_CM = max(5, FOCUS_CM - 1); set_focus(FOCUS_CM)
        elif key == ord("g"):                       # farther
            FOCUS_CM = min(50, FOCUS_CM + 1); set_focus(FOCUS_CM)

        elif key in (ord("e"), ord("r")):
            # Manual exposure: too bright = everything white, too dark = everything black
            if exposure_us is None:
                exposure_us = 10000
            exposure_us = int(exposure_us * (1.25 if key == ord("e") else 0.8))
            exposure_us = max(100, min(exposure_us, 100000))
            picam.set_controls({"AeEnable": False, "ExposureTime": exposure_us, "AnalogueGain": 1.0})
        elif key == ord("a"):
            exposure_us = None
            picam.set_controls({"AeEnable": True})

finally:
    # Always turn the light off and release the camera, even after an error
    if ir_light:
        ir_light.off()
    picam.stop()
    cv2.destroyAllWindows()
    print("IR light OFF. Bye.")
