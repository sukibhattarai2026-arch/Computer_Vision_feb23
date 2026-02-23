import cv2
import numpy as np

IMAGE_FILE = "image.jpg"

# Enter known height of reference object (in cm)
REFERENCE_HEIGHT_CM = 185  # Example: door = 200 cm

clicked = []

def mouse_cb(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked.append((x, y))
        cv2.circle(img, (x, y), 6, (0, 255, 0), -1)
        cv2.imshow("Click Points", img)
        print(f"Clicked: ({x}, {y})")

img = cv2.imread(IMAGE_FILE)
if img is None:
    raise FileNotFoundError("Image not found")

cv2.namedWindow("Click Points", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Click Points", mouse_cb)
cv2.imshow("Click Points", img)

print("\nClick in this order:")
print("1️⃣ Your feet")
print("2️⃣ Your head")
print("3️⃣ Reference bottom")
print("4️⃣ Reference top")
print("Press ESC when done.\n")

while True:
    if cv2.waitKey(20) & 0xFF == 27:
        break

cv2.destroyAllWindows()

if len(clicked) < 4:
    raise RuntimeError("Need 4 clicks.")

# Compute pixel heights (vertical distance only)
your_pixels = abs(clicked[1][1] - clicked[0][1])
ref_pixels = abs(clicked[3][1] - clicked[2][1])

your_height = (your_pixels / ref_pixels) * REFERENCE_HEIGHT_CM

print("\n=========== RESULT ===========")
print(f"Estimated Your Height: {your_height:.2f} cm")
print("================================")
