
import cv2
import numpy as np

# ================= CONFIG =================
CALIB_FILE = "camera_calib_results.npz"
IMAGE_FILE = "image.jpg"

# camera height from ground in cm (measure from lens center to floor)
CAMERA_HEIGHT_CM = 132.0

# =========================================

data = np.load(CALIB_FILE, allow_pickle=True)
K = data["K"].astype(np.float64)
dist = data["dist"].astype(np.float64)

# ---------- Ray from clicked pixel (robust way) ----------
def pixel_to_ray_from_distorted_pixel(u: float, v: float, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    pts = np.array([[[u, v]]], dtype=np.float32)     # (1,1,2)
    # undistortPoints returns normalized image coords (x, y) on z=1 plane
    und = cv2.undistortPoints(pts, K, dist)          # (1,1,2)
    x, y = und[0, 0]
    ray = np.array([x, y, 1.0], dtype=np.float64)
    ray /= np.linalg.norm(ray)
    return ray

# ---------- Click UI ----------
clicked = []
img = cv2.imread(IMAGE_FILE)
if img is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_FILE}")

display = img.copy()

def mouse_cb(event, x, y, flags, param):
    global display
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked.append((x, y))
        cv2.circle(display, (x, y), 6, (0, 255, 0), -1)
        cv2.putText(display, str(len(clicked)), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Click Feet then Head (ESC to finish)", display)
        print(f"Clicked #{len(clicked)}: ({x}, {y})")

cv2.namedWindow("Click Feet then Head (ESC to finish)", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Click Feet then Head (ESC to finish)", mouse_cb)
cv2.imshow("Click Feet then Head (ESC to finish)", display)

print("\nClick in order:")
print("1️⃣ Feet point (ground contact)")
print("2️⃣ Head top")
print("Press ESC when done.\n")

while True:
    key = cv2.waitKey(20) & 0xFF
    if key == 27:  # ESC
        break

cv2.destroyAllWindows()

if len(clicked) < 2:
    raise RuntimeError("Need 2 clicks: feet then head.")


def to_world_ray_from_opencv_ray(ray_cv: np.ndarray) -> np.ndarray:
    # ray_cv: [x_right, y_down, z_forward]
    # world:  [x_right, y_up,   z_forward]
    return np.array([ray_cv[0], -ray_cv[1], ray_cv[2]], dtype=np.float64)

foot_ray_cv = pixel_to_ray_from_distorted_pixel(clicked[0][0], clicked[0][1], K, dist)
head_ray_cv = pixel_to_ray_from_distorted_pixel(clicked[1][0], clicked[1][1], K, dist)

foot_ray = to_world_ray_from_opencv_ray(foot_ray_cv)
head_ray = to_world_ray_from_opencv_ray(head_ray_cv)

# Camera position in world coordinates (ground plane is Y=0)
cam_pos = np.array([0.0, CAMERA_HEIGHT_CM, 0.0], dtype=np.float64)

# Intersect foot ray with ground plane Y=0:
# cam_pos.y + s * ray.y = 0  => s = -cam_pos.y / ray.y
if abs(foot_ray[1]) < 1e-9:
    raise RuntimeError("Foot ray is parallel to ground plane (bad click or camera geometry).")

s_foot = -cam_pos[1] / foot_ray[1]
if s_foot <= 0:
    raise RuntimeError(
        "Ground intersection is behind the camera. "
        "This usually means the camera is tilted and the simple model doesn't apply, "
        "or the feet click is wrong."
    )

foot_world = cam_pos + s_foot * foot_ray  # (X, Y≈0, Z)


eps = 1e-9
sx = (foot_world[0] - cam_pos[0]) / head_ray[0] if abs(head_ray[0]) > eps else None
sz = (foot_world[2] - cam_pos[2]) / head_ray[2] if abs(head_ray[2]) > eps else None

s_candidates = [s for s in [sx, sz] if s is not None and np.isfinite(s)]
if len(s_candidates) == 0:
    raise RuntimeError("Head ray has near-zero X and Z components; cannot solve intersection robustly.")

s_head = float(np.mean(s_candidates))
if s_head <= 0:
    raise RuntimeError("Head intersection is behind the camera (bad click or model mismatch).")

head_world = cam_pos + s_head * head_ray

# Height is vertical difference between head and ground (Y=0)
height_cm = head_world[1] - 0.0

print("\n=========== RESULT ===========")
print(f"Estimated Height: {height_cm:.2f} cm")
print("================================")

# Optional: print debug
print("\n[DEBUG]")
print("Foot world:", foot_world)
print("Head world:", head_world)
print("Camera pos:", cam_pos)