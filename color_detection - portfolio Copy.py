
import cv2
import numpy as np

# ==========================================
# REAL-TIME COLOR DETECTION SYSTEM
# ==========================================

# Start webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not detected!")
    exit()

# Set webcam resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


# ==========================================
# DEFINE COLOR RANGES IN HSV
# ==========================================

color_ranges = {

    "RED": [
        (np.array([0, 100, 100]),
         np.array([10, 255, 255])),

        (np.array([160, 100, 100]),
         np.array([180, 255, 255]))
    ],

    "GREEN": [
        (np.array([35, 80, 80]),
         np.array([85, 255, 255]))
    ],

    "BLUE": [
        (np.array([90, 80, 80]),
         np.array([130, 255, 255]))
    ],

    "YELLOW": [
        (np.array([20, 100, 100]),
         np.array([35, 255, 255]))
    ]
}


# ==========================================
# DEFINE DISPLAY COLORS
# ==========================================

display_colors = {

    "RED": (0, 0, 255),

    "GREEN": (0, 255, 0),

    "BLUE": (255, 0, 0),

    "YELLOW": (0, 255, 255)

}


# ==========================================
# MAIN LOOP
# ==========================================

while True:

    # Capture webcam frame
    ret, frame = cap.read()

    if not ret:
        print("Unable to capture video")
        break

    # Convert BGR image to HSV
    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    detected_color = "NO COLOR DETECTED"

    best_area = 0
    best_box = None
    best_color = None
    best_mask = None

    # ======================================
    # COLOR DETECTION
    # ======================================

    for color_name, ranges in color_ranges.items():

        # Create an empty mask
        mask = np.zeros(
            frame.shape[:2],
            dtype=np.uint8
        )

        # Combine HSV ranges for each color
        for lower, upper in ranges:

            color_mask = cv2.inRange(
                hsv,
                lower,
                upper
            )

            mask = cv2.bitwise_or(
                mask,
                color_mask
            )

        # Remove small noise
        kernel = np.ones((5, 5), np.uint8)

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            kernel
        )

        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        # Find object contours
        contours, hierarchy = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        # Find the largest detected object
        for contour in contours:

            area = cv2.contourArea(contour)

            if area > best_area and area > 800:

                x, y, w, h = cv2.boundingRect(
                    contour
                )

                best_area = area
                best_box = (x, y, w, h)
                best_color = color_name
                best_mask = mask

    # ======================================
    # DISPLAY DETECTED OBJECT
    # ======================================

    if best_box is not None:

        x, y, w, h = best_box

        detected_color = best_color

        box_color = display_colors[best_color]

        # Draw bounding rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            box_color,
            3
        )

        # Display detected color name
        cv2.putText(
            frame,
            detected_color,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            box_color,
            2
        )

        # Display object area
        cv2.putText(
            frame,
            f"Area: {int(best_area)}",
            (x, y + h + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2
        )

    # ======================================
    # DISPLAY INFORMATION
    # ======================================

    cv2.putText(
        frame,
        "COLOR DETECTION SYSTEM",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Detected: " + detected_color,
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Press Q to Exit",
        (10, 460),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # Show webcam output
    cv2.imshow(
        "Real-Time Color Detection",
        frame
    )

    # Show binary color mask
    if best_mask is not None:

        cv2.imshow(
            "Color Detection Mask",
            best_mask
        )

    else:

        blank_mask = np.zeros(
            frame.shape[:2],
            dtype=np.uint8
        )

        cv2.imshow(
            "Color Detection Mask",
            blank_mask
        )

    # Exit when Q is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ==========================================
# RELEASE RESOURCES
# ==========================================

cap.release()

cv2.destroyAllWindows()

print("Color Detection Program Closed")
