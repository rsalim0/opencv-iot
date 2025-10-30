import cv2
import time
import collections

# Load face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# For smoothing center position
center_buffer = collections.deque(maxlen=5)  # Average last 5 centers

prev_time = None
font = cv2.FONT_HERSHEY_SIMPLEX

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

    current_time = time.time()
    direction = "Still"
    speed = 0.0

    if len(faces) > 0:
        (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
        cx = x + w // 2
        cy = y + h // 2

        # Add to buffer for smoothing
        center_buffer.append((cx, cy))
        
        # Use average of last few centers
        if len(center_buffer) > 1:
            avg_cx = sum(p[0] for p in center_buffer) // len(center_buffer)
            avg_cy = sum(p[1] for p in center_buffer) // len(center_buffer)
        else:
            avg_cx, avg_cy = cx, cy

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Calculate movement from previous *average* center
        if len(center_buffer) >= 2 and prev_time is not None:
            dt = current_time - prev_time
            if dt > 0:
                prev_avg = center_buffer[-2]  # Previous averaged center
                dx = avg_cx - prev_avg[0]
                dy = avg_cy - prev_avg[1]

                dist = (dx**2 + dy**2)**0.5
                speed = dist / dt

                # LOWER threshold + prioritize direction
                THRESH = 3  # Was 10 → now 3px is enough!
                if dist > THRESH:
                    if abs(dx) > abs(dy):
                        direction = "Right" if dx > 0 else "Left"
                    else:
                        direction = "Down" if dy > 0 else "Up"

        # Display
        text = f"{direction} {speed:.0f} px/s"
        cv2.putText(frame, text, (x, y - 10), font, 0.7, (0, 255, 0), 2)
        cv2.circle(frame, (avg_cx, avg_cy), 5, (255, 0, 0), -1)  # Blue dot = center

        prev_time = current_time

    else:
        center_buffer.clear()
        prev_time = None
        cv2.putText(frame, "No Face", (10, 30), font, 0.8, (0, 0, 255), 2)

    cv2.imshow('Face Direction Tracker', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()