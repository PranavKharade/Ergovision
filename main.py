import cv2
import mediapipe as mp
import math

# Set up MediaPipe Pose tracking
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

# Mathematical function to calculate the angle between two points
def calculate_angle(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    # Calculate the difference in coordinates
    dx = x2 - x1
    dy = y2 - y1
    # Calculate the angle in degrees
    angle = math.degrees(math.atan2(dy, dx))
    return abs(angle)

cap = cv2.VideoCapture(0)
print("Camera active. Remember to click the video window before pressing 'q' to quit.")

while True:
    success, img = cap.read()
    if not success:
        break

    # Get the height and width of the webcam frame
    h, w, c = img.shape

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = pose.process(img_rgb)

    if results.pose_landmarks:
        # Draw the tracking skeleton
        mp_draw.draw_landmarks(img, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        
        # Extract all the landmark dots
        landmarks = results.pose_landmarks.landmark
        
        # Grab the X and Y coordinates for the Left Ear (7) and Left Shoulder (11)
        # We multiply by width (w) and height (h) to convert them to real pixel values
        ear_x, ear_y = int(landmarks[7].x * w), int(landmarks[7].y * h)
        shoulder_x, shoulder_y = int(landmarks[11].x * w), int(landmarks[11].y * h)
        
        # Calculate the neck angle
        neck_angle = calculate_angle((ear_x, ear_y), (shoulder_x, shoulder_y))
        
        # Print the angle on the screen in Cyan
        cv2.putText(img, f"Neck Angle: {int(neck_angle)}", (30, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        
        # The Posture Logic: If the angle drops below a certain threshold, flag it
        # (You will need to adjust the number 65 based on how your webcam is angled)
        if neck_angle < 65:
            # Print a warning in Red (OpenCV uses BGR, so Red is 0, 0, 255)
            cv2.putText(img, "BAD POSTURE!", (30, 100), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

    cv2.imshow("AI Posture Coach", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()