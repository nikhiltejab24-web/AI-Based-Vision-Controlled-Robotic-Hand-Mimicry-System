import cv2
import mediapipe as mp
import numpy as np
import serial
import time

# ================= SERIAL =================
ser = serial.Serial('COM3', 9600)
time.sleep(2)

# ================= MEDIAPIPE =================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.8,
    min_tracking_confidence=0.8
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# ================= ANGLE FUNCTION =================
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    return np.degrees(
        np.arccos(
            np.clip(
                np.dot(ba, bc) /
                (np.linalg.norm(ba) * np.linalg.norm(bc)),
                -1.0, 1.0
            )
        )
    )

# ================= SMOOTHING =================
prev = [0,0,0,0,0]

alpha = 0.65
thumb_alpha = 0.45
pinky_alpha = 0.68   # same speed as others

DEAD_ZONE = 6        # only filter noise

# ================= PINKY STATE =================
pinky_state = 0
pinky_hold_frames = 0

# ================= MAIN LOOP =================
while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame,1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:

        hand = result.multi_hand_landmarks[0]
        lm = hand.landmark

        def p(i):
            return np.array([lm[i].x, lm[i].y])

        # ================= PALM CENTER =================
        palm = (p(0)+p(5)+p(9)+p(13)+p(17))/5

        # ================= ANGLES =================
        index_a  = calculate_angle(p(5),p(6),p(8))
        middle_a = calculate_angle(p(9),p(10),p(12))
        ring_a   = calculate_angle(p(13),p(14),p(16))
        pinky_a  = calculate_angle(p(17),p(18),p(20))

        # ================= FIST LEVEL =================
        fist_driver = max(index_a,middle_a,ring_a)
        fist_level = np.interp(fist_driver,[50,155],[0,1])
        fist_level = np.clip(fist_level,0,1)

        # ================= THUMB =================
        thumb_dist = np.linalg.norm(p(4)-palm)
        thumb = np.interp(thumb_dist,[0.08,0.22],[0,180])
        thumb = np.clip(thumb,0,180)

        # ================= OTHER FINGERS =================
        index  = np.interp(index_a,[35,165],[180,0])
        middle = np.interp(middle_a,[35,165],[180,0])
        ring   = np.interp(ring_a,[35,165],[180,0])

        # ================= PINKY =================
        pinky_base = np.interp(pinky_a,[40,150],[180,0])
        pinky_base = np.clip(pinky_base,0,180)

        # noise filter only
        if abs(pinky_base-prev[4]) < DEAD_ZONE:
            pinky_base = prev[4]

        pinky = pinky_base

        # ================= SMOOTHING =================
        raw = [thumb,index,middle,ring,pinky]
        servo = []

        for i,a in enumerate(raw):

            if i==0:
                a_alpha = thumb_alpha
            elif i==4:
                a_alpha = pinky_alpha
            else:
                a_alpha = alpha

            a = a_alpha*prev[i] + (1-a_alpha)*a

            prev[i] = a
            servo.append(int(np.clip(a,0,180)))

        # ================= SEND =================
        ser.write((",".join(map(str,servo))+"\n").encode())

        mp_draw.draw_landmarks(frame,hand,mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Hand Tracking",frame)

    if cv2.waitKey(1)&0xFF==27:
        break

cap.release()
cv2.destroyAllWindows()
ser.close()