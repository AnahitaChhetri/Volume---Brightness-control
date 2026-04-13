import mediapipe as medpipe
import cv2
import numpy as np
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
from comtypes import CLSCTX_ALL
from math import hypot
import screen_brightness_control as screen_bright_ctrl
from ctypes import cast, POINTER
Hands= medpipe.solutions.hands
hands= Hands.Hands(min_detection_confidence=0.7,min_tracking_confidence=0.7)
draw= medpipe.solutions.drawing_utils
thumb, index_f= Hands.HandLandmark.THUMB_TIP, Hands.HandLandmark.INDEX_FINGER_TIP

try:
    #code that may fail
    audio=AudioUtilities.GetDefaultOutputDevice() if hasattr(AudioUtilities, "GetDefaultOutputDevice") else AudioUtilities.GetSpeakers()
    #if the method exists, use it, if not, use the other method
    interface = audio.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    volume_control= cast(interface, POINTER(IAudioEndpointVolume))
    #now volume_control has access to your volume controls
    min_volume, max_volume = volume_control.GetVolumeRange()[:2]
    #Takes min and max volume
except Exception as e:
    print(f"PYCAW ERROR! {e}")
    exit()
    #exit the program so the program doesn't continue

capture = cv2.VideoCapture(0)
if not capture.isOpened(): 
    print("ERROR! Webcam unaccessible!")
    exit()

window_name= "Hand Gesture Control"; cv2.namedWindow(window_name,cv2.WINDOW_NORMAL)
#display window's creation
while True:
    is_working, image = capture.read()
    if not is_working: 
        break
    image = cv2.flip(image, 1); height, width = image.shape[:2]
    result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    #If the camera feed isn't working, break from the loop
    #Flips the webcam to become a mirror 
    #Reads the frame height and width to later convert it into pixel form
    #Converts BGR to RGB
  
    if result.multi_hand_landmarks and result.multi_handedness:
        for index, hand in enumerate(result.multi_hand_landmarks):
            label = result.multi_handedness[index].classification[0].label
            medpipe_draw = draw.draw_landmarks(image, hand, Hands.HAND_CONNECTIONS)    
            #drawing the landmarks!
            lm=hand.landmark
            tp = (int(lm[thumb].x*width), int(lm[thumb].y*height)); 
            ip=(int(lm[index_f].x*width), int(lm[index_f].y*height))
            cv2.circle(image, tp, 10, (255,0,0), cv2.FILLED)
            cv2.circle(image, ip, 10, (255, 0, 0), cv2.FILLED)
            cv2.line(image, tp, ip, (0,255,0), 3)
            distance = hypot(ip[0] - tp[0], ip[1] - tp[1])
            if label == "Right":
                 # Control volume
                new_volume = np.interp(distance, [30, 300], [min_volume, max_volume])
                try:
                    volume_control.SetMasterVolumeLevel(new_volume, None)
                except Exception as e:
                    print(f"Error adjusting volume: {e}")


            elif label == "Left":
                # Control brightness
                brightness = np.interp(distance, [30, 300], [0, 100])
                try:
                    screen_bright_ctrl.set_brightness(brightness)
                except Exception as e:
                    print(f"Error adjusting brightness: {e}")

                # Brightness bar
                brightness_bar = np.interp(distance, [30, 300], [400, 150])
                cv2.rectangle(image, (100, 150), (135, 400), (0, 255, 0), 2)
                cv2.rectangle(image, (100, int(brightness_bar)), (135, 400), (0, 255, 0), cv2.FILLED)
                cv2.putText(image, f'Brightness: {int(brightness)}%',
                            (90, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

                # Volume bar
                volume_bar = np.interp(distance, [30, 300], [400, 150])
                cv2.rectangle(image, (50, 150), (85, 400), (255, 0, 0), 2)
                cv2.rectangle(image, (50, int(volume_bar)), (85, 400), (255, 0, 0), cv2.FILLED)
                cv2.putText(image, f'Volume: {int(np.interp(distance, [30, 300], [0, 100]))}%',
                            (40, 450), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
    cv2.imshow("Gesture-Based Volume and Brightness control", image)

    if cv2.waitKey(1)& 0xFF == ord("q"):
        break


capture.release()
cv2.destroyAllWindows()