import cv2
from deepface import DeepFace
from datetime import datetime

cap = cv2.VideoCapture(0)

database_path = "database"

while True:

    ret, frame = cap.read()

    try:
        result = DeepFace.find(
            img_path=frame,
            db_path=database_path,
            model_name="ArcFace",
            detector_backend="opencv",
            enforce_detection=False
        )

        if len(result[0]) > 0:

            identity = result[0]['identity'][0]
            name = identity.split("\\")[-2]

            color = (0,0,255)

        else:
            name = "UNKNOWN"
            color = (0,255,0)

    except:
        name = "UNKNOWN"
        color = (0,255,0)

    now = datetime.now()
    date_time = now.strftime("%d-%m-%Y %H:%M:%S")

    cv2.putText(frame,name,(30,50),
                cv2.FONT_HERSHEY_SIMPLEX,1,color,2)

    cv2.putText(frame,date_time,(30,90),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,color,2)

    # create an infrared-like view by converting to grayscale and applying a colormap
    infrared = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    infrared = cv2.applyColorMap(infrared, cv2.COLORMAP_JET)

    cv2.putText(infrared,name,(30,50),
                cv2.FONT_HERSHEY_SIMPLEX,1,color,2)
    cv2.putText(infrared,date_time,(30,90),
                cv2.FONT_HERSHEY_SIMPLEX,0.7,color,2)

    # show both windows separately
    cv2.imshow("AI Face Recognition",frame)
    cv2.imshow("Infrared View",infrared)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()