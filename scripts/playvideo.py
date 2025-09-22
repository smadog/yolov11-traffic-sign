import cv2

def play_output_video():
    cap = cv2.VideoCapture('output_video.mp4')
    cv2.namedWindow('Processed Video', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Processed Video', 1280, 720)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow('Processed Video', frame)

        key = cv2.waitKey(25) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            cv2.waitKey(0)

    cap.release()
    cv2.destroyAllWindows()

play_output_video()