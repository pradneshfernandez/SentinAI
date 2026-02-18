import cv2
import numpy as np

class Gatekeeper:
    def __init__(self):
        # MOG2 Background Subtractor: history=500, varThreshold=16, detectShadows=True
        self.backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=True)
        self.min_motion_area = 500  # Minimum contour area to be considered motion
        self.blur_threshold = 100   # Variance of Laplacian threshold (lower is blurrier)

    def check_motion(self, frame):
        """
        Checks for motion in the frame using Background Subtraction.
        Returns True if significant motion is detected.
        """
        fgMask = self.backSub.apply(frame)
        
        # Remove noise
        kernel = np.ones((5,5), np.uint8)
        fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_OPEN, kernel)

        # Find contours
        contours, _ = cv2.findContours(fgMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            if cv2.contourArea(contour) > self.min_motion_area:
                return True
        return False

    def check_clarity(self, frame):
        """
        Checks if the frame is clear enough (not blurry) using Laplacian Variance.
        Returns True if frame is clear.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        return variance > self.blur_threshold

    def process(self, frame):
        """
        Decides if the frame is worth processing by the expert.
        Returns True if frame has motion and is clear.
        """
        if self.check_motion(frame):
            if self.check_clarity(frame):
                return True
        return False
