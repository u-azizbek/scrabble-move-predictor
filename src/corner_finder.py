import cv2
import numpy as np
from util import distance

class ScrabbleCornerFinder:
    """
    Detects the corners of a Scrabble board from a given image.
    """
    def __init__(self):
        self._aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
        self._aruco_detector = cv2.aruco.ArucoDetector(self._aruco_dict)

    def find_corners(self, image):
        """
        Detects and returns the corners of the Scrabble board.

        Args:
            image (numpy.ndarray): The input image of the Scrabble board.

        Returns:
            list: List of corners in the order [top-left, top-right, bottom-right, bottom-left],
                  or None if corners cannot be detected.
        """
        draw = image.copy()

        # Step 1: Detect ArUco markers
        corners, ids, _ = self._aruco_detector.detectMarkers(image)
        if corners is not None and ids is not None:
            # Map marker IDs to corresponding corner positions
            marker_to_corner = {10: "tl", 20: "tr", 30: "bl", 40: "br"}
            detected_corners = {marker_to_corner[marker_id[0]]: corner[0] for corner, marker_id in zip(corners, ids) if marker_id[0] in marker_to_corner}

            if len(detected_corners) == 4:
                # Extract the corners in the required order
                tl = detected_corners["tl"][2]  # Top-left marker's bottom-right point
                tr = detected_corners["tr"][3]  # Top-right marker's bottom-left point
                br = detected_corners["br"][0]  # Bottom-right marker's top-left point
                bl = detected_corners["bl"][1]  # Bottom-left marker's top-right point

                ordered_corners = [tuple(map(int, tl)), tuple(map(int, tr)), tuple(map(int, br)), tuple(map(int, bl))]
                for corner in ordered_corners:
                    cv2.circle(draw, corner, 10, (0, 255, 0), -1)
                return ordered_corners

        # Step 2: Fallback to contour detection if ArUco markers are not found
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        max_contour = max(contours, key=cv2.contourArea, default=None)

        if max_contour is not None:
            perimeter = cv2.arcLength(max_contour, True)
            approx = cv2.approxPolyDP(max_contour, 0.02 * perimeter, True)

            if len(approx) == 4:  # Ensure we have a quadrilateral
                approx = sorted(approx[:, 0, :], key=lambda p: (p[1], p[0]))  # Sort by y, then x
                top = sorted(approx[:2], key=lambda p: p[0])  # Top-left, Top-right
                bottom = sorted(approx[2:], key=lambda p: p[0], reverse=True)  # Bottom-right, Bottom-left
                ordered_corners = [tuple(top[0]), tuple(top[1]), tuple(bottom[0]), tuple(bottom[1])]
                for corner in ordered_corners:
                    cv2.circle(draw, corner, 10, (255, 0, 0), -1)
                return ordered_corners

        return None




# Example usage:
# corner_finder = ScrabbleCornerFinder()
# corners = corner_finder.find_corners(scrabble_board_image)
# print("Detected corners:", corners)
