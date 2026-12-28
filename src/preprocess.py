"""Image enhancement shared by the demo and offline experiments."""

import cv2


def equalize_luminance(image):
    """Equalize only luminance, preserving the two chroma channels."""
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def darken(image, factor=0.6):
    """Reduce brightness without changing image geometry."""
    return cv2.convertScaleAbs(image, alpha=factor)
