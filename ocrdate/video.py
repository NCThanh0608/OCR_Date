"""Nguồn khung hình: video MP4 (H.264) hoặc mọi định dạng OpenCV đọc được."""
import cv2


def iter_video(path):
    """-> (generator (idx, BGR frame), fps)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 15

    def gen():
        i = 0
        try:
            while True:
                ok, f = cap.read()
                if not ok or f is None:
                    break
                yield i, f
                i += 1
        finally:
            cap.release()
    return gen(), fps


def read_frame(path, idx):
    """Đọc tuần tự tới khung idx (seek của H.264 không chính xác tuyệt đối)."""
    frames, _ = iter_video(path)
    for i, f in frames:
        if i == idx:
            return f
    return None
