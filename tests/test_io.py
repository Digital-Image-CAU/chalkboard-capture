import numpy as np

from chalkboard_capture import io


def test_image_roundtrip(tmp_path):
    img = np.random.default_rng(0).random((20, 30, 3), dtype=np.float32)
    io.write_image(tmp_path / "a.png", img)
    back = io.read_image(tmp_path / "a.png")
    assert back.shape == img.shape and back.dtype == np.float32
    assert np.abs(back - img).max() <= 1 / 255


def test_rgb_order(tmp_path):
    img = np.zeros((4, 4, 3), np.float32)
    img[..., 0] = 1.0  # pure red
    io.write_image(tmp_path / "red.png", img)
    back = io.read_image(tmp_path / "red.png")
    assert back[0, 0].tolist() == [1.0, 0.0, 0.0]


def test_video_roundtrip(tmp_path):
    frames = [np.full((32, 48, 3), k / 10, np.float32) for k in range(10)]
    io.write_video(tmp_path / "v.mp4", frames, fps=10)
    info = io.video_info(tmp_path / "v.mp4")
    assert (info.width, info.height) == (48, 32)
    read = list(io.iter_frames(tmp_path / "v.mp4", step=3))
    assert [i for i, _ in read] == [0, 3, 6, 9]


def test_display_scale():
    # Large photos are reduced to fit the screen, small ones are shown as they are.
    assert io.display_scale((3000, 4000, 3)) == 800 / 3000
    assert io.display_scale((2250, 4000)) == 1280 / 4000
    assert io.display_scale((300, 400, 3)) == 1.0


def test_select_points_without_display(monkeypatch, capsys):
    # Headless OpenCV raises cv2.error when a window is created: no crash, None.
    import cv2

    def no_display(*args, **kwargs):
        raise cv2.error("The function is not implemented")

    monkeypatch.setattr(cv2, "namedWindow", no_display)
    assert io.select_points(np.zeros((40, 60, 3), np.float32)) is None
    assert "no display" in capsys.readouterr().out


def test_pdf(tmp_path):
    imgs = [np.full((30, 40, 3), 0.5, np.float32), np.zeros((20, 20), np.float32)]
    assert io.write_pdf(tmp_path / "s.pdf", imgs) == 2
    data = (tmp_path / "s.pdf").read_bytes()
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    assert data.count(b"/Type /Page ") == 2 and b"/Count 2" in data
