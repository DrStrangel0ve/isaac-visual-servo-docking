import numpy as np

from visual_servo_docking.preprocess import red_mask_stats, rgb_to_chw_float


def test_rgb_to_chw_float_resizes_and_normalizes():
    image = np.zeros((20, 40, 3), dtype=np.uint8)
    image[:, :, 0] = 255

    output = rgb_to_chw_float(image, image_size=16)

    assert output.shape == (3, 16, 16)
    assert output.dtype == np.float32
    assert output[0].mean() > 0.9
    assert output[1].mean() < -0.9


def test_red_mask_stats_reports_normalized_offset():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[12:20, 22:28, 0] = 240

    offset, area = red_mask_stats(image)

    assert offset > 0.3
    assert area > 0.0

