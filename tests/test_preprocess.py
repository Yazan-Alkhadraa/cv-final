import cv2
import numpy as np
import pytest
from ar_wordsearch.contracts import CELL
from ar_wordsearch.video.preprocess import (BasicPreprocessor, ConfigurablePreprocessor, binarize, denoise)
from experiments.T1.noise_blur_benchmark import Case, TemplateProbe, score_reading
from tools.degrade import (gaussian_noise, light_gain, motion_blur, motion_blur_kernel, psnr, salt_pepper,
                           uneven_light)
from tools.make_synthetic import sample


def test_basic_preprocessor_output_is_unchanged():
    """The day-1 baseline must stay bit-identical: T2 was tuned on it."""
    pre = BasicPreprocessor()
    frame, _ = sample(2)
    gray = pre.gray(frame)
    for image in (gray, cv2.resize(gray, (640, 360)), gray[100:400, 200:700]):
        blur = cv2.GaussianBlur(image, (3, 3), 0)
        block = max(15, (min(image.shape) // 20) | 1)
        expected = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 10)
        assert np.array_equal(pre.binary(image), expected)


@pytest.mark.parametrize("kind,ksize", [("none", 3), ("gaussian", 5), ("median", 5), ("bilateral", 7)])
def test_every_filter_keeps_shape_and_type(kind, ksize):
    gray = np.random.default_rng(0).integers(0, 255, (60, 80), dtype=np.uint8)
    out = denoise(gray, kind, ksize)
    assert out.shape == gray.shape and out.dtype == np.uint8


def test_bad_arguments_are_rejected():
    gray = np.zeros((20, 20), np.uint8)
    with pytest.raises(ValueError):
        denoise(gray, "wavelet")
    with pytest.raises(ValueError):
        denoise(gray, "median", 4)                       # even kernel
    with pytest.raises(ValueError):
        binarize(gray, "sauvola")
    with pytest.raises(ValueError):
        ConfigurablePreprocessor(denoise="box")
    with pytest.raises(ValueError):
        ConfigurablePreprocessor(threshold="triangle")


def test_median_beats_gaussian_on_salt_and_pepper_and_bilateral_keeps_edges():
    frame, _ = sample(1, noise=0.0, shade=0.0)
    clean = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    noisy = salt_pepper(clean, 0.05, seed=1)
    assert psnr(denoise(noisy, "median", 3), clean) > psnr(denoise(noisy, "gaussian", 3), clean) + 3
    grainy = gaussian_noise(clean, 12, seed=1)
    assert psnr(denoise(grainy, "bilateral", 9, 75, 75), clean) > psnr(denoise(grainy, "gaussian", 5), clean)


def test_otsu_breaks_in_a_shadow_and_adaptive_does_not():
    page = np.full((200, 400), 220, np.uint8)
    page[::20, :] = 40                                   # dark lines on paper
    lit = uneven_light(page, "shadow")
    truth = page < 128
    otsu = binarize(lit, "otsu") > 0
    adaptive = binarize(lit, "adaptive", block=31) > 0
    f1 = lambda m: 2 * np.count_nonzero(m & truth) / (np.count_nonzero(m) + np.count_nonzero(truth))
    assert f1(adaptive) > 0.8 and f1(otsu) < 0.6 * f1(adaptive) + 0.2


def test_otsu_and_adaptive_both_give_ink_255_on_clean_light():
    page = np.full((120, 160), 230, np.uint8)
    page[40:80, 78:82] = 30                              # a 4 px stroke, as thick as the letter strokes
    for method in ("otsu", "adaptive"):
        out = binarize(page, method, block=31)
        assert set(np.unique(out)) <= {0, 255} and out[60, 80] == 255 and out[5, 5] == 0


def test_adaptive_hollows_out_blobs_much_wider_than_its_block():
    """Known limit: a dark blob wider than the block has no local contrast in its middle."""
    page = np.full((120, 160), 230, np.uint8)
    page[30:90, 50:110] = 30
    assert binarize(page, "adaptive", block=15)[60, 80] == 0 and binarize(page, "otsu")[60, 80] == 255


def test_configurable_preprocessor_matches_the_functions():
    gray = np.random.default_rng(3).integers(0, 255, (120, 160), dtype=np.uint8)
    pre = ConfigurablePreprocessor("median", 5, "otsu")
    assert np.array_equal(pre.binary(gray), binarize(denoise(gray, "median", 5), "otsu"))
    assert "median 5" in pre.describe() and "otsu" in pre.describe()


# ---- degradation tools
def test_motion_kernel_sums_to_one_and_points_the_right_way():
    for length, angle in ((1, 0), (7, 0), (9, 45), (15, 90)):
        assert motion_blur_kernel(length, angle).sum() == pytest.approx(1.0)
    img = np.zeros((41, 41), np.uint8)
    img[20, 20] = 255
    horiz = motion_blur(img, 9, 0)
    vert = motion_blur(img, 9, 90)
    assert np.count_nonzero(horiz[20]) >= 7 and np.count_nonzero(horiz[:, 20]) == 1
    assert np.count_nonzero(vert[:, 20]) >= 7 and np.count_nonzero(vert[20]) == 1


def test_motion_blur_length_one_is_identity_and_blur_lowers_psnr():
    frame, _ = sample(0, noise=0.0, shade=0.0)
    assert np.array_equal(motion_blur(frame, 1, 30), frame)
    assert psnr(motion_blur(frame, 15, 0), frame) < psnr(motion_blur(frame, 5, 0), frame) < 99


def test_noise_is_repeatable_and_has_the_requested_strength():
    flat = np.full((200, 200), 128, np.uint8)
    a, b = gaussian_noise(flat, 10, seed=4), gaussian_noise(flat, 10, seed=4)
    assert np.array_equal(a, b) and not np.array_equal(a, gaussian_noise(flat, 10, seed=5))
    assert a.astype(float).std() == pytest.approx(10, abs=0.5)
    sp = salt_pepper(flat, 0.1, seed=1)
    assert np.count_nonzero(sp != 128) / sp.size == pytest.approx(0.1, abs=0.01)
    assert np.array_equal(gaussian_noise(flat, 0), flat) and np.array_equal(salt_pepper(flat, 0), flat)


def test_lighting_gains_and_psnr():
    shape = (90, 160)
    assert np.all(light_gain(shape, "none") == 1)
    ramp = light_gain(shape, "ramp")
    assert ramp[:, 0].max() < ramp[:, -1].min()
    shadow = light_gain(shape, "shadow")
    assert shadow.min() == pytest.approx(0.4, abs=0.02) and shadow.max() > 0.95
    with pytest.raises(ValueError):
        light_gain(shape, "disco")
    img = np.full((30, 30, 3), 200, np.uint8)
    assert uneven_light(img, "spot").shape == img.shape
    assert psnr(img, img) == 99.0 and psnr(img, img // 2) < 20


# ---- the measuring stick of the experiment
def test_template_probe_reads_a_clean_grid_perfectly():
    case = Case(1)
    letters = TemplateProbe().read(binarize(case.warp(case.gray), "adaptive"), case.rows, case.cols)
    flat = [(g, t) for gr, tr in zip(letters, case.truth["letters"]) for g, t in zip(gr, tr)]
    assert sum(g == t for g, t in flat) / len(flat) > 0.98
    assert len(letters) == case.rows and len(letters[0]) == case.cols


def test_case_truth_matches_the_grid_and_reading_shows_the_otsu_failure():
    case = Case(2, light="shadow", noise=("gauss", 5))
    assert case.truth_ink.shape == (case.rows * CELL, case.cols * CELL) and case.truth_ink.any()
    _, adaptive_letters, _ = score_reading(case, "none", "adaptive")
    _, otsu_letters, _ = score_reading(case, "none", "otsu")
    assert adaptive_letters > 0.95 and otsu_letters < adaptive_letters - 0.2


# ---- command line
def test_command_line_options_reach_the_preprocessor():
    from ar_wordsearch.__main__ import make_parser, make_preprocessor
    ap = make_parser()
    base = make_preprocessor(ap.parse_args(["--words", "w.txt"]))
    assert isinstance(base, BasicPreprocessor)
    chosen = make_preprocessor(ap.parse_args(["--words", "w.txt", "--denoise", "median", "--ksize", "5",
                                              "--threshold", "otsu"]))
    assert (chosen.denoise_kind, chosen.ksize, chosen.threshold) == ("median", 5, "otsu")
    with pytest.raises(ValueError):
        make_preprocessor(ap.parse_args(["--words", "w.txt", "--denoise", "median", "--ksize", "4"]))


def test_build_uses_the_given_preprocessor():
    from ar_wordsearch.factory import build
    pre = ConfigurablePreprocessor("bilateral", 5, "otsu")
    controller, _ = build(["CAMERA"], preprocessor=pre)
    assert controller.detector.pre is pre
