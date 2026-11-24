import zipfile

import numpy as np
import pytest

from libskit.calibration import (
    ALSBackground,
    AryCalibration,
    BilinearCalibration,
    IntensityCalibration,
    PerOrderCalibration,
    ResponseCurve,
)
from libskit.readers import AryReader, OrderData


def measurement(tmp_path, *, edge_artifacts=False):
    path = tmp_path / "test.ary"
    x = np.linspace(279, 281, 101)
    data = np.empty(x.size, dtype=AryReader._TMP_DTYPE)
    data["x"], data["y"] = x, 20 + 10 * (x - 279)
    if edge_artifacts:
        data["y"][[0, -1]] = -1e6
    aif = np.zeros(1, dtype=AryReader._AIF_DTYPE)
    aif["indEnd"], aif["order"], aif["pixEnd"] = 100, 84, 100
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("test.~tmp", data.tobytes())
        archive.writestr("test.~aif", aif.tobytes())
    return path


def response():
    return IntensityCalibration(ResponseCurve(np.array([279., 281.]), np.array([2., 4.])))


@pytest.mark.parametrize("wavelength", [
    BilinearCalibration(0, 0, -0.083),
    PerOrderCalibration({84: (280., -0.083, 1.)}),
])
def test_raw_response_before_direct_vacuum_map(tmp_path, wavelength):
    reader = AryReader(measurement(tmp_path), calibration=AryCalibration(wavelength, response()))
    raw = reader.orders_raw[0]
    order = reader.orders[0]
    np.testing.assert_allclose(order.wavelengths, raw.wavelengths + .083)
    np.testing.assert_allclose(order.intensities, 10, atol=1e-4)
    np.testing.assert_array_equal(reader.orders_raw[0].intensities, raw.intensities)
    np.testing.assert_array_equal(reader.spectrum().wavelengths, order.wavelengths)
    assert order.wavelength_medium == "vacuum"
    assert raw.wavelength_medium == "air"


def test_missing_order_and_coverage_errors(tmp_path):
    path = measurement(tmp_path)
    reader = AryReader(path, calibration=AryCalibration(PerOrderCalibration({83: (280., 0., 1.)}), response()))
    with pytest.raises(KeyError, match="84"):
        _ = reader.orders
    intensity = IntensityCalibration(ResponseCurve(np.array([279.5, 280.5]), np.ones(2)))
    calibration = AryCalibration(BilinearCalibration(0, 0, -.083), intensity)
    with pytest.raises(ValueError, match="cover"):
        _ = AryReader(path, calibration=calibration).orders
    with pytest.warns(UserWarning, match="Cropping"):
        order = AryReader(path, calibration=calibration, response_coverage="crop").orders[0]
    assert order.excluded_pixels.size == 50
    assert order.raw_wavelengths.size == 51
    with pytest.raises(ValueError, match="not both"):
        AryReader(path, wl_correction=(0, 0, 0), calibration=calibration)


def test_als_preserves_baseline_and_negative_residuals(tmp_path):
    baseline = 2 + np.linspace(0, 1, 201)
    values = baseline + 10 * np.exp(-((np.arange(201) - 100) / 3)**2)
    estimated = ALSBackground(smoothing=1e5).estimate(values)
    assert np.max(np.abs(estimated - baseline)) < .03
    np.testing.assert_allclose(ALSBackground().estimate(np.zeros(10)), 0)
    reader = AryReader(measurement(tmp_path), calibration=AryCalibration(
        BilinearCalibration(0, 0, -.083), response()), background=ALSBackground())
    order = reader.orders[0]
    np.testing.assert_array_equal(order.intensities, order.calibrated_intensities)
    np.testing.assert_allclose(reader.spectrum().irradiance,
                               order.intensities - reader.background.estimate(order.intensities))
    residual = values - estimated
    assert np.min(residual) < 0


@pytest.mark.parametrize("wavelength_range", [None, (279.5, 282.)])
@pytest.mark.parametrize("center_noise", [False, True])
def test_als_runs_once_after_stitching(tmp_path, monkeypatch, wavelength_range, center_noise):
    path = tmp_path / "overlap.ary"
    x = np.concatenate([np.linspace(279, 281, 101), np.linspace(280.5, 282.5, 101)])
    data = np.empty(x.size, dtype=AryReader._TMP_DTYPE)
    data["x"] = x
    data["y"] = 3 + .5 * (x - 279) + 10 * np.exp(-((x - 280.7) / .1)**2)
    aif = np.zeros(2, dtype=AryReader._AIF_DTYPE)
    aif["indStart"], aif["indEnd"] = [0, 101], [100, 201]
    aif["order"], aif["pixEnd"] = [84, 83], 100
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("overlap.~tmp", data.tobytes())
        archive.writestr("overlap.~aif", aif.tobytes())
    intensity = IntensityCalibration(ResponseCurve(np.array([279., 283.]), np.ones(2)))
    calibration = AryCalibration(BilinearCalibration(0, 0, -.083), intensity)
    without_background = AryReader(path, calibration=calibration).spectrum(
        wavelength_range=wavelength_range)
    estimated = ALSBackground(smoothing=1e5, center_noise=center_noise).estimate(
        without_background.irradiance)
    calls = []
    estimate = ALSBackground.estimate

    def record_estimate(self, values):
        calls.append(values.copy())
        return estimate(self, values)

    monkeypatch.setattr(ALSBackground, "estimate", record_estimate)
    reader = AryReader(path, calibration=calibration,
                       background=ALSBackground(smoothing=1e5, center_noise=center_noise))
    _ = reader.orders
    assert calls == []
    spectrum = reader.spectrum(wavelength_range=wavelength_range)
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], without_background.irradiance)
    np.testing.assert_array_equal(spectrum.wavelengths, without_background.wavelengths)
    np.testing.assert_allclose(spectrum.irradiance, without_background.irradiance - estimated)
    np.testing.assert_array_equal(reader.spectrum_raw().irradiance,
                                   AryReader(path).spectrum_raw().irradiance)


@pytest.mark.parametrize("width", [.001, .004])
def test_noise_centred_als_preserves_peaks_and_centres_varying_noise(width):
    rng = np.random.default_rng(100)
    x = np.linspace(0, 1, 10000)
    baseline = 2 + .3 * x
    noise = .01 + .04 * x
    peaks = .6 * np.exp(-((x - .3) / width)**2) + .9 * np.exp(-((x - .7) / width)**2)
    values = baseline + peaks + rng.normal(size=x.size) * noise
    estimated = ALSBackground(center_noise=True).estimate(values)
    residual = values - estimated
    for region in [x < .4, x > .6]:
        noise_only = region & (peaks < 1e-8)
        assert abs(np.median((residual / noise)[noise_only])) < .1
        assert .4 < np.mean(residual[noise_only] < 0) < .6
    indices = np.array([3000, 7000])
    assert np.all(np.abs(estimated[indices] - baseline[indices]) < noise[indices])


def test_noise_centred_als_constant_input_and_invalid_option():
    np.testing.assert_array_equal(ALSBackground(center_noise=True).estimate(np.ones(10)), np.ones(10))
    np.testing.assert_array_equal(ALSBackground(center_noise=True).estimate(np.zeros(10)), np.zeros(10))
    with pytest.raises(TypeError, match="center_noise"):
        ALSBackground(center_noise="yes")


def test_range_excludes_noisy_edges_before_als(tmp_path):
    reader = AryReader(measurement(tmp_path, edge_artifacts=True),
                       calibration=AryCalibration(BilinearCalibration(0, 0, -.083), response()),
                       background=ALSBackground())
    spectrum = reader.spectrum(wavelength_range=(279.183, 280.983))
    assert spectrum.wavelengths[0] >= 279.183
    assert spectrum.wavelengths[-1] <= 280.983
    assert np.max(np.abs(spectrum.irradiance)) < 1e-3
    assert reader.orders_raw[0].intensities[0] == -1e6


@pytest.mark.parametrize("bounds", [(281., 279.), (279., np.nan), (279.,), (400., 401.)])
def test_invalid_spectrum_range_is_explicit(tmp_path, bounds):
    reader = AryReader(measurement(tmp_path))
    with pytest.raises(ValueError, match="wavelength_range"):
        reader.spectrum(wavelength_range=bounds)


def test_invalid_calibration_and_duplicate_stitch_samples():
    with pytest.raises(ValueError):
        ResponseCurve(np.array([280, 279]), np.ones(2))
    with pytest.raises(ValueError):
        PerOrderCalibration({84: (280., 0., -1.)})
    with pytest.raises(ValueError):
        ALSBackground(asymmetry=0)
    with pytest.raises(ValueError, match="No orders"):
        AryReader._dissolve_orders([])


def test_per_order_export_requires_explicit_vacuum(tmp_path):
    path = tmp_path / "map.csv"
    path.write_text("order,centre_raw_nm,shift_nm,dispersion,output_medium\n84,280,-0.083,1,air\n")
    with pytest.raises(ValueError, match="vacuum"):
        PerOrderCalibration.from_csv(path)
    path.write_text("order,centre_raw_nm,shift_nm,dispersion,output_medium\n84,280,-0.083,1,vacuum\n")
    np.testing.assert_allclose(PerOrderCalibration.from_csv(path).apply(
        np.array([280]), np.array([0]), 84), [280.083])


def test_npz_coordinates_and_per_order_response_selection(tmp_path):
    path = tmp_path / "response.npz"
    np.savez(path, order_numbers=[84, 85], wavelength_nm_order_84=[279., 281.],
             response_order_84=[2., 4.], wavelength_nm_order_85=[279., 281.],
             response_order_85=[20., 40.])
    intensity = IntensityCalibration.from_npz(path, coordinates="raw_air_nm")
    np.testing.assert_array_equal(intensity.curve(85).response, [20., 40.])
    with pytest.raises(ValueError, match="raw_air_nm"):
        IntensityCalibration.from_npz(path, coordinates="vacuum")
    with pytest.raises(KeyError, match="83"):
        intensity.curve(83)
    np.savez(path, order_numbers=[84, 84])
    with pytest.raises(ValueError, match="unique"):
        IntensityCalibration.from_npz(path, coordinates="raw_air_nm")


def test_monotonicity_and_overlap_midpoints(tmp_path):
    calibration = AryCalibration(BilinearCalibration(0, 2, 0), response())
    with pytest.raises(ValueError, match="vacuum axis"):
        _ = AryReader(measurement(tmp_path), calibration=calibration).orders
    left = OrderData(84, np.array([279., 280., 281.]), np.array([1., 2., 3.]), np.arange(3))
    right = OrderData(83, np.array([280.5, 281.5, 282.5]), np.array([4., 5., 6.]), np.arange(3))
    x, y = AryReader._dissolve_orders([left, right])
    np.testing.assert_array_equal(x, [279., 280., 281.5, 282.5])
    np.testing.assert_array_equal(y, [1., 2., 5., 6.])
    with pytest.raises(ValueError, match="increasing"):
        AryReader._dissolve_orders([left, left])
