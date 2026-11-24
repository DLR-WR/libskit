Tutorials
=========

LIBSkit includes a series of interactive Jupyter notebooks that walk through
the library's features step by step.  The notebooks live in the ``notebooks/``
directory of the repository.

Deeper scientific exploration notebooks (convergence studies, uncertainty
propagation, ChemCam reanalysis, multiplet Boltzmann methods, autodiff
comparisons, etc.) live in the companion `libskit_experiments`_ repository
organised by topic.

.. _libskit_experiments: https://codebase.helmholtz.cloud/christoph.egerland/libskit-experiments

Tutorial 1 – Database Loading and Verification
-----------------------------------------------

Learn how LIBSkit manages the atomic databases that underpin every
calculation.  Topics include inspecting the bundled database path,
verifying file integrity, and overriding the database path when
needed.

.. code-block:: python

    import libskit

    # Databases are loaded automatically on import.
    print(libskit.get_database_path())

    # Verify database integrity
    from libskit.database_verification import verify_databases
    result = verify_databases(libskit.get_database_path())
    print(result.is_valid)

**Key APIs:** ``get_database_path``, ``set_database_path``, ``load_databases``,
``database_verification.verify_databases``

Tutorial 2 – LTE Spectrum Modelling
------------------------------------

Create Local Thermodynamic Equilibrium (LTE) plasma models and
compute synthetic LIBS spectra.  Explore how temperature, electron
density, and elemental composition influence the spectral output.

.. code-block:: python

    import libskit
    import numpy as np

    model = libskit.LTEModel(
        {"Si": 0.72, "Na": 0.09, "Ca": 0.19},
        17300.0, 2.53e23, 2.4e-3
    )

    wavelengths = np.arange(250, 900, 0.05)
    instrument  = libskit.GenericSpectrometer(0.05, 0.001)
    spectrum    = instrument.calculate_spectrum(wavelengths, model)

**Key APIs:** ``LTEModel``, ``GenericSpectrometer``, ``calculate_irradiance``,
``get_population_fractions``

Tutorial 4 – Parameter Optimisation
------------------------------------

Fit LTE model parameters to a measured spectrum using gradient-based
(L-BFGS) and gradient-free (Nelder-Mead) optimisers.  Includes
convergence analysis with multi-start Latin Hypercube Sampling.

.. code-block:: python

    import libskit

    experiment = libskit.Experiment(
        libskit.LossType.IntensityWeightedLoss,
        initial_model, instrument, target_spectrum
    )

    opt = libskit.Optimizer(experiment, algorithm="LD_LBFGS")
    result = opt.optimize()

**Key APIs:** ``Experiment``, ``Optimizer``, ``LossType``,
``convergence_analysis``, ``visualization.plot_optimization_results``

Tutorial 5 – Multi-Layer Plasma Modelling
-----------------------------------------

Build realistic multi-layer plasma simulations where temperature,
density, and composition vary along the optical path.

.. code-block:: python

    import libskit

    layer1 = libskit.LTEModel({"Fe": 1.0}, 12000, 1e23, 1e-3)
    layer2 = libskit.LTEModel({"Fe": 0.8, "Ca": 0.2}, 9000, 5e22, 2e-3)
    layers = libskit.LTELayers([layer1, layer2])

    spectrum = instrument.calculate_spectrum(wavelengths, layers)

**Key APIs:** ``LTELayers``, ``get_parameter_names``, ``get_parameter``,
``set_parameter``

Tutorial 6 – Time-Integrated Modelling
---------------------------------------

Simulate time-integrated LIBS spectra where plasma temperature and
electron density decay asymptotically during the detector gate.

.. code-block:: python

    import libskit

    ti_model = libskit.LTETimeIntegrated(
        {"Fe": 1.0},
        start_temperature=13000, end_temperature=6500,
        tau_temperature=195e-9,
        start_electron_density=4e23, end_electron_density=0.8e23,
        tau_electron_density=90e-9,
        start_length=0.5e-3, end_length=3.0e-3,
        tau_length=109e-9,
        integration_time=1990e-9
    )

    spectrum = instrument.calculate_spectrum(wavelengths, ti_model)

**Key APIs:** ``LTETimeIntegrated``

Tutorial 7 – Loading Measurement Data
--------------------------------------

Load experimental LIBS spectra from Aryelle echelle spectrometers,
apply wavelength calibration and order stitching, and compare with
LTE simulations.

.. code-block:: python

    import libskit

    response = libskit.IntensityCalibration.from_npz(
        "calibration_curve_per_order.npz", coordinates="raw_air_nm")
    wavelength = libskit.PerOrderCalibration.from_csv("raw_to_vacuum.csv")
    reader = libskit.AryReader(
        "measurement.ary",
        calibration=libskit.AryCalibration(wavelength, response),
        background=libskit.ALSBackground(smoothing=1e7, asymmetry=0.001),
        response_coverage="crop",
    )
    spec = reader.spectrum(wavelength_range=(285, 850))  # vacuum nm; selected BEFORE ALS
    cropped = spec.crop(350, 450).normalize("max")

Calibration application
~~~~~~~~~~~~~~~~~~~~~~~

Calibration derivation remains external. No instrument-specific coefficients
are bundled or applied by default. ``AryReader(path)`` now returns raw air
wavelengths; explicit ``wl_correction=(a,b,c)`` retains the deprecated legacy
air-output path. This is a change from the previous hardcoded default correction.
``AryCalibration`` requires both intensity and wavelength data. Its processed
orders and stitched spectrum always use vacuum nm.

Intensity response is interpolated on each order's original raw air grid and
counts are divided by response **before** wavelength relabelling. Both global
``wavelength_nm``/``response`` NPZs and per-order NPZs (``order_numbers``,
``wavelength_nm_order_N``, ``response_order_N``) are supported. A global curve
cannot represent different blaze responses in overlapping orders. Curves must
contain strictly increasing coordinates and finite positive response values.
Unsupported coverage raises by default; explicit ``response_coverage="crop"``
warns and records removed pixels. No response extrapolation is performed.

``BilinearCalibration(a,b,c)`` maps directly to vacuum as
``raw - (a*pixel + b*raw + c)``. ``PerOrderCalibration`` uses
``centre_raw_nm - shift_nm + dispersion*(raw-centre_raw_nm)``. CSV columns are
``order,centre_raw_nm,shift_nm,dispersion,output_medium`` with ``output_medium``
equal to ``vacuum``. Old air-output coefficients cannot be relabelled as vacuum.
Missing orders raise; trend completion must be performed by the external producer.

Optional ALS runs **once on the whole stitched spectrum**, after intensity and
wavelength calibration and stitching. Supply ``spectrum(wavelength_range=(lo, hi))``
to select a usable interval **before ALS**; bounds use the output wavelength
medium (vacuum nm for calibrated imports). By default the entire range is retained.
Finite positive response alone does not establish a usable measurement:
low-response detector edges can amplify noise and bias ALS. Range selection
does not change ``orders`` or ``orders_raw``. ALS operates in sample-index space;
smoothing values need validation when changing sampling. Negative residuals
are preserved. Classic ALS estimates a lower envelope: small ``asymmetry`` can
leave the residual noise systematically positive. Opt in to
``ALSBackground(center_noise=True)`` to refine the baseline with symmetric
weights on noise samples. Local 301-sample median/MAD statistics identify
positive three-sigma peaks; a five-pixel margin excludes their shoulders. The baseline
is still fitted globally with the same smoothing penalty, not by rolling median
or separately per order. Intensities and negative residuals are never clipped.
The default remains classic ALS.

``reader.orders`` returns calibrated orders **without background
subtraction** and exposes ``raw_wavelengths``, ``calibrated_intensities`` and
``excluded_pixels`` alongside the processed arrays. ``orders_raw`` remains
untouched. ``stitch_boundaries`` gives
corrected-vacuum overlap midpoints. Stitching hard-cuts without averaging or
resampling and rejects duplicate/nonmonotonic output wavelengths.

**Key APIs:** ``AryReader``, ``Spectrum``, ``SlopingSpectrometer``,
``vacuum_to_air``, ``air_to_vacuum``
