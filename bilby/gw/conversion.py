"""
A collection of functions to convert between parameters describing
gravitational-wave sources.
"""

import os
import sys
import multiprocessing
import pickle
from functools import lru_cache

import numpy as np
from pandas import DataFrame, Series
from scipy.stats import norm

from .utils import (lalsim_SimNeutronStarEOS4ParamSDGammaCheck,
                    lalsim_SimNeutronStarEOS4ParameterSpectralDecomposition,
                    lalsim_SimNeutronStarEOS4ParamSDViableFamilyCheck,
                    lalsim_SimNeutronStarEOS3PieceDynamicPolytrope,
                    lalsim_SimNeutronStarEOS6ParameterHybrid,
                    lalsim_SimNeutronStarEOS3PieceCausalAnalytic,
                    lalsim_CreateSimNeutronStarFamily,
                    lalsim_SimNeutronStarEOSMaxPseudoEnthalpy,
                    lalsim_SimNeutronStarEOSSpeedOfSoundGeometerized,
                    lalsim_SimNeutronStarFamMinimumMass,
                    lalsim_SimNeutronStarMaximumMass,
                    lalsim_SimNeutronStarRadius,
                    lalsim_SimNeutronStarLoveNumberK2,
                    lalsim_SimNeutronStarFamMassOfCentralPressure,
                    lalsim_SimNeutronStarFamRadiusOfCentralPressure,
                    lalsim_SimNeutronStarFamLoveNumberK2OfCentralPressure,
                    lalsim_SimNeutronStarFamNumberOfBranches,
                    lalsim_SimNeutronStarFamMinCentralPressurePerBranch,
                    lalsim_SimNeutronStarFamMaxCentralPressurePerBranch,
                    lalsim_SimNeutronStarFamMassOfCentralPressurePerBranch,
                    lalsim_SimNeutronStarEOSMinAcausalPseudoEnthalpy,
                    lalsim_SimNeutronStarEOSPseudoEnthalpyOfPressure)

from ..compat.utils import array_module
from ..core.likelihood import MarginalizedLikelihoodReconstructionError
from ..core.utils import logger, solar_mass, gravitational_constant, speed_of_light, command_line_args, safe_file_dump
from ..core.prior import DeltaFunction
from .utils import lalsim_SimInspiralTransformPrecessingNewInitialConditions
from .eos.eos import IntegrateTOV
from .cosmology import get_cosmology, z_at_value


def redshift_to_luminosity_distance(redshift, cosmology=None):
    cosmology = get_cosmology(cosmology)
    return cosmology.luminosity_distance(redshift).value


def redshift_to_comoving_distance(redshift, cosmology=None):
    cosmology = get_cosmology(cosmology)
    return cosmology.comoving_distance(redshift).value


def luminosity_distance_to_redshift(distance, cosmology=None):
    from astropy import units
    cosmology = get_cosmology(cosmology)
    if isinstance(distance, Series):
        distance = distance.values
    return z_at_value(cosmology.luminosity_distance, distance * units.Mpc)


def comoving_distance_to_redshift(distance, cosmology=None):
    from astropy import units
    cosmology = get_cosmology(cosmology)
    if isinstance(distance, Series):
        distance = distance.values
    return z_at_value(cosmology.comoving_distance, distance * units.Mpc)


def comoving_distance_to_luminosity_distance(distance, cosmology=None):
    cosmology = get_cosmology(cosmology)
    redshift = comoving_distance_to_redshift(distance, cosmology)
    return redshift_to_luminosity_distance(redshift, cosmology)


def luminosity_distance_to_comoving_distance(distance, cosmology=None):
    cosmology = get_cosmology(cosmology)
    redshift = luminosity_distance_to_redshift(distance, cosmology)
    return redshift_to_comoving_distance(redshift, cosmology)


_cosmology_docstring = """
Convert from {input} to {output}

Parameters
----------
{input}: float
    The {input} to convert.
cosmology: astropy.cosmology.Cosmology
    The cosmology to use for the transformation.
    See :code:`bilby.gw.cosmology.get_cosmology` for details of how to
    specify this.

Returns
-------
float
    The {output} corresponding to the provided {input}.
"""

for _func in [
    comoving_distance_to_luminosity_distance,
    comoving_distance_to_redshift,
    luminosity_distance_to_comoving_distance,
    luminosity_distance_to_redshift,
    redshift_to_comoving_distance,
    redshift_to_luminosity_distance,
]:
    input, output = _func.__name__.split("_to_")
    _func.__doc__ = _cosmology_docstring.format(input=input, output=output)


def bilby_to_lalsimulation_spins(
    theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2, mass_1, mass_2,
    reference_frequency, phase
):
    """
    Convert from Bilby spin parameters to lalsimulation ones.

    All parameters are defined at the reference frequency and in SI units.

    Parameters
    ==========
    theta_jn: float
        Inclination angle
    phi_jl: float
        Spin phase angle
    tilt_1: float
        Primary object tilt
    tilt_2: float
        Secondary object tilt
    phi_12: float
        Relative spin azimuthal angle
    a_1: float
        Primary dimensionless spin magnitude
    a_2: float
        Secondary dimensionless spin magnitude
    mass_1: float
        Primary mass in SI units
    mass_2: float
        Secondary mass in SI units
    reference_frequency: float
    phase: float
        Orbital phase

    Returns
    =======
    iota: float
        Transformed inclination
    spin_1x, spin_1y, spin_1z, spin_2x, spin_2y, spin_2z: float
        Cartesian spin components
    """
    if (a_1 == 0 or tilt_1 in [0, np.pi]) and (a_2 == 0 or tilt_2 in [0, np.pi]):
        spin_1x = 0
        spin_1y = 0
        spin_1z = a_1 * np.cos(tilt_1)
        spin_2x = 0
        spin_2y = 0
        spin_2z = a_2 * np.cos(tilt_2)
        iota = theta_jn
    else:
        from numbers import Number
        args = (
            theta_jn, phi_jl, tilt_1, tilt_2, phi_12, a_1, a_2, mass_1,
            mass_2, reference_frequency, phase
        )
        float_inputs = all([isinstance(arg, Number) for arg in args])
        if float_inputs:
            func = lalsim_SimInspiralTransformPrecessingNewInitialConditions
        else:
            func = transform_precessing_spins
        iota, spin_1x, spin_1y, spin_1z, spin_2x, spin_2y, spin_2z = func(*args)
    return iota, spin_1x, spin_1y, spin_1z, spin_2x, spin_2y, spin_2z


@np.vectorize
def transform_precessing_spins(*args):
    """
    Vectorized wrapper for
    lalsimulation.SimInspiralTransformPrecessingNewInitialConditions

    For detailed documentation see
    :code:`bilby.gw.conversion.bilby_to_lalsimulation_spins`.
    This will be removed from the public API in a future release.
    """
    return lalsim_SimInspiralTransformPrecessingNewInitialConditions(*args)


def convert_to_lal_binary_black_hole_parameters(parameters):
    """
    Convert parameters we have into parameters we need.

    This is defined by the parameters of bilby.source.lal_binary_black_hole()


    Mass: mass_1, mass_2
    Spin: a_1, a_2, tilt_1, tilt_2, phi_12, phi_jl
    Extrinsic: luminosity_distance, theta_jn, phase, ra, dec, geocent_time, psi

    This involves popping a lot of things from parameters.
    The keys in added_keys should be popped after evaluating the waveform.

    Parameters
    ==========
    parameters: dict
        dictionary of parameter values to convert into the required parameters

    Returns
    =======
    converted_parameters: dict
        dict of the required parameters
    added_keys: list
        keys which are added to parameters during function call
    """
    converted_parameters = parameters.copy()
    original_keys = list(converted_parameters.keys())
    xp = array_module(parameters)
    if 'luminosity_distance' not in original_keys:
        if 'redshift' in converted_parameters.keys():
            converted_parameters['luminosity_distance'] = \
                redshift_to_luminosity_distance(parameters['redshift'])
        elif 'comoving_distance' in converted_parameters.keys():
            converted_parameters['luminosity_distance'] = \
                comoving_distance_to_luminosity_distance(
                    parameters['comoving_distance'])

    for key in original_keys:
        if key[-7:] == '_source':
            if 'redshift' not in converted_parameters.keys():
                converted_parameters['redshift'] =\
                    luminosity_distance_to_redshift(
                        parameters['luminosity_distance'])
            converted_parameters[key[:-7]] = converted_parameters[key] * (
                1 + converted_parameters['redshift'])

    # we do not require the component masses be added if no mass parameters are present
    converted_parameters = generate_component_masses(converted_parameters, require_add=False)

    for idx in ['1', '2']:
        key = 'chi_{}'.format(idx)
        if key in original_keys:
            if "chi_{}_in_plane".format(idx) in original_keys:
                converted_parameters["a_{}".format(idx)] = (
                    converted_parameters[f"chi_{idx}"] ** 2
                    + converted_parameters[f"chi_{idx}_in_plane"] ** 2
                ) ** 0.5
                converted_parameters[f"cos_tilt_{idx}"] = (
                    converted_parameters[f"chi_{idx}"]
                    / converted_parameters[f"a_{idx}"]
                )
            elif "a_{}".format(idx) not in original_keys:
                converted_parameters['a_{}'.format(idx)] = abs(
                    converted_parameters[key])
                converted_parameters['cos_tilt_{}'.format(idx)] = \
                    xp.sign(xp.asarray(converted_parameters[key]))
            else:
                with np.errstate(invalid="raise"):
                    try:
                        converted_parameters[f"cos_tilt_{idx}"] = (
                            converted_parameters[key] / converted_parameters[f"a_{idx}"]
                        )
                    except (FloatingPointError, ZeroDivisionError):
                        logger.debug(
                            "Error in conversion to spherical spin tilt. "
                            "This is often due to the spin parameters being zero. "
                            f"Setting cos_tilt_{idx} = 1."
                        )
                        converted_parameters[f"cos_tilt_{idx}"] = 1.0

    for key in ["phi_jl", "phi_12"]:
        if key not in converted_parameters:
            converted_parameters[key] = 0.0

    for angle in ['tilt_1', 'tilt_2', 'theta_jn']:
        cos_angle = str('cos_' + angle)
        if cos_angle in converted_parameters.keys():
            with np.errstate(invalid="ignore"):
                converted_parameters[angle] = xp.arccos(converted_parameters[cos_angle])

    if "delta_phase" in converted_parameters:
        with np.errstate(invalid="ignore"):
            converted_parameters["phase"] = xp.mod(
                converted_parameters["delta_phase"]
                - xp.sign(xp.cos(converted_parameters["theta_jn"]))
                * converted_parameters["psi"],
                2 * np.pi)
    added_keys = [key for key in converted_parameters.keys()
                  if key not in original_keys]

    return converted_parameters, added_keys


def convert_to_lal_binary_neutron_star_parameters(parameters):
    """
    Convert parameters we have into parameters we need.

    This is defined by the parameters of bilby.source.lal_binary_black_hole()


    Mass: mass_1, mass_2
    Spin: a_1, a_2, tilt_1, tilt_2, phi_12, phi_jl
    Extrinsic: luminosity_distance, theta_jn, phase, ra, dec, geocent_time, psi
    Tidal: lambda_1, lamda_2, lambda_tilde, delta_lambda_tilde

    This involves popping a lot of things from parameters.
    The keys in added_keys should be popped after evaluating the waveform.
    For details on tidal parameters see https://arxiv.org/pdf/1402.5156.pdf.

    Parameters
    ==========
    parameters: dict
        dictionary of parameter values to convert into the required parameters

    Returns
    =======
    converted_parameters: dict
        dict of the required parameters
    added_keys: list
        keys which are added to parameters during function call
    """
    converted_parameters = parameters.copy()
    original_keys = list(converted_parameters.keys())
    converted_parameters, added_keys =\
        convert_to_lal_binary_black_hole_parameters(converted_parameters)

    if not any([key in converted_parameters for key in
                ['lambda_1', 'lambda_2',
                 'lambda_tilde', 'delta_lambda_tilde', 'lambda_symmetric',
                 'eos_polytrope_gamma_0', 'eos_hybrid_gamma_0', 'eos_spectral_pca_gamma_0',
                 'eos_spectral_gamma_0', 'eos_spectral_ln_gamma_0', 'eos_v1']]):
        converted_parameters['lambda_1'] = 0
        converted_parameters['lambda_2'] = 0
        added_keys = added_keys + ['lambda_1', 'lambda_2']
        return converted_parameters, added_keys

    if 'delta_lambda_tilde' in converted_parameters.keys():
        converted_parameters['lambda_1'], converted_parameters['lambda_2'] =\
            lambda_tilde_delta_lambda_tilde_to_lambda_1_lambda_2(
                converted_parameters['lambda_tilde'],
                parameters['delta_lambda_tilde'], converted_parameters['mass_1'],
                converted_parameters['mass_2'])
    elif 'lambda_tilde' in converted_parameters.keys():
        converted_parameters['lambda_1'], converted_parameters['lambda_2'] =\
            lambda_tilde_to_lambda_1_lambda_2(
                converted_parameters['lambda_tilde'],
                converted_parameters['mass_1'], converted_parameters['mass_2'])
    if 'lambda_2' not in converted_parameters.keys() and 'lambda_1' in converted_parameters.keys():
        converted_parameters['lambda_2'] =\
            converted_parameters['lambda_1']\
            * converted_parameters['mass_1']**5\
            / converted_parameters['mass_2']**5
    elif 'lambda_2' in converted_parameters.keys() and converted_parameters['lambda_2'] is None:
        converted_parameters['lambda_2'] =\
            converted_parameters['lambda_1']\
            * converted_parameters['mass_1']**5\
            / converted_parameters['mass_2']**5
    elif 'ns_central_pressure_scale' in converted_parameters.keys() and \
            any(key in converted_parameters for key in SPECTRAL_COORDINATES):
        # the spectral decomposition on the central-pressure path, in any of its coordinate sets
        # (spectral_parameters_to_gammas), with the optional adiabatic-index range keys
        first = next(key for key in SPECTRAL_COORDINATES if key in converted_parameters)
        eos_keys = list(SPECTRAL_COORDINATES[first][0]) + \
            [key for key in SPECTRAL_GAMMA_BOUND_KEYS if key in converted_parameters] + \
            ['ns_central_pressure_ratio', 'ns_central_pressure_scale', 'luminosity_distance']
        float_eos_params = {}
        max_len = 1
        for key in eos_keys:
            try:
                if (len(converted_parameters[key]) > max_len):
                    max_len = len(converted_parameters[key])
            except TypeError:
                float_eos_params[key] = converted_parameters[key]
        if len(float_eos_params) == len(eos_keys):  # case where all params are floats (single sample)
            converted_parameters.update(spectral_central_pressure_sample(converted_parameters))
        else:  # case where some or none are floats (batch of samples)
            for key in float_eos_params.keys():
                converted_parameters[key] = np.ones(max_len) * converted_parameters[key]
            stars = [spectral_central_pressure_sample({key: converted_parameters[key][i] for key in eos_keys})
                     for i in range(max_len)]
            for key in stars[0]:
                converted_parameters[key] = np.array([star[key] for star in stars])
            for key in float_eos_params.keys():
                converted_parameters[key] = float_eos_params[key]
    elif 'eos_spectral_pca_gamma_0' in converted_parameters.keys():  # FIXME: This is a clunky way to do this
        converted_parameters = generate_source_frame_parameters(converted_parameters)
        float_eos_params = {}
        max_len = 1
        eos_keys = ['eos_spectral_pca_gamma_0',
                    'eos_spectral_pca_gamma_1',
                    'eos_spectral_pca_gamma_2',
                    'eos_spectral_pca_gamma_3',
                    'mass_1_source', 'mass_2_source']
        for key in eos_keys:
            try:
                if (len(converted_parameters[key]) > max_len):
                    max_len = len(converted_parameters[key])
            except TypeError:
                float_eos_params[key] = converted_parameters[key]
        if len(float_eos_params) == len(eos_keys):  # case where all eos params are floats (pinned)
            g0, g1, g2, g3 = spectral_pca_to_spectral(
                converted_parameters['eos_spectral_pca_gamma_0'],
                converted_parameters['eos_spectral_pca_gamma_1'],
                converted_parameters['eos_spectral_pca_gamma_2'],
                converted_parameters['eos_spectral_pca_gamma_3'])
            converted_parameters['lambda_1'], converted_parameters['lambda_2'], converted_parameters['eos_check'] = \
                spectral_params_to_lambda_1_lambda_2(
                    g0, g1, g2, g3, converted_parameters['mass_1_source'], converted_parameters['mass_2_source'])
        elif len(float_eos_params) < len(eos_keys):  # case where some or none of the eos params are floats (pinned)
            for key in float_eos_params.keys():
                converted_parameters[key] = np.ones(max_len) * converted_parameters[key]
            g0pca = converted_parameters['eos_spectral_pca_gamma_0']
            g1pca = converted_parameters['eos_spectral_pca_gamma_1']
            g2pca = converted_parameters['eos_spectral_pca_gamma_2']
            g3pca = converted_parameters['eos_spectral_pca_gamma_3']
            m1s = converted_parameters['mass_1_source']
            m2s = converted_parameters['mass_2_source']
            all_lambda_1 = list()
            all_lambda_2 = list()
            all_eos_check = list()
            for (g_0pca, g_1pca, g_2pca, g_3pca, m1_s, m2_s) in zip(g0pca, g1pca, g2pca, g3pca, m1s, m2s):
                g_0, g_1, g_2, g_3 = spectral_pca_to_spectral(g_0pca, g_1pca, g_2pca, g_3pca)
                lambda_1, lambda_2, eos_check = \
                    spectral_params_to_lambda_1_lambda_2(g_0, g_1, g_2, g_3, m1_s, m2_s)
                all_lambda_1.append(lambda_1)
                all_lambda_2.append(lambda_2)
                all_eos_check.append(eos_check)
            converted_parameters['lambda_1'] = np.array(all_lambda_1)
            converted_parameters['lambda_2'] = np.array(all_lambda_2)
            converted_parameters['eos_check'] = np.array(all_eos_check)
            for key in float_eos_params.keys():
                converted_parameters[key] = float_eos_params[key]
    elif 'ns_central_pressure_scale' in converted_parameters.keys() and \
            'eos_polytrope_log10_pressure_1' in converted_parameters.keys():
        # Central-pressure sampling is defined only with the reparameterised joining
        # pressures; without this guard the branch below would run and fail with an
        # unrelated KeyError on the missing source-frame masses.
        raise ValueError(
            "Sampling central pressures (ns_central_pressure_scale / ns_central_pressure_ratio) "
            "requires the EOS joining pressures as eos_polytrope_scaled_pressure_ratio and "
            "eos_polytrope_scaled_pressure_2, not eos_polytrope_log10_pressure_1 / _2.")
    elif 'eos_polytrope_gamma_0' in converted_parameters.keys() and \
            'eos_polytrope_log10_pressure_1' in converted_parameters.keys():
        converted_parameters = generate_source_frame_parameters(converted_parameters)
        float_eos_params = {}
        max_len = 1
        eos_keys = ['eos_polytrope_gamma_0',
                    'eos_polytrope_gamma_1',
                    'eos_polytrope_gamma_2',
                    'eos_polytrope_log10_pressure_1',
                    'eos_polytrope_log10_pressure_2',
                    'mass_1_source', 'mass_2_source']
        for key in eos_keys:
            try:
                if (len(converted_parameters[key]) > max_len):
                    max_len = len(converted_parameters[key])
            except TypeError:
                float_eos_params[key] = converted_parameters[key]
        if len(float_eos_params) == len(eos_keys):  # case where all eos params are floats (pinned)
            converted_parameters['lambda_1'], converted_parameters['lambda_2'], converted_parameters['eos_check'] = \
                polytrope_or_causal_params_to_lambda_1_lambda_2(
                    converted_parameters['eos_polytrope_gamma_0'],
                    converted_parameters['eos_polytrope_log10_pressure_1'],
                    converted_parameters['eos_polytrope_gamma_1'],
                    converted_parameters['eos_polytrope_log10_pressure_2'],
                    converted_parameters['eos_polytrope_gamma_2'],
                    converted_parameters['mass_1_source'],
                    converted_parameters['mass_2_source'],
                    causal=0)
        elif len(float_eos_params) < len(eos_keys):  # case where some or none are floats (pinned)
            for key in float_eos_params.keys():
                converted_parameters[key] = np.ones(max_len) * converted_parameters[key]
            pg0 = converted_parameters['eos_polytrope_gamma_0']
            pg1 = converted_parameters['eos_polytrope_gamma_1']
            pg2 = converted_parameters['eos_polytrope_gamma_2']
            logp1 = converted_parameters['eos_polytrope_log10_pressure_1']
            logp2 = converted_parameters['eos_polytrope_log10_pressure_2']
            m1s = converted_parameters['mass_1_source']
            m2s = converted_parameters['mass_2_source']
            all_lambda_1 = np.empty(0)
            all_lambda_2 = np.empty(0)
            all_eos_check = np.empty(0, dtype=bool)
            for (pg_0, pg_1, pg_2, logp_1, logp_2, m1_s, m2_s) in zip(pg0, pg1, pg2, logp1, logp2, m1s, m2s):
                lambda_1, lambda_2, eos_check = \
                    polytrope_or_causal_params_to_lambda_1_lambda_2(
                        pg_0, logp_1, pg_1, logp_2, pg_2, m1_s, m2_s, causal=0)
                all_lambda_1 = np.append(all_lambda_1, lambda_1)
                all_lambda_2 = np.append(all_lambda_2, lambda_2)
                all_eos_check = np.append(all_eos_check, eos_check)
            converted_parameters['lambda_1'] = all_lambda_1
            converted_parameters['lambda_2'] = all_lambda_2
            converted_parameters['eos_check'] = all_eos_check
            for key in float_eos_params.keys():
                converted_parameters[key] = float_eos_params[key]
    elif 'ns_central_pressure_scale' in converted_parameters.keys() and \
            'eos_polytrope_gamma_0' in converted_parameters.keys():
        float_eos_params = {}
        max_len = 1
        eos_keys = ['eos_polytrope_gamma_0',
                    'eos_polytrope_gamma_1',
                    'eos_polytrope_gamma_2',
                    'eos_polytrope_scaled_pressure_ratio',
                    'eos_polytrope_scaled_pressure_2',
                    'ns_central_pressure_ratio',
                    'ns_central_pressure_scale',
                    'luminosity_distance']
        for key in eos_keys:
            try:
                if (len(converted_parameters[key]) > max_len):
                    max_len = len(converted_parameters[key])
            except TypeError:
                float_eos_params[key] = converted_parameters[key]
        if len(float_eos_params) == len(eos_keys):  # case where all params are floats (single sample)
            logp1, logp2 = log_pressure_reparameterization_conversion(
                converted_parameters['eos_polytrope_scaled_pressure_ratio'],
                converted_parameters['eos_polytrope_scaled_pressure_2'])
            log10_ns_cp1, log10_ns_cp2 = central_pressure_reparameterization_conversion(
                converted_parameters['ns_central_pressure_ratio'],
                converted_parameters['ns_central_pressure_scale'])
            mass_1_source, mass_2_source, lambda_1, lambda_2, eos_check = \
                polytrope_central_pressures_to_masses_and_lambdas(
                    converted_parameters['eos_polytrope_gamma_0'],
                    logp1,
                    converted_parameters['eos_polytrope_gamma_1'],
                    logp2,
                    converted_parameters['eos_polytrope_gamma_2'],
                    log10_ns_cp1,
                    log10_ns_cp2)
            redshift = luminosity_distance_to_redshift(converted_parameters['luminosity_distance'])
            converted_parameters['redshift'] = redshift
            converted_parameters['mass_1_source'] = mass_1_source
            converted_parameters['mass_2_source'] = mass_2_source
            converted_parameters['mass_1'] = mass_1_source * (1.0 + redshift)
            converted_parameters['mass_2'] = mass_2_source * (1.0 + redshift)
            converted_parameters['lambda_1'] = lambda_1
            converted_parameters['lambda_2'] = lambda_2
            converted_parameters['eos_check'] = eos_check
        elif len(float_eos_params) < len(eos_keys):  # case where some or none are floats (batch of samples)
            for key in float_eos_params.keys():
                converted_parameters[key] = np.ones(max_len) * converted_parameters[key]
            pg0 = converted_parameters['eos_polytrope_gamma_0']
            pg1 = converted_parameters['eos_polytrope_gamma_1']
            pg2 = converted_parameters['eos_polytrope_gamma_2']
            scaledratio = converted_parameters['eos_polytrope_scaled_pressure_ratio']
            scaled_p2 = converted_parameters['eos_polytrope_scaled_pressure_2']
            ns_cp_ratio = converted_parameters['ns_central_pressure_ratio']
            ns_cp_scale = converted_parameters['ns_central_pressure_scale']
            lum_dist = converted_parameters['luminosity_distance']
            all_mass_1_source = np.empty(0)
            all_mass_2_source = np.empty(0)
            all_lambda_1 = np.empty(0)
            all_lambda_2 = np.empty(0)
            all_eos_check = np.empty(0, dtype=bool)
            all_redshift = np.empty(0)
            all_mass_1 = np.empty(0)
            all_mass_2 = np.empty(0)
            for (pg_0, pg_1, pg_2, scaled_ratio, scaled_p_2, ns_r, ns_s, ld) in zip(
                    pg0, pg1, pg2, scaledratio, scaled_p2, ns_cp_ratio, ns_cp_scale, lum_dist):
                logp_1, logp_2 = log_pressure_reparameterization_conversion(scaled_ratio, scaled_p_2)
                log10_ns_cp_1, log10_ns_cp_2 = central_pressure_reparameterization_conversion(ns_r, ns_s)
                m1s, m2s, lam1, lam2, eos_chk = polytrope_central_pressures_to_masses_and_lambdas(
                    pg_0, logp_1, pg_1, logp_2, pg_2, log10_ns_cp_1, log10_ns_cp_2)
                z = luminosity_distance_to_redshift(ld)
                all_mass_1_source = np.append(all_mass_1_source, m1s)
                all_mass_2_source = np.append(all_mass_2_source, m2s)
                all_lambda_1 = np.append(all_lambda_1, lam1)
                all_lambda_2 = np.append(all_lambda_2, lam2)
                all_eos_check = np.append(all_eos_check, eos_chk)
                all_redshift = np.append(all_redshift, z)
                all_mass_1 = np.append(all_mass_1, m1s * (1.0 + z))
                all_mass_2 = np.append(all_mass_2, m2s * (1.0 + z))
            converted_parameters['mass_1_source'] = all_mass_1_source
            converted_parameters['mass_2_source'] = all_mass_2_source
            converted_parameters['lambda_1'] = all_lambda_1
            converted_parameters['lambda_2'] = all_lambda_2
            converted_parameters['eos_check'] = all_eos_check
            converted_parameters['redshift'] = all_redshift
            converted_parameters['mass_1'] = all_mass_1
            converted_parameters['mass_2'] = all_mass_2
            for key in float_eos_params.keys():
                converted_parameters[key] = float_eos_params[key]
    elif 'ns_central_pressure_scale' in converted_parameters.keys() and \
            'eos_hybrid_gamma_0' in converted_parameters.keys():
        float_eos_params = {}
        max_len = 1
        eos_keys = ['eos_hybrid_gamma_0',
                    'eos_hybrid_gamma_1',
                    'eos_hybrid_scaled_pressure_ratio',
                    'eos_hybrid_scaled_pressure_t',
                    'eos_hybrid_energy_jump',
                    'eos_hybrid_cs2',
                    'ns_central_pressure_ratio',
                    'ns_central_pressure_scale',
                    'luminosity_distance']
        for key in eos_keys:
            try:
                if (len(converted_parameters[key]) > max_len):
                    max_len = len(converted_parameters[key])
            except TypeError:
                float_eos_params[key] = converted_parameters[key]
        if len(float_eos_params) == len(eos_keys):  # case where all params are floats (single sample)
            logp1, logpt = log_pressure_reparameterization_conversion(
                converted_parameters['eos_hybrid_scaled_pressure_ratio'],
                converted_parameters['eos_hybrid_scaled_pressure_t'])
            log10_ns_cp1, log10_ns_cp2 = central_pressure_reparameterization_conversion(
                converted_parameters['ns_central_pressure_ratio'],
                converted_parameters['ns_central_pressure_scale'])
            mass_1_source, mass_2_source, lambda_1, lambda_2, eos_check = \
                hybrid_central_pressures_to_masses_and_lambdas(
                    converted_parameters['eos_hybrid_gamma_0'],
                    logp1,
                    converted_parameters['eos_hybrid_gamma_1'],
                    logpt,
                    converted_parameters['eos_hybrid_energy_jump'],
                    converted_parameters['eos_hybrid_cs2'],
                    log10_ns_cp1,
                    log10_ns_cp2)
            redshift = luminosity_distance_to_redshift(converted_parameters['luminosity_distance'])
            converted_parameters['redshift'] = redshift
            converted_parameters['mass_1_source'] = mass_1_source
            converted_parameters['mass_2_source'] = mass_2_source
            converted_parameters['mass_1'] = mass_1_source * (1.0 + redshift)
            converted_parameters['mass_2'] = mass_2_source * (1.0 + redshift)
            converted_parameters['lambda_1'] = lambda_1
            converted_parameters['lambda_2'] = lambda_2
            converted_parameters['eos_check'] = eos_check
        elif len(float_eos_params) < len(eos_keys):  # case where some or none are floats (batch of samples)
            for key in float_eos_params.keys():
                converted_parameters[key] = np.ones(max_len) * converted_parameters[key]
            pg0 = converted_parameters['eos_hybrid_gamma_0']
            pg1 = converted_parameters['eos_hybrid_gamma_1']
            scaledratio = converted_parameters['eos_hybrid_scaled_pressure_ratio']
            scaled_pt = converted_parameters['eos_hybrid_scaled_pressure_t']
            deps = converted_parameters['eos_hybrid_energy_jump']
            cs2 = converted_parameters['eos_hybrid_cs2']
            ns_cp_ratio = converted_parameters['ns_central_pressure_ratio']
            ns_cp_scale = converted_parameters['ns_central_pressure_scale']
            lum_dist = converted_parameters['luminosity_distance']
            all_mass_1_source = np.empty(0)
            all_mass_2_source = np.empty(0)
            all_lambda_1 = np.empty(0)
            all_lambda_2 = np.empty(0)
            all_eos_check = np.empty(0, dtype=bool)
            all_redshift = np.empty(0)
            all_mass_1 = np.empty(0)
            all_mass_2 = np.empty(0)
            for (pg_0, pg_1, scaled_ratio, scaled_p_t, dps, css, ns_r, ns_s, ld) in zip(
                    pg0, pg1, scaledratio, scaled_pt, deps, cs2, ns_cp_ratio, ns_cp_scale, lum_dist):
                logp_1, logp_t = log_pressure_reparameterization_conversion(scaled_ratio, scaled_p_t)
                log10_ns_cp_1, log10_ns_cp_2 = central_pressure_reparameterization_conversion(ns_r, ns_s)
                m1s, m2s, lam1, lam2, eos_chk = hybrid_central_pressures_to_masses_and_lambdas(
                    pg_0, logp_1, pg_1, logp_t, dps, css, log10_ns_cp_1, log10_ns_cp_2)
                z = luminosity_distance_to_redshift(ld)
                all_mass_1_source = np.append(all_mass_1_source, m1s)
                all_mass_2_source = np.append(all_mass_2_source, m2s)
                all_lambda_1 = np.append(all_lambda_1, lam1)
                all_lambda_2 = np.append(all_lambda_2, lam2)
                all_eos_check = np.append(all_eos_check, eos_chk)
                all_redshift = np.append(all_redshift, z)
                all_mass_1 = np.append(all_mass_1, m1s * (1.0 + z))
                all_mass_2 = np.append(all_mass_2, m2s * (1.0 + z))
            converted_parameters['mass_1_source'] = all_mass_1_source
            converted_parameters['mass_2_source'] = all_mass_2_source
            converted_parameters['lambda_1'] = all_lambda_1
            converted_parameters['lambda_2'] = all_lambda_2
            converted_parameters['eos_check'] = all_eos_check
            converted_parameters['redshift'] = all_redshift
            converted_parameters['mass_1'] = all_mass_1
            converted_parameters['mass_2'] = all_mass_2
            for key in float_eos_params.keys():
                converted_parameters[key] = float_eos_params[key]
    elif 'eos_polytrope_gamma_0' in converted_parameters.keys() and \
            'eos_polytrope_scaled_pressure_ratio' in converted_parameters.keys():
        converted_parameters = generate_source_frame_parameters(converted_parameters)
        float_eos_params = {}
        max_len = 1
        eos_keys = ['eos_polytrope_gamma_0',
                    'eos_polytrope_gamma_1',
                    'eos_polytrope_gamma_2',
                    'eos_polytrope_scaled_pressure_ratio',
                    'eos_polytrope_scaled_pressure_2',
                    'mass_1_source', 'mass_2_source']
        for key in eos_keys:
            try:
                if (len(converted_parameters[key]) > max_len):
                    max_len = len(converted_parameters[key])
            except TypeError:
                float_eos_params[key] = converted_parameters[key]
        if len(float_eos_params) == len(eos_keys):  # case where all eos params are floats (pinned)
            logp1, logp2 = log_pressure_reparameterization_conversion(
                converted_parameters['eos_polytrope_scaled_pressure_ratio'],
                converted_parameters['eos_polytrope_scaled_pressure_2'])
            converted_parameters['lambda_1'], converted_parameters['lambda_2'], converted_parameters['eos_check'] = \
                polytrope_or_causal_params_to_lambda_1_lambda_2(
                    converted_parameters['eos_polytrope_gamma_0'],
                    logp1,
                    converted_parameters['eos_polytrope_gamma_1'],
                    logp2,
                    converted_parameters['eos_polytrope_gamma_2'],
                    converted_parameters['mass_1_source'],
                    converted_parameters['mass_2_source'],
                    causal=0)
        elif len(float_eos_params) < len(eos_keys):  # case where some or none are floats (pinned)
            for key in float_eos_params.keys():
                converted_parameters[key] = np.ones(max_len) * converted_parameters[key]
            pg0 = converted_parameters['eos_polytrope_gamma_0']
            pg1 = converted_parameters['eos_polytrope_gamma_1']
            pg2 = converted_parameters['eos_polytrope_gamma_2']
            scaledratio = converted_parameters['eos_polytrope_scaled_pressure_ratio']
            scaled_p2 = converted_parameters['eos_polytrope_scaled_pressure_2']
            m1s = converted_parameters['mass_1_source']
            m2s = converted_parameters['mass_2_source']
            all_lambda_1 = np.empty(0)
            all_lambda_2 = np.empty(0)
            all_eos_check = np.empty(0, dtype=bool)
            for (pg_0, pg_1, pg_2, scaled_ratio, scaled_p_2, m1_s,
                    m2_s) in zip(pg0, pg1, pg2, scaledratio, scaled_p2, m1s, m2s):
                logp_1, logp_2 = log_pressure_reparameterization_conversion(scaled_ratio, scaled_p_2)
                lambda_1, lambda_2, eos_check = \
                    polytrope_or_causal_params_to_lambda_1_lambda_2(
                        pg_0, logp_1, pg_1, logp_2, pg_2, m1_s, m2_s, causal=0)
                all_lambda_1 = np.append(all_lambda_1, lambda_1)
                all_lambda_2 = np.append(all_lambda_2, lambda_2)
                all_eos_check = np.append(all_eos_check, eos_check)
            converted_parameters['lambda_1'] = all_lambda_1
            converted_parameters['lambda_2'] = all_lambda_2
            converted_parameters['eos_check'] = all_eos_check
            for key in float_eos_params.keys():
                converted_parameters[key] = float_eos_params[key]
    elif 'eos_v1' in converted_parameters.keys():
        converted_parameters = generate_source_frame_parameters(converted_parameters)
        float_eos_params = {}
        max_len = 1
        eos_keys = ['eos_v1',
                    'eos_v2',
                    'eos_v3',
                    'eos_log10_pressure1_cgs',
                    'eos_log10_pressure2_cgs',
                    'mass_1_source', 'mass_2_source']
        for key in eos_keys:
            try:
                if (len(converted_parameters[key]) > max_len):
                    max_len = len(converted_parameters[key])
            except TypeError:
                float_eos_params[key] = converted_parameters[key]
        if len(float_eos_params) == len(eos_keys):  # case where all eos params are floats (pinned)
            converted_parameters['lambda_1'], converted_parameters['lambda_2'], converted_parameters['eos_check'] = \
                polytrope_or_causal_params_to_lambda_1_lambda_2(
                    converted_parameters['eos_v1'],
                    converted_parameters['eos_log10_pressure1_cgs'],
                    converted_parameters['eos_v2'],
                    converted_parameters['eos_log10_pressure2_cgs'],
                    converted_parameters['eos_v3'],
                    converted_parameters['mass_1_source'],
                    converted_parameters['mass_2_source'],
                    causal=1)
        elif len(float_eos_params) < len(eos_keys):  # case where some or none are floats (pinned)
            for key in float_eos_params.keys():
                converted_parameters[key] = np.ones(max_len) * converted_parameters[key]
            v1 = converted_parameters['eos_v1']
            v2 = converted_parameters['eos_v2']
            v3 = converted_parameters['eos_v3']
            logp1 = converted_parameters['eos_log10_pressure1_cgs']
            logp2 = converted_parameters['eos_log10_pressure2_cgs']
            m1s = converted_parameters['mass_1_source']
            m2s = converted_parameters['mass_2_source']
            all_lambda_1 = np.empty(0)
            all_lambda_2 = np.empty(0)
            all_eos_check = np.empty(0, dtype=bool)
            for (v_1, v_2, v_3, logp_1, logp_2, m1_s, m2_s) in zip(v1, v2, v3, logp1, logp2, m1s, m2s):
                lambda_1, lambda_2, eos_check = \
                    polytrope_or_causal_params_to_lambda_1_lambda_2(
                        v_1, logp_1, v_2, logp_2, v_3, m1_s, m2_s, causal=1)
                all_lambda_1 = np.append(all_lambda_1, lambda_1)
                all_lambda_2 = np.append(all_lambda_2, lambda_2)
                all_eos_check = np.append(all_eos_check, eos_check)
            converted_parameters['lambda_1'] = all_lambda_1
            converted_parameters['lambda_2'] = all_lambda_2
            converted_parameters['eos_check'] = all_eos_check
            for key in float_eos_params.keys():
                converted_parameters[key] = float_eos_params[key]
    elif 'lambda_symmetric' in converted_parameters.keys():
        if 'lambda_antisymmetric' in converted_parameters.keys():
            converted_parameters['lambda_1'], converted_parameters['lambda_2'] =\
                lambda_symmetric_lambda_antisymmetric_to_lambda_1_lambda_2(
                    converted_parameters['lambda_symmetric'],
                    converted_parameters['lambda_antisymmetric'])
        elif 'mass_ratio' in converted_parameters.keys():
            if 'binary_love_uniform' in converted_parameters.keys():
                converted_parameters['lambda_1'], converted_parameters['lambda_2'] =\
                    binary_love_lambda_symmetric_to_lambda_1_lambda_2_manual_marginalisation(
                        converted_parameters['binary_love_uniform'],
                        converted_parameters['lambda_symmetric'],
                        converted_parameters['mass_ratio'])
            else:
                converted_parameters['lambda_1'], converted_parameters['lambda_2'] =\
                    binary_love_lambda_symmetric_to_lambda_1_lambda_2_automatic_marginalisation(
                        converted_parameters['lambda_symmetric'],
                        converted_parameters['mass_ratio'])

    added_keys = [key for key in converted_parameters.keys()
                  if key not in original_keys]

    return converted_parameters, added_keys


def log_pressure_reparameterization_conversion(scaled_pressure_ratio, scaled_pressure_2, minimum_pressure=33.0):
    '''
    Converts the reparameterization joining pressures from
        (scaled_pressure_ratio,scaled_pressure_2) to (log10_pressure_1,log10_pressure_2).
    This reparameterization with a triangular prior (with mode = max)  on scaled_pressure_2
        and a uniform prior on scaled_pressure_ratio
        mimics identical uniform priors on log10_pressure_1 and log10_pressure_2
        where samples with log10_pressure_2 > log10_pressure_1 are rejected.
    This reparameterization allows for a faster initialization.
    The default minimum log10_pressure of 33 (in cgs units) is chosen to be slightly higher than the low-density
        crust EOS that is stitched to the dynamic polytrope EOS model in LALSimulation.

    Parameters
    ----------
    scaled_pressure_ratio, scaled_pressure_2: float
        reparameterizations of the dividing pressures
    minimum_pressure: float, optional
        log10 of the pressure (cgs units) that scaled_pressure_2 = 0 corresponds to; default 33.0

    Returns
    -------
    log10_pressure_1, log10_pressure_2: float
        joining pressures in the original parameterization

    '''
    log10_pressure_1 = (scaled_pressure_ratio * scaled_pressure_2) + minimum_pressure
    log10_pressure_2 = minimum_pressure + scaled_pressure_2

    return log10_pressure_1, log10_pressure_2


def log_pressure_reparameterization_inverse(log10_pressure_1, log10_pressure_2, minimum_pressure=33.0):
    '''
    Inverse of log_pressure_reparameterization_conversion: the sampled
        (scaled_pressure_ratio, scaled_pressure_2) of the joining pressures
        (log10_pressure_1, log10_pressure_2). Use it to write an injection or an
        initial sample in the sampled parameters with the same offset the
        conversion applies.

    Parameters
    ----------
    log10_pressure_1, log10_pressure_2: float
        joining pressures in log10 cgs units, log10_pressure_1 <= log10_pressure_2
    minimum_pressure: float, optional
        log10 of the pressure (cgs units) that scaled_pressure_2 = 0 corresponds to; default 33.0

    Returns
    -------
    scaled_pressure_ratio, scaled_pressure_2: float
        reparameterizations of the dividing pressures

    Raises
    ------
    ValueError
        if log10_pressure_2 is not above minimum_pressure or log10_pressure_1 is not between them,
        since no sampled point in the prior ranges maps there

    '''
    scaled_pressure_2 = log10_pressure_2 - minimum_pressure
    if scaled_pressure_2 <= 0:
        raise ValueError(f"log10_pressure_2 = {log10_pressure_2} must be above the offset {minimum_pressure}")
    scaled_pressure_ratio = (log10_pressure_1 - minimum_pressure) / scaled_pressure_2
    if not 0 <= scaled_pressure_ratio <= 1:
        raise ValueError(f"log10_pressure_1 = {log10_pressure_1} must lie between the offset {minimum_pressure} "
                         f"and log10_pressure_2 = {log10_pressure_2}")
    return scaled_pressure_ratio, scaled_pressure_2


def spectral_pca_to_spectral(gamma_pca_0, gamma_pca_1, gamma_pca_2, gamma_pca_3):
    '''
    Change of basis on parameter space
        from an efficient space to sample in (sample space)
        to the space used in spectral eos model (model space).
    Uses principle component analysis (PCA) to sample spectral gamma parameters more efficiently.
    See arxiv:2001.01747 for the PCA conversion transformation matrix, mean, and standard deviation.
    (Note that this transformation matrix is the inverse of the one referenced
        in order to perform the inverse transformation.)

    Parameters
    ----------
    gamma_pca_0, gamma_pca_1, gamma_pca_2, gamma_pca_3: float
        Spectral gamma PCA parameters to be converted to spectral gamma parameters.

    Returns
    -------
    converted_gamma_parameters:  np.array()
        array of gamma_0, gamma_1, gamma_2, gamma_3 in model space

    '''
    xp = array_module(gamma_pca_0)
    sampled_pca_gammas = xp.asarray([gamma_pca_0, gamma_pca_1, gamma_pca_2, gamma_pca_3])
    transformation_matrix = xp.asarray(
        [
            [0.43801, -0.76705, 0.45143, 0.12646],
            [-0.53573, 0.17169, 0.67968, 0.47070],
            [0.52660, 0.31255, -0.19454, 0.76626],
            [-0.49379, -0.53336, -0.54444, 0.41868]
        ]
    )

    model_space_mean = xp.asarray([0.89421, 0.33878, -0.07894, 0.00393])
    model_space_standard_deviation = xp.asarray([0.35700, 0.25769, 0.05452, 0.00312])
    converted_gamma_parameters = \
        model_space_mean + model_space_standard_deviation * (transformation_matrix @ sampled_pca_gammas)

    return converted_gamma_parameters


# The spectral decomposition's table in lalsimulation runs from p_0 = 4.43784199e-13 (geometric units,
# 10^31.73 Pa, the top of the SLy crust) to p_0 exp(SPECTRAL_X_MAX) in x = ln(p / p_0), and its
# SimNeutronStarEOS4ParamSDGammaCheck tests the adiabatic index on the 500-point grid x_i = i dx against the
# fixed range [0.6, 4.5] (LALSimNeutronStarEOSSpectralDecomposition.c). spectral_adiabatic_index_check is that
# test with the range as arguments.
SPECTRAL_X_MAX = 12.3081
SPECTRAL_CHECK_X = (SPECTRAL_X_MAX / 500) * np.arange(500)
SPECTRAL_GAMMA_MINIMUM = 0.6
SPECTRAL_GAMMA_MAXIMUM = 4.5
# The node coordinates of the spectral decomposition: ln Gamma at four pressures equally spaced in x between the
# crust and the top of the table (log10 p = 31.73, 33.51, 35.29, 37.08 Pa). The gammas are the cubic through
# the nodes, a fixed linear map: ln Gamma(nodes) = SPECTRAL_NODE_MATRIX @ gamma. Uniform priors on the node
# coordinates over [ln gamma_minimum, ln gamma_maximum] are uniform on the gammas over every cubic that meets
# the adiabatic-index range at the nodes, so the prior is set by that range alone.
SPECTRAL_NODES_X = np.linspace(0.0, SPECTRAL_X_MAX, 4)
SPECTRAL_NODE_MATRIX = np.vander(SPECTRAL_NODES_X, 4, increasing=True)
# the coordinate sets the central-pressure path accepts, first key to the map onto the gammas
SPECTRAL_COORDINATES = {
    'eos_spectral_gamma_0': (['eos_spectral_gamma_{}'.format(i) for i in range(4)], None),
    'eos_spectral_ln_gamma_0': (['eos_spectral_ln_gamma_{}'.format(i) for i in range(4)], 'spectral_nodes_to_spectral'),
    'eos_spectral_pca_gamma_0': (['eos_spectral_pca_gamma_{}'.format(i) for i in range(4)], 'spectral_pca_to_spectral'),
}
SPECTRAL_GAMMA_BOUND_KEYS = ['eos_spectral_gamma_minimum', 'eos_spectral_gamma_maximum']


def spectral_adiabatic_index(gamma_0, gamma_1, gamma_2, gamma_3, x):
    """
    The adiabatic index Gamma(x) = exp(gamma_0 + gamma_1 x + gamma_2 x^2 + gamma_3 x^3) of the spectral
    decomposition at x = ln(p / p_0).

    Parameters
    ----------
    gamma_0, gamma_1, gamma_2, gamma_3: float
        Spectral decomposition parameters (model space).
    x: float or array_like
        ln(p / p_0), 0 at the top of the crust and SPECTRAL_X_MAX at the top of the table.

    Returns
    -------
    float or array
    """
    return np.exp(np.polyval([gamma_3, gamma_2, gamma_1, gamma_0], x))


def spectral_adiabatic_index_check(gamma_0, gamma_1, gamma_2, gamma_3,
                                   gamma_minimum=SPECTRAL_GAMMA_MINIMUM, gamma_maximum=SPECTRAL_GAMMA_MAXIMUM):
    """
    lalsimulation's admissibility test of a spectral EOS with an adjustable range: the adiabatic index must
    stay within [gamma_minimum, gamma_maximum] on the 500-point grid of SimNeutronStarEOS4ParamSDGammaCheck,
    whose own range is fixed at [0.6, 4.5] (the defaults here, with which the two tests agree).

    Parameters
    ----------
    gamma_0, gamma_1, gamma_2, gamma_3: float
        Spectral decomposition parameters (model space).
    gamma_minimum, gamma_maximum: float
        Admissible range of the adiabatic index.

    Returns
    -------
    bool
    """
    gamma = spectral_adiabatic_index(gamma_0, gamma_1, gamma_2, gamma_3, SPECTRAL_CHECK_X)
    return bool(np.all(gamma >= gamma_minimum) and np.all(gamma <= gamma_maximum))


def spectral_nodes_to_spectral(ln_gamma_0, ln_gamma_1, ln_gamma_2, ln_gamma_3):
    """
    The spectral decomposition parameters of the cubic ln Gamma(x) through the four nodes: the inverse of
    spectral_to_spectral_nodes.

    Parameters
    ----------
    ln_gamma_0, ln_gamma_1, ln_gamma_2, ln_gamma_3: float
        ln of the adiabatic index at the nodes SPECTRAL_NODES_X (log10 p = 31.73, 33.51, 35.29, 37.08 Pa).

    Returns
    -------
    gamma_0, gamma_1, gamma_2, gamma_3: array
        Spectral decomposition parameters (model space).
    """
    return np.linalg.solve(SPECTRAL_NODE_MATRIX, np.asarray([ln_gamma_0, ln_gamma_1, ln_gamma_2, ln_gamma_3],
                                                            dtype=float))


def spectral_to_spectral_nodes(gamma_0, gamma_1, gamma_2, gamma_3):
    """
    The node coordinates of a spectral EOS, ln Gamma at the four nodes SPECTRAL_NODES_X: the inverse of
    spectral_nodes_to_spectral.

    Parameters
    ----------
    gamma_0, gamma_1, gamma_2, gamma_3: float
        Spectral decomposition parameters (model space).

    Returns
    -------
    ln_gamma_0, ln_gamma_1, ln_gamma_2, ln_gamma_3: array
    """
    return SPECTRAL_NODE_MATRIX @ np.asarray([gamma_0, gamma_1, gamma_2, gamma_3], dtype=float)


def spectral_parameters_to_gammas(parameters):
    """
    The four spectral decomposition parameters (model space) of a sample in any of the coordinate sets the
    central-pressure path accepts: eos_spectral_gamma_0..3 (model space), eos_spectral_ln_gamma_0..3 (the node
    coordinates, spectral_nodes_to_spectral) or eos_spectral_pca_gamma_0..3 (the PCA coordinates,
    spectral_pca_to_spectral).

    Parameters
    ----------
    parameters: dict
        A single sample (scalar values).

    Returns
    -------
    gamma_0, gamma_1, gamma_2, gamma_3: float
    keys: list
        The four keys the sample holds.
    """
    for first, (keys, converter) in SPECTRAL_COORDINATES.items():
        if first in parameters:
            values = [parameters[key] for key in keys]
            if converter is not None:
                values = globals()[converter](*values)
            return tuple(float(v) for v in values), keys
    raise KeyError("no spectral decomposition parameters in the sample")


def spectral_adiabatic_index_range(parameters):
    """
    The admissible range of the adiabatic index a sample asks for: the optional keys eos_spectral_gamma_minimum
    and eos_spectral_gamma_maximum (fixed priors in a run), lalsimulation's 0.6 and 4.5 when absent.

    Parameters
    ----------
    parameters: dict

    Returns
    -------
    gamma_minimum, gamma_maximum: float
    """
    return (float(parameters.get('eos_spectral_gamma_minimum', SPECTRAL_GAMMA_MINIMUM)),
            float(parameters.get('eos_spectral_gamma_maximum', SPECTRAL_GAMMA_MAXIMUM)))


def spectral_central_pressure_sample(sample):
    """
    One sample of the spectral decomposition on the central-pressure path: the gammas from whichever
    coordinates the sample holds, the central pressures from ns_central_pressure_ratio and
    ns_central_pressure_scale, the stars from spectral_central_pressures_to_masses_and_lambdas, the
    detector-frame masses from the sampled luminosity distance.

    Parameters
    ----------
    sample: dict
        Scalar values of the spectral coordinates, the optional adiabatic-index range keys,
        ns_central_pressure_ratio, ns_central_pressure_scale and luminosity_distance.

    Returns
    -------
    dict
        mass_1_source, mass_2_source, lambda_1, lambda_2, eos_check, redshift, mass_1, mass_2
    """
    gammas, _ = spectral_parameters_to_gammas(sample)
    gamma_minimum, gamma_maximum = spectral_adiabatic_index_range(sample)
    log10_ns_cp_1, log10_ns_cp_2 = central_pressure_reparameterization_conversion(
        sample['ns_central_pressure_ratio'], sample['ns_central_pressure_scale'])
    mass_1_source, mass_2_source, lambda_1, lambda_2, eos_check = \
        spectral_central_pressures_to_masses_and_lambdas(
            *gammas, float(log10_ns_cp_1), float(log10_ns_cp_2), gamma_minimum, gamma_maximum)
    redshift = float(luminosity_distance_to_redshift(sample['luminosity_distance']))
    return dict(mass_1_source=mass_1_source, mass_2_source=mass_2_source, lambda_1=lambda_1, lambda_2=lambda_2,
                eos_check=eos_check, redshift=redshift,
                mass_1=mass_1_source * (1.0 + redshift), mass_2=mass_2_source * (1.0 + redshift))


def spectral_params_to_lambda_1_lambda_2(gamma_0, gamma_1, gamma_2, gamma_3, mass_1_source, mass_2_source):
    '''
    Converts from the 4 spectral decomposition parameters and the source masses
    to the tidal deformability parameters.

    Parameters
    ----------
    gamma_0, gamma_1, gamma_2, gamma_3: float
        sampled spectral decomposition parameters
    mass_1_source, mass_2_source: float
        sampled component mass parameters converted to source frame in solar masses

    Returns
    -------
    lambda_1, lambda_2: float
        component tidal deformability parameters
    eos_check: bool
        whether or not the equation of state is viable /
            if eos_check = False, lambdas are 0 and the sample is rejected.

    '''
    eos_check = True
    if lalsim_SimNeutronStarEOS4ParamSDGammaCheck(gamma_0, gamma_1, gamma_2, gamma_3) != 0:
        lambda_1 = 0.0
        lambda_2 = 0.0
        eos_check = False
    else:
        eos = lalsim_SimNeutronStarEOS4ParameterSpectralDecomposition(gamma_0, gamma_1, gamma_2, gamma_3)
        if lalsim_SimNeutronStarEOS4ParamSDViableFamilyCheck(gamma_0, gamma_1, gamma_2, gamma_3) != 0:
            lambda_1 = 0.0
            lambda_2 = 0.0
            eos_check = False
        else:
            lambda_1, lambda_2, eos_check = neutron_star_family_physical_check(eos, mass_1_source, mass_2_source)

    return lambda_1, lambda_2, eos_check


@lru_cache(maxsize=1)
def polytrope_or_causal_params_to_lambda_1_lambda_2(
        param1, log10_pressure1_cgs, param2, log10_pressure2_cgs, param3, mass_1_source, mass_2_source, causal):
    """
    Converts parameters from sampled dynamic piecewise polytrope parameters
        to component tidal deformablity parameters.
    Enforces log10_pressure1_cgs < log10_pressure2_cgs.
    Checks number of points in the equation of state for viability.
    Note that subtracting 1 from the log10 pressure in cgs converts it to
        log10 pressure in si units.

    Parameters
    ----------
    param1, param2, param3: float
        either the sampled adiabatic indices in piecewise polytrope model
        or the sampled causal model params v1, v2, v3
    log10_pressure1_cgs, log10_pressure2_cgs: float
        dividing pressures in piecewise polytrope model or causal model
    mass_1_source, mass_2_source: float
        source frame component mass parameters in Msuns
    causal: bool
        whether or not to use causal polytrope model
        1 - causal; 0 - not causal

    Returns
    -------
    lambda_1: float
        tidal deformability parameter associated with mass 1
    lambda_2: float
        tidal deformability parameter associated with mass 2
    eos_check: bool
        whether eos is valid or not

    """
    eos_check = True
    if log10_pressure1_cgs >= log10_pressure2_cgs:
        lambda_1 = 0.0
        lambda_2 = 0.0
        eos_check = False
    else:
        if causal == 0:
            eos = lalsim_SimNeutronStarEOS3PieceDynamicPolytrope(
                param1, log10_pressure1_cgs - 1., param2, log10_pressure2_cgs - 1., param3)
        else:
            eos = lalsim_SimNeutronStarEOS3PieceCausalAnalytic(
                param1, log10_pressure1_cgs - 1., param2, log10_pressure2_cgs - 1., param3)
        lambda_1, lambda_2, eos_check = neutron_star_family_physical_check(eos, mass_1_source, mass_2_source)

    return lambda_1, lambda_2, eos_check


def neutron_star_family_physical_check(eos, mass_1_source, mass_2_source):
    """
    Takes in a lalsim eos object. Performs causal and max/min mass eos checks.
    Calculates component lambdas if eos object passes causality.
    Returns lambda = 0 if not.

    Parameters
    ----------
    eos: lalsim swig-wrapped eos object
        the neutron star equation of state
    mass_1_source, mass_2_source: float
        source frame component masses 1 and 2 in solar masses

    Returns
    -------
    lambda_1, lambda_2: float
        component tidal deformability parameters
    eos_check: bool
        whether or not the equation of state is physically allowed

    """
    eos_check = True
    # Check causality before the expensive TOV integration
    max_pseudo_enthalpy = lalsim_SimNeutronStarEOSMaxPseudoEnthalpy(eos)
    max_speed_of_sound = lalsim_SimNeutronStarEOSSpeedOfSoundGeometerized(max_pseudo_enthalpy, eos)
    if max_speed_of_sound > 1.1:
        return 0.0, 0.0, False
    try:
        family = lalsim_CreateSimNeutronStarFamily(eos)
    except RuntimeError:  # no stable branch
        return 0.0, 0.0, False
    # The mass-sampled paths map each mass to the star on the first stable branch (see the wrappers in
    # utils.py), as the previous single-branch TOV solver did; masses outside that branch are rejected.
    # Stars on later branches (twin stars) are reachable through the central-pressure sampling path.
    min_mass = lalsim_SimNeutronStarFamMinimumMass(family) / solar_mass
    max_mass = lalsim_SimNeutronStarMaximumMass(family) / solar_mass
    if min_mass <= mass_1_source <= max_mass and min_mass <= mass_2_source <= max_mass:
        lambda_1 = lambda_from_mass_and_family(mass_1_source, family)
        lambda_2 = lambda_from_mass_and_family(mass_2_source, family)
    else:
        lambda_1 = 0.0
        lambda_2 = 0.0
        eos_check = False

    return lambda_1, lambda_2, eos_check


def lambda_from_mass_and_family(mass_i, family):
    """
    Convert from equation of state model parameters to
    component tidal parameters.

    Parameters
    ----------
    family: lalsim family object
        EOS family of type lalsimulation.SimNeutronStarFamily.
    mass_i: Component mass of neutron star in solar masses.

    Returns
    -------
    lambda_1: float
        component tidal deformability parameter

    """
    radius = lalsim_SimNeutronStarRadius(mass_i * solar_mass, family)
    love_number_k2 = lalsim_SimNeutronStarLoveNumberK2(mass_i * solar_mass, family)
    mass_geometrized = mass_i * solar_mass * gravitational_constant / speed_of_light ** 2.
    compactness = mass_geometrized / radius
    lambda_i = (2. / 3.) * love_number_k2 / compactness ** 5.

    return lambda_i


# Lowest central pressure of a lalsuite TOV sequence, log10(p / Pa). XLALCreateSimNeutronStarFamily starts
# the sequence at exp(75.5) Pa = 10^32.7892 Pa (LALSimNeutronStarFamily.c), the lightest star it resolves;
# a star with a lower central pressure lies on no stable branch and would always be rejected, so the
# central-pressure prior starts here (rounded up so that ns_central_pressure_scale = 0 lies inside the first
# branch). This differs from the joining-pressure floor (33.0 in log10 dyn/cm^2, just above the crust)
# used by log_pressure_reparameterization_conversion.
MINIMUM_CENTRAL_LOG10_PRESSURE_SI = 32.79


def central_pressure_reparameterization_conversion(ns_central_pressure_ratio, ns_central_pressure_scale,
                                                   minimum_pressure_si=MINIMUM_CENTRAL_LOG10_PRESSURE_SI):
    '''
    Converts the reparameterization of NS central pressures from
        (ns_central_pressure_ratio, ns_central_pressure_scale) to
        (log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si).
    Central pressure 1 >= central pressure 2 by construction, so on a single stable branch
        mass_1 >= mass_2, the bilby convention. (On a multi-branch EOS the heavier central
        pressure can be the lighter star; see polytrope_central_pressures_to_masses_and_lambdas.)
    A triangular prior (mode = max) on ns_central_pressure_scale with a uniform prior on
        ns_central_pressure_ratio is uniform in both log central pressures above the floor
        MINIMUM_CENTRAL_LOG10_PRESSURE_SI, the lightest star in a lalsuite TOV sequence.
    Uses log10 pressures in SI units (Pa).

    Parameters
    ----------
    ns_central_pressure_ratio: float
        ratio = (logp2 - minimum) / (logp1 - minimum), in [0, 1]
    ns_central_pressure_scale: float
        scale = logp1 - minimum (must be >= 0)
    minimum_pressure_si: float, optional
        log10 of the pressure (Pa) that ns_central_pressure_scale = 0 corresponds to;
        default MINIMUM_CENTRAL_LOG10_PRESSURE_SI

    Returns
    -------
    log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si: float
        NS central pressures in log10 Pa, pressure 1 >= pressure 2

    '''
    log10_ns_central_pressure_1_si = minimum_pressure_si + ns_central_pressure_scale
    log10_ns_central_pressure_2_si = ns_central_pressure_ratio * ns_central_pressure_scale + minimum_pressure_si
    return log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si


def central_pressure_reparameterization_inverse(log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si,
                                                minimum_pressure_si=MINIMUM_CENTRAL_LOG10_PRESSURE_SI):
    '''
    Inverse of central_pressure_reparameterization_conversion: the sampled
        (ns_central_pressure_ratio, ns_central_pressure_scale) of a pair of NS central pressures.
        Use it to write an injection or an initial sample in the sampled parameters with the
        same offset the conversion applies.

    Parameters
    ----------
    log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si: float
        NS central pressures in log10 Pa, pressure 1 >= pressure 2
    minimum_pressure_si: float, optional
        log10 of the pressure (Pa) that ns_central_pressure_scale = 0 corresponds to;
        default MINIMUM_CENTRAL_LOG10_PRESSURE_SI

    Returns
    -------
    ns_central_pressure_ratio, ns_central_pressure_scale: float
        ratio = (logp2 - minimum) / (logp1 - minimum) in [0, 1], scale = logp1 - minimum

    Raises
    ------
    ValueError
        if pressure 1 is not above the floor or pressure 2 is not between the floor and pressure 1,
        since no sampled point in the prior ranges maps there

    '''
    ns_central_pressure_scale = log10_ns_central_pressure_1_si - minimum_pressure_si
    if ns_central_pressure_scale <= 0:
        raise ValueError(f"log10_ns_central_pressure_1_si = {log10_ns_central_pressure_1_si} must be above the "
                         f"floor {minimum_pressure_si}")
    ns_central_pressure_ratio = (log10_ns_central_pressure_2_si - minimum_pressure_si) / ns_central_pressure_scale
    if not 0 <= ns_central_pressure_ratio <= 1:
        raise ValueError(f"log10_ns_central_pressure_2_si = {log10_ns_central_pressure_2_si} must lie between the "
                         f"floor {minimum_pressure_si} and log10_ns_central_pressure_1_si = "
                         f"{log10_ns_central_pressure_1_si}")
    return ns_central_pressure_ratio, ns_central_pressure_scale


def lambda_from_central_pressure_and_family(pressure_si, mass_source, family):
    """
    Compute the tidal deformability for a NS given its central pressure and source-frame mass.
    Requires a pressure-indexed family (fam_flag=2 or fam_flag=3).

    Parameters
    ----------
    pressure_si: float
        NS central pressure in Pa (SI).
    mass_source: float
        Source-frame NS mass in solar masses.
    family: lalsim family object
        Pressure-indexed NS family (created with fam_flag=2 or 3).

    Returns
    -------
    lambda_i: float
        Tidal deformability parameter.

    """
    radius = lalsim_SimNeutronStarFamRadiusOfCentralPressure(pressure_si, family)
    love_number_k2 = lalsim_SimNeutronStarFamLoveNumberK2OfCentralPressure(pressure_si, family)
    mass_geometrized = mass_source * solar_mass * gravitational_constant / speed_of_light ** 2.
    compactness = mass_geometrized / radius
    lambda_i = (2. / 3.) * love_number_k2 / compactness ** 5.
    return lambda_i


def eos_is_causal_at_maximum_mass_star(eos, family):
    """
    The causality check of the central-pressure sampling path: the speed of sound
    must not exceed c anywhere inside the maximum-mass star.

    The maximum-mass star is the top of whichever stable branch of the family reaches
    the largest mass. The EOS passes when that star's central pseudo-enthalpy is at or
    below the lowest pseudo-enthalpy at which the EOS becomes acausal, so the EOS is
    constrained only where stars exist. (neutron_star_family_physical_check, used by
    the mass-sampled paths, instead tests the top of the EOS table against 1.1 c.)

    Parameters
    ----------
    eos: lalsim swig-wrapped eos object
    family: lalsim family object
        The family of that EOS (any fam_flag).

    Returns
    -------
    bool
    """
    h_acausal = lalsim_SimNeutronStarEOSMinAcausalPseudoEnthalpy(eos)
    p_top, m_top = None, -1.0
    for i in range(lalsim_SimNeutronStarFamNumberOfBranches(family)):
        p_hi = lalsim_SimNeutronStarFamMaxCentralPressurePerBranch(family, i)
        m_hi = lalsim_SimNeutronStarFamMassOfCentralPressurePerBranch(p_hi, family, i)
        if m_hi > m_top:
            p_top, m_top = p_hi, m_hi
    if p_top is None:
        return False
    return lalsim_SimNeutronStarEOSPseudoEnthalpyOfPressure(p_top, eos) <= h_acausal


def polytrope_params_to_family(
        gamma_0, log10_eos_pressure_1_cgs, gamma_1, log10_eos_pressure_2_cgs, gamma_2,
        fam_flag=2, causality_check=True):
    """
    Build the 3-piece dynamic polytrope EOS and its neutron star family (TOV sequence
    with all stable branches).

    This is the EOS-level half of the central-pressure sampling path: it is done once
    per EOS, after which any number of stars can be evaluated on the family with
    masses_and_lambdas_from_central_pressures.

    Parameters
    ----------
    gamma_0, gamma_1, gamma_2: float
        Piecewise polytrope adiabatic indices.
    log10_eos_pressure_1_cgs, log10_eos_pressure_2_cgs: float
        EOS dividing pressures in log10 CGS units.
    fam_flag: int
        Which interpolators the family builds (see lalsim_CreateSimNeutronStarFamily);
        2 (pressure-indexed) is what the central-pressure functions need.
    causality_check: bool
        Reject the EOS when eos_is_causal_at_maximum_mass_star fails (the default of
        the sampling path). With False the family is returned regardless, for callers
        that apply the check themselves or want the family of an acausal EOS.

    Returns
    -------
    family: lalsim family object, or None
        None when the EOS has no stable branch or fails the causality check.
    """
    eos = lalsim_SimNeutronStarEOS3PieceDynamicPolytrope(
        gamma_0, log10_eos_pressure_1_cgs - 1.,
        gamma_1, log10_eos_pressure_2_cgs - 1.,
        gamma_2)
    try:
        family = lalsim_CreateSimNeutronStarFamily(eos, fam_flag=fam_flag)
    except RuntimeError:  # no stable branch
        return None
    if causality_check and not eos_is_causal_at_maximum_mass_star(eos, family):
        return None
    return family


def hybrid_params_to_family(
        gamma_0, log10_eos_pressure_1_cgs, gamma_1, log10_eos_pressure_t_cgs, deps,
        cs2, fam_flag=2, causality_check=True):
    """
    Build the 6-parameter hybrid EOS (two polytropes on the SLy crust, a first-order
    phase transition at pressure_t, a constant-sound-speed core) and its neutron star
    family (TOV sequence with all stable branches).

    This is the EOS-level half of the central-pressure sampling path: it is done once
    per EOS, after which any number of stars can be evaluated on the family with
    masses_and_lambdas_from_central_pressures.

    Parameters
    ----------
    gamma_0, gamma_1: float
        Adiabatic indices of the two polytropes (crust to pressure 1, pressure 1 to the transition).
    log10_eos_pressure_1_cgs, log10_eos_pressure_t_cgs: float
        Joining pressure and phase-transition pressure in log10 CGS units.
    deps: float
        Relative energy-density jump at the transition, (e_after - e_before) / e_before; 0 is no jump.
    cs2: float
        Squared speed of sound of the core in units of c^2.
    fam_flag: int
        Which interpolators the family builds (see lalsim_CreateSimNeutronStarFamily);
        2 (pressure-indexed) is what the central-pressure functions need.
    causality_check: bool
        Reject the EOS when eos_is_causal_at_maximum_mass_star fails (the default of
        the sampling path). With False the family is returned regardless, for callers
        that apply the check themselves or want the family of an acausal EOS.

    Returns
    -------
    family: lalsim family object, or None
        None when lalsimulation rejects the parameters (pressure_t below pressure 1, a
        negative jump, cs2 outside (0, 1]), when the EOS has no stable branch, or when
        it fails the causality check.
    """
    try:
        eos = lalsim_SimNeutronStarEOS6ParameterHybrid(
            gamma_0, log10_eos_pressure_1_cgs - 1.,
            gamma_1, log10_eos_pressure_t_cgs - 1.,
            deps, cs2)
    except RuntimeError:  # bad ordering or an out-of-range parameter: no EOS
        return None
    try:
        family = lalsim_CreateSimNeutronStarFamily(eos, fam_flag=fam_flag)
    except RuntimeError:  # no stable branch
        return None
    if causality_check and not eos_is_causal_at_maximum_mass_star(eos, family):
        return None
    return family


def spectral_params_to_family(
        gamma_0, gamma_1, gamma_2, gamma_3, fam_flag=2, causality_check=True,
        gamma_minimum=SPECTRAL_GAMMA_MINIMUM, gamma_maximum=SPECTRAL_GAMMA_MAXIMUM):
    """
    Build the 4-parameter spectral decomposition EOS (Lindblom 2010, on the SLy crust)
    and its neutron star family (TOV sequence with all stable branches).

    This is the EOS-level half of the central-pressure sampling path: it is done once
    per EOS, after which any number of stars can be evaluated on the family with
    masses_and_lambdas_from_central_pressures.

    Parameters
    ----------
    gamma_0, gamma_1, gamma_2, gamma_3: float
        Spectral decomposition parameters (model space): the adiabatic index is
        Gamma(x) = exp(sum_i gamma_i x^i) with x = ln(p / p_0).
    fam_flag: int
        Which interpolators the family builds (see lalsim_CreateSimNeutronStarFamily);
        2 (pressure-indexed) is what the central-pressure functions need.
    causality_check: bool
        Reject the EOS when eos_is_causal_at_maximum_mass_star fails (the default of
        the sampling path). With False the family is returned regardless, for callers
        that apply the check themselves or want the family of an acausal EOS.
    gamma_minimum, gamma_maximum: float
        Admissible range of the adiabatic index over the whole table, tested with
        spectral_adiabatic_index_check. The defaults are lalsimulation's own (0.6 and
        4.5, SimNeutronStarEOS4ParamSDGammaCheck); a larger maximum admits EOSs as
        stiff as the polytrope models allow.

    Returns
    -------
    family: lalsim family object, or None
        None when the adiabatic index leaves its range, when the EOS has no stable
        branch, or when it fails the causality check.
    """
    if not spectral_adiabatic_index_check(gamma_0, gamma_1, gamma_2, gamma_3, gamma_minimum, gamma_maximum):
        return None
    try:
        eos = lalsim_SimNeutronStarEOS4ParameterSpectralDecomposition(gamma_0, gamma_1, gamma_2, gamma_3)
        family = lalsim_CreateSimNeutronStarFamily(eos, fam_flag=fam_flag)
    except RuntimeError:  # lalsimulation cannot build the EOS, or it has no stable branch
        return None
    if causality_check and not eos_is_causal_at_maximum_mass_star(eos, family):
        return None
    return family


def central_pressure_is_on_stable_branch(pressure_si, family):
    """
    Whether a central pressure (Pa) lies inside one of the stable branches of a family.

    Parameters
    ----------
    pressure_si: float
        NS central pressure in Pa (SI).
    family: lalsim family object

    Returns
    -------
    bool
    """
    n_branches = lalsim_SimNeutronStarFamNumberOfBranches(family)
    return any(
        lalsim_SimNeutronStarFamMinCentralPressurePerBranch(family, i) <= pressure_si <=
        lalsim_SimNeutronStarFamMaxCentralPressurePerBranch(family, i)
        for i in range(n_branches))


def masses_and_lambdas_from_central_pressures(
        log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si, family):
    """
    Source-frame masses and tidal deformabilities of the two stars with the given
    central pressures on a pressure-indexed family (the star-level half of the
    central-pressure sampling path).

    A pair is accepted when both central pressures lie on a stable branch; no further
    cut is made on the derived masses or tidal deformabilities. Rejected pairs return
    eos_check = False with NaN masses and zero tidal deformabilities. Central pressure 1
    is meant to be the larger one, so mass_1 >= mass_2 on a single branch; on a
    multi-branch EOS the star with the larger central pressure can be the lighter one.

    Parameters
    ----------
    log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si: float
        NS central pressures in log10 Pa (SI).
    family: lalsim family object
        Pressure-indexed family (fam_flag 2 or 3), e.g. from polytrope_params_to_family.

    Returns
    -------
    mass_1_source, mass_2_source: float
        Source-frame component masses in solar masses.
    lambda_1, lambda_2: float
        Tidal deformability parameters.
    eos_check: bool
        Whether both stars exist.
    """
    rejected = (np.nan, np.nan, 0.0, 0.0, False)
    p1_si = 10. ** log10_ns_central_pressure_1_si
    p2_si = 10. ** log10_ns_central_pressure_2_si
    if not (central_pressure_is_on_stable_branch(p1_si, family) and
            central_pressure_is_on_stable_branch(p2_si, family)):
        return rejected
    mass_1_source = lalsim_SimNeutronStarFamMassOfCentralPressure(p1_si, family) / solar_mass
    mass_2_source = lalsim_SimNeutronStarFamMassOfCentralPressure(p2_si, family) / solar_mass
    lambda_1 = lambda_from_central_pressure_and_family(p1_si, mass_1_source, family)
    lambda_2 = lambda_from_central_pressure_and_family(p2_si, mass_2_source, family)
    return mass_1_source, mass_2_source, lambda_1, lambda_2, True


@lru_cache(maxsize=1)
def polytrope_central_pressures_to_masses_and_lambdas(
        gamma_0, log10_eos_pressure_1_cgs, gamma_1, log10_eos_pressure_2_cgs, gamma_2,
        log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si):
    """
    Compute source-frame masses and tidal deformabilities from polytrope EOS parameters
    and NS central pressures (pressure-based sampling pathway).

    Uses a pressure-indexed NS family (fam_flag=2) so that each central pressure
    maps uniquely to one stable branch, breaking the mass-radius degeneracy in
    twin-star EOSs.

    A sample is accepted when the EOS is causal (speed of sound at most c inside
    the maximum-mass star, eos_is_causal_at_maximum_mass_star) and both central
    pressures lie on a stable branch of the family; no further cut is made on the derived masses or
    tidal deformabilities. Rejected samples return eos_check = False with NaN
    masses and zero tidal deformabilities. Central pressure 1 is the larger one,
    so mass_1 >= mass_2 on a single branch; on a multi-branch EOS the star with
    the larger central pressure can be the lighter one.

    This is polytrope_params_to_family followed by
    masses_and_lambdas_from_central_pressures; code that evaluates many stars on
    one EOS should call those two directly so the family is built once.

    Parameters
    ----------
    gamma_0, gamma_1, gamma_2: float
        Piecewise polytrope adiabatic indices.
    log10_eos_pressure_1_cgs, log10_eos_pressure_2_cgs: float
        EOS dividing pressures in log10 CGS units.
    log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si: float
        NS central pressures in log10 Pa (SI).

    Returns
    -------
    mass_1_source, mass_2_source: float
        Source-frame component masses in solar masses.
    lambda_1, lambda_2: float
        Tidal deformability parameters.
    eos_check: bool
        Whether the EOS and pressure combination is physically valid.

    """
    family = polytrope_params_to_family(
        gamma_0, log10_eos_pressure_1_cgs, gamma_1, log10_eos_pressure_2_cgs, gamma_2)
    if family is None:
        return (np.nan, np.nan, 0.0, 0.0, False)
    return masses_and_lambdas_from_central_pressures(
        log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si, family)


@lru_cache(maxsize=1)
def hybrid_central_pressures_to_masses_and_lambdas(
        gamma_0, log10_eos_pressure_1_cgs, gamma_1, log10_eos_pressure_t_cgs, deps, cs2,
        log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si):
    """
    Compute source-frame masses and tidal deformabilities from hybrid EOS parameters
    and NS central pressures (pressure-based sampling pathway).

    Uses a pressure-indexed NS family (fam_flag=2) so that each central pressure
    maps uniquely to one stable branch, breaking the mass-radius degeneracy in
    twin-star EOSs.

    A sample is accepted when the EOS is causal (speed of sound at most c inside
    the maximum-mass star, eos_is_causal_at_maximum_mass_star) and both central
    pressures lie on a stable branch of the family; no further cut is made on the derived masses or
    tidal deformabilities. Rejected samples return eos_check = False with NaN
    masses and zero tidal deformabilities. Central pressure 1 is the larger one,
    so mass_1 >= mass_2 on a single branch; on a multi-branch EOS the star with
    the larger central pressure can be the lighter one.

    This is hybrid_params_to_family followed by
    masses_and_lambdas_from_central_pressures; code that evaluates many stars on
    one EOS should call those two directly so the family is built once.

    Parameters
    ----------
    gamma_0, gamma_1: float
        Adiabatic indices of the two polytropes (crust to pressure 1, pressure 1 to the transition).
    log10_eos_pressure_1_cgs, log10_eos_pressure_t_cgs: float
        Joining pressure and phase-transition pressure in log10 CGS units.
    deps: float
        Relative energy-density jump at the transition, (e_after - e_before) / e_before; 0 is no jump.
    cs2: float
        Squared speed of sound of the core in units of c^2.
    log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si: float
        NS central pressures in log10 Pa (SI).

    Returns
    -------
    mass_1_source, mass_2_source: float
        Source-frame component masses in solar masses.
    lambda_1, lambda_2: float
        Tidal deformability parameters.
    eos_check: bool
        Whether the EOS and pressure combination is physically valid.

    """
    family = hybrid_params_to_family(
        gamma_0, log10_eos_pressure_1_cgs, gamma_1, log10_eos_pressure_t_cgs, deps, cs2)
    if family is None:
        return (np.nan, np.nan, 0.0, 0.0, False)
    return masses_and_lambdas_from_central_pressures(
        log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si, family)


@lru_cache(maxsize=1)
def spectral_central_pressures_to_masses_and_lambdas(
        gamma_0, gamma_1, gamma_2, gamma_3,
        log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si,
        gamma_minimum=SPECTRAL_GAMMA_MINIMUM, gamma_maximum=SPECTRAL_GAMMA_MAXIMUM):
    """
    Compute source-frame masses and tidal deformabilities from the four spectral
    decomposition parameters and NS central pressures (pressure-based sampling pathway).

    Uses a pressure-indexed NS family (fam_flag=2) so that each central pressure
    maps uniquely to one stable branch, breaking the mass-radius degeneracy in
    twin-star EOSs.

    A sample is accepted when the adiabatic index stays within [gamma_minimum,
    gamma_maximum] over the whole table (spectral_adiabatic_index_check), the EOS is
    causal (speed of sound at most c inside the maximum-mass star,
    eos_is_causal_at_maximum_mass_star) and both central pressures lie on a stable
    branch of the family; no further cut is made on the derived masses or tidal
    deformabilities. Rejected samples return eos_check = False with NaN masses and
    zero tidal deformabilities. Central pressure 1 is the larger one, so
    mass_1 >= mass_2 on a single branch; on a multi-branch EOS the star with the
    larger central pressure can be the lighter one.

    This is spectral_params_to_family followed by
    masses_and_lambdas_from_central_pressures; code that evaluates many stars on
    one EOS should call those two directly so the family is built once.

    Parameters
    ----------
    gamma_0, gamma_1, gamma_2, gamma_3: float
        Spectral decomposition parameters (model space, not the PCA coordinates).
    log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si: float
        NS central pressures in log10 Pa (SI).
    gamma_minimum, gamma_maximum: float
        Admissible range of the adiabatic index (lalsimulation's own check uses 0.6 and 4.5).

    Returns
    -------
    mass_1_source, mass_2_source: float
        Source-frame component masses in solar masses.
    lambda_1, lambda_2: float
        Tidal deformability parameters.
    eos_check: bool
        Whether the EOS and pressure combination is physically valid.

    """
    family = spectral_params_to_family(
        gamma_0, gamma_1, gamma_2, gamma_3, gamma_minimum=gamma_minimum, gamma_maximum=gamma_maximum)
    if family is None:
        return (np.nan, np.nan, 0.0, 0.0, False)
    return masses_and_lambdas_from_central_pressures(
        log10_ns_central_pressure_1_si, log10_ns_central_pressure_2_si, family)


def eos_family_physical_check(eos):
    """
    Function that determines if the EoS family contains
    sufficient number of points before maximum mass is reached.

    e_min is chosen to be sufficiently small so that the entire
    EoS is captured when converting to mass-radius space.

    Returns True if family is valid, False if not.
    """
    e_min = 1.6e-10
    e_central = eos.e_pdat[-1, 1]
    loge_min = np.log(e_min)
    loge_central = np.log(e_central)
    logedat = np.linspace(loge_min, loge_central, num=eos.npts)
    edat = np.exp(logedat)

    # Generate m, r, and k2 lists
    mdat = []
    rdat = []
    k2dat = []
    for i in range(8):
        tov_solver = IntegrateTOV(eos, edat[i])
        m, r, k2 = tov_solver.integrate_TOV()
        mdat.append(m)
        rdat.append(r)
        k2dat.append(k2)

        # Check if maximum mass has been found
        if i > 0 and mdat[i] <= mdat[i - 1]:
            break

    if len(mdat) < 8:
        return False
    else:
        return True


def total_mass_and_mass_ratio_to_component_masses(mass_ratio, total_mass):
    """
    Convert total mass and mass ratio of a binary to its component masses.

    Parameters
    ==========
    mass_ratio: float
        Mass ratio (mass_2/mass_1) of the binary
    total_mass: float
        Total mass of the binary

    Returns
    =======
    mass_1: float
        Mass of the heavier object
    mass_2: float
        Mass of the lighter object
    """

    mass_1 = total_mass / (1 + mass_ratio)
    mass_2 = mass_1 * mass_ratio
    return mass_1, mass_2


def chirp_mass_and_mass_ratio_to_component_masses(chirp_mass, mass_ratio):
    """
    Convert total mass and mass ratio of a binary to its component masses.

    Parameters
    ==========
    chirp_mass: float
        Chirp mass of the binary
    mass_ratio: float
        Mass ratio (mass_2/mass_1) of the binary

    Returns
    =======
    mass_1: float
        Mass of the heavier object
    mass_2: float
        Mass of the lighter object
    """
    total_mass = chirp_mass_and_mass_ratio_to_total_mass(chirp_mass=chirp_mass,
                                                         mass_ratio=mass_ratio)
    mass_1, mass_2 = (
        total_mass_and_mass_ratio_to_component_masses(
            total_mass=total_mass, mass_ratio=mass_ratio)
    )
    return mass_1, mass_2


def symmetric_mass_ratio_to_mass_ratio(symmetric_mass_ratio):
    """
    Convert the symmetric mass ratio to the normal mass ratio.

    Parameters
    ==========
    symmetric_mass_ratio: float
        Symmetric mass ratio of the binary

    Returns
    =======
    mass_ratio: float
        Mass ratio of the binary
    """

    temp = (1 / symmetric_mass_ratio / 2 - 1)
    return temp - (temp ** 2 - 1) ** 0.5


def chirp_mass_and_total_mass_to_symmetric_mass_ratio(chirp_mass, total_mass):
    """
    Convert chirp mass and total mass of a binary to its symmetric mass ratio.

    Parameters
    ==========
    chirp_mass: float
        Chirp mass of the binary
    total_mass: float
        Total mass of the binary

    Returns
    =======
    symmetric_mass_ratio: float
        Symmetric mass ratio of the binary
    """

    return (chirp_mass / total_mass) ** (5 / 3)


def chirp_mass_and_primary_mass_to_mass_ratio(chirp_mass, mass_1):
    """
    Convert chirp mass and mass ratio of a binary to its total mass.

    Rearranging the relation for chirp mass (as a function of mass_1 and
    mass_2) and q = mass_2 / mass_1, it can be shown that

        (chirp_mass/mass_1)^5 = q^3 / (1 + q)

    Solving for q, we find the relation expressed in python below for q.

    Parameters
    ==========
    chirp_mass: float
        Chirp mass of the binary
    mass_1: float
        The primary mass

    Returns
    =======
    mass_ratio: float
        Mass ratio (mass_2/mass_1) of the binary
    """
    a = (chirp_mass / mass_1) ** 5
    t0 = (9 * a + 3**0.5 * (27 * a ** 2 - 4 * a ** 3)**0.5)**(1 / 3)
    t1 = (2)**(1 / 3) * 3 ** (2 / 3)
    t2 = (2 / 3)**(1 / 3) * a
    return t2 / t0 + t0 / t1


def chirp_mass_and_mass_ratio_to_total_mass(chirp_mass, mass_ratio):
    """
    Convert chirp mass and mass ratio of a binary to its total mass.

    Parameters
    ==========
    chirp_mass: float
        Chirp mass of the binary
    mass_ratio: float
        Mass ratio (mass_2/mass_1) of the binary

    Returns
    =======
    mass_1: float
        Mass of the heavier object
    mass_2: float
        Mass of the lighter object
    """

    with np.errstate(invalid="ignore"):
        return chirp_mass * (1 + mass_ratio) ** 1.2 / mass_ratio ** 0.6


def component_masses_to_chirp_mass(mass_1, mass_2):
    """
    Convert the component masses of a binary to its chirp mass.

    Parameters
    ==========
    mass_1: float
        Mass of the heavier object
    mass_2: float
        Mass of the lighter object

    Returns
    =======
    chirp_mass: float
        Chirp mass of the binary
    """

    return (mass_1 * mass_2) ** 0.6 / (mass_1 + mass_2) ** 0.2


def component_masses_to_total_mass(mass_1, mass_2):
    """
    Convert the component masses of a binary to its total mass.

    Parameters
    ==========
    mass_1: float
        Mass of the heavier object
    mass_2: float
        Mass of the lighter object

    Returns
    =======
    total_mass: float
        Total mass of the binary
    """

    return mass_1 + mass_2


def component_masses_to_symmetric_mass_ratio(mass_1, mass_2):
    """
    Convert the component masses of a binary to its symmetric mass ratio.

    Parameters
    ==========
    mass_1: float
        Mass of the heavier object
    mass_2: float
        Mass of the lighter object

    Returns
    =======
    symmetric_mass_ratio: float
        Symmetric mass ratio of the binary
    """
    xp = array_module(mass_1)
    return xp.minimum((mass_1 * mass_2) / (mass_1 + mass_2) ** 2, xp.asarray(0.25))


def component_masses_to_mass_ratio(mass_1, mass_2):
    """
    Convert the component masses of a binary to its chirp mass.

    Parameters
    ==========
    mass_1: float
        Mass of the heavier object
    mass_2: float
        Mass of the lighter object

    Returns
    =======
    mass_ratio: float
        Mass ratio of the binary
    """

    return mass_2 / mass_1


def mass_1_and_chirp_mass_to_mass_ratio(mass_1, chirp_mass):
    """
    Calculate mass ratio from mass_1 and chirp_mass.

    This involves solving mc = m1 * q**(3/5) / (1 + q)**(1/5).

    Parameters
    ==========
    mass_1: float
        Mass of the heavier object
    chirp_mass: float
        Mass of the lighter object

    Returns
    =======
    mass_ratio: float
        Mass ratio of the binary
    """
    temp = (chirp_mass / mass_1) ** 5
    mass_ratio = (2 / 3 / (3 ** 0.5 * (27 * temp ** 2 - 4 * temp ** 3) ** 0.5 +
                           9 * temp)) ** (1 / 3) * temp + \
                 ((3 ** 0.5 * (27 * temp ** 2 - 4 * temp ** 3) ** 0.5 +
                   9 * temp) / (2 * 3 ** 2)) ** (1 / 3)
    return mass_ratio


def mass_2_and_chirp_mass_to_mass_ratio(mass_2, chirp_mass):
    """
    Calculate mass ratio from mass_1 and chirp_mass.

    This involves solving mc = m2 * (1/q)**(3/5) / (1 + (1/q))**(1/5).

    Parameters
    ==========
    mass_2: float
        Mass of the lighter object
    chirp_mass: float
        Chirp mass of the binary

    Returns
    =======
    mass_ratio: float
        Mass ratio of the binary
    """
    # Passing mass_2, the expression from the function above
    # returns 1/q (because chirp mass is invariant under
    # mass_1 <-> mass_2)
    return 1 / mass_1_and_chirp_mass_to_mass_ratio(mass_2, chirp_mass)


def _mass_ordered_tidal_inputs(lambda_1, lambda_2, mass_1, mass_2):
    """
    Order the inputs of the tidal combinations so that star 1 is the more massive one.

    lambda_tilde and delta_lambda_tilde (Wade et al. 2014) are defined with
    mass_1 >= mass_2: their formulas use (1 - 4 eta)**0.5 for the mass
    difference (mass_1 - mass_2) / (mass_1 + mass_2). Star 1 can be the lighter
    one when sampling central pressures on a multi-branch EOS, where star 1 is
    the star with the higher central pressure. Swapping the stars elementwise
    here keeps both combinations at their conventional, mass-ordered values
    for any labelling, and leaves mass-ordered inputs unchanged.
    """
    xp = array_module(mass_1)
    swap = mass_2 > mass_1
    return (xp.where(swap, lambda_2, lambda_1), xp.where(swap, lambda_1, lambda_2),
            xp.where(swap, mass_2, mass_1), xp.where(swap, mass_1, mass_2))


def lambda_1_lambda_2_to_lambda_tilde(lambda_1, lambda_2, mass_1, mass_2):
    """
    Convert from individual tidal parameters to domainant tidal term.

    See, e.g., Wade et al., https://arxiv.org/pdf/1402.5156.pdf.

    The result is the conventional one with star 1 the more massive star; the
    inputs may be labelled either way (see _mass_ordered_tidal_inputs).

    Parameters
    ==========
    lambda_1: float
        Tidal parameter of neutron star 1.
    lambda_2: float
        Tidal parameter of neutron star 2.
    mass_1: float
        Mass of neutron star 1.
    mass_2: float
        Mass of neutron star 2.

    Returns
    =======
    lambda_tilde: float
        Dominant tidal term.

    """
    lambda_1, lambda_2, mass_1, mass_2 = _mass_ordered_tidal_inputs(lambda_1, lambda_2, mass_1, mass_2)
    eta = component_masses_to_symmetric_mass_ratio(mass_1, mass_2)
    lambda_plus = lambda_1 + lambda_2
    lambda_minus = lambda_1 - lambda_2
    lambda_tilde = 8 / 13 * (
        (1 + 7 * eta - 31 * eta**2) * lambda_plus +
        (1 - 4 * eta)**0.5 * (1 + 9 * eta - 11 * eta**2) * lambda_minus)

    return lambda_tilde


def lambda_1_lambda_2_to_delta_lambda_tilde(lambda_1, lambda_2, mass_1, mass_2):
    """
    Convert from individual tidal parameters to second domainant tidal term.

    See, e.g., Wade et al., https://arxiv.org/pdf/1402.5156.pdf.

    The result is the conventional one with star 1 the more massive star; the
    inputs may be labelled either way (see _mass_ordered_tidal_inputs). Note
    that delta_lambda_tilde changes sign under relabelling the stars, so this
    is what fixes its sign.

    Parameters
    ==========
    lambda_1: float
        Tidal parameter of neutron star 1.
    lambda_2: float
        Tidal parameter of neutron star 2.
    mass_1: float
        Mass of neutron star 1.
    mass_2: float
        Mass of neutron star 2.

    Returns
    =======
    delta_lambda_tilde: float
        Second dominant tidal term.
    """
    lambda_1, lambda_2, mass_1, mass_2 = _mass_ordered_tidal_inputs(lambda_1, lambda_2, mass_1, mass_2)
    eta = component_masses_to_symmetric_mass_ratio(mass_1, mass_2)
    lambda_plus = lambda_1 + lambda_2
    lambda_minus = lambda_1 - lambda_2
    delta_lambda_tilde = 1 / 2 * (
        (1 - 4 * eta) ** 0.5 * (1 - 13272 / 1319 * eta + 8944 / 1319 * eta**2) *
        lambda_plus + (1 - 15910 / 1319 * eta + 32850 / 1319 * eta ** 2 +
                       3380 / 1319 * eta ** 3) * lambda_minus)
    return delta_lambda_tilde


def lambda_tilde_delta_lambda_tilde_to_lambda_1_lambda_2(
        lambda_tilde, delta_lambda_tilde, mass_1, mass_2):
    """
    Convert from dominant tidal terms to individual tidal parameters.

    See, e.g., Wade et al., https://arxiv.org/pdf/1402.5156.pdf.

    This inverse assumes mass_1 >= mass_2 and returns the tidal parameters in
    mass order (lambda_1 belongs to the more massive star).

    Parameters
    ==========
    lambda_tilde: float
        Dominant tidal term.
    delta_lambda_tilde: float
        Secondary tidal term.
    mass_1: float
        Mass of more massive neutron star.
    mass_2: float
        Mass of less massive neutron star.

    Returns
    =======
    lambda_1: float
        Tidal parameter of more massive neutron star.
    lambda_2: float
        Tidal parameter of less massive neutron star.

    """
    eta = component_masses_to_symmetric_mass_ratio(mass_1, mass_2)
    coefficient_1 = (1 + 7 * eta - 31 * eta**2)
    coefficient_2 = (1 - 4 * eta)**0.5 * (1 + 9 * eta - 11 * eta**2)
    coefficient_3 = (1 - 4 * eta)**0.5 *\
                    (1 - 13272 / 1319 * eta + 8944 / 1319 * eta**2)
    coefficient_4 = (1 - 15910 / 1319 * eta + 32850 / 1319 * eta**2 +
                     3380 / 1319 * eta**3)
    lambda_1 =\
        (13 * lambda_tilde / 8 * (coefficient_3 - coefficient_4) -
         2 * delta_lambda_tilde * (coefficient_1 - coefficient_2))\
        / ((coefficient_1 + coefficient_2) * (coefficient_3 - coefficient_4) -
           (coefficient_1 - coefficient_2) * (coefficient_3 + coefficient_4))
    lambda_2 =\
        (13 * lambda_tilde / 8 * (coefficient_3 + coefficient_4) -
         2 * delta_lambda_tilde * (coefficient_1 + coefficient_2)) \
        / ((coefficient_1 - coefficient_2) * (coefficient_3 + coefficient_4) -
           (coefficient_1 + coefficient_2) * (coefficient_3 - coefficient_4))

    return lambda_1, lambda_2


def lambda_tilde_to_lambda_1_lambda_2(
        lambda_tilde, mass_1, mass_2):
    """
    Convert from dominant tidal term to individual tidal parameters
    assuming lambda_1 * mass_1**5 = lambda_2 * mass_2**5.

    See, e.g., Wade et al., https://arxiv.org/pdf/1402.5156.pdf.

    Parameters
    ==========
    lambda_tilde: float
        Dominant tidal term.
    mass_1: float
        Mass of more massive neutron star.
    mass_2: float
        Mass of less massive neutron star.

    Returns
    =======
    lambda_1: float
        Tidal parameter of more massive neutron star.
    lambda_2: float
        Tidal parameter of less massive neutron star.
    """
    eta = component_masses_to_symmetric_mass_ratio(mass_1, mass_2)
    q = mass_2 / mass_1
    lambda_1 = 13 / 8 * lambda_tilde / (
        (1 + 7 * eta - 31 * eta**2) * (1 + q**-5) +
        (1 - 4 * eta)**0.5 * (1 + 9 * eta - 11 * eta**2) * (1 - q**-5))
    lambda_2 = lambda_1 / q**5
    return lambda_1, lambda_2


def lambda_1_lambda_2_to_lambda_symmetric(lambda_1, lambda_2):
    """
    Convert from individual tidal parameters to symmetric tidal term.

    See, e.g., Yagi & Yunes, https://arxiv.org/abs/1512.02639

    Parameters
    ==========
    lambda_1: float
        Tidal parameter of more massive neutron star.
    lambda_2: float
        Tidal parameter of less massive neutron star.

    Returns
    ======
    lambda_symmetric: float
        Symmetric tidal parameter.
    """
    lambda_symmetric = (lambda_2 + lambda_1) / 2.
    return lambda_symmetric


def lambda_1_lambda_2_to_lambda_antisymmetric(lambda_1, lambda_2):
    """
    Convert from individual tidal parameters to antisymmetric tidal term.

    See, e.g., Yagi & Yunes, https://arxiv.org/abs/1512.02639

    Parameters
    ==========
    lambda_1: float
        Tidal parameter of more massive neutron star.
    lambda_2: float
        Tidal parameter of less massive neutron star.

    Returns
    ======
    lambda_antisymmetric: float
        Antisymmetric tidal parameter.
    """
    lambda_antisymmetric = (lambda_2 - lambda_1) / 2.
    return lambda_antisymmetric


def lambda_symmetric_lambda_antisymmetric_to_lambda_1(lambda_symmetric, lambda_antisymmetric):
    """
    Convert from symmetric and  antisymmetric tidal terms to lambda_1

    See, e.g., Yagi & Yunes, https://arxiv.org/abs/1512.02639

    Parameters
    ==========
    lambda_symmetric: float
        Symmetric tidal parameter.
    lambda_antisymmetric: float
        Antisymmetric tidal parameter.

    Returns
    ======
    lambda_1: float
        Tidal parameter of more massive neutron star.
    """
    lambda_1 = lambda_symmetric - lambda_antisymmetric
    return lambda_1


def lambda_symmetric_lambda_antisymmetric_to_lambda_2(lambda_symmetric, lambda_antisymmetric):
    """
    Convert from symmetric and antisymmetric tidal terms to lambda_2

    See, e.g., Yagi & Yunes, https://arxiv.org/abs/1512.02639

    Parameters
    ==========
    lambda_symmetric: float
        Symmetric tidal parameter.
    lambda_antisymmetric: float
        Antisymmetric tidal parameter.

    Returns
    ======
    lambda_2: float
        Tidal parameter of less massive neutron star.
    """
    lambda_2 = lambda_symmetric + lambda_antisymmetric
    return lambda_2


def lambda_symmetric_lambda_antisymmetric_to_lambda_1_lambda_2(lambda_symmetric, lambda_antisymmetric):
    """
    Convert from symmetric and antisymmetric tidal terms to lambda_1 and lambda_2

    See, e.g., Yagi & Yunes, https://arxiv.org/abs/1512.02639

    Parameters
    ==========
    lambda_symmetric: float
        Symmetric tidal parameter.
    lambda_antisymmetric: float
        Antisymmetric tidal parameter.

    Returns
    ======
    lambda_1: float
        Tidal parameter of more massive neutron star.
    lambda_2: float
        Tidal parameter of less massive neutron star.
    """
    lambda_1 = lambda_symmetric_lambda_antisymmetric_to_lambda_1(lambda_symmetric, lambda_antisymmetric)
    lambda_2 = lambda_symmetric_lambda_antisymmetric_to_lambda_2(lambda_symmetric, lambda_antisymmetric)
    return lambda_1, lambda_2


def binary_love_fit_lambda_symmetric_mass_ratio_to_lambda_antisymmetric(lambda_symmetric, mass_ratio):

    """
    Convert from symmetric tidal terms and mass ratio to antisymmetric tidal terms
    using BinaryLove relations.
    This function does only the fit itself, and doesn't account for marginalisation
    over the uncertanties in the fit

    See Yagi & Yunes, https://arxiv.org/abs/1512.02639
    and Chatziioannou, Haster, Zimmerman, https://arxiv.org/abs/1804.03221

    This function will use the implementation from the CHZ paper, which
    marginalises over the uncertainties in the BinaryLove fits.
    This is also implemented in LALInference through the function
    LALInferenceBinaryLove.

    Parameters
    ==========
    lambda_symmetric: float
        Symmetric tidal parameter.
    mass_ratio: float
        Mass ratio (mass_2/mass_1, with mass_2 < mass_1) of the binary

    Returns
    ======
    lambda_antisymmetric: float
        Antisymmetric tidal parameter.
    """
    lambda_symmetric_m1o5 = lambda_symmetric ** (-1 / 5)
    lambda_symmetric_m2o5 = lambda_symmetric_m1o5 * lambda_symmetric_m1o5
    lambda_symmetric_m3o5 = lambda_symmetric_m2o5 * lambda_symmetric_m1o5

    q = mass_ratio
    q2 = mass_ratio ** 2

    # Eqn.2 from CHZ, incorporating the dependence on mass ratio

    n_polytropic = 0.743  # average polytropic index for the EoSs included in the fit
    q_for_Fnofq = q ** (10. / (3. - n_polytropic))
    Fnofq = (1. - q_for_Fnofq) / (1. + q_for_Fnofq)

    # b_ij and c_ij coefficients are given in Table I of CHZ

    b11 = -27.7408
    b12 = 8.42358
    b21 = 122.686
    b22 = -19.7551
    b31 = -175.496
    b32 = 133.708

    c11 = -25.5593
    c12 = 5.58527
    c21 = 92.0337
    c22 = 26.8586
    c31 = -70.247
    c32 = -56.3076

    # Eqn 1 from CHZ, giving the lambda_antisymmetric_fitOnly
    # not yet accounting for the uncertainty in the fit

    numerator = 1.0 + \
        (b11 * q * lambda_symmetric_m1o5) + (b12 * q2 * lambda_symmetric_m1o5) + \
        (b21 * q * lambda_symmetric_m2o5) + (b22 * q2 * lambda_symmetric_m2o5) + \
        (b31 * q * lambda_symmetric_m3o5) + (b32 * q2 * lambda_symmetric_m3o5)

    denominator = 1.0 + \
        (c11 * q * lambda_symmetric_m1o5) + (c12 * q2 * lambda_symmetric_m1o5) + \
        (c21 * q * lambda_symmetric_m2o5) + (c22 * q2 * lambda_symmetric_m2o5) + \
        (c31 * q * lambda_symmetric_m3o5) + (c32 * q2 * lambda_symmetric_m3o5)

    lambda_antisymmetric_fitOnly = Fnofq * lambda_symmetric * numerator / denominator

    return lambda_antisymmetric_fitOnly


def binary_love_lambda_symmetric_to_lambda_1_lambda_2_manual_marginalisation(binary_love_uniform,
                                                                             lambda_symmetric, mass_ratio):
    """
    Convert from symmetric tidal terms to lambda_1 and lambda_2
    using BinaryLove relations

    See Yagi & Yunes, https://arxiv.org/abs/1512.02639
    and Chatziioannou, Haster, Zimmerman, https://arxiv.org/abs/1804.03221

    This function will use the implementation from the CHZ paper, which
    marginalises over the uncertainties in the BinaryLove fits.
    This is also implemented in LALInference through the function
    LALInferenceBinaryLove.

    Parameters
    ==========
    binary_love_uniform: float (defined in the range [0,1])
        Uniformly distributed variable used in BinaryLove uncertainty marginalisation
    lambda_symmetric: float
        Symmetric tidal parameter.
    mass_ratio: float
        Mass ratio (mass_2/mass_1, with mass_2 < mass_1) of the binary

    Returns
    ======
    lambda_1: float
        Tidal parameter of more massive neutron star.
    lambda_2: float
        Tidal parameter of less massive neutron star.
    """
    lambda_antisymmetric_fitOnly = binary_love_fit_lambda_symmetric_mass_ratio_to_lambda_antisymmetric(lambda_symmetric,
                                                                                                       mass_ratio)

    lambda_symmetric_sqrt = lambda_symmetric ** 0.5

    q = mass_ratio
    q2 = mass_ratio ** 2

    # mu_i and sigma_i coefficients are given in Table II of CHZ

    mu_1 = 137.1252739
    mu_2 = -32.8026613
    mu_3 = 0.5168637
    mu_4 = -11.2765281
    mu_5 = 14.9499544
    mu_6 = - 4.6638851

    sigma_1 = -0.0000739
    sigma_2 = 0.0103778
    sigma_3 = 0.4581717
    sigma_4 = -0.8341913
    sigma_5 = -201.4323962
    sigma_6 = 273.9268276
    sigma_7 = -71.2342246

    # Eqn 6 from CHZ, correction on fit for lambdaA caused by
    # uncertainty in the mean of the lambdaS residual fit,
    # using coefficients mu_1, mu_2 and mu_3 from Table II of CHZ

    lambda_antisymmetric_lambda_symmetric_meanCorr = \
        (mu_1 / (lambda_symmetric * lambda_symmetric)) + \
        (mu_2 / lambda_symmetric) + mu_3

    # Eqn 8 from CHZ, correction on fit for lambdaA caused by
    # uncertainty in the standard deviation of lambdaS residual fit,
    # using coefficients sigma_1, sigma_2, sigma_3 and  sigma_4 from Table II

    lambda_antisymmetric_lambda_symmetric_stdCorr = \
        (sigma_1 * lambda_symmetric * lambda_symmetric_sqrt) + \
        (sigma_2 * lambda_symmetric) + \
        (sigma_3 * lambda_symmetric_sqrt) + sigma_4

    # Eqn 7, correction on fit for lambdaA caused by
    # uncertainty in the mean of the q residual fit,
    # using coefficients mu_4, mu_5 and mu_6 from Table II

    lambda_antisymmetric_mass_ratio_meanCorr = \
        (mu_4 * q2) + (mu_5 * q) + mu_6

    # Eqn 9 from CHZ, correction on fit for lambdaA caused by
    # uncertainty in the standard deviation of the q residual fit,
    # using coefficients sigma_5, sigma_6 and sigma_7 from Table II

    lambda_antisymmetric_mass_ratio_stdCorr = \
        (sigma_5 * q2) + (sigma_6 * q) + sigma_7

    # Eqn 4 from CHZ, averaging the corrections from the
    # mean of the residual fits

    lambda_antisymmetric_meanCorr = \
        (lambda_antisymmetric_lambda_symmetric_meanCorr +
            lambda_antisymmetric_mass_ratio_meanCorr) / 2.

    # Eqn 5 from CHZ, averaging the corrections from the
    # standard deviations of the residual fits

    lambda_antisymmetric_stdCorr = (
        lambda_antisymmetric_lambda_symmetric_stdCorr ** 2
        + lambda_antisymmetric_mass_ratio_stdCorr ** 2
    ) ** 0.5

    # Draw a correction on the fit from a
    # Gaussian distribution with width lambda_antisymmetric_stdCorr
    # this is done by sampling a percent point function  (inverse cdf)
    # through a U{0,1} variable called binary_love_uniform

    lambda_antisymmetric_scatter = norm.ppf(binary_love_uniform, loc=0.,
                                            scale=lambda_antisymmetric_stdCorr)

    # Add the correction of the residual mean
    # and the Gaussian scatter to the lambda_antisymmetric_fitOnly value

    lambda_antisymmetric = lambda_antisymmetric_fitOnly + \
        (lambda_antisymmetric_meanCorr + lambda_antisymmetric_scatter)

    lambda_1 = lambda_symmetric_lambda_antisymmetric_to_lambda_1(lambda_symmetric, lambda_antisymmetric)
    lambda_2 = lambda_symmetric_lambda_antisymmetric_to_lambda_2(lambda_symmetric, lambda_antisymmetric)

    # The BinaryLove model is only physically valid where
    # lambda_2 > lambda_1 as it assumes mass_1 > mass_2
    # It also assumes both lambda1 and lambda2 to be positive
    # This is an explicit feature of the "raw" model fit,
    # but since this implementation also incorporates
    # marginalisation over the fit uncertainty, there can
    # be instances where those assumptions are randomly broken.
    # For those cases, set lambda_1 and lambda_2 to negative
    # values, which in turn will cause (effectively all) the
    # waveform models in LALSimulation to fail, thus setting
    # logL = -infinity

    # if np.greater(lambda_1, lambda_2) or np.less(lambda_1, 0) or np.less(lambda_2, 0):
    #    lambda_1 = -np.inf
    #    lambda_2 = -np.inf

    # For now set this through an explicit constraint prior instead

    return lambda_1, lambda_2


def binary_love_lambda_symmetric_to_lambda_1_lambda_2_automatic_marginalisation(lambda_symmetric, mass_ratio):
    """
    Convert from symmetric tidal terms to lambda_1 and lambda_2
    using BinaryLove relations

    See Yagi & Yunes, https://arxiv.org/abs/1512.02639
    and Chatziioannou, Haster, Zimmerman, https://arxiv.org/abs/1804.03221

    This function will use the implementation from the CHZ paper, which
    marginalises over the uncertainties in the BinaryLove fits.
    This is also implemented in LALInference through the function
    LALInferenceBinaryLove.

    This function should be used when the BinaryLove marginalisation wasn't
    explicitly active in the sampling stage. It will draw a random number in U[0,1]
    here instead.

    Parameters
    ==========
    lambda_symmetric: float
        Symmetric tidal parameter.
    mass_ratio: float
        Mass ratio (mass_2/mass_1, with mass_2 < mass_1) of the binary

    Returns
    ======
    lambda_1: float
        Tidal parameter of more massive neutron star.
    lambda_2: float
        Tidal parameter of less massive neutron star.
    """
    from ..core.utils import random

    binary_love_uniform = random.rng.uniform(0, 1, len(lambda_symmetric))

    lambda_1, lambda_2 = binary_love_lambda_symmetric_to_lambda_1_lambda_2_manual_marginalisation(
        binary_love_uniform, lambda_symmetric, mass_ratio)

    return lambda_1, lambda_2


def _generate_all_cbc_parameters(sample, defaults, base_conversion,
                                 likelihood=None, priors=None, npool=1):
    """Generate all cbc parameters, helper function for BBH/BNS"""
    output_sample = sample.copy()

    waveform_defaults = defaults
    for key in waveform_defaults:
        try:
            output_sample[key] = \
                likelihood.waveform_generator.waveform_arguments[key]
        except (KeyError, AttributeError):
            default = waveform_defaults[key]
            output_sample[key] = default
            logger.debug('Assuming {} = {}'.format(key, default))

    output_sample = fill_from_fixed_priors(output_sample, priors)
    output_sample, _ = base_conversion(output_sample)
    if likelihood is not None:
        added_time_jitter = (
            getattr(likelihood, "time_marginalization", False)
            and getattr(likelihood, "jitter_time", False)
            and "time_jitter" not in output_sample
        )
        if added_time_jitter:
            # Injection parameters do not include time jitter.
            # Use the centre of the jitter grid while calculating
            # post-processing diagnostics.
            logger.debug("Adding time jitter to sample for post-processing")
            output_sample["time_jitter"] = 0.0

        compute_per_detector_log_likelihoods(
            samples=output_sample, likelihood=likelihood, npool=npool)

        marginalized_parameters = getattr(likelihood, "_marginalized_parameters", list())
        if len(marginalized_parameters) > 0:
            try:
                generate_posterior_samples_from_marginalized_likelihood(
                    samples=output_sample, likelihood=likelihood, npool=npool)
            except MarginalizedLikelihoodReconstructionError as e:
                logger.warning(
                    "Marginalised parameter reconstruction failed with message "
                    "{}. Some parameters may not have the intended "
                    "interpretation.".format(e)
                )
        if priors is not None:
            misnamed_marginalizations = dict(
                luminosity_distance="distance",
                geocent_time="time",
                recalib_index="calibration",
            )
            for par in marginalized_parameters:
                name = misnamed_marginalizations.get(par, par)
                if (
                    getattr(likelihood, f'{name}_marginalization', False)
                    and par in likelihood.priors
                ):
                    priors[par] = likelihood.priors[par]

        if (
            not getattr(likelihood, "reference_frame", "sky") == "sky"
            or "geocent" not in getattr(likelihood, "time_reference", "geocent")
        ):
            try:
                generate_sky_frame_parameters(
                    samples=output_sample, likelihood=likelihood
                )
            except TypeError:
                logger.info(
                    "Failed to generate sky frame parameters for type {}"
                    .format(type(output_sample))
                )
        compute_snrs(output_sample, likelihood, npool=npool)
        # Remove the time jitter if it was added
        if added_time_jitter:
            output_sample.pop("time_jitter")
    for key, func in zip(["mass", "spin", "source frame"], [
            generate_mass_parameters, generate_spin_parameters,
            generate_source_frame_parameters]):
        try:
            output_sample = func(output_sample)
        except KeyError as e:
            logger.info(
                "Generation of {} parameters failed with message {}".format(
                    key, e))

    return output_sample


def generate_all_bbh_parameters(sample, likelihood=None, priors=None, npool=1):
    """
    From either a single sample or a set of samples fill in all missing
    BBH parameters, in place.

    Parameters
    ==========
    sample: dict or pandas.DataFrame
        Samples to fill in with extra parameters, this may be either an
        injection or posterior samples.
    likelihood: bilby.gw.likelihood.GravitationalWaveTransient, optional
        GravitationalWaveTransient used for sampling, used for waveform and
        likelihood.interferometers.
    priors: dict, optional
        Dictionary of prior objects, used to fill in non-sampled parameters.
    """
    waveform_defaults = {
        'reference_frequency': 50.0, 'waveform_approximant': 'IMRPhenomPv2',
        'minimum_frequency': 20.0}
    output_sample = _generate_all_cbc_parameters(
        sample, defaults=waveform_defaults,
        base_conversion=convert_to_lal_binary_black_hole_parameters,
        likelihood=likelihood, priors=priors, npool=npool)
    return output_sample


def generate_all_bns_parameters(sample, likelihood=None, priors=None, npool=1):
    """
    From either a single sample or a set of samples fill in all missing
    BNS parameters, in place.

    Since we assume BNS waveforms are aligned, component spins won't be
    calculated.

    Parameters
    ==========
    sample: dict or pandas.DataFrame
        Samples to fill in with extra parameters, this may be either an
        injection or posterior samples.
    likelihood: bilby.gw.likelihood.GravitationalWaveTransient, optional
        GravitationalWaveTransient used for sampling, used for waveform and
        likelihood.interferometers.
    priors: dict, optional
        Dictionary of prior objects, used to fill in non-sampled parameters.
    npool: int, (default=1)
        If given, perform generation (where possible) using a multiprocessing pool
    """
    waveform_defaults = {
        'reference_frequency': 50.0, 'waveform_approximant': 'TaylorF2',
        'minimum_frequency': 20.0}
    output_sample = _generate_all_cbc_parameters(
        sample, defaults=waveform_defaults,
        base_conversion=convert_to_lal_binary_neutron_star_parameters,
        likelihood=likelihood, priors=priors, npool=npool)
    try:
        output_sample = generate_tidal_parameters(output_sample)
    except KeyError as e:
        logger.debug(
            "Generation of tidal parameters failed with message {}".format(e))
    return output_sample


def generate_specific_parameters(sample, parameters):
    """
    Generate a specific subset of parameters that can be generated.

    Parameters
    ----------
    sample: dict
        The input sample to be converted.
    parameters: list
        The list of parameters to return.

    Returns
    -------
    output_sample: dict
        The converted parameters

    Notes
    -----
    This is _not_ an optimized function. Under the hood, it generates all
    possible parameters and then downselects.

    If the passed :code:`parameters` do not include the input parameters,
    those will not be returned.
    """
    updated_sample = generate_all_bns_parameters(sample=sample.copy())
    output_sample = sample.__class__()
    for key in parameters:
        if key in updated_sample:
            output_sample[key] = updated_sample[key]
        else:
            raise KeyError("{} not in converted sample.".format(key))
    return output_sample


def fill_from_fixed_priors(sample, priors):
    """Add parameters with delta function prior to the data frame/dictionary.

    Parameters
    ==========
    sample: dict
        A dictionary or data frame
    priors: dict
        A dictionary of priors

    Returns
    =======
    dict:
    """
    output_sample = sample.copy()
    if priors is not None:
        for name in priors:
            if isinstance(priors[name], DeltaFunction):
                output_sample[name] = priors[name].peak
    return output_sample


def generate_component_masses(sample, require_add=False, source=False):
    """"
    Add the component masses to the dataframe/dictionary
    We add:
        mass_1, mass_2
    Or if source=True
        mass_1_source, mass_2_source
    We also add any other masses which may be necessary for
    intermediate steps, i.e. typically the  total mass is necessary, along
    with the mass ratio, so these will usually be added to the dictionary

    If `require_add` is True, then having an incomplete set of mass
    parameters (so that the component mass parameters cannot be added)
    will throw an error, otherwise it will quietly add nothing to the
    dictionary.

    Parameters
    =========
    sample : dict
        The input dictionary with at least one
        component with overall mass scaling (i.e.
        chirp_mass, mass_1, mass_2, total_mass) and
        then any other mass parameter.
    source : bool, default False
        If True, then perform the conversions for source mass parameters
        i.e. mass_1_source instead of mass_1

    Returns
    dict : the updated dictionary
    """
    def check_and_return_quietly(require_add, sample):
        if require_add:
            raise KeyError("Insufficient mass parameters in input dictionary")
        else:
            return sample
    output_sample = sample.copy()

    if source:
        mass_1_key = "mass_1_source"
        mass_2_key = "mass_2_source"
        total_mass_key = "total_mass_source"
        chirp_mass_key = "chirp_mass_source"
    else:
        mass_1_key = "mass_1"
        mass_2_key = "mass_2"
        total_mass_key = "total_mass"
        chirp_mass_key = "chirp_mass"

    if mass_1_key in sample.keys():
        if mass_2_key in sample.keys():
            return output_sample
        if total_mass_key in sample.keys():
            output_sample[mass_2_key] = output_sample[total_mass_key] - (
                output_sample[mass_1_key]
            )
            return output_sample

        elif "mass_ratio" in sample.keys():
            pass
        elif "symmetric_mass_ratio" in sample.keys():
            output_sample["mass_ratio"] = (
                symmetric_mass_ratio_to_mass_ratio(
                    output_sample["symmetric_mass_ratio"])
            )
        elif chirp_mass_key in sample.keys():
            output_sample["mass_ratio"] = (
                mass_1_and_chirp_mass_to_mass_ratio(
                    mass_1=output_sample[mass_1_key],
                    chirp_mass=output_sample[chirp_mass_key])
            )
        else:
            return check_and_return_quietly(require_add, sample)

        output_sample[mass_2_key] = (
            output_sample["mass_ratio"] * output_sample[mass_1_key]
        )

        return output_sample

    elif mass_2_key in sample.keys():
        # mass_1 is not in the dict
        if total_mass_key in sample.keys():
            output_sample[mass_1_key] = (
                output_sample[total_mass_key] - output_sample[mass_2_key]
            )
            return output_sample
        elif "mass_ratio" in sample.keys():
            pass
        elif "symmetric_mass_ratio" in sample.keys():
            output_sample["mass_ratio"] = (
                symmetric_mass_ratio_to_mass_ratio(
                    output_sample["symmetric_mass_ratio"])
            )
        elif chirp_mass_key in sample.keys():
            output_sample["mass_ratio"] = (
                mass_2_and_chirp_mass_to_mass_ratio(
                    mass_2=output_sample[mass_2_key],
                    chirp_mass=output_sample[chirp_mass_key])
            )
        else:
            check_and_return_quietly(require_add, sample)

        output_sample[mass_1_key] = 1 / output_sample["mass_ratio"] * (
            output_sample[mass_2_key]
        )

        return output_sample

    # Only if neither mass_1 or mass_2 is in the input sample
    if total_mass_key in sample.keys():
        if "mass_ratio" in sample.keys():
            pass  # We have everything we need already
        elif "symmetric_mass_ratio" in sample.keys():
            output_sample["mass_ratio"] = (
                symmetric_mass_ratio_to_mass_ratio(
                    output_sample["symmetric_mass_ratio"])
            )
        elif chirp_mass_key in sample.keys():
            output_sample["symmetric_mass_ratio"] = (
                chirp_mass_and_total_mass_to_symmetric_mass_ratio(
                    chirp_mass=output_sample[chirp_mass_key],
                    total_mass=output_sample[total_mass_key])
            )
            output_sample["mass_ratio"] = (
                symmetric_mass_ratio_to_mass_ratio(
                    output_sample["symmetric_mass_ratio"])
            )
        else:
            return check_and_return_quietly(require_add, sample)

    elif chirp_mass_key in sample.keys():
        if "mass_ratio" in sample.keys():
            pass
        elif "symmetric_mass_ratio" in sample.keys():
            output_sample["mass_ratio"] = (
                symmetric_mass_ratio_to_mass_ratio(
                    sample["symmetric_mass_ratio"])
            )
        else:
            return check_and_return_quietly(require_add, sample)

        output_sample[total_mass_key] = (
            chirp_mass_and_mass_ratio_to_total_mass(
                chirp_mass=output_sample[chirp_mass_key],
                mass_ratio=output_sample["mass_ratio"])
        )

    # We haven't matched any of the criteria
    if total_mass_key not in output_sample.keys() or (
            "mass_ratio" not in output_sample.keys()):
        return check_and_return_quietly(require_add, sample)
    mass_1, mass_2 = (
        total_mass_and_mass_ratio_to_component_masses(
            total_mass=output_sample[total_mass_key],
            mass_ratio=output_sample["mass_ratio"])
    )
    output_sample[mass_1_key] = mass_1
    output_sample[mass_2_key] = mass_2

    return output_sample


def generate_mass_parameters(sample, source=False):
    """
    Add the known mass parameters to the data frame/dictionary.  We do
    not recompute keys already present in the dictionary

    We add, potentially:
        chirp_mass, total_mass, symmetric_mass_ratio, mass_ratio, mass_1, mass_2
    Or if source=True:
        chirp_mass_source, total_mass_source, symmetric_mass_ratio, mass_ratio, mass_1_source, mass_2_source

    Parameters
    ==========
    sample : dict
        The input dictionary with two "spanning" mass parameters
        e.g. (mass_1, mass_2), or (chirp_mass, mass_ratio), but not e.g. only
        (mass_ratio, symmetric_mass_ratio)
    source : bool, default False
        If True, then perform the conversions for source mass parameters
        i.e. mass_1_source instead of mass_1

    Returns
    =======
    dict: The updated dictionary

    """
    # Only add the parameters if they're not already present
    intermediate_sample = generate_component_masses(sample, source=source)
    output_sample = intermediate_sample.copy()

    if source:
        mass_1_key = 'mass_1_source'
        mass_2_key = 'mass_2_source'
        total_mass_key = 'total_mass_source'
        chirp_mass_key = 'chirp_mass_source'
    else:
        mass_1_key = 'mass_1'
        mass_2_key = 'mass_2'
        total_mass_key = 'total_mass'
        chirp_mass_key = 'chirp_mass'

    if chirp_mass_key not in output_sample.keys():
        output_sample[chirp_mass_key] = (
            component_masses_to_chirp_mass(output_sample[mass_1_key],
                                           output_sample[mass_2_key])
        )
    if total_mass_key not in output_sample.keys():
        output_sample[total_mass_key] = (
            component_masses_to_total_mass(output_sample[mass_1_key],
                                           output_sample[mass_2_key])
        )
    if 'symmetric_mass_ratio' not in output_sample.keys():
        output_sample['symmetric_mass_ratio'] = (
            component_masses_to_symmetric_mass_ratio(output_sample[mass_1_key],
                                                     output_sample[mass_2_key])
        )
    if 'mass_ratio' not in output_sample.keys():
        output_sample['mass_ratio'] = (
            component_masses_to_mass_ratio(output_sample[mass_1_key],
                                           output_sample[mass_2_key])
        )

    return output_sample


def generate_spin_parameters(sample):
    """
    Add all spin parameters to the data frame/dictionary.

    We add:
        cartesian spin components, chi_eff, chi_p cos tilt 1, cos tilt 2

    Parameters
    ==========
    sample : dict, pandas.DataFrame
        The input dictionary with some spin parameters

    Returns
    =======
    dict: The updated dictionary

    """
    output_sample = sample.copy()

    output_sample = generate_component_spins(output_sample)
    xp = array_module(sample)

    output_sample['chi_eff'] = (output_sample['spin_1z'] +
                                output_sample['spin_2z'] *
                                output_sample['mass_ratio']) /\
                               (1 + output_sample['mass_ratio'])

    output_sample['chi_1_in_plane'] = (
        output_sample['spin_1x'] ** 2 + output_sample['spin_1y'] ** 2
    ) ** 0.5
    output_sample['chi_2_in_plane'] = (
        output_sample['spin_2x'] ** 2 + output_sample['spin_2y'] ** 2
    ) ** 0.5

    output_sample['chi_p'] = xp.maximum(
        output_sample['chi_1_in_plane'],
        (4 * output_sample['mass_ratio'] + 3) /
        (3 * output_sample['mass_ratio'] + 4) * output_sample['mass_ratio'] *
        output_sample['chi_2_in_plane'])

    try:
        output_sample['cos_tilt_1'] = xp.cos(output_sample['tilt_1'])
        output_sample['cos_tilt_2'] = xp.cos(output_sample['tilt_2'])
    except KeyError:
        pass

    return output_sample


def generate_component_spins(sample):
    """
    Add the component spins to the data frame/dictionary.

    This function uses a lalsimulation function to transform the spins.

    Parameters
    ==========
    sample: A dictionary with the necessary spin conversion parameters:
    'theta_jn', 'phi_jl', 'tilt_1', 'tilt_2', 'phi_12', 'a_1', 'a_2', 'mass_1',
    'mass_2', 'reference_frequency', 'phase'

    Returns
    =======
    dict: The updated dictionary

    """
    output_sample = sample.copy()
    spin_conversion_parameters =\
        ['theta_jn', 'phi_jl', 'tilt_1', 'tilt_2', 'phi_12', 'a_1', 'a_2',
         'mass_1', 'mass_2', 'reference_frequency', 'phase']
    if all(key in output_sample.keys() for key in spin_conversion_parameters):
        xp = array_module(output_sample["theta_jn"])
        (
            output_sample['iota'], output_sample['spin_1x'],
            output_sample['spin_1y'], output_sample['spin_1z'],
            output_sample['spin_2x'], output_sample['spin_2y'],
            output_sample['spin_2z']
        ) = xp.vectorize(bilby_to_lalsimulation_spins)(
            output_sample['theta_jn'], output_sample['phi_jl'],
            output_sample['tilt_1'], output_sample['tilt_2'],
            output_sample['phi_12'], output_sample['a_1'], output_sample['a_2'],
            output_sample['mass_1'] * solar_mass,
            output_sample['mass_2'] * solar_mass,
            output_sample['reference_frequency'], output_sample['phase']
        )

        output_sample['phi_1'] =\
            xp.fmod(2 * np.pi + xp.arctan2(
                output_sample['spin_1y'], output_sample['spin_1x']), 2 * np.pi)
        output_sample['phi_2'] =\
            xp.fmod(2 * np.pi + xp.arctan2(
                output_sample['spin_2y'], output_sample['spin_2x']), 2 * np.pi)

    elif 'chi_1' in output_sample and 'chi_2' in output_sample:
        output_sample['spin_1x'] = 0
        output_sample['spin_1y'] = 0
        output_sample['spin_1z'] = output_sample['chi_1']
        output_sample['spin_2x'] = 0
        output_sample['spin_2y'] = 0
        output_sample['spin_2z'] = output_sample['chi_2']
    else:
        logger.debug("Component spin extraction failed.")

    return output_sample


def generate_tidal_parameters(sample):
    """
    Generate all tidal parameters

    lambda_tilde, delta_lambda_tilde

    Parameters
    ==========
    sample: dict, pandas.DataFrame
        Should contain lambda_1, lambda_2

    Returns
    =======
    output_sample: dict, pandas.DataFrame
        Updated sample
    """
    output_sample = sample.copy()

    output_sample['lambda_tilde'] =\
        lambda_1_lambda_2_to_lambda_tilde(
            output_sample['lambda_1'], output_sample['lambda_2'],
            output_sample['mass_1'], output_sample['mass_2'])
    output_sample['delta_lambda_tilde'] = \
        lambda_1_lambda_2_to_delta_lambda_tilde(
            output_sample['lambda_1'], output_sample['lambda_2'],
            output_sample['mass_1'], output_sample['mass_2'])

    return output_sample


def generate_source_frame_parameters(sample):
    """
    Generate source frame masses along with redshifts and comoving distance.

    Parameters
    ==========
    sample: dict, pandas.DataFrame

    Returns
    =======
    output_sample: dict, pandas.DataFrame
    """
    output_sample = sample.copy()

    output_sample['redshift'] =\
        luminosity_distance_to_redshift(output_sample['luminosity_distance'])
    output_sample['comoving_distance'] =\
        redshift_to_comoving_distance(output_sample['redshift'])

    for key in ['mass_1', 'mass_2', 'chirp_mass', 'total_mass']:
        if key in output_sample:
            output_sample['{}_source'.format(key)] =\
                output_sample[key] / (1 + output_sample['redshift'])

    return output_sample


def compute_snrs(sample, likelihood, npool=1):
    """
    Compute the optimal and matched filter snrs of all posterior samples
    and print it out.

    Parameters
    ==========
    sample: dict or array_like

    likelihood: bilby.gw.likelihood.GravitationalWaveTransient
        Likelihood function to be applied on the posterior

    """
    if likelihood is not None:
        if isinstance(sample, dict):
            signal_polarizations = likelihood.waveform_generator.frequency_domain_strain(sample.copy())
            for ifo in likelihood.interferometers:
                per_detector_snr = likelihood.calculate_snrs(signal_polarizations, ifo, parameters=sample)
                sample['{}_matched_filter_snr'.format(ifo.name)] =\
                    per_detector_snr.complex_matched_filter_snr
                sample['{}_optimal_snr'.format(ifo.name)] = \
                    per_detector_snr.optimal_snr_squared.real ** 0.5
        else:
            from tqdm.auto import tqdm
            logger.info('Computing SNRs for every sample.')

            fill_args = [(ii, row) for ii, row in sample.iterrows()]
            if npool > 1:
                from ..core.sampler.base_sampler import _initialize_global_variables
                pool = multiprocessing.Pool(
                    processes=npool,
                    initializer=_initialize_global_variables,
                    initargs=(likelihood, None, None, False, dict()),
                )
                logger.info(
                    "Using a pool with size {} for nsamples={}".format(npool, len(sample))
                )
                new_samples = pool.map(_compute_snrs, tqdm(fill_args, file=sys.stdout))
                pool.close()
                pool.join()
            else:
                from ..core.sampler.base_sampler import _sampling_convenience_dump
                _sampling_convenience_dump.likelihood = likelihood
                new_samples = [_compute_snrs(xx) for xx in tqdm(fill_args, file=sys.stdout)]

            for ii, ifo in enumerate(likelihood.interferometers):
                snr_updates = dict()
                for key in new_samples[0][ii].snrs_as_sample.keys():
                    snr_updates[f"{ifo.name}_{key}"] = list()
                for new_sample in new_samples:
                    snr_update = new_sample[ii].snrs_as_sample
                    for key, val in snr_update.items():
                        snr_updates[f"{ifo.name}_{key}"].append(val)
                for k, v in snr_updates.items():
                    sample[k] = v
    else:
        logger.debug('Not computing SNRs.')


def _compute_snrs(args):
    """A wrapper of computing the SNRs to enable multiprocessing"""
    from ..core.sampler.base_sampler import _sampling_convenience_dump
    likelihood = _sampling_convenience_dump.likelihood
    ii, sample = args
    sample = dict(sample).copy()
    signal_polarizations = likelihood.waveform_generator.frequency_domain_strain(
        sample.copy()
    )
    snrs = list()
    for ifo in likelihood.interferometers:
        snrs.append(likelihood.calculate_snrs(
            signal_polarizations, ifo, return_array=False, parameters=sample
        ))
    return snrs


def compute_per_detector_log_likelihoods(samples, likelihood, npool=1, block=10):
    """
    Calculate the log likelihoods in each detector.

    Parameters
    ==========
    samples: DataFrame
        Posterior from run with a marginalised likelihood.
    likelihood: bilby.gw.likelihood.GravitationalWaveTransient
        Likelihood used during sampling.
    npool: int, (default=1)
        If given, perform generation (where possible) using a multiprocessing pool
    block: int, (default=10)
        Size of the blocks to use in multiprocessing

    Returns
    =======
    sample: DataFrame
        Returns the posterior with new samples.
    """
    if likelihood is not None:
        if not callable(likelihood.compute_per_detector_log_likelihood):
            logger.debug('Not computing per-detector log likelihoods.')
            return samples

        if isinstance(samples, dict):
            samples = likelihood.compute_per_detector_log_likelihood(samples)
            return samples

        elif not isinstance(samples, DataFrame):
            raise ValueError("Unable to handle input samples of type {}".format(type(samples)))
        from tqdm.auto import tqdm

        logger.info('Computing per-detector log likelihoods.')

        # Initialize cache dict
        cached_samples_dict = dict()

        # Store samples to convert for checking
        cached_samples_dict["_samples"] = samples

        # Set up the multiprocessing
        if npool > 1:
            from ..core.sampler.base_sampler import _initialize_global_variables
            pool = multiprocessing.Pool(
                processes=npool,
                initializer=_initialize_global_variables,
                initargs=(likelihood, None, None, False, dict()),
            )
            logger.info(
                "Using a pool with size {} for nsamples={}"
                .format(npool, len(samples))
            )
        else:
            from ..core.sampler.base_sampler import _sampling_convenience_dump
            _sampling_convenience_dump.likelihood = likelihood
            pool = None

        fill_args = [(ii, row) for ii, row in samples.iterrows()]
        ii = 0
        pbar = tqdm(total=len(samples), file=sys.stdout)
        while ii < len(samples):
            if ii in cached_samples_dict:
                ii += block
                pbar.update(block)
                continue

            if pool is not None:
                subset_samples = pool.map(_compute_per_detector_log_likelihoods,
                                          fill_args[ii: ii + block])
            else:
                subset_samples = [list(_compute_per_detector_log_likelihoods(xx))
                                  for xx in fill_args[ii: ii + block]]

            cached_samples_dict[ii] = subset_samples

            ii += block
            pbar.update(len(subset_samples))
        pbar.close()

        if pool is not None:
            pool.close()
            pool.join()

        new_samples = np.concatenate(
            [np.array(val) for key, val in cached_samples_dict.items() if key != "_samples"]
        )

        for ii, key in \
                enumerate([f'{ifo.name}_log_likelihood' for ifo in likelihood.interferometers]):
            samples[key] = new_samples[:, ii]

        return samples

    else:
        logger.debug('Not computing per-detector log likelihoods.')


def _compute_per_detector_log_likelihoods(args):
    """A wrapper of computing the per-detector log likelihoods to enable multiprocessing"""
    from ..core.sampler.base_sampler import _sampling_convenience_dump
    likelihood = _sampling_convenience_dump.likelihood
    _, sample = args
    sample = dict(sample).copy()
    new_sample = likelihood.compute_per_detector_log_likelihood(sample)
    return tuple((new_sample[key] for key in
                  [f'{ifo.name}_log_likelihood' for ifo in likelihood.interferometers]))


def generate_posterior_samples_from_marginalized_likelihood(
        samples, likelihood, npool=1, block=10, use_cache=True):
    """
    Reconstruct the distance posterior from a run which used a likelihood which
    explicitly marginalised over time/distance/phase.

    See Eq. (C29-C32) of https://arxiv.org/abs/1809.02293

    Parameters
    ==========
    samples: DataFrame
        Posterior from run with a marginalised likelihood.
    likelihood: bilby.gw.likelihood.GravitationalWaveTransient
        Likelihood used during sampling.
    npool: int, (default=1)
        If given, perform generation (where possible) using a multiprocessing pool
    block: int, (default=10)
        Size of the blocks to use in multiprocessing
    use_cache: bool, (default=True)
        If true, cache the generation so that reconstuction can begin from the
        cache on restart.

    Returns
    =======
    sample: DataFrame
        Returns the posterior with new samples.
    """
    from ..core.utils.random import generate_seeds

    marginalized_parameters = getattr(likelihood, "_marginalized_parameters", list())
    if len(marginalized_parameters) == 0:
        return samples

    # pass through a dictionary
    if isinstance(samples, dict):
        return samples
    elif not isinstance(samples, DataFrame):
        raise ValueError("Unable to handle input samples of type {}".format(type(samples)))
    from tqdm.auto import tqdm

    logger.info('Reconstructing marginalised parameters.')

    try:
        cache_filename = f"{likelihood.outdir}/.{likelihood.label}_generate_posterior_cache.pickle"
    except AttributeError:
        logger.warning("Likelihood has no outdir and label attribute: caching disabled")
        use_cache = False

    if use_cache and os.path.exists(cache_filename) and not command_line_args.clean:
        try:
            with open(cache_filename, "rb") as f:
                cached_samples_dict = pickle.load(f)
        except EOFError:
            logger.warning("Cache file is empty")
            cached_samples_dict = None

        # Check the samples are identical between the cache and current
        if (cached_samples_dict is not None) and (cached_samples_dict["_samples"].equals(samples)):
            # Calculate reconstruction percentage and print a log message
            nsamples_converted = np.sum(
                [len(val) for key, val in cached_samples_dict.items() if key != "_samples"]
            )
            perc = 100 * nsamples_converted / len(cached_samples_dict["_samples"])
            logger.info(f'Using cached reconstruction with {perc:0.1f}% converted.')
        else:
            logger.info("Cached samples dict out of date, ignoring")
            cached_samples_dict = dict(_samples=samples)

    else:
        # Initialize cache dict
        cached_samples_dict = dict()

        # Store samples to convert for checking
        cached_samples_dict["_samples"] = samples

    # Set up the multiprocessing
    if npool > 1:
        from ..core.sampler.base_sampler import _initialize_global_variables
        pool = multiprocessing.Pool(
            processes=npool,
            initializer=_initialize_global_variables,
            initargs=(likelihood, None, None, False, dict()),
        )
        logger.info(
            "Using a pool with size {} for nsamples={}"
            .format(npool, len(samples))
        )
    else:
        from ..core.sampler.base_sampler import _sampling_convenience_dump
        _sampling_convenience_dump.likelihood = likelihood
        pool = None

    seeds = generate_seeds(len(samples))
    fill_args = [(ii, row, seed) for (ii, row), seed in zip(samples.iterrows(), seeds)]
    ii = 0
    pbar = tqdm(total=len(samples), file=sys.stdout)
    while ii < len(samples):
        if ii in cached_samples_dict:
            ii += block
            pbar.update(block)
            continue

        if pool is not None:
            subset_samples = pool.map(fill_sample, fill_args[ii: ii + block])
        else:
            subset_samples = [list(fill_sample(xx)) for xx in fill_args[ii: ii + block]]

        cached_samples_dict[ii] = subset_samples

        if use_cache:
            safe_file_dump(cached_samples_dict, cache_filename, "pickle")

        ii += block
        pbar.update(len(subset_samples))
    pbar.close()

    if pool is not None:
        pool.close()
        pool.join()

    new_samples = np.concatenate(
        [np.array(val) for key, val in cached_samples_dict.items() if key != "_samples"]
    )

    for ii, key in enumerate(marginalized_parameters):
        samples[key] = new_samples[:, ii]

    return samples


def generate_sky_frame_parameters(samples, likelihood):
    if isinstance(samples, dict):
        samples.update(likelihood.get_sky_frame_parameters(samples))
        return
    elif not isinstance(samples, DataFrame):
        raise ValueError
    from tqdm.auto import tqdm

    logger.info('Generating sky frame parameters.')
    new_samples = list()
    for ii in tqdm(range(len(samples)), file=sys.stdout):
        sample = dict(samples.iloc[ii]).copy()
        new_samples.append(likelihood.get_sky_frame_parameters(sample))
    new_samples = DataFrame(new_samples)
    for key in new_samples:
        samples[key] = new_samples[key]


def fill_sample(args):
    from ..core.sampler.base_sampler import _sampling_convenience_dump
    from ..core.utils.random import seed

    _, sample, rseed = args
    seed(rseed)
    likelihood = _sampling_convenience_dump.likelihood
    marginalized_parameters = getattr(likelihood, "_marginalized_parameters", list())
    sample = dict(sample).copy()
    new_sample = likelihood.generate_posterior_sample_from_marginalized_likelihood(sample)
    return tuple((new_sample[key] for key in marginalized_parameters))


def identity_map_conversion(parameters):
    """An identity map conversion function that makes no changes to the parameters,
    but returns the correct signature expected by other conversion functions
    (e.g. convert_to_lal_binary_black_hole_parameters)"""
    return parameters, []


def identity_map_generation(sample, likelihood=None, priors=None, npool=1):
    """An identity map generation function that handles marginalizations, SNRs, etc. correctly,
    but does not attempt e.g. conversions in mass or spins

    Parameters
    ==========
    sample: dict or pandas.DataFrame
        Samples to fill in with extra parameters, this may be either an
        injection or posterior samples.
    likelihood: bilby.gw.likelihood.GravitationalWaveTransient, optional
        GravitationalWaveTransient used for sampling, used for waveform and
        likelihood.interferometers.
    priors: dict, optional
        Dictionary of prior objects, used to fill in non-sampled parameters.

    Returns
    =======

    """
    output_sample = sample.copy()

    output_sample = fill_from_fixed_priors(output_sample, priors)

    if likelihood is not None:
        compute_per_detector_log_likelihoods(
            samples=output_sample, likelihood=likelihood, npool=npool)

        marginalized_parameters = getattr(likelihood, "_marginalized_parameters", list())
        if len(marginalized_parameters) > 0:
            try:
                generate_posterior_samples_from_marginalized_likelihood(
                    samples=output_sample, likelihood=likelihood, npool=npool)
            except MarginalizedLikelihoodReconstructionError as e:
                logger.warning(
                    "Marginalised parameter reconstruction failed with message "
                    "{}. Some parameters may not have the intended "
                    "interpretation.".format(e)
                )

        if ("ra" in output_sample.keys() and "dec" in output_sample.keys() and "psi" in output_sample.keys()):
            compute_snrs(output_sample, likelihood, npool=npool)
        else:
            logger.info(
                "Skipping SNR computation since samples have insufficient sky location information"
            )

    return output_sample
