import unittest

import array_api_compat as aac
import numpy as np
import pandas as pd
import pytest

import bilby
from bilby.gw import conversion


@pytest.mark.array_backend
@pytest.mark.usefixtures("xp_class")
class TestBasicConversions(unittest.TestCase):
    def setUp(self):
        self.mass_1 = self.xp.asarray(1.4)
        self.mass_2 = self.xp.asarray(1.3)
        self.mass_ratio = self.xp.asarray(13 / 14)
        self.total_mass = self.xp.asarray(2.7)
        self.chirp_mass = (self.mass_1 * self.mass_2) ** 0.6 / self.total_mass ** 0.2
        self.symmetric_mass_ratio = (self.mass_1 * self.mass_2) / self.total_mass ** 2
        self.cos_angle = self.xp.asarray(-1.0)
        self.angle = self.xp.pi
        self.lambda_1 = self.xp.asarray(300.0)
        self.lambda_2 = self.xp.asarray(300.0 * (14 / 13) ** 5)
        self.lambda_tilde = self.xp.asarray(
            8
            / 13
            * (
                (
                    1
                    + 7 * self.symmetric_mass_ratio
                    - 31 * self.symmetric_mass_ratio ** 2
                )
                * (self.lambda_1 + self.lambda_2)
                + (1 - 4 * self.symmetric_mass_ratio) ** 0.5
                * (
                    1
                    + 9 * self.symmetric_mass_ratio
                    - 11 * self.symmetric_mass_ratio ** 2
                )
                * (self.lambda_1 - self.lambda_2)
            )
        )
        self.delta_lambda_tilde = self.xp.asarray(
            1
            / 2
            * (
                (1 - 4 * self.symmetric_mass_ratio) ** 0.5
                * (
                    1
                    - 13272 / 1319 * self.symmetric_mass_ratio
                    + 8944 / 1319 * self.symmetric_mass_ratio ** 2
                )
                * (self.lambda_1 + self.lambda_2)
                + (
                    1
                    - 15910 / 1319 * self.symmetric_mass_ratio
                    + 32850 / 1319 * self.symmetric_mass_ratio ** 2
                    + 3380 / 1319 * self.symmetric_mass_ratio ** 3
                )
                * (self.lambda_1 - self.lambda_2)
            )
        )

    def tearDown(self):
        del self.mass_1
        del self.mass_2
        del self.mass_ratio
        del self.total_mass
        del self.chirp_mass
        del self.symmetric_mass_ratio

    def test_total_mass_and_mass_ratio_to_component_masses(self):
        mass_1, mass_2 = conversion.total_mass_and_mass_ratio_to_component_masses(
            self.mass_ratio, self.total_mass
        )
        self.assertTrue(
            all([abs(mass_1 - self.mass_1) < 1e-5, abs(mass_2 - self.mass_2) < 1e-5])
        )
        self.assertEqual(aac.get_namespace(mass_1), self.xp)
        self.assertEqual(aac.get_namespace(mass_2), self.xp)

    def test_chirp_mass_and_primary_mass_to_mass_ratio(self):
        mass_ratio = conversion.chirp_mass_and_primary_mass_to_mass_ratio(
            self.chirp_mass, self.mass_1
        )
        self.assertAlmostEqual(float(self.mass_ratio), float(mass_ratio))
        self.assertEqual(aac.get_namespace(mass_ratio), self.xp)

    def test_symmetric_mass_ratio_to_mass_ratio(self):
        mass_ratio = conversion.symmetric_mass_ratio_to_mass_ratio(
            self.symmetric_mass_ratio
        )
        self.assertAlmostEqual(float(self.mass_ratio), float(mass_ratio))
        self.assertEqual(aac.get_namespace(mass_ratio), self.xp)

    def test_chirp_mass_and_total_mass_to_symmetric_mass_ratio(self):
        symmetric_mass_ratio = conversion.chirp_mass_and_total_mass_to_symmetric_mass_ratio(
            self.chirp_mass, self.total_mass
        )
        self.assertAlmostEqual(float(self.symmetric_mass_ratio), float(symmetric_mass_ratio))
        self.assertEqual(aac.get_namespace(symmetric_mass_ratio), self.xp)

    def test_chirp_mass_and_mass_ratio_to_total_mass(self):
        total_mass = conversion.chirp_mass_and_mass_ratio_to_total_mass(
            self.chirp_mass, self.mass_ratio
        )
        self.assertAlmostEqual(float(self.total_mass), float(total_mass))
        self.assertEqual(aac.get_namespace(total_mass), self.xp)

    def test_chirp_mass_and_mass_ratio_to_component_masses(self):
        mass_1, mass_2 = \
            conversion.chirp_mass_and_mass_ratio_to_component_masses(
                self.chirp_mass, self.mass_ratio)
        self.assertAlmostEqual(self.mass_1, mass_1)
        self.assertAlmostEqual(self.mass_2, mass_2)
        self.assertEqual(aac.get_namespace(mass_1), self.xp)
        self.assertEqual(aac.get_namespace(mass_2), self.xp)

    def test_component_masses_to_chirp_mass(self):
        chirp_mass = conversion.component_masses_to_chirp_mass(self.mass_1, self.mass_2)
        self.assertAlmostEqual(self.chirp_mass, chirp_mass)
        self.assertEqual(aac.get_namespace(chirp_mass), self.xp)

    def test_component_masses_to_total_mass(self):
        total_mass = conversion.component_masses_to_total_mass(self.mass_1, self.mass_2)
        self.assertAlmostEqual(self.total_mass, total_mass)
        self.assertEqual(aac.get_namespace(total_mass), self.xp)

    def test_component_masses_to_symmetric_mass_ratio(self):
        symmetric_mass_ratio = conversion.component_masses_to_symmetric_mass_ratio(
            self.mass_1, self.mass_2
        )
        self.assertAlmostEqual(self.symmetric_mass_ratio, symmetric_mass_ratio)
        self.assertEqual(aac.get_namespace(symmetric_mass_ratio), self.xp)

    def test_component_masses_to_mass_ratio(self):
        mass_ratio = conversion.component_masses_to_mass_ratio(self.mass_1, self.mass_2)
        self.assertAlmostEqual(float(self.mass_ratio), float(mass_ratio))
        self.assertEqual(aac.get_namespace(mass_ratio), self.xp)

    def test_mass_1_and_chirp_mass_to_mass_ratio(self):
        mass_ratio = conversion.mass_1_and_chirp_mass_to_mass_ratio(
            self.mass_1, self.chirp_mass
        )
        self.assertAlmostEqual(self.mass_ratio, mass_ratio)
        self.assertEqual(aac.get_namespace(mass_ratio), self.xp)

    def test_lambda_tilde_to_lambda_1_lambda_2(self):
        lambda_1, lambda_2 = conversion.lambda_tilde_to_lambda_1_lambda_2(
            self.lambda_tilde, self.mass_1, self.mass_2
        )
        self.assertTrue(
            all(
                [
                    abs(self.lambda_1 - lambda_1) < 1e-5,
                    abs(self.lambda_2 - lambda_2) < 1e-5,
                ]
            )
        )
        self.assertEqual(aac.get_namespace(lambda_1), self.xp)
        self.assertEqual(aac.get_namespace(lambda_2), self.xp)

    def test_lambda_tilde_delta_lambda_tilde_to_lambda_1_lambda_2(self):
        (
            lambda_1,
            lambda_2,
        ) = conversion.lambda_tilde_delta_lambda_tilde_to_lambda_1_lambda_2(
            self.lambda_tilde, self.delta_lambda_tilde, self.mass_1, self.mass_2
        )
        self.assertTrue(
            all(
                [
                    abs(self.lambda_1 - lambda_1) < 1e-5,
                    abs(self.lambda_2 - lambda_2) < 1e-5,
                ]
            )
        )
        self.assertEqual(aac.get_namespace(lambda_1), self.xp)
        self.assertEqual(aac.get_namespace(lambda_2), self.xp)

    def test_lambda_1_lambda_2_to_lambda_tilde(self):
        lambda_tilde = conversion.lambda_1_lambda_2_to_lambda_tilde(
            self.lambda_1, self.lambda_2, self.mass_1, self.mass_2
        )
        self.assertTrue((self.lambda_tilde - lambda_tilde) < 1e-5)
        self.assertEqual(aac.get_namespace(lambda_tilde), self.xp)

    def test_lambda_1_lambda_2_to_delta_lambda_tilde(self):
        delta_lambda_tilde = conversion.lambda_1_lambda_2_to_delta_lambda_tilde(
            self.lambda_1, self.lambda_2, self.mass_1, self.mass_2
        )
        self.assertTrue((self.delta_lambda_tilde - delta_lambda_tilde) < 1e-5)
        self.assertEqual(aac.get_namespace(delta_lambda_tilde), self.xp)

    def test_tidal_combinations_do_not_depend_on_star_labelling(self):
        """
        lambda_tilde and delta_lambda_tilde are defined with star 1 the more massive
        star. Passing the lighter star as star 1 must give the same values, scalar
        and elementwise.
        """
        lambda_tilde = conversion.lambda_1_lambda_2_to_lambda_tilde(
            self.lambda_2, self.lambda_1, self.mass_2, self.mass_1
        )
        delta_lambda_tilde = conversion.lambda_1_lambda_2_to_delta_lambda_tilde(
            self.lambda_2, self.lambda_1, self.mass_2, self.mass_1
        )
        self.assertTrue(abs(self.lambda_tilde - lambda_tilde) < 1e-5)
        self.assertTrue(abs(self.delta_lambda_tilde - delta_lambda_tilde) < 1e-5)
        # one array with both labellings
        lambda_a = self.xp.stack([self.lambda_1, self.lambda_2])
        lambda_b = self.xp.stack([self.lambda_2, self.lambda_1])
        mass_a = self.xp.stack([self.mass_1, self.mass_2])
        mass_b = self.xp.stack([self.mass_2, self.mass_1])
        lambda_tilde = conversion.lambda_1_lambda_2_to_lambda_tilde(lambda_a, lambda_b, mass_a, mass_b)
        delta_lambda_tilde = conversion.lambda_1_lambda_2_to_delta_lambda_tilde(lambda_a, lambda_b, mass_a, mass_b)
        self.assertTrue(self.xp.all(abs(self.lambda_tilde - lambda_tilde) < 1e-5))
        self.assertTrue(self.xp.all(abs(self.delta_lambda_tilde - delta_lambda_tilde) < 1e-5))
        self.assertEqual(aac.get_namespace(lambda_tilde), self.xp)

    def test_identity_conversion(self):
        original_samples = dict(
            mass_1=self.mass_1,
            mass_2=self.mass_2,
            mass_ratio=self.mass_ratio,
            total_mass=self.total_mass,
            chirp_mass=self.chirp_mass,
            symmetric_mass_ratio=self.symmetric_mass_ratio,
            cos_angle=self.cos_angle,
            angle=self.angle,
            lambda_1=self.lambda_1,
            lambda_2=self.lambda_2,
            lambda_tilde=self.lambda_tilde,
            delta_lambda_tilde=self.delta_lambda_tilde
        )
        identity_samples, blank_list = conversion.identity_map_conversion(original_samples)
        assert blank_list == []
        for key, val in identity_samples.items():
            assert val == self.__dict__[key]


class TestConvertToLALParams(unittest.TestCase):
    def setUp(self):
        self.search_keys = []
        self.parameters = dict()
        self.component_mass_pars = dict(mass_1=1.4, mass_2=1.4)
        self.mass_parameters = self.component_mass_pars.copy()
        self.mass_parameters["mass_ratio"] = conversion.component_masses_to_mass_ratio(
            **self.component_mass_pars
        )
        self.mass_parameters[
            "symmetric_mass_ratio"
        ] = conversion.component_masses_to_symmetric_mass_ratio(
            **self.component_mass_pars
        )
        self.mass_parameters["chirp_mass"] = conversion.component_masses_to_chirp_mass(
            **self.component_mass_pars
        )
        self.mass_parameters["total_mass"] = conversion.component_masses_to_total_mass(
            **self.component_mass_pars
        )
        self.component_tidal_parameters = dict(lambda_1=300, lambda_2=300)
        self.all_component_pars = self.component_tidal_parameters.copy()
        self.all_component_pars.update(self.component_mass_pars)
        self.tidal_parameters = self.component_tidal_parameters.copy()
        self.tidal_parameters[
            "lambda_tilde"
        ] = conversion.lambda_1_lambda_2_to_lambda_tilde(**self.all_component_pars)
        self.tidal_parameters[
            "delta_lambda_tilde"
        ] = conversion.lambda_1_lambda_2_to_delta_lambda_tilde(
            **self.all_component_pars
        )

    def tearDown(self):
        del self.search_keys
        del self.parameters

    def bbh_convert(self):
        (
            self.parameters,
            self.added_keys,
        ) = conversion.convert_to_lal_binary_black_hole_parameters(self.parameters)

    def bns_convert(self):
        (
            self.parameters,
            self.added_keys,
        ) = conversion.convert_to_lal_binary_neutron_star_parameters(self.parameters)

    def test_redshift_to_luminosity_distance(self):
        self.parameters["redshift"] = 1
        dl = conversion.redshift_to_luminosity_distance(self.parameters["redshift"])
        self.bbh_convert()
        self.assertEqual(self.parameters["luminosity_distance"], dl)

    def test_comoving_to_luminosity_distance(self):
        self.parameters["comoving_distance"] = 1
        dl = conversion.comoving_distance_to_luminosity_distance(
            self.parameters["comoving_distance"]
        )
        self.bbh_convert()
        self.assertEqual(self.parameters["luminosity_distance"], dl)

    def test_source_to_lab_frame(self):
        self.parameters["test_source"] = 1
        self.parameters["redshift"] = 1
        lab = self.parameters["test_source"] * (1 + self.parameters["redshift"])
        self.bbh_convert()
        self.assertEqual(self.parameters["test"], lab)

    def _conversion_to_component_mass(self, keys):
        for key in keys:
            self.parameters[key] = self.mass_parameters[key]
        self.bbh_convert()
        self.assertAlmostEqual(
            max(
                [
                    abs(self.parameters[key] - self.component_mass_pars[key])
                    for key in ["mass_1", "mass_2"]
                ]
            ),
            0,
        )

    def test_chirp_mass_total_mass(self):
        self._conversion_to_component_mass(["chirp_mass", "total_mass"])

    def test_chirp_mass_sym_mass_ratio(self):
        self._conversion_to_component_mass(["chirp_mass", "symmetric_mass_ratio"])

    def test_chirp_mass_mass_ratio(self):
        self._conversion_to_component_mass(["chirp_mass", "mass_ratio"])

    def test_total_mass_sym_mass_ratio(self):
        self._conversion_to_component_mass(["total_mass", "symmetric_mass_ratio"])

    def test_total_mass_mass_ratio(self):
        self._conversion_to_component_mass(["total_mass", "mass_ratio"])

    def test_total_mass_mass_1(self):
        self._conversion_to_component_mass(["total_mass", "mass_1"])

    def test_total_mass_mass_2(self):
        self._conversion_to_component_mass(["total_mass", "mass_2"])

    def test_sym_mass_ratio_mass_1(self):
        self._conversion_to_component_mass(["symmetric_mass_ratio", "mass_1"])

    def test_sym_mass_ratio_mass_2(self):
        self._conversion_to_component_mass(["symmetric_mass_ratio", "mass_2"])

    def test_mass_ratio_mass_1(self):
        self._conversion_to_component_mass(["mass_ratio", "mass_1"])

    def test_mass_ratio_mass_2(self):
        self._conversion_to_component_mass(["mass_ratio", "mass_2"])

    def test_bbh_aligned_spin_to_spherical(self):
        self.parameters["chi_1"] = -0.5
        a_1 = abs(self.parameters["chi_1"])
        tilt_1 = np.arccos(np.sign(self.parameters["chi_1"]))
        phi_jl = 0.0
        phi_12 = 0.0
        self.bbh_convert()
        self.assertDictEqual(
            {
                key: self.parameters[key]
                for key in ["a_1", "tilt_1", "phi_12", "phi_jl"]
            },
            dict(a_1=a_1, tilt_1=tilt_1, phi_jl=phi_jl, phi_12=phi_12),
        )

    def test_bbh_zero_aligned_spin_to_spherical_with_magnitude(self):
        """
        Test the the conversion returns the correct tilt angles when zero
        aligned spin is passed if the magnitude is also pass.

        If the magnitude is zero this returns tilt = 0.
        If the magnitude is non-zero this returns tilt = pi.
        """
        self.parameters["chi_1"] = 0
        self.parameters["chi_2"] = 0
        a_1 = 0
        self.parameters["a_1"] = a_1
        a_2 = 1
        self.parameters["a_2"] = a_2
        tilt_1 = 0
        tilt_2 = np.pi / 2
        phi_jl = 0
        phi_12 = 0
        self.bbh_convert()
        self.assertDictEqual(
            {
                key: self.parameters[key]
                for key in ["a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl"]
            },
            dict(a_1=a_1, a_2=a_2, tilt_1=tilt_1, tilt_2=tilt_2, phi_jl=phi_jl, phi_12=phi_12),
        )

    def test_bbh_zero_aligned_spin_to_spherical_without_magnitude(self):
        """
        Test the the conversion returns the correct tilt angles when zero
        aligned spin is passed if the magnitude is also pass.

        If the magnitude is zero this returns tilt = 0.
        If the magnitude is non-zero this returns tilt = pi.
        """
        self.parameters["chi_1"] = 0
        a_1 = 0
        tilt_1 = np.pi / 2
        phi_jl = 0
        phi_12 = 0
        self.bbh_convert()
        self.assertDictEqual(
            {
                key: self.parameters[key]
                for key in ["a_1", "tilt_1", "phi_12", "phi_jl"]
            },
            dict(a_1=a_1, tilt_1=tilt_1, phi_jl=phi_jl, phi_12=phi_12),
        )

    def test_bbh_cos_angle_to_angle_conversion(self):
        self.parameters["cos_tilt_1"] = 1
        t1 = np.arccos(self.parameters["cos_tilt_1"])
        self.bbh_convert()
        self.assertEqual(self.parameters["tilt_1"], t1)

    def _conversion_to_component_tidal(self, keys):
        for key in keys:
            self.parameters[key] = self.tidal_parameters[key]
        for key in ["mass_1", "mass_2"]:
            self.parameters[key] = self.mass_parameters[key]
        self.bns_convert()
        component_dict = {key: self.parameters[key] for key in ["lambda_1", "lambda_2"]}
        self.assertDictEqual(component_dict, self.component_tidal_parameters)

    def test_lambda_tilde_delta_lambda_tilde(self):
        self._conversion_to_component_tidal(["lambda_tilde", "delta_lambda_tilde"])

    def test_lambda_tilde(self):
        self._conversion_to_component_tidal(["lambda_tilde"])

    def test_lambda_1(self):
        self._conversion_to_component_tidal(["lambda_1"])


class TestGenerateAllParameters(unittest.TestCase):
    def setUp(self):
        self.parameters = dict(
            mass_1=36.0,
            mass_2=29.0,
            a_1=0.4,
            a_2=0.3,
            tilt_1=0.5,
            tilt_2=1.0,
            phi_12=1.7,
            phi_jl=0.3,
            luminosity_distance=2000.0,
            theta_jn=0.4,
            psi=2.659,
            phase=1.3,
            geocent_time=1126259642.413,
            ra=1.375,
            dec=-1.2108,
            lambda_tilde=1000,
            delta_lambda_tilde=0,
        )
        self.expected_bbh_keys = [
            "mass_1",
            "mass_2",
            "a_1",
            "a_2",
            "tilt_1",
            "tilt_2",
            "phi_12",
            "phi_jl",
            "luminosity_distance",
            "theta_jn",
            "psi",
            "phase",
            "geocent_time",
            "ra",
            "dec",
            "reference_frequency",
            "waveform_approximant",
            "minimum_frequency",
            "chirp_mass",
            "total_mass",
            "symmetric_mass_ratio",
            "mass_ratio",
            "iota",
            "spin_1x",
            "spin_1y",
            "spin_1z",
            "spin_2x",
            "spin_2y",
            "spin_2z",
            "phi_1",
            "phi_2",
            "chi_eff",
            "chi_1_in_plane",
            "chi_2_in_plane",
            "chi_p",
            "cos_tilt_1",
            "cos_tilt_2",
            "redshift",
            "comoving_distance",
            "mass_1_source",
            "mass_2_source",
            "chirp_mass_source",
            "total_mass_source",
        ]
        self.expected_tidal_keys = [
            "lambda_1",
            "lambda_2",
            "lambda_tilde",
            "delta_lambda_tilde",
        ]
        self.data_frame = pd.DataFrame({
            key: [value] * 100 for key, value in self.parameters.items()
        })

    def test_generate_all_bbh_parameters(self):
        self._generate(
            bilby.gw.conversion.generate_all_bbh_parameters,
            self.expected_bbh_keys,
        )

    def test_generate_all_bns_parameters(self):
        self._generate(
            bilby.gw.conversion.generate_all_bns_parameters,
            self.expected_bbh_keys + self.expected_tidal_keys,
        )

    def _generate(self, func, expected):
        for values in [self.parameters, self.data_frame]:
            new_parameters = func(values)
            for key in expected:
                self.assertIn(key, new_parameters)

    def test_generate_bbh_parameters_with_likelihood(self):
        priors = bilby.gw.prior.BBHPriorDict()
        priors["geocent_time"] = bilby.core.prior.Uniform(0.4, 0.6)
        ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
        ifos.set_strain_data_from_power_spectral_densities(duration=1, sampling_frequency=256)
        wfg = bilby.gw.waveform_generator.WaveformGenerator(
            frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole
        )
        likelihood = bilby.gw.likelihood.GravitationalWaveTransient(
            interferometers=ifos,
            waveform_generator=wfg,
            priors=priors,
            phase_marginalization=True,
            time_marginalization=True,
            reference_frame="H1L1",
        )
        self.parameters["zenith"] = 0.0
        self.parameters["azimuth"] = 0.0
        del self.parameters["ra"], self.parameters["dec"]
        initial_likelihood_parameters = dict(mass_1=-1.0)
        converted = bilby.gw.conversion.generate_all_bbh_parameters(
            sample=self.parameters, likelihood=likelihood, priors=priors
        )
        converted_with_time_jitter = bilby.gw.conversion.generate_all_bbh_parameters(
            sample={**self.parameters, "time_jitter": 0.0},
            likelihood=likelihood,
            priors=priors,
        )
        extra_expected = [
            "geocent_time",
            "phase",
            "H1_optimal_snr",
            "H1_matched_filter_snr",
            "L1_optimal_snr",
            "L1_matched_filter_snr",
            "ra",
            "dec",
        ]
        for key in extra_expected:
            self.assertIn(key, converted)
        self.assertNotIn("time_jitter", converted)
        for ifo in ifos:
            np.testing.assert_allclose(
                converted[f"{ifo.name}_log_likelihood"],
                converted_with_time_jitter[f"{ifo.name}_log_likelihood"],
            )
        self.assertNotEqual(converted["mass_1"], initial_likelihood_parameters["mass_1"])

    def test_identity_generation_no_likelihood(self):
        test_fixed_prior = bilby.core.prior.PriorDict({
            "test_param_a": bilby.core.prior.DeltaFunction(0, name="test_param_a"),
            "test_param_b": bilby.core.prior.DeltaFunction(1, name="test_param_b")
        }
        )
        output_sample = conversion.identity_map_generation(self.parameters, priors=test_fixed_prior)
        assert output_sample.pop("test_param_a") == 0
        assert output_sample.pop("test_param_b") == 1
        for key, val in self.parameters.items():
            assert output_sample.pop(key) == val
        assert output_sample == {}

    def test_identity_generation_with_likelihood(self):
        priors = bilby.gw.prior.BBHPriorDict()
        priors["geocent_time"] = bilby.core.prior.Uniform(0.4, 0.6)
        self.parameters["time_jitter"] = 0.0
        # Note we do *not* switch to azimuth/zenith, because the identity generation function
        # is not intended to be capable of that conversion
        ifos = bilby.gw.detector.InterferometerList(["H1"])
        ifos.set_strain_data_from_power_spectral_densities(duration=1, sampling_frequency=256)
        wfg = bilby.gw.waveform_generator.WaveformGenerator(
            frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole
        )
        likelihood = bilby.gw.likelihood.GravitationalWaveTransient(
            interferometers=ifos,
            waveform_generator=wfg,
            priors=priors,
            phase_marginalization=True,
            time_marginalization=True,
            reference_frame="sky",
        )
        output_sample = conversion.identity_map_generation(self.parameters, priors=priors, likelihood=likelihood)
        extra_expected = [
            "phase",
            "geocent_time",
            "H1_optimal_snr",
            "H1_matched_filter_snr",
        ]
        for key in extra_expected:
            self.assertIn(key, output_sample)
        for key, val in self.parameters.items():
            self.assertTrue(output_sample[key] == val)


class TestDistanceTransformations(unittest.TestCase):
    def setUp(self):
        self.distances = np.linspace(1, 1000, 100)

    def test_luminosity_redshift_with_cosmology(self):
        z = conversion.luminosity_distance_to_redshift(
            self.distances, cosmology="WMAP9"
        )
        dl = conversion.redshift_to_luminosity_distance(z, cosmology="WMAP9")
        self.assertAlmostEqual(max(abs(dl - self.distances)), 0, 4)

    def test_comoving_redshift_with_cosmology(self):
        z = conversion.comoving_distance_to_redshift(self.distances, cosmology="WMAP9")
        dc = conversion.redshift_to_comoving_distance(z, cosmology="WMAP9")
        self.assertAlmostEqual(max(abs(dc - self.distances)), 0, 4)

    def test_comoving_luminosity_with_cosmology(self):
        dc = conversion.comoving_distance_to_luminosity_distance(
            self.distances, cosmology="WMAP9"
        )
        dl = conversion.luminosity_distance_to_comoving_distance(dc, cosmology="WMAP9")
        self.assertAlmostEqual(max(abs(dl - self.distances)), 0, 4)


@pytest.mark.array_backend
@pytest.mark.usefixtures("xp_class")
class TestGenerateMassParameters(unittest.TestCase):
    def setUp(self):
        self.expected_values = {'mass_1': self.xp.asarray(2.0),
                                'mass_2': self.xp.asarray(1.0),
                                'chirp_mass': self.xp.asarray(1.2167286837864113),
                                'total_mass': self.xp.asarray(3.0),
                                'mass_1_source': self.xp.asarray(4.0),
                                'mass_2_source': self.xp.asarray(2.0),
                                'chirp_mass_source': self.xp.asarray(2.433457367572823),
                                'total_mass_source': self.xp.asarray(6),
                                'symmetric_mass_ratio': self.xp.asarray(0.2222222222222222),
                                'mass_ratio': self.xp.asarray(0.5)}

    def helper_generation_from_keys(self, keys, expected_values, source=False):
        # Explicitly test the helper generate_component_masses
        local_test_vars = \
            {key: expected_values[key] for key in keys}
        local_test_vars_with_component_masses = \
            conversion.generate_component_masses(local_test_vars, source=source)
        if source:
            self.assertTrue("mass_1_source" in local_test_vars_with_component_masses.keys())
            self.assertTrue("mass_2_source" in local_test_vars_with_component_masses.keys())
        else:
            self.assertTrue("mass_1" in local_test_vars_with_component_masses.keys())
            self.assertTrue("mass_2" in local_test_vars_with_component_masses.keys())
        for key in local_test_vars_with_component_masses.keys():
            self.assertAlmostEqual(
                np.asarray(local_test_vars_with_component_masses[key]),
                np.asarray(self.expected_values[key]))

        # Test the function more generally
        local_all_mass_parameters = \
            conversion.generate_mass_parameters(local_test_vars, source=source)
        if source:
            self.assertEqual(
                set(local_all_mass_parameters.keys()),
                set(["mass_1_source",
                     "mass_2_source",
                     "chirp_mass_source",
                     "total_mass_source",
                     "symmetric_mass_ratio",
                     "mass_ratio",
                     ]
                    )
            )
        else:
            self.assertEqual(
                set(local_all_mass_parameters.keys()),
                set(["mass_1",
                     "mass_2",
                     "chirp_mass",
                     "total_mass",
                     "symmetric_mass_ratio",
                     "mass_ratio",
                     ]
                    )
            )
        for key in local_all_mass_parameters.keys():
            self.assertAlmostEqual(
                np.asarray(expected_values[key]),
                np.asarray(local_all_mass_parameters[key]),
            )
            self.assertEqual(
                aac.get_namespace(local_all_mass_parameters[key]),
                self.xp,
            )

    def test_from_mass_1_and_mass_2(self):
        self.helper_generation_from_keys(["mass_1", "mass_2"],
                                         self.expected_values)

    def test_from_mass_1_and_mass_ratio(self):
        self.helper_generation_from_keys(["mass_1", "mass_ratio"],
                                         self.expected_values)

    def test_from_mass_2_and_mass_ratio(self):
        self.helper_generation_from_keys(["mass_2", "mass_ratio"],
                                         self.expected_values)

    def test_from_mass_1_and_total_mass(self):
        self.helper_generation_from_keys(["mass_2", "total_mass"],
                                         self.expected_values)

    def test_from_chirp_mass_and_mass_ratio(self):
        self.helper_generation_from_keys(["chirp_mass", "mass_ratio"],
                                         self.expected_values)

    def test_from_chirp_mass_and_symmetric_mass_ratio(self):
        self.helper_generation_from_keys(["chirp_mass", "symmetric_mass_ratio"],
                                         self.expected_values)

    def test_from_chirp_mass_and_symmetric_mass_1(self):
        self.helper_generation_from_keys(["chirp_mass", "mass_1"],
                                         self.expected_values)

    def test_from_chirp_mass_and_symmetric_mass_2(self):
        self.helper_generation_from_keys(["chirp_mass", "mass_2"],
                                         self.expected_values)

    def test_from_mass_1_source_and_mass_2_source(self):
        self.helper_generation_from_keys(["mass_1_source", "mass_2_source"],
                                         self.expected_values, source=True)

    def test_from_mass_1_source_and_mass_ratio(self):
        self.helper_generation_from_keys(["mass_1_source", "mass_ratio"],
                                         self.expected_values, source=True)

    def test_from_mass_2_source_and_mass_ratio(self):
        self.helper_generation_from_keys(["mass_2_source", "mass_ratio"],
                                         self.expected_values, source=True)

    def test_from_mass_1_source_and_total_mass(self):
        self.helper_generation_from_keys(["mass_2_source", "total_mass_source"],
                                         self.expected_values, source=True)

    def test_from_chirp_mass_source_and_mass_ratio(self):
        self.helper_generation_from_keys(["chirp_mass_source", "mass_ratio"],
                                         self.expected_values, source=True)

    def test_from_chirp_mass_source_and_symmetric_mass_ratio(self):
        self.helper_generation_from_keys(["chirp_mass_source", "symmetric_mass_ratio"],
                                         self.expected_values, source=True)

    def test_from_chirp_mass_source_and_symmetric_mass_1(self):
        self.helper_generation_from_keys(["chirp_mass_source", "mass_1_source"],
                                         self.expected_values, source=True)

    def test_from_chirp_mass_source_and_symmetric_mass_2(self):
        self.helper_generation_from_keys(["chirp_mass_source", "mass_2_source"],
                                         self.expected_values, source=True)


@pytest.mark.array_backend
@pytest.mark.usefixtures("xp_class")
class TestEquationOfStateConversions(unittest.TestCase):
    '''
    Class to test equation of state conversions.
    The test points were generated from a simulation independent of bilby using the original lalsimulation calls.
    Specific cases tested are described within each function.

    '''
    def setUp(self):
        self.mass_1_source_spectral = self.xp.asarray([
            4.922542724434885,
            4.350626907771598,
            4.206155335439082,
            1.7822696459661311,
            1.3091740103047926
        ])
        self.mass_2_source_spectral = self.xp.asarray([
            3.459974694590303,
            1.2276461777181447,
            3.7287707089639976,
            0.3724016563531846,
            1.055042934805801
        ])
        self.spectral_pca_gamma_0 = self.xp.asarray([
            0.7074873121348357,
            0.05855931126849878,
            0.7795329261793462,
            1.467907561566463,
            2.9066488405635624
        ])
        self.spectral_pca_gamma_1 = self.xp.asarray([
            -0.29807111670823816,
            2.027708558522935,
            -1.4415775226512115,
            -0.7104870098896858,
            -0.4913817181089619
        ])
        self.spectral_pca_gamma_2 = self.xp.asarray([
            0.25625095371021156,
            -0.19574096643220049,
            -0.2710238103460012,
            0.22815820981582358,
            -0.1543413205016374
        ])
        self.spectral_pca_gamma_3 = self.xp.asarray([
            -0.04030365100175101,
            0.05698030777919032,
            -0.045595911403040264,
            -0.023480394227900117,
            -0.07114492992285618
        ])
        self.spectral_gamma_0 = [
            1.1259406796075457,
            0.3191335618787259,
            1.3651245109783452,
            1.3540140238735314,
            1.4551949842961993
        ]
        self.spectral_gamma_1 = [
            0.26791504475282835,
            0.3930374252139248,
            0.11438399886108475,
            0.14181113477953,
            -0.11989033256620368
        ]
        self.spectral_gamma_2 = [
            -0.06810849354463173,
            -0.038250139296677754,
            -0.0801540229444505,
            -0.05230330841791625,
            -0.005197303281460286
        ]
        self.spectral_gamma_3 = [
            0.002848121360389597,
            0.000872447754855139,
            0.005528747386660879,
            0.0024325946344566484,
            0.00043890906202786106
        ]
        self.mass_1_source_polytrope = [
            2.2466565877822573,
            2.869741556013239,
            4.123897187899834,
            2.014160764697004,
            1.414796714032148,
            2.0919349759766614
        ]
        self.mass_2_source_polytrope = [
            0.36696047254774256,
            0.8580637120326807,
            1.650477659961306,
            1.310399737462001,
            0.5470843356210495,
            1.2311162283818198
        ]
        self.polytrope_log10_pressure_1 = [
            34.05849276958394,
            33.06962096113144,
            33.07579629429792,
            33.93412833210738,
            34.24096323517809,
            35.293288373856534
        ]
        self.polytrope_log10_pressure_2 = [
            33.82891829901602,
            35.14230456819543,
            34.940095188881976,
            34.72710820593933,
            35.42780071717415,
            35.648689969687915
        ]
        self.polytrope_gamma_0 = [
            2.359580734009537,
            2.3111471709796945,
            4.784129809424835,
            1.4900432021657437,
            1.0037220431922798,
            4.183994058757201
        ]
        self.polytrope_gamma_1 = [
            1.9497583698697314,
            1.0141111305083874,
            2.8228335336587826,
            4.032519623275465,
            1.10894361284508,
            3.168076721819637
        ]
        self.polytrope_gamma_2 = [
            4.6001755196585385,
            4.424090418206996,
            4.429607300132092,
            1.8176338276795763,
            2.9938859949129797,
            1.300271383168368
        ]
        self.lambda_1_spectral = [0., 0., 0., 0., 1275.7253186286332]
        self.lambda_2_spectral = [0., 0., 0., 0., 4504.897675043909]
        # Reference values from the multi-branch TOV solver (lalsuite new-tov-solver), reproducible to
        # about 1e-5 (100-node pressure grid, ODE tolerance 1e-6). The previous single-branch solver gave
        # 234.66424898184766 and 3710.931378294547, a 2e-5 relative shift.
        self.lambda_1_polytrope = [0., 0., 0., 0., 0., 234.6631360255473]
        self.lambda_2_polytrope = [0., 0., 0., 0., 0., 3710.8465802518763]
        self.eos_check_spectral = [0, 0, 0, 0, 1]
        self.eos_check_polytrope = [0, 0, 0, 0, 0, 1]

    def test_spectral_pca_to_spectral(self):
        for i in range(len(self.mass_1_source_spectral)):
            spectral_gamma_0, spectral_gamma_1, spectral_gamma_2, spectral_gamma_3 = \
                conversion.spectral_pca_to_spectral(
                    self.spectral_pca_gamma_0[i],
                    self.spectral_pca_gamma_1[i],
                    self.spectral_pca_gamma_2[i],
                    self.spectral_pca_gamma_3[i]
                )
            self.assertAlmostEqual(float(spectral_gamma_0), self.spectral_gamma_0[i], places=5)
            self.assertAlmostEqual(float(spectral_gamma_1), self.spectral_gamma_1[i], places=5)
            self.assertAlmostEqual(float(spectral_gamma_2), self.spectral_gamma_2[i], places=5)
            self.assertAlmostEqual(float(spectral_gamma_3), self.spectral_gamma_3[i], places=5)
            for val in [spectral_gamma_0, spectral_gamma_1, spectral_gamma_2, spectral_gamma_3]:
                self.assertEqual(aac.get_namespace(val), self.xp)

    def test_spectral_params_to_lambda_1_lambda_2(self):
        '''
        The points cover 5 test cases:
            - Fail SimNeutronStarEOS4ParamSDGammaCheck()
            - Fail max_speed_of_sound_ <=1.1
            - Fail mass_1_source <= max_mass
            - Fail mass_2_source >= min_mass
            - Passes all and produces accurate lambda_1, lambda_2, eos_check values
        '''
        for i in range(len(self.mass_1_source_spectral)):
            spectral_gamma_0, spectral_gamma_1, spectral_gamma_2, spectral_gamma_3 = \
                conversion.spectral_pca_to_spectral(
                    self.spectral_pca_gamma_0[i],
                    self.spectral_pca_gamma_1[i],
                    self.spectral_pca_gamma_2[i],
                    self.spectral_pca_gamma_3[i]
                )
            lambda_1, lambda_2, eos_check = \
                conversion.spectral_params_to_lambda_1_lambda_2(
                    spectral_gamma_0,
                    spectral_gamma_1,
                    spectral_gamma_2,
                    spectral_gamma_3,
                    self.mass_1_source_spectral[i],
                    self.mass_2_source_spectral[i]
                )
            self.assertAlmostEqual(self.lambda_1_spectral[i], float(lambda_1), places=0)
            self.assertAlmostEqual(self.lambda_2_spectral[i], float(lambda_2), places=0)
            self.assertAlmostEqual(self.eos_check_spectral[i], eos_check)

    def test_polytrope_or_causal_params_to_lambda_1_lambda_2_causal(self):
        '''
        The points cover 6 test cases:
            - Fail log10_pressure1 >= log10_pressure2
            - Fail the family build or the min/max mass check (formerly SimNeutronStarEOS3PDViableFamilyCheck())
            - Fail max_speed_of_sound_ <= 1.1
            - Fail mass_1_source <= max_mass
            - Fail mass_2_source >= min_mass
            - Passes all and produces accurate lambda_1, lambda_2, eos_check values
        '''
        for i in range(len(self.mass_1_source_polytrope)):
            lambda_1, lambda_2, eos_check = \
                conversion.polytrope_or_causal_params_to_lambda_1_lambda_2(
                    self.polytrope_gamma_0[i],
                    self.polytrope_log10_pressure_1[i],
                    self.polytrope_gamma_1[i],
                    self.polytrope_log10_pressure_2[i],
                    self.polytrope_gamma_2[i],
                    self.mass_1_source_polytrope[i],
                    self.mass_2_source_polytrope[i],
                    0
                )
            self.assertAlmostEqual(self.lambda_1_polytrope[i], lambda_1, places=2)
            self.assertAlmostEqual(self.lambda_2_polytrope[i], lambda_2, places=1)
            self.assertAlmostEqual(self.eos_check_polytrope[i], eos_check)

    # Central-pressure sampling path (ns_central_pressure_scale / ns_central_pressure_ratio).
    # The reference polytrope is gamma = (2.8, 2.5, 2.0) with joining pressures 10^34.08 and 10^34.8 dyn/cm^2.
    central_pressure_polytrope = (2.8, 34.08, 2.5, 34.8, 2.0)

    def test_central_pressure_reparameterization_conversion(self):
        '''
        Pressure 1 is the larger central pressure (mass_1 >= mass_2 on one branch), and the floor of the
        reparameterization is the lowest central pressure of a lalsuite TOV sequence, so that
        ns_central_pressure_scale = 0 is the lightest star the family contains.
        '''
        import lalsimulation
        log10_p1, log10_p2 = conversion.central_pressure_reparameterization_conversion(0.6, 2.0)
        self.assertAlmostEqual(log10_p1, conversion.MINIMUM_CENTRAL_LOG10_PRESSURE_SI + 2.0)
        self.assertAlmostEqual(log10_p2, conversion.MINIMUM_CENTRAL_LOG10_PRESSURE_SI + 1.2)
        self.assertGreaterEqual(log10_p1, log10_p2)
        eos = lalsimulation.SimNeutronStarEOS3PieceDynamicPolytrope(2.8, 33.08, 2.5, 33.8, 2.0)
        family = lalsimulation.CreateSimNeutronStarFamily(eos, 2)
        family_floor = np.log10(lalsimulation.SimNeutronStarFamMinCentralPressure(family))
        self.assertGreaterEqual(conversion.MINIMUM_CENTRAL_LOG10_PRESSURE_SI, family_floor)
        self.assertLess(conversion.MINIMUM_CENTRAL_LOG10_PRESSURE_SI - family_floor, 1e-3)

    def test_reparameterization_inverses_round_trip(self):
        '''
        The inverse functions return the sampled parameters that the conversions map back onto the
        given pressures, with the conversions' own default offsets, and refuse pressures no sampled
        point in the prior ranges reaches.
        '''
        for log10_pc1, log10_pc2 in [(34.0, 33.9), (35.5, 33.0), (34.3611, 33.7254)]:
            ratio, scale = conversion.central_pressure_reparameterization_inverse(log10_pc1, log10_pc2)
            self.assertGreaterEqual(ratio, 0)
            self.assertLessEqual(ratio, 1)
            back = conversion.central_pressure_reparameterization_conversion(ratio, scale)
            self.assertAlmostEqual(back[0], log10_pc1)
            self.assertAlmostEqual(back[1], log10_pc2)
        ratio, scale = conversion.central_pressure_reparameterization_inverse(34.0, 33.9)
        self.assertAlmostEqual(scale, 34.0 - conversion.MINIMUM_CENTRAL_LOG10_PRESSURE_SI)
        ratio, scale = conversion.central_pressure_reparameterization_inverse(34.0, 33.9, minimum_pressure_si=32.0)
        self.assertAlmostEqual(scale, 2.0)
        self.assertAlmostEqual(ratio, 0.95)
        for bad in [(32.0, 31.0), (34.0, 32.0), (33.9, 34.0)]:
            with self.assertRaises(ValueError):
                conversion.central_pressure_reparameterization_inverse(*bad)

        for log10_p1, log10_p2 in [(34.5, 35.5), (34.08, 34.8), (33.0, 36.0)]:
            ratio, scaled = conversion.log_pressure_reparameterization_inverse(log10_p1, log10_p2)
            self.assertGreaterEqual(ratio, 0)
            self.assertLessEqual(ratio, 1)
            back = conversion.log_pressure_reparameterization_conversion(ratio, scaled)
            self.assertAlmostEqual(back[0], log10_p1)
            self.assertAlmostEqual(back[1], log10_p2)
        ratio, scaled = conversion.log_pressure_reparameterization_inverse(34.5, 35.5)
        self.assertAlmostEqual(scaled, 2.5)
        self.assertAlmostEqual(ratio, 0.6)
        for bad in [(33.0, 33.0), (32.5, 34.0), (35.0, 34.0)]:
            with self.assertRaises(ValueError):
                conversion.log_pressure_reparameterization_inverse(*bad)

    def test_polytrope_central_pressures_round_trip(self):
        '''
        The masses and tidal deformabilities from a pair of central pressures agree with the
        tidal deformabilities the mass-sampled path returns for those masses.
        '''
        g0, lp1, g1, lp2, g2 = self.central_pressure_polytrope
        for scale, ratio in [(1.72, 0.98), (1.0, 0.9)]:
            log10_pc1, log10_pc2 = conversion.central_pressure_reparameterization_conversion(ratio, scale)
            mass_1, mass_2, lambda_1, lambda_2, eos_check = \
                conversion.polytrope_central_pressures_to_masses_and_lambdas(g0, lp1, g1, lp2, g2, log10_pc1, log10_pc2)
            self.assertTrue(eos_check)
            self.assertGreaterEqual(mass_1, mass_2)
            lambda_1_mass, lambda_2_mass, eos_check_mass = \
                conversion.polytrope_or_causal_params_to_lambda_1_lambda_2(g0, lp1, g1, lp2, g2, mass_1, mass_2, 0)
            self.assertTrue(eos_check_mass)
            self.assertAlmostEqual(lambda_1 / lambda_1_mass, 1.0, delta=1e-3)
            self.assertAlmostEqual(lambda_2 / lambda_2_mass, 1.0, delta=1e-3)

    def test_polytrope_central_pressures_rejection(self):
        '''
        A central pressure above the maximum-mass star of every stable branch, or an acausal EOS,
        gives eos_check = False with NaN masses; the lightest star (scale = 0) is accepted.
        '''
        g0, lp1, g1, lp2, g2 = self.central_pressure_polytrope
        log10_pc1, log10_pc2 = conversion.central_pressure_reparameterization_conversion(0.9, 2.5)
        mass_1, mass_2, lambda_1, lambda_2, eos_check = \
            conversion.polytrope_central_pressures_to_masses_and_lambdas(g0, lp1, g1, lp2, g2, log10_pc1, log10_pc2)
        self.assertFalse(eos_check)
        self.assertTrue(np.isnan(mass_1) and np.isnan(mass_2))
        self.assertEqual((lambda_1, lambda_2), (0.0, 0.0))
        log10_pc1, log10_pc2 = conversion.central_pressure_reparameterization_conversion(0.9, 1.5)
        _, _, _, _, eos_check = \
            conversion.polytrope_central_pressures_to_masses_and_lambdas(6.0, lp1, 6.0, lp2, 6.0, log10_pc1, log10_pc2)
        self.assertFalse(eos_check)
        log10_pc1, log10_pc2 = conversion.central_pressure_reparameterization_conversion(1.0, 0.0)
        mass_1, mass_2, _, _, eos_check = \
            conversion.polytrope_central_pressures_to_masses_and_lambdas(g0, lp1, g1, lp2, g2, log10_pc1, log10_pc2)
        self.assertTrue(eos_check)
        self.assertLess(mass_1, 0.5)

    def test_family_and_star_halves_reproduce_the_central_pressure_conversion(self):
        """
        polytrope_params_to_family followed by masses_and_lambdas_from_central_pressures gives the same stars as
        the one-call function, the family is reused across stars, and the rejections are reported the same way.
        """
        eos = (2.8, 34.4 + 1, 2.5, 35.3 + 1, 2.0)      # log10 pressures in cgs
        family = conversion.polytrope_params_to_family(*eos)
        self.assertIsNotNone(family)
        for log10_p1, log10_p2 in [(34.51, 34.49), (35.0, 34.0), (36.8, 33.5)]:
            expected = conversion.polytrope_central_pressures_to_masses_and_lambdas(*eos, log10_p1, log10_p2)
            got = conversion.masses_and_lambdas_from_central_pressures(log10_p1, log10_p2, family)
            self.assertEqual(expected[4], got[4])
            if got[4]:
                for e, g in zip(expected[:4], got[:4]):
                    self.assertEqual(e, g)
            else:
                self.assertTrue(np.isnan(got[0]) and np.isnan(got[1]))
                self.assertEqual(got[2:4], (0.0, 0.0))
        # the star-level check alone
        p_lo = conversion.lalsim_SimNeutronStarFamMinCentralPressurePerBranch(family, 0)
        p_hi = conversion.lalsim_SimNeutronStarFamMaxCentralPressurePerBranch(family, 0)
        self.assertTrue(conversion.central_pressure_is_on_stable_branch(np.sqrt(p_lo * p_hi), family))
        self.assertFalse(conversion.central_pressure_is_on_stable_branch(10 * p_hi, family))
        # an acausal EOS is rejected unless the check is skipped
        stiff = (2.0, 34.0 + 1, 2.0, 34.5 + 1, 9.0)
        self.assertIsNone(conversion.polytrope_params_to_family(*stiff))
        self.assertFalse(conversion.polytrope_central_pressures_to_masses_and_lambdas(*stiff, 34.5, 34.3)[4])
        self.assertIsNotNone(conversion.polytrope_params_to_family(*stiff, causality_check=False))

    def test_causality_is_judged_at_the_maximum_mass_star(self):
        """
        The central-pressure path constrains the sound speed only where stars exist: an EOS that is acausal
        above its maximum-mass star is accepted, and one that is acausal inside that star is rejected even when
        its top-of-table sound speed is within the 1.1 c margin of the mass-sampled paths.
        """
        def top_of_table_speed(params):
            g0, lp1, g1, lp2, g2 = params
            eos = conversion.lalsim_SimNeutronStarEOS3PieceDynamicPolytrope(g0, lp1 - 1, g1, lp2 - 1, g2)
            h_max = conversion.lalsim_SimNeutronStarEOSMaxPseudoEnthalpy(eos)
            return conversion.lalsim_SimNeutronStarEOSSpeedOfSoundGeometerized(h_max, eos)

        # acausal only above the maximum-mass star (soft middle piece, stiff top piece): accepted
        acausal_above_stars = (2.66, 34.95 + 1, 1.83, 35.79 + 1, 2.66)
        self.assertGreater(top_of_table_speed(acausal_above_stars), 1.1)
        self.assertIsNotNone(conversion.polytrope_params_to_family(*acausal_above_stars))
        # acausal in a stiff middle piece that the maximum-mass star reaches, soft top piece: rejected
        acausal_inside_star = (5.21, 35.43 + 1, 4.86, 35.92 + 1, 2.07)
        self.assertLessEqual(top_of_table_speed(acausal_inside_star), 1.1)
        self.assertIsNone(conversion.polytrope_params_to_family(*acausal_inside_star))
        family = conversion.polytrope_params_to_family(*acausal_inside_star, causality_check=False)
        self.assertIsNotNone(family)
        eos = conversion.lalsim_SimNeutronStarEOS3PieceDynamicPolytrope(
            5.21, 35.43, 4.86, 35.92, 2.07)
        self.assertFalse(conversion.eos_is_causal_at_maximum_mass_star(eos, family))

    def test_central_pressures_with_direct_joining_pressures_is_rejected_clearly(self):
        """
        Central-pressure sampling is defined only with the reparameterised joining pressures.
        Combining it with eos_polytrope_log10_pressure_1/2 must raise a clear error rather than
        fall through to the mass-sampled branch and fail with a KeyError on mass_1_source.
        """
        parameters = dict(
            eos_polytrope_gamma_0=2.8, eos_polytrope_gamma_1=2.5, eos_polytrope_gamma_2=2.0,
            eos_polytrope_log10_pressure_1=34.4, eos_polytrope_log10_pressure_2=35.3,
            ns_central_pressure_scale=1.72, ns_central_pressure_ratio=0.98,
            luminosity_distance=40.0)
        with self.assertRaisesRegex(ValueError, "eos_polytrope_scaled_pressure_ratio"):
            conversion.convert_to_lal_binary_neutron_star_parameters(parameters)

    def test_convert_to_lal_binary_neutron_star_parameters_central_pressures(self):
        '''
        The full conversion with central pressures sampled: scalar input returns masses, tidal
        deformabilities and eos_check; array input handles accepted and rejected samples together.
        '''
        base = dict(luminosity_distance=40.0, a_1=0.0, a_2=0.0, tilt_1=0.0, tilt_2=0.0, phi_12=0.0, phi_jl=0.0,
                    theta_jn=0.4, phase=0.0, ra=1.0, dec=0.3, geocent_time=0.0, psi=0.0,
                    eos_polytrope_gamma_0=2.8, eos_polytrope_gamma_1=2.5, eos_polytrope_gamma_2=2.0,
                    eos_polytrope_scaled_pressure_ratio=0.6, eos_polytrope_scaled_pressure_2=1.8)
        out, added_keys = conversion.convert_to_lal_binary_neutron_star_parameters(
            dict(base, ns_central_pressure_scale=1.72, ns_central_pressure_ratio=0.98))
        for key in ['mass_1', 'mass_2', 'mass_1_source', 'mass_2_source', 'lambda_1', 'lambda_2', 'redshift']:
            self.assertIn(key, added_keys)
        self.assertTrue(out['eos_check'])
        self.assertGreaterEqual(out['mass_1'], out['mass_2'])
        self.assertAlmostEqual(out['mass_1'] / out['mass_1_source'], 1 + out['redshift'])
        n = 3
        arrays = {key: np.full(n, value) for key, value in base.items()}
        arrays['ns_central_pressure_scale'] = np.array([1.72, 2.5, 1.0])
        arrays['ns_central_pressure_ratio'] = np.array([0.98, 0.9, 0.9])
        out, _ = conversion.convert_to_lal_binary_neutron_star_parameters(arrays)
        self.assertEqual(list(out['eos_check']), [True, False, True])
        self.assertTrue(np.isnan(out['mass_1'][1]))
        self.assertEqual(out['lambda_1'][1], 0.0)
        self.assertTrue(np.all(out['mass_1'][[0, 2]] >= out['mass_2'][[0, 2]]))

    # The hybrid EOS on the central-pressure path. The reference EOS is the twin-star injection of eos_two_step's
    # hybrid_twin_star template: gamma = (3.25, 4.0), joining pressure 10^33.5 Pa, transition at 10^33.85 Pa with
    # a relative energy-density jump of 1.15 and a core sound speed squared of 0.999. Pressures below are cgs.
    central_pressure_hybrid = (3.25, 33.5 + 1, 4.0, 33.85 + 1, 1.15, 0.999)

    def test_hybrid_params_to_family_rejections(self):
        """
        Parameters lalsimulation refuses (transition below the joining pressure, a negative jump, a superluminal
        core) give no family and a NaN rejection from the one-call function; an acausal EOS is rejected unless
        the causality check is skipped.
        """
        g0, lp1, g1, lpt, deps, cs2 = self.central_pressure_hybrid
        for bad in [(g0, lpt, g1, lp1, deps, cs2), (g0, lp1, g1, lpt, -0.5, cs2), (g0, lp1, g1, lpt, deps, 1.5)]:
            self.assertIsNone(conversion.hybrid_params_to_family(*bad))
            mass_1, mass_2, lambda_1, lambda_2, eos_check = \
                conversion.hybrid_central_pressures_to_masses_and_lambdas(*bad, 34.0, 33.8)
            self.assertFalse(eos_check)
            self.assertTrue(np.isnan(mass_1) and np.isnan(mass_2))
            self.assertEqual((lambda_1, lambda_2), (0.0, 0.0))
        # a stiff second polytrope that the maximum-mass star reaches: acausal
        acausal = (3.0, 34.0 + 1, 8.0, 35.0 + 1, 0.1, 0.5)
        self.assertIsNone(conversion.hybrid_params_to_family(*acausal))
        family = conversion.hybrid_params_to_family(*acausal, causality_check=False)
        self.assertIsNotNone(family)
        eos = conversion.lalsim_SimNeutronStarEOS6ParameterHybrid(3.0, 34.0, 8.0, 35.0, 0.1, 0.5)
        self.assertFalse(conversion.eos_is_causal_at_maximum_mass_star(eos, family))

    def test_hybrid_family_and_star_halves_reproduce_the_central_pressure_conversion(self):
        """
        hybrid_params_to_family followed by masses_and_lambdas_from_central_pressures gives the same stars as
        the one-call function, and the rejections are reported the same way.
        """
        family = conversion.hybrid_params_to_family(*self.central_pressure_hybrid)
        self.assertIsNotNone(family)
        for log10_p1, log10_p2 in [(34.3611, 33.7254), (33.9, 33.2), (36.5, 33.5)]:
            expected = conversion.hybrid_central_pressures_to_masses_and_lambdas(
                *self.central_pressure_hybrid, log10_p1, log10_p2)
            got = conversion.masses_and_lambdas_from_central_pressures(log10_p1, log10_p2, family)
            self.assertEqual(expected[4], got[4])
            if got[4]:
                for e, g in zip(expected[:4], got[:4]):
                    self.assertEqual(e, g)
            else:
                self.assertTrue(np.isnan(got[0]) and np.isnan(got[1]))
                self.assertEqual(got[2:4], (0.0, 0.0))
        self.assertFalse(conversion.hybrid_central_pressures_to_masses_and_lambdas(
            *self.central_pressure_hybrid, 36.5, 33.5)[4])

    def test_hybrid_twin_star_injection(self):
        """
        The twin-star injection comes out as eos_two_step builds it: two stable branches, star 1 (the larger
        central pressure, 10^34.3611 Pa) of 1.450 Msun on the hybrid branch and star 2 (10^33.7254 Pa) of
        1.285 Msun on the hadronic branch, so the heavier central pressure is the heavier star here, with
        Lambda 200.2 and 1340.8.
        """
        family = conversion.hybrid_params_to_family(*self.central_pressure_hybrid)
        self.assertEqual(conversion.lalsim_SimNeutronStarFamNumberOfBranches(family), 2)
        log10_pc1, log10_pc2 = 34.3611, 33.7254
        p_lo_1 = conversion.lalsim_SimNeutronStarFamMinCentralPressurePerBranch(family, 1)
        self.assertGreater(10 ** log10_pc1, p_lo_1)
        self.assertLess(10 ** log10_pc2, p_lo_1)
        mass_1, mass_2, lambda_1, lambda_2, eos_check = \
            conversion.hybrid_central_pressures_to_masses_and_lambdas(
                *self.central_pressure_hybrid, log10_pc1, log10_pc2)
        self.assertTrue(eos_check)
        self.assertAlmostEqual(mass_1, 1.4500, delta=1e-3)
        self.assertAlmostEqual(mass_2, 1.2851, delta=1e-3)
        self.assertAlmostEqual(lambda_1 / 200.2, 1.0, delta=1e-2)
        self.assertAlmostEqual(lambda_2 / 1340.8, 1.0, delta=1e-2)

    def test_convert_to_lal_binary_neutron_star_parameters_hybrid_central_pressures(self):
        '''
        The full conversion keyed on eos_hybrid_gamma_0, with the sampled joining and transition pressures
        (offset 33 in log10 dyn/cm^2) and the central pressures of the twin-star injection: scalar input returns
        the injected stars; array input handles accepted and rejected samples together.
        '''
        base = dict(luminosity_distance=57.16, a_1=0.0, a_2=0.0, tilt_1=0.0, tilt_2=0.0, phi_12=0.0, phi_jl=0.0,
                    theta_jn=0.4, phase=0.0, ra=1.0, dec=0.3, geocent_time=0.0, psi=0.0,
                    eos_hybrid_gamma_0=3.25, eos_hybrid_gamma_1=4.0,
                    eos_hybrid_scaled_pressure_t=1.85, eos_hybrid_scaled_pressure_ratio=1.5 / 1.85,
                    eos_hybrid_energy_jump=1.15, eos_hybrid_cs2=0.999)
        scale = 34.3611 - conversion.MINIMUM_CENTRAL_LOG10_PRESSURE_SI
        ratio = (33.7254 - conversion.MINIMUM_CENTRAL_LOG10_PRESSURE_SI) / scale
        out, added_keys = conversion.convert_to_lal_binary_neutron_star_parameters(
            dict(base, ns_central_pressure_scale=scale, ns_central_pressure_ratio=ratio))
        for key in ['mass_1', 'mass_2', 'mass_1_source', 'mass_2_source', 'lambda_1', 'lambda_2', 'redshift']:
            self.assertIn(key, added_keys)
        self.assertTrue(out['eos_check'])
        self.assertAlmostEqual(out['mass_1_source'], 1.4500, delta=1e-3)
        self.assertAlmostEqual(out['mass_2_source'], 1.2851, delta=1e-3)
        self.assertAlmostEqual(out['mass_1'] / out['mass_1_source'], 1 + out['redshift'])
        n = 3
        arrays = {key: np.full(n, value) for key, value in base.items()}
        arrays['ns_central_pressure_scale'] = np.array([scale, 3.2, 1.0])
        arrays['ns_central_pressure_ratio'] = np.array([ratio, 0.9, 0.9])
        out, _ = conversion.convert_to_lal_binary_neutron_star_parameters(arrays)
        self.assertEqual(list(out['eos_check']), [True, False, True])
        self.assertAlmostEqual(out['mass_1_source'][0], 1.4500, delta=1e-3)
        self.assertTrue(np.isnan(out['mass_1'][1]))
        self.assertEqual(out['lambda_1'][1], 0.0)

    # The spectral decomposition on the central-pressure path. The reference EOS is the injection of eos_two_step's
    # spectral_single_branch template: the spectral EOS whose stars match the polytrope template's (one stable
    # branch, causal, M_max 2.18 Msun; Gamma runs from 2.3 to 3.1 over the table), with the stars of that
    # injection at 10^33.9995 and 10^33.8988 Pa: 1.4446 and 1.3145 Msun, Lambda 420.9 and 756.8.
    central_pressure_spectral = (1.00835, 0.09777, -0.02274, 0.00114)
    central_pressure_spectral_stars = (33.999491029553326, 33.89875658545922)

    def test_spectral_adiabatic_index_check_matches_lalsim(self):
        """
        With its default range spectral_adiabatic_index_check is lalsimulation's SimNeutronStarEOS4ParamSDGammaCheck
        on 2000 draws (uniform in the node coordinates over ln 0.5 to ln 5, where both outcomes are common); a
        wider range admits more.
        """
        rng = np.random.default_rng(3)
        ln_gamma = rng.uniform(np.log(0.5), np.log(5.0), size=(2000, 4))
        mine, lal, wide = [], [], []
        for nodes in ln_gamma:
            gammas = conversion.spectral_nodes_to_spectral(*nodes)
            mine.append(conversion.spectral_adiabatic_index_check(*gammas))
            lal.append(conversion.lalsim_SimNeutronStarEOS4ParamSDGammaCheck(*gammas) == 0)
            wide.append(conversion.spectral_adiabatic_index_check(*gammas, gamma_maximum=10.0))
        self.assertEqual(mine, lal)
        self.assertTrue(0.3 < np.mean(mine) < 0.7)
        self.assertTrue(all(w or not m for w, m in zip(wide, mine)))
        self.assertGreater(np.mean(wide), np.mean(mine))

    def test_spectral_nodes_round_trip(self):
        """The node coordinates are ln Gamma at the four node pressures and the two maps invert each other."""
        gammas = self.central_pressure_spectral
        nodes = conversion.spectral_to_spectral_nodes(*gammas)
        expected = np.log(conversion.spectral_adiabatic_index(*gammas, conversion.SPECTRAL_NODES_X))
        self.assertTrue(np.allclose(nodes, expected, rtol=0, atol=1e-12))
        self.assertTrue(np.allclose(conversion.spectral_nodes_to_spectral(*nodes), gammas, rtol=0, atol=1e-10))
        self.assertTrue(np.allclose(conversion.SPECTRAL_NODES_X, [0, 4.1027, 8.2054, 12.3081], atol=1e-4))

    def test_spectral_params_to_family_rejections(self):
        """
        An adiabatic index outside the range gives no family and a NaN rejection from the one-call function:
        a constant Gamma of 7 fails lalsimulation's 4.5 and passes a maximum of 10, Gamma 11 fails both, Gamma
        0.5 fails the minimum; an acausal EOS is rejected unless the causality check is skipped.
        """
        stiff = (np.log(7.0), 0.0, 0.0, 0.0)
        self.assertNotEqual(conversion.lalsim_SimNeutronStarEOS4ParamSDGammaCheck(*stiff), 0)
        self.assertIsNone(conversion.spectral_params_to_family(*stiff))
        self.assertFalse(conversion.spectral_central_pressures_to_masses_and_lambdas(*stiff, 34.0, 33.8)[4])
        family = conversion.spectral_params_to_family(*stiff, gamma_maximum=10.0, causality_check=False)
        self.assertIsNotNone(family)
        eos = conversion.lalsim_SimNeutronStarEOS4ParameterSpectralDecomposition(*stiff)
        causal = conversion.eos_is_causal_at_maximum_mass_star(eos, family)
        self.assertEqual(conversion.spectral_params_to_family(*stiff, gamma_maximum=10.0) is not None, causal)
        for bad in [(np.log(11.0), 0.0, 0.0, 0.0), (np.log(0.5), 0.0, 0.0, 0.0)]:
            self.assertIsNone(conversion.spectral_params_to_family(*bad, gamma_maximum=10.0))
            mass_1, mass_2, lambda_1, lambda_2, eos_check = \
                conversion.spectral_central_pressures_to_masses_and_lambdas(*bad, 34.0, 33.8, 0.6, 10.0)
            self.assertFalse(eos_check)
            self.assertTrue(np.isnan(mass_1) and np.isnan(mass_2))
            self.assertEqual((lambda_1, lambda_2), (0.0, 0.0))

    def test_spectral_family_and_star_halves_reproduce_the_central_pressure_conversion(self):
        """
        spectral_params_to_family followed by masses_and_lambdas_from_central_pressures gives the same stars as
        the one-call function, and the rejections are reported the same way.
        """
        family = conversion.spectral_params_to_family(*self.central_pressure_spectral)
        self.assertIsNotNone(family)
        for log10_p1, log10_p2 in [self.central_pressure_spectral_stars, (33.9, 33.2), (36.5, 33.5)]:
            expected = conversion.spectral_central_pressures_to_masses_and_lambdas(
                *self.central_pressure_spectral, log10_p1, log10_p2)
            got = conversion.masses_and_lambdas_from_central_pressures(log10_p1, log10_p2, family)
            self.assertEqual(expected[4], got[4])
            if got[4]:
                for e, g in zip(expected[:4], got[:4]):
                    self.assertEqual(e, g)
            else:
                self.assertTrue(np.isnan(got[0]) and np.isnan(got[1]))
                self.assertEqual(got[2:4], (0.0, 0.0))
        self.assertFalse(conversion.spectral_central_pressures_to_masses_and_lambdas(
            *self.central_pressure_spectral, 36.5, 33.5)[4])

    def test_spectral_injection(self):
        """The injection comes out as eos_two_step builds it: one stable branch, the stars of 1.4446 and 1.3145 Msun
        with Lambda 420.9 and 756.8."""
        family = conversion.spectral_params_to_family(*self.central_pressure_spectral)
        self.assertEqual(conversion.lalsim_SimNeutronStarFamNumberOfBranches(family), 1)
        mass_1, mass_2, lambda_1, lambda_2, eos_check = \
            conversion.spectral_central_pressures_to_masses_and_lambdas(
                *self.central_pressure_spectral, *self.central_pressure_spectral_stars)
        self.assertTrue(eos_check)
        self.assertAlmostEqual(mass_1, 1.4446, delta=1e-3)
        self.assertAlmostEqual(mass_2, 1.3145, delta=1e-3)
        self.assertAlmostEqual(lambda_1 / 420.9, 1.0, delta=1e-2)
        self.assertAlmostEqual(lambda_2 / 756.8, 1.0, delta=1e-2)

    def test_convert_to_lal_binary_neutron_star_parameters_spectral_central_pressures(self):
        '''
        The full conversion keyed on ns_central_pressure_scale with the spectral EOS in each of its coordinate
        sets (model space, the node coordinates, the PCA coordinates) and the optional adiabatic-index range:
        scalar input returns the injected stars; array input handles accepted and rejected samples together;
        the range keys are honoured (Gamma = 7 rejected by default, accepted with a maximum of 10).
        '''
        base = dict(luminosity_distance=57.63, a_1=0.0, a_2=0.0, tilt_1=0.0, tilt_2=0.0, phi_12=0.0, phi_jl=0.0,
                    theta_jn=0.4, phase=0.0, ra=1.0, dec=0.3, geocent_time=0.0, psi=0.0)
        gammas = self.central_pressure_spectral
        ratio, scale = conversion.central_pressure_reparameterization_inverse(*self.central_pressure_spectral_stars)
        # the PCA coordinates of the injection: spectral_pca_to_spectral is affine, so invert it from its values
        # at the origin and the unit vectors
        offset = np.asarray(conversion.spectral_pca_to_spectral(0.0, 0.0, 0.0, 0.0))
        matrix = np.column_stack([np.asarray(conversion.spectral_pca_to_spectral(*row)) - offset
                                  for row in np.eye(4)])
        pca = np.linalg.solve(matrix, np.asarray(gammas) - offset)
        coordinates = {
            'eos_spectral_gamma_{}': gammas,
            'eos_spectral_ln_gamma_{}': conversion.spectral_to_spectral_nodes(*gammas),
            'eos_spectral_pca_gamma_{}': pca,
        }
        for pattern, values in coordinates.items():
            sample = dict(base, ns_central_pressure_scale=scale, ns_central_pressure_ratio=ratio,
                          **{pattern.format(i): float(v) for i, v in enumerate(values)})
            out, added_keys = conversion.convert_to_lal_binary_neutron_star_parameters(sample)
            for key in ['mass_1', 'mass_2', 'mass_1_source', 'mass_2_source', 'lambda_1', 'lambda_2', 'redshift']:
                self.assertIn(key, added_keys)
            self.assertTrue(out['eos_check'])
            self.assertAlmostEqual(out['mass_1_source'], 1.4446, delta=1e-3)
            self.assertAlmostEqual(out['mass_2_source'], 1.3145, delta=1e-3)
            self.assertAlmostEqual(out['lambda_1'] / 420.9, 1.0, delta=1e-2)
            self.assertAlmostEqual(out['mass_1'] / out['mass_1_source'], 1 + out['redshift'])
            n = 3
            arrays = {key: np.full(n, value) for key, value in sample.items()}
            arrays['ns_central_pressure_scale'] = np.array([scale, 3.2, 1.0])
            arrays['ns_central_pressure_ratio'] = np.array([ratio, 0.9, 0.9])
            out, _ = conversion.convert_to_lal_binary_neutron_star_parameters(arrays)
            self.assertEqual(list(out['eos_check']), [True, False, True])
            self.assertAlmostEqual(out['mass_1_source'][0], 1.4446, delta=1e-3)
            self.assertTrue(np.isnan(out['mass_1'][1]))
            self.assertEqual(out['lambda_1'][1], 0.0)
            self.assertTrue(out['mass_1'][2] >= out['mass_2'][2])
        # the adiabatic-index range keys
        stiff = dict(base, ns_central_pressure_scale=1.0, ns_central_pressure_ratio=0.9,
                     eos_spectral_gamma_0=np.log(7.0), eos_spectral_gamma_1=0.0, eos_spectral_gamma_2=0.0,
                     eos_spectral_gamma_3=0.0)
        self.assertFalse(conversion.convert_to_lal_binary_neutron_star_parameters(stiff)[0]['eos_check'])
        stiff_gammas = [stiff['eos_spectral_gamma_{}'.format(i)] for i in range(4)]
        family = conversion.spectral_params_to_family(*stiff_gammas, gamma_maximum=10.0)
        out, _ = conversion.convert_to_lal_binary_neutron_star_parameters(
            dict(stiff, eos_spectral_gamma_minimum=0.6, eos_spectral_gamma_maximum=10.0))
        log10_pc1, log10_pc2 = conversion.central_pressure_reparameterization_conversion(0.9, 1.0)
        expected = family is not None and \
            conversion.masses_and_lambdas_from_central_pressures(log10_pc1, log10_pc2, family)[4]
        self.assertEqual(out['eos_check'], expected)


if __name__ == "__main__":
    unittest.main()
