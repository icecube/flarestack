import logging
import os
from functools import cached_property
from typing import Optional

import healpy as hp
import numpy as np
from astropy.table import Table
from scipy.interpolate import LinearNDInterpolator, RegularGridInterpolator
from scipy.optimize import bisect
from scipy.stats import norm, rayleigh

from flarestack.core.astro import angular_distance, fast_angular_distance
from flarestack.core.stats import king
from flarestack.shared import bkg_spline_path
from flarestack.utils.make_SoB_splines import SoB_splines

logger = logging.getLogger(__name__)


class SpatialPDF:
    """General SpatialPDF holder class. Has separate signal and background
    spatial PDF objects.
    """

    def __init__(self, spatial_pdf_dict, season, SoB: Optional[SoB_splines]):
        self.signal = SignalSpatialPDF.create(spatial_pdf_dict)
        self.background = BackgroundSpatialPDF.create(spatial_pdf_dict, season, SoB)

        self.simulate_distribution = self.signal.simulate_distribution
        self.signal_spatial = self.signal.signal_spatial
        self.rotate_to_position = self.signal.rotate_to_position

        self.background_spatial = self.background.background_spatial


# ==============================================================================
# Signal Spatial PDFs
# ==============================================================================


class SignalSpatialPDF:
    """Base Signal Spatial PDF class."""

    subclasses: "dict[str, type[SignalSpatialPDF]]" = {}

    def __init__(self, spatial_pdf_dict):
        pass

    def simulate_distribution(self, source, data: Table) -> Table:
        return data

    def signal_spatial(self, source: Table, events: Table) -> np.ndarray:
        raise NotImplementedError

    @classmethod
    def register_subclass(cls, spatial_pdf_name):
        """Adds a new subclass of SpatialPDF, with class name equal to
        "spatial_pdf_name".
        """

        def decorator(subclass):
            cls.subclasses[spatial_pdf_name] = subclass
            return subclass

        return decorator

    @classmethod
    def create(cls, s_pdf_dict) -> "SignalSpatialPDF":
        try:
            s_pdf_name = s_pdf_dict["spatial_pdf_name"]
        except KeyError:
            s_pdf_name = "circular_gaussian"

        if s_pdf_name not in cls.subclasses:
            raise ValueError(
                "Bad Signal Spatial PDF name {0} \n"
                "Available names are {1}".format(s_pdf_name, cls.subclasses)
            )

        return cls.subclasses[s_pdf_name](s_pdf_dict)

    @staticmethod
    def rotate(ra1, dec1, ra2, dec2, ra3, dec3):
        """Rotate ra1 and dec1 in a way that ra2 and dec2 will exactly map
        onto ra3 and dec3, respectively. All angles are treated as radians.
        Essentially rotates the events, so that they behave as if they were
        originally incident on the source.

        :param ra1: Event Right Ascension
        :param dec1: Event Declination
        :param ra2: True Event Right Ascension
        :param dec2: True Event Declination
        :param ra3: Source Right Ascension
        :param dec3: Source Declination
        :return: Returns new Right Ascensions and Declinations
        """
        # Turns Right Ascension/Declination into Azimuth/Zenith for healpy
        phi1 = ra1 - np.pi
        zen1 = np.pi / 2.0 - dec1
        phi2 = ra2 - np.pi
        zen2 = np.pi / 2.0 - dec2
        phi3 = ra3 - np.pi
        zen3 = np.pi / 2.0 - dec3

        # Rotate each ra1 and dec1 towards the pole?
        x = np.array(
            [
                hp.rotator.rotateDirection(
                    hp.rotator.get_rotation_matrix((dp, -dz, 0.0))[0], z, p
                )
                for z, p, dz, dp in zip(zen1, phi1, zen2, phi2)
            ]
        )

        # Rotate **all** these vectors towards ra3, dec3 (source_path)
        zen, phi = hp.rotator.rotateDirection(
            np.dot(
                hp.rotator.get_rotation_matrix((-phi3, 0, 0))[0],
                hp.rotator.get_rotation_matrix((0, zen3, 0.0))[0],
            ),
            x[:, 0],
            x[:, 1],
        )

        dec = np.pi / 2.0 - zen

        ra = phi + np.pi
        return np.atleast_1d(ra), np.atleast_1d(dec)

    def rotate_to_position(self, ev: Table, ra: float, dec: float) -> Table:
        """Modifies the events by reassigning the Right Ascension and
        Declination of the events. Rotates the events, so that they are
        distributed as if they originated from the source. Removes the
        additional Monte Carlo information from sampled events, so that they
        appear like regular data.

        The fields removed are:
            True Right Ascension,
            True Declination,
            True Energy,
            OneWeight

        :param ev: Events
        :param ra: Source Right Ascension (radians)
        :param dec: Source Declination (radians)
        :return: Events (modified)
        """
        names = ev.dtype.names

        # Rotates the events to lie on the source
        ev["ra"], rot_dec = self.rotate(
            ev["ra"], np.arcsin(ev["sinDec"]), ev["trueRa"], ev["trueDec"], ra, dec
        )

        if "dec" in names:
            ev["dec"] = rot_dec
        ev["sinDec"] = np.sin(rot_dec)

        # Deletes the Monte Carlo information from sampled events
        ev.remove_columns(["trueRa", "trueDec", "trueE", "ow"])

        return ev


@SignalSpatialPDF.register_subclass("circular_gaussian")
class CircularGaussian(SignalSpatialPDF):

    def __init__(self, spatial_pdf_dict: dict) -> None:
        super().__init__(spatial_pdf_dict)

        if (spatial_box_width := spatial_pdf_dict.get("spatial_box_width")) is not None:
            self._normalization_r = np.deg2rad(spatial_box_width)
        else:
            # do not normalize to the box
            self._normalization_r = None

    def simulate_distribution(self, source, data: Table) -> Table:
        data = data.copy()
        data["ra"][:] = np.pi + norm.rvs(size=len(data)) * data["sigma"]
        data["dec"][:] = norm.rvs(size=len(data)) * data["sigma"]
        data["sinDec"][:] = np.sin(data["dec"])
        data["trueRa"][:] = np.ones_like(data["dec"]) * np.pi
        data["trueDec"][:] = np.zeros_like(data["dec"])

        data = self.rotate_to_position(data, source["ra_rad"], source["dec_rad"])

        return data

    def signal_spatial(self, source: Table, events: Table) -> np.ndarray:
        """Calculates the angular distance between the source and the
        coincident dataset. Uses a Gaussian PDF function, centered on the
        source. Returns the value of the Gaussian at the given distances.

        :param source: Single Source
        :param events: Subset of Dataset with coincident events
        :return: Array of Spatial PDF values
        """
        distance = angular_distance(
            events["ra"], events["dec"], source["ra_rad"], source["dec_rad"]
        )
        space_term = (
            1.0
            / (2.0 * np.pi * events["sigma"] ** 2.0)
            * np.exp(-0.5 * (distance / events["sigma"]) ** 2.0)
        )

        if self._normalization_r is not None:
            space_term /= rayleigh.cdf(self._normalization_r, scale=events["sigma"])

        return space_term


@SignalSpatialPDF.register_subclass("northern_tracks_kde")
class NorthernTracksKDE(SignalSpatialPDF):
    """Spatial PDF class for use with the KDE-smoothed MC PDFs introduced for the 10-yr NT analysis.
    Current limitation: In the NT analysis, this PDF depends on the spectral index gamma . Here
    a fixed gamma is used (either by setting 'spatial_pdf_data' to the location of the
    4D-photospline-tables of the PDF and 'spatial_pdf_index' to the preferred gamma value, or
    (more efficiently) setting 'spatial_pdf_data' directly to the corresponding 3D-spline table.

    In the 4D case, if 'spatial_pdf_index' is provided then the spline is evaluated at the user-defined
    gamma, otherwise it will be evaluated at all the gamma support points when creating the spatial cache.
    Note, the latter takes SIGNIFICANTLY more time so it should be used either for testing,
    or for very few sources O(100).

    In the 3D case, there is no gamma-dependence for the spline evaluation by default.
    """

    def __init__(self, spatial_pdf_dict) -> None:
        super().__init__(spatial_pdf_dict)
        assert "spatial_pdf_data" in spatial_pdf_dict.keys() and os.path.exists(
            spatial_pdf_dict["spatial_pdf_data"]
        )
        KDEfile = spatial_pdf_dict["spatial_pdf_data"]

        try:
            from photospline import SplineTable
        except ImportError as exc:
            logger.error("Photospline is not installed, cannot use KDE spatial PDF")
            raise ImportError(
                "Photospline is not installed, cannot use KDE spatial PDF"
            ) from exc

        self.KDE_eval_gamma = None
        self.KDEspline = SplineTable(KDEfile)
        if self.KDEspline.ndim == 3:
            self.SplineIs4D = False
        elif self.KDEspline.ndim == 4:
            self.SplineIs4D = True
            if "spatial_pdf_index" in spatial_pdf_dict.keys():
                assert isinstance(
                    spatial_pdf_dict["spatial_pdf_index"], float
                ), "'spatial_pdf_index' is not float"
                self.KDE_eval_gamma = spatial_pdf_dict["spatial_pdf_index"]
                logger.debug(
                    f"Fixing the gamma for 4D KDE spline evaluation to {self.KDE_eval_gamma}"
                )
            else:
                logger.warning(
                    "The 4D KDE spline will be evaluated each time for 144 gamma points, better be sure about this!"
                )
        else:
            raise RuntimeError(
                f"{KDEfile} does not seem to be a valid photospline table for the PSF"
            )

        logger.info("Using KDE spatial PDF from file {0}.".format(KDEfile))

        if (spatial_box_width := spatial_pdf_dict.get("spatial_box_width")) is not None:
            self._normalization_logr = np.log10(np.deg2rad(spatial_box_width))
        else:
            # do not normalize to the box
            self._normalization_logr = None

    def _make_cdf(self, normalize=True):
        """Interpolate the cumulative distribution function (CDF) of the KDE in the distance dimension"""
        logSigma, logE, logR = self.KDEspline.knots[:3]
        dR = np.diff(10**logR, axis=0) / (2 * np.log(10))
        dPdR = self.KDEspline.grideval([logSigma, logE, logR]) / 10**logR
        # trapezoid rule integration
        p = np.cumsum((dPdR[..., 1:] + dPdR[..., :-1]) * dR[None, None, ...], axis=2)
        if normalize:
            # normalize the CDF to 1 at the end of the distance range
            p /= p[..., -1:]
        return RegularGridInterpolator(
            [logSigma, logE, logR[1:]],
            p,
            bounds_error=False,
        )

    @cached_property
    def _cdf(self) -> RegularGridInterpolator:
        """CDF, useful for sampling"""
        return self._make_cdf(normalize=True)

    @cached_property
    def _raw_cdf(self) -> RegularGridInterpolator:
        """CDF without normalization, useful normalizing the spatial PDF to the configured selection radius"""
        return self._make_cdf(normalize=False)

    def simulate_distribution(
        self, source: Table, data: Table, gamma: float = 2.0
    ) -> Table:
        nevents = len(data)
        phi = np.random.rand(nevents) * 2.0 * np.pi
        bounds = self.KDEspline.knots[2][1], self.KDEspline.knots[2][-1]
        distance = np.power(
            10,
            [
                bisect(
                    lambda x: self._cdf((logSigma, logE, x)) - p,
                    *bounds,
                    xtol=1e-6,
                    rtol=1e-6,
                    maxiter=1000,
                )
                for logSigma, logE, p in zip(
                    np.log10(data["sigma"]),
                    data["logE"],
                    np.random.uniform(size=nevents),
                )
            ],
        )

        data["ra"] = np.pi + distance * np.cos(phi)
        data["dec"] = distance * np.sin(phi)
        data["sinDec"] = np.sin(data["dec"])
        data.add_columns(
            [np.ones_like(data["dec"]) * np.pi, np.zeros_like(data["dec"])],
            ["trueRa", "trueDec"],
        )

        data = self.rotate_to_position(data, source["ra_rad"], source["dec_rad"])

        return data.copy()

    def signal_spatial(self, source, cut_data, gamma: Optional[float]):  # type: ignore[override]
        """Calculates the angular distance between the source and the coincident dataset.
        This class provides an interface for the KDE-smoothed MC PDF introduced for the 10yr NT analysis.
        Returns the value of the PDF at the given distances between the source and the events.

        :param source: Single Source
        :param cut_data: Subset of Dataset with coincident events
        :param gamma (float | None): gamma = None if 3D KDE or 4D KDE with a specified gamma for spline evaluation,
                                else gamma-dependent pdf
        :return: Array of Spatial PDF values
        """

        # logger.debug(f"signal_spatial called with gamma={gamma}.")

        distance = fast_angular_distance(
            cut_data["ra"], cut_data["dec"], source["ra_rad"], source["dec_rad"], np.pi
        )

        if self.SplineIs4D:
            if self.KDE_eval_gamma is not None:
                assert (
                    gamma is None
                ), "Provided gamma for 4D KDE spline evaluation, set gamma to None"
                space_term = self.KDEspline.evaluate_simple(
                    [
                        np.log10(cut_data["sigma"]),
                        cut_data["logE"],
                        np.log10(distance),
                        self.KDE_eval_gamma,
                    ]
                )
            else:
                assert (
                    gamma is not None
                ), "Chose 4D KDE and haven't provided gamma, you need gamma-dependence for evaluating spline"
                space_term = self.KDEspline.evaluate_simple(
                    [
                        np.log10(cut_data["sigma"]),
                        cut_data["logE"],
                        np.log10(distance),
                        gamma,
                    ]
                )
        else:
            assert (
                gamma is None
            ), "Using 3D KDE splines no need for gamma, set it to None"
            # paranoia
            assert (
                self.KDE_eval_gamma is None
            ), "Using 3D KDE splines no need to specify gamma"
            space_term = self.KDEspline.evaluate_simple(
                [np.log10(cut_data["sigma"]), cut_data["logE"], np.log10(distance)]
            )

        space_term /= 2 * np.pi * np.log(10) * (distance**2)
        if self._normalization_logr is not None:
            # normalize to the box
            space_term /= self._raw_cdf(
                (
                    np.log10(cut_data["sigma"]),
                    cut_data["logE"],
                    self._normalization_logr,
                )
            )

        return space_term


class NorthernTracksKingBase(SignalSpatialPDF):
    def __init__(self, spatial_pdf_dict) -> None:
        super().__init__(spatial_pdf_dict)

        if (spatial_box_width := spatial_pdf_dict.get("spatial_box_width")) is not None:
            self._normalization_r = np.deg2rad(spatial_box_width)
        else:
            # do not normalize to the box
            self._normalization_r = None

    def _get_params(
        self, sigma: np.ndarray, logE: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _get_params_from_table(self, data: Table) -> tuple[np.ndarray, np.ndarray]:
        """Extracts the parameters for the fit from the data.

        :param data: Table with 'logE' and 'sigma' columns
        :return: Tuple of shape and logScale parameters
        """
        return self._get_params(np.asarray(data["sigma"]), np.asarray(data["logE"]))

    def simulate_distribution(self, source: Table, data: Table) -> Table:
        nevents = len(data)
        phi = np.random.rand(nevents) * 2.0 * np.pi

        shape, scale = self._get_params_from_table(data)

        distance = king.rvs(size=nevents, shape=shape, scale=scale)

        data["ra"] = np.pi + distance * np.cos(phi)
        data["dec"] = distance * np.sin(phi)
        data["sinDec"] = np.sin(data["dec"])
        data.add_columns(
            [np.ones_like(data["dec"]) * np.pi, np.zeros_like(data["dec"])],
            ["trueRa", "trueDec"],
        )

        data = self.rotate_to_position(data, source["ra_rad"], source["dec_rad"])

        return data.copy()

    def signal_spatial(self, source: Table, events: Table) -> np.ndarray:
        """Calculates the angular distance between the source and the coincident dataset.
        This class provides an interface for the KDE-smoothed MC PDF introduced for the 10yr NT analysis.
        Returns the value of the PDF at the given distances between the source and the events.

        :param source: Single Source
        :param cut_data: Subset of Dataset with coincident events
        :param gamma (float | None): gamma = None if 3D KDE or 4D KDE with a specified gamma for spline evaluation,
                                else gamma-dependent pdf
        :return: Array of Spatial PDF values
        """

        distance = fast_angular_distance(
            events["ra"], events["dec"], source["ra_rad"], source["dec_rad"], np.pi
        )

        shape, scale = self._get_params_from_table(events)

        space_term = king.pdf(
            distance,
            shape=shape,
            scale=scale,
        ) / (2 * np.pi * distance)

        if self._normalization_r is not None:
            # normalize to the box
            space_term /= king.cdf(
                self._normalization_r,
                shape=shape,
                scale=scale,
            )

        return space_term


@SignalSpatialPDF.register_subclass("northern_tracks_king_interpolated")
class NorthernTracksKingInterpolated(NorthernTracksKingBase):
    """
    Normalizable representation of the Northern Tracks PSF, using the King function.
    """

    def __init__(self, spatial_pdf_dict) -> None:
        super().__init__(spatial_pdf_dict)
        assert "spatial_pdf_data" in spatial_pdf_dict.keys() and os.path.exists(
            spatial_pdf_dict["spatial_pdf_data"]
        )

        fit_params = Table.read(spatial_pdf_dict["spatial_pdf_data"])

        self._fit_params = LinearNDInterpolator(
            np.vstack(((fit_params["logE"]), fit_params["logSigma"])).T,
            np.vstack(((fit_params["shape"]), fit_params["logScale"])).T,
            fill_value=np.nan,
            rescale=True,
        )

    def _get_params(
        self, sigma: np.ndarray, logE: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extracts the parameters for the fit from the data.

        :param data: Table with 'logE' and 'sigma' columns
        :return: Tuple of shape and logScale parameters
        """
        v = self._fit_params(logE, np.log10(sigma))
        # fall back to 1.5 outside the domain of the fit
        shape = np.where(np.isfinite(v[:, 0]), 1 + np.exp(v[:, 0]), 1.5)
        # fall back to data["sigma"] outside the domain of the fit
        scale = np.where(np.isfinite(v[:, 1]), (10 ** v[:, 1]) * sigma, sigma)
        return shape, scale


@SignalSpatialPDF.register_subclass("northern_tracks_king")
class NorthernTracksKing(NorthernTracksKingBase):
    """
    Normalizable representation of the Northern Tracks PSF, using the King function.
    """

    def __init__(self, spatial_pdf_dict) -> None:
        super().__init__(spatial_pdf_dict)
        for label in "shape", "scale":
            assert f"spatial_pdf_{label}" in spatial_pdf_dict.keys() and os.path.exists(
                spatial_pdf_dict[f"spatial_pdf_{label}"]
            )

        try:
            from photospline import SplineTable
        except ImportError as exc:
            logger.error("Photospline is not installed, cannot use King spatial PDF")
            raise ImportError(
                "Photospline is not installed, cannot use King spatial PDF"
            ) from exc

        self._shape_spline = SplineTable(spatial_pdf_dict["spatial_pdf_shape"])
        self._scale_spline = SplineTable(spatial_pdf_dict["spatial_pdf_scale"])

    def _get_params(
        self, sigma: np.ndarray, logE: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        shape = 1 + np.exp(self._shape_spline((np.log10(sigma), logE)))
        scale = (10 ** self._scale_spline((np.log10(sigma), logE))) * sigma
        return shape, scale


# ==============================================================================
# Background Spatial PDFs
# ==============================================================================


class BackgroundSpatialPDF:
    subclasses: "dict[str, type[BackgroundSpatialPDF]]" = {}

    def __init__(self, spatial_pdf_dict, season, SoB: Optional[SoB_splines]):
        pass

    @classmethod
    def register_subclass(cls, bkg_spatial_name):
        """Adds a new subclass of BackgroundSpatialPDF, with class name equal to
        "spatial_pdf_name".
        """

        def decorator(subclass):
            cls.subclasses[bkg_spatial_name] = subclass
            return subclass

        return decorator

    @classmethod
    def create(
        cls, s_pdf_dict, season, SoB: Optional[SoB_splines]
    ) -> "BackgroundSpatialPDF":
        try:
            s_pdf_name = s_pdf_dict["bkg_spatial_pdf"]
        except KeyError:
            s_pdf_name = "zenith_spline"

        if s_pdf_name not in cls.subclasses:
            raise ValueError(
                "Bad Background Spatial PDF name {0} \n"
                "Available names are {1}".format(s_pdf_name, cls.subclasses)
            )

        return cls.subclasses[s_pdf_name](s_pdf_dict, season, SoB)

    def background_spatial(self, events):
        return np.ones(len(events))


@BackgroundSpatialPDF.register_subclass("uniform")
class UniformPDF(BackgroundSpatialPDF):
    """A highly-simplified spatial PDF in which events are distributed
    uniformly over the celestial sphere.
    """

    def background_spatial(self, events):
        space_term = (1.0 / (4.0 * np.pi)) * np.ones(len(events))
        return space_term


@BackgroundSpatialPDF.register_subclass("uniform_solid_angle")
class UniformSolidAngle(BackgroundSpatialPDF):
    """Generic class for a background PDF that is uniform over some fixed
    area, and 0 otherwise. Requires an argument to be passed in the
    'spatial_pdf_dict', with key 'background_solid_angle'. In the limit of a
    solid angle of 4 pi, this becomes identical to the UniformPDF class.
    """

    def __init__(self, spatial_pdf_dict, season):
        BackgroundSpatialPDF.__init__(self, spatial_pdf_dict, season, None)

        try:
            self.solid_angle = spatial_pdf_dict["background_solid_angle"]
        except KeyError:
            raise KeyError(
                "No solid angle passed to UniformSolidAngle class.\n"
                "Please include an entry 'background_solid_angle' "
                "in the 'spatial_pdf_dict'."
            )

        if self.solid_angle > 4 * np.pi:
            raise ValueError(
                "Solid angle {0} was provided, but this is "
                "larger than 4pi. Please provide a valid solid "
                "angle."
            )

    def background_spatial(self, events):
        space_term = (1.0 / self.solid_angle) * np.ones(len(events))
        return space_term


@BackgroundSpatialPDF.register_subclass("zenith_spline")
class ZenithSpline(BackgroundSpatialPDF):
    """A 1D background spatial PDF, in which the background is assumed to be
    uniform in azimuth, but varying as a function of zenith. A
    spline is used to parameterise this distribution.
    """

    def __init__(self, spatial_pdf_dict, season, SoB):
        BackgroundSpatialPDF.__init__(self, spatial_pdf_dict, season, SoB)
        if SoB is None:
            raise TypeError(
                "For 'zenith_spline' background spatial pdf you need the SoB"
            )

        self.bkg_f = self.create_background_function(season, SoB)

    @staticmethod
    def create_background_function(season, SoB):
        # Checks if background spatial spline has been created
        if not os.path.isfile(bkg_spline_path(season, SoB.spline_name)):
            season.make_background_spatial(SoB)

        return SoB.load_bkg_spatial_spline(season)

    def background_spatial(self, events):
        space_term = (1.0 / (2.0 * np.pi)) * np.exp(self.bkg_f(events["sinDec"]))

        return space_term
