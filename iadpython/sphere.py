"""
Class for managing integrating spheres.

This module contains the Sphere class, designed to simulate and analyze the
behavior of light within an integrating sphere. An integrating sphere is a
device used in optical measurements, which allows for the uniform scattering
of light. It is commonly used for reflection and transmission measurements
of materials.

The Sphere class models the geometrical and optical properties of an
integrating sphere, enabling the calculation of various parameters such as
the areas of spherical caps given port diameters, relative port areas,
and the gain caused by reflections within the sphere. It supports different
measurement scenarios by adjusting port diameters, detector reflectivity,
wall reflectivity, and using a reflectance standard.

Attributes:
    d_sphere (float): Diameter of the integrating sphere in millimeters.
    d_sample (float): Diameter of the port that holds the sample.
    d_third (float): Diameter of the third port.
    d_detector (float): Diameter of the port with the detector.
    r_detector (float): Reflectivity of the detector.
    r_wall (float): Reflectivity of the sphere's internal wall.
    r_std (float): Reflectivity of the standard used for calibration.

Methods:
    gain: sphere gain relative to an isotropic diffuse source in the center of a black sphere

Example usage:
    >>> import iadpython
    >>> s = iadpython.Sphere(250, 20)
    >>> print(s)

    >>> s = iadpython.Sphere(200, 20, d_third=10, d_detector=10, r_detector=0.8, r_wall=0.99, r_std=0.99)
    >>> print(s)
    >>> area_sample = s.sample.cap_area_exact()
    >>> print(f"Sample port area: {area_sample:.2f} mm²")
"""

import random
import time
from enum import Enum
import numpy as np
import iadpython as iad


class PortType(Enum):
    """Possible sphere wall locations."""

    WALL = 0
    SAMPLE = 1
    DETECTOR = 2
    THIRD = 3


class Sphere:
    """Container class for a three-port integrating sphere.

    For a reflection measurement, the third port is the one through
    which light enters to hit the sample.  For a transmission measurement,
    this is the port that might allow unscattered transmission to leave.  It
    reflects nothing unless `r_third` is given.

    By default, the sample port is at z=-R, the third port is across from it at z=R,
    and the detector is on the side at x=R.

    Attributes:
        - d: diameter of integrating sphere [mm]
        - r_wall: reflectivity of the wall
        - a_wall: fraction of the sphere that is wall
        - r_std: reflectivity of the standard used with the sphere
        - sample: port object representing sample port
        - third: port object for the entrance port in the reflection sphere
          or the port for unscattered light in the transmission sphere
        - detector: port object representing detector port
        - x: x-coordinate of photon on wall
        - y: y-coordinate of photon on wall
        - z: z-coordinate of photon on wall

    Example::

        >>> import iadpython as iad
        >>> s = iad.Sphere(200, 20)
        >>> print(s)
    """

    def __init__(
        self,
        d_sphere,
        d_sample,
        d_third=0,
        r_third=0,
        d_detector=0,
        r_detector=0,
        r_std=0.99,
        r_wall=0.99,
        refl=True,
    ):
        """Initialization."""
        self._d = d_sphere
        self._r_wall = r_wall
        self._r_std = r_std
        self.refl = refl
        R = d_sphere / 2
        self.sample = iad.Port(self, d_sample, uru=0, x=0, y=0, z=-R)
        self.detector = iad.Port(self, d_detector, uru=r_detector, x=R, y=0, z=0)
        self.third = iad.Port(self, d_third, uru=r_third, x=0, y=0, z=R)
        self._a_wall = 1 - self.sample.a - self.third.a - self.detector.a
        self.x = 0
        self.y = 0
        self.z = 0
        self.baffle = False
        self.weight = 0

    def __repr__(self):
        """Return basic details as a string for printing."""
        s = ""
        s += "Sphere: d=%s, " % iad.stringify("%5.2f", self.d)
        s += "r_wall=%s, " % iad.stringify("%5.1f%%", self.r_wall * 100)
        s += "r_std=%s, " % iad.stringify("%5.1f%%", self.r_std * 100)
        s += "baffle= %s\n" % self.baffle
        s += "    Sample: " + repr(self.sample)
        s += "     Third: " + repr(self.third)
        s += "  Detector: " + repr(self.detector)
        return s

    def __str__(self):
        """Return full details as a string for printing."""
        if self.refl:
            s = "Reflectance "
        else:
            s = "Transmittance "
        s += "Sphere\n"
        s += "        diameter = %s mm\n" % iad.stringify("%7.2f", self.d)
        s += "          radius = %s mm\n" % iad.stringify("%7.2f", self.d / 2)
        s += "   relative area = %s\n" % iad.stringify("%7.1f%%", self.a_wall * 100)
        s += "       uru walls = %s\n" % iad.stringify("%7.1f%%", self.r_wall * 100)
        s += "    uru standard = %s\n" % iad.stringify("%7.1f%%", self.r_std * 100)
        s += "          baffle = %s\n" % self.baffle
        s += "Sample Port\n" + str(self.sample)
        if self.refl:
            s += "Entrance Port\n" + str(self.third)
        else:
            s += "Third Port\n" + str(self.third)
        s += "Detector Port\n" + str(self.detector)
        s += "Gain range\n"
        s += "    (sample uru =   0%%)  gain = %s\n" % iad.stringify("%7.3f", self.gain(0.0))
        ss = iad.stringify("%7.3f", self.gain(self.sample.uru))
        s += "    (sample uru = %3.0f%%)  gain = %s\n" % (self.sample.uru * 100, ss)
        s += "    (sample uru =  std)  gain = %s\n" % iad.stringify("%7.3f", self.gain(self.r_std))
        s += "    (sample uru = 100%%)  gain = %s\n" % iad.stringify("%7.3f", self.gain(1.0))
        return s

    def gain(self, sample_uru=None, third_uru=None):
        """
        Determine the gain on detector due to multiple bounces in the sphere.

        If UX1 is the power passing through the sample UT1 or the power reflected by the
        sample UR1, then the power falling on the detector port will be

        P_detector = a_detector * gain * first_bounce * UX1 * P_0

        where P_0 is the incident light and first_bounce depends on the baffle.  The
        power detected will be reduced by the reflectivity of the detector,

        P_detected = (1-r_detector) * P_detector

        Without a baffle, light from the flat sample can reach the detector directly, but
        it cannot return directly to the sample.  The same is true for the detector.
        """
        if sample_uru is None:
            sample_uru = self.sample.uru

        if third_uru is None:
            third_uru = self.third.uru

        if self.baffle:
            denom = 1 - self._a_wall * self.r_wall - self.third.a * third_uru
            flat_ports = self.detector.a * self.detector.uru + self.sample.a * sample_uru
            denom = denom - self.first_bounce(sample_uru, third_uru) * flat_ports
        else:
            detector = self._leaves_flat_port(self.detector.a, self.detector.uru)
            sample = self._leaves_flat_port(self.sample.a, sample_uru)
            denom = 1 - self._a_wall * self.r_wall
            denom -= self.detector.a * self.detector.uru * detector
            denom -= self.sample.a * sample_uru * sample
            denom -= self.third.a * third_uru
            denom /= (1 - self.detector.a) * detector

        denom = np.asarray(denom)
        return np.where(denom == 0, np.inf, 1 / denom)

    @staticmethod
    def _leaves_flat_port(area, uru):
        """Increase in light from a flat port because none of it returns directly to the port."""
        return 1 / (1 - area * (1 - uru))

    def first_bounce(self, sample_uru, third_uru=0):
        """Return the fraction of light leaving the sample that starts multiple reflections.

        With a baffle, light from the sample must be reflected before it can reach the
        detector or return to the sample.  Without one, it is slightly more than 1
        because none of the light lands on the flat sample that it came from.
        """
        if self.baffle:
            return self.r_wall * (1 - self.third.a) + third_uru * self.third.a
        return self._leaves_flat_port(self.sample.a, sample_uru)

    def first_bounce_from_wall(self):
        """Return the same fraction for light reflected by the wall beside the sample.

        A baffle hides this part of the wall from the detector.  Without one, the light
        reaches everything in the sphere.
        """
        return self.r_wall * (1 - self.third.a) if self.baffle else 1.0

    def spread_to_sample(self, sample_uru, third_uru=0):
        """Return the light reaching the sample for each unit that is reflected in plain view.

        This is for light reflected by the third port or by the wall across from the
        sample.  Both the sample and the detector can see these places.
        """
        gain = self.gain(sample_uru, third_uru)
        if self.baffle:
            return self.sample.a * gain
        gain = gain / ((1 - self.detector.a) * self._leaves_flat_port(self.detector.a, self.detector.uru))
        return self.sample.a * (1 - self.sample.a) * self.first_bounce(sample_uru) * gain

    def wall_to_sample(self, sample_uru):
        """Return the light reaching the sample for each unit reflected by the wall beside it."""
        return self.first_bounce_from_wall() * self.spread_to_sample(sample_uru)

    def sample_to_sample(self, sample_uru, third_uru=0):
        """Return the light that comes back to the sample for each unit that leaves it."""
        returned = self.spread_to_sample(sample_uru, third_uru)
        if not self.baffle:
            returned = returned - self.sample.a
        return self.first_bounce(sample_uru, third_uru) * returned

    def third_port(self, f_u=1):
        """Return the reflectance of the third port when measuring transmission.

        Unscattered light crosses the sphere and is reflected by whatever is in the third
        port.  A port with no area is part of the wall.  Otherwise it holds the standard
        for the 100% measurement.  If f_u=0, then it is open when the sample is measured.

        Args:
            f_u: the fraction of unscattered transmission collected

        Returns:
            (r_third, r_cal) with the sample in place and with an empty sample port
        """
        if self.third.a == 0:
            return self.r_wall, self.r_wall
        return (0 if f_u == 0 else self.r_std), self.r_std

    def MR(self, sample_ur1, sample_uru=None, R_u=0, f_u=1, f_w=0, wall_effect=None):
        """
        Determine the value of MR due to multiple bounces in the sphere.

        Args:
            sample_ur1: The reflectance of the sample for normal illumination.
            sample_uru: The reflectance of the sample for diffuse illumination.
            R_u (optional): The unscattered reflectance from the sample.
            f_u (optional): The fraction of unscattered reflected light collected.
            f_w (optional): The fraction of light that hits the sphere wall first.
            wall_effect (optional): `WallEffect` when the sample port has a wall.

        Returns:
            float: The calibrated measured reflection
        """
        if sample_uru is None:
            # use collimated total reflectance as approximate value for uru
            sample_uru = sample_ur1

        r_diffuse = sample_ur1 - R_u

        # what the standard and an empty port look like from inside the sphere
        if wall_effect is None:
            std_direct, std_diffuse, empty = self.r_std, self.r_std, 0
        else:
            std_direct, std_diffuse, empty = wall_effect[:3]

        # nothing in sample port or third (entrance) port
        gain_0 = self.gain(empty, 0)

        # sample in sample port, third (entrance) port is empty
        gain = self.gain(sample_uru, 0)

        # sample port has known standard, third (entrance) port is empty
        gain_cal = self.gain(std_diffuse, 0)

        # light that hits the wall first is there whatever is in the sample port
        P_w = self.first_bounce_from_wall() * f_w * self.r_wall
        P_cal = gain_cal * (self.first_bounce(std_diffuse) * std_direct * (1 - f_w) + P_w)
        P_0 = gain_0 * P_w

        P_ss = self.first_bounce(sample_uru) * r_diffuse * (1 - f_w) + P_w
        P_su = self.r_wall * (1 - f_w) * f_u * R_u
        P = gain * (P_ss + P_su)

        MR = self.r_std * (P - P_0) / (P_cal - P_0)

        #         print("UR1   =  %6.3f   r_diffuse = %6.3f" % (sample_ur1, r_diffuse))
        #         print("URU   =  %6.3f   R_u       = %6.3f" % (sample_uru, R_u))
        #         print("P_ss  =  %6.3f   P_su      = %6.3f" % (P_ss, P_su))
        #         print("G_0   =  %6.3f   P_0       = %6.3f" % (gain_0, P_0))
        #         print("G     =  %6.3f   P         = %6.3f" % (gain, P))
        #         print("G_cal =  %6.3f   P_cal     = %6.3f" % (gain_cal, P_cal))
        #         print("MR    =  %6.3f" % (MR))

        return MR

    def MT(self, sample_ut1, sample_uru, T_u=0, f_u=1, wall_effect=None):
        """
        Determine the measured transmission (MT) due to multiple bounces in the sphere.

        The f_u variable describes the fraction of unscattered transmission
        that is collected by the sphere.  It is equivalent to the -C option for the iad
        program and the default is that all the unscattered transmission is collected
        (because the third port is blocked).  If the third port allows unscattered light
        to leave the sphere then it should be set to zero.

        Args:
            sample_ut1: The transmission of the sample for normal illumination.
            sample_uru: The reflectance of the sample for diffuse illumination.
            T_u (optional): The unscattered transmission of the sample.
            f_u (optional): The fraction of unscattered transmission collected.
            wall_effect (optional): `WallEffect` when the sample port has a wall.

        Returns:
            float: The calculated measured transmission (MT) value.
        """
        r_third, r_cal = self.third_port(f_u)
        r_first = self.first_bounce(sample_uru, r_third)

        ut1_diffuse = sample_ut1 - T_u

        gain = self.gain(sample_uru, r_third)
        gain_cal = self.gain(0 if wall_effect is None else wall_effect.empty_t, r_cal)

        P_ss = r_first * ut1_diffuse
        P_su = r_third * T_u * f_u
        P = (P_su + P_ss) * gain
        P_cal = r_cal * gain_cal

        # an empty sample port has MT=1
        MT = P / P_cal

        #         print("UT1     =  %6.3f   URU   = %6.3f" % (sample_ut1, sample_uru))
        #         print("T_u     =  %6.3f   f_u   = %5.2f" % (T_u,f_u))
        #         print("P_ss    =  %6.3f   P_su  = %6.3f" % (P_ss, P_su))
        #         print("G       =  %6.3f   P     = %6.3f" % (gain, P))
        #         print("G_cal   =  %6.3f   P_cal = %6.3f" % (gain_cal, P_cal))
        #         print("r_first =  %6.3f" % (r_first))
        #         print("r_cal   =  %6.3f" % (r_cal))
        #         print("r_third =  %6.3f" % (r_third))
        #         print("MT      =  %6.3f" % (MT))

        return MT

    def pdetector(self):
        """Print the detector power."""
        P = (1 - self.third.a) * self.r_wall
        N = 1000
        pd = np.zeros(N)
        pw = np.zeros(N)
        ps = np.zeros(N)

        pd[0] = self.detector.a * P
        ps[0] = self.sample.a * P
        pw[0] = self.a_wall * P

        for j in range(N - 1):
            pd[j + 1] = self.detector.a * self.r_wall * pw[j]
            ps[j + 1] = self.sample.a * self.r_wall * pw[j]
            pw[j + 1] = self.a_wall * self.r_wall * pw[j]
            pw[j + 1] += (1 - self.third.a) * self.detector.uru * pd[j]
            pw[j + 1] += (1 - self.third.a) * self.sample.uru * ps[j]

        sumw = np.cumsum(pw)
        sumw -= sumw[1]
        sumd = np.cumsum(pd)
        print(" k    P_d^k   P_w^k    sum(P_d^k)   sum(P_w^k)")
        for j in range(10):
            print("%3d %9.5f %9.5f %9.5f %9.5f" % (j + 1, pd[j], pw[j], sumd[j], sumw[j]))
        print("%3d %9.5f %9.5f %9.5f %9.5f" % (N - 1, pd[N - 1], pw[N - 1], sumd[N - 1], sumw[N - 1]))
        print()

        pd[0] = self.detector.a * P
        ps[0] = self.sample.a * P
        pw[0] = self.a_wall * P

        pw[1] = self.a_wall * self.r_wall * pw[0]
        pw[1] += (1 - self.third.a) * self.detector.uru * pd[0]
        pw[1] += (1 - self.third.a) * self.sample.uru * ps[0]
        pd[1] = self.detector.a * self.r_wall * pw[0]

        beta = 1 - self.third.a
        beta *= self.detector.a * self.detector.uru + self.sample.a * self.sample.uru
        for j in range(1, N - 1):
            pw[j + 1] = self.r_wall * (self.a_wall * pw[j] + beta * pw[j - 1])

        sumw = np.cumsum(pw)
        sumw -= sumw[1]
        sumd = np.cumsum(pd)
        print(" k    P_d^k   P_w^k    sum(P_d^k)   sum(P_w^k)")
        for j in range(10):
            print("%3d %9.5f %9.5f %9.5f %9.5f" % (j + 1, pd[j], pw[j], sumd[j], sumw[j]))
        print("%3d %9.5f %9.5f %9.5f %9.5f" % (N - 1, pd[N - 1], pw[N - 1], sumd[N - 1], sumw[N - 1]))
        print()

        beta = 1 - self.third.a
        beta *= self.detector.a * self.detector.uru + self.sample.a * self.sample.uru
        numer = self.a_wall**3 * self.r_wall + beta * (2 * self.a_wall + self.a_wall**2 * self.r_wall + beta)
        denom = 1 - self.r_wall * (self.a_wall + beta)
        sum3 = self.r_wall * numer / denom * P

        pdx = self.detector.a * P
        pdx += self.detector.a * self.r_wall * self.a_wall * P
        pdx += self.detector.a * self.r_wall * (self.a_wall**2 * self.r_wall + beta) * P
        pdx += self.detector.a * self.r_wall * sum3

        print("%9.5f" % pdx)

        beta = 1 - self.third.a
        beta *= self.detector.a * self.detector.uru + self.sample.a * self.sample.uru
        pdx = self.detector.a * P / (1 - self.r_wall * (self.a_wall + beta))
        print("%9.5f" % pdx)

    @property
    def d(self):
        """Getter property for sphere diameter."""
        return self._d

    @d.setter
    def d(self, value):
        """When the size is changed, ratios become invalid."""
        assert self.sample.d <= value, "sphere must be bigger than sample port"
        assert self.third.d <= value, "sphere must be bigger than third port"
        assert self.detector.d <= value, "sphere must be bigger than detector port"
        scale = value / self._d
        self._d = value
        for port in (self.sample, self.third, self.detector):
            port.set_center(port.x * scale, port.y * scale, port.z * scale)
            port.d = port.d  # updates everything that depends on the size of the sphere
        self._a_wall = 1 - self.sample.a - self.third.a - self.detector.a

    @property
    def a_wall(self):
        """Getter property for relative wall area."""
        return self._a_wall

    @a_wall.setter
    def a_wall(self, value):
        """Change the relative wall area: a bit crazy."""
        assert 0 <= value <= 1, "relative wall area must be between 0 and 1"
        # Find the diameter of a spherical cap assuming all non-wall
        # port area is assigned to a single sample port
        self.sample.d = 2 * self._d * np.sqrt(value - value**2)
        self.third.d = 0
        self.detector.d = 0
        self._a_wall = value

    @property
    def r_std(self):
        """Getter property for reflectance standard."""
        return self._r_std

    @r_std.setter
    def r_std(self, value):
        """Change the reflectance standard used."""
        if not np.all((np.asarray(value) >= 0) & (np.asarray(value) <= 1)):
            raise ValueError("Reflectivity of standard must be between 0 and 1")
        self._r_std = value
        self.gain_cal = self.gain(self.r_std)

    @property
    def r_wall(self):
        """Getter property for wall reflectivity."""
        return self._r_wall

    @r_wall.setter
    def r_wall(self, value):
        """Change the wall reflectivity."""
        if not np.all((np.asarray(value) >= 0) & (np.asarray(value) <= 1)):
            raise ValueError("Reflectivity of wall must be between 0 and 1")
        self._r_wall = value

    def set_unchecked(self, r_wall=None, r_std=None):
        """Change reflectances without testing them.

        One bad value in a column should not stop an entire data file, so the rows
        are tested one at a time with `is_possible()`.
        """
        if r_wall is not None:
            self._r_wall = r_wall
        if r_std is not None:
            self._r_std = r_std
            self.gain_cal = self.gain(r_std)

    def reflectances_are_possible(self):
        """Return True when the wall, detector, and standard reflect between 0 and 100%."""
        return all(0 <= r <= 1 for r in (self.r_wall, self.detector.uru, self.r_std))

    def is_possible(self):
        """Return True when the sphere has the same limits as in CWEB `measure_OK()`.

        The equations for a sphere need each port to be less than 20% of its area.
        """
        ports = (self.sample, self.detector, self.third)
        return self.reflectances_are_possible() and all(0 <= port.a < 0.2 for port in ports)

    def uniform(self):
        """
        Generate a point uniformly distributed on the surface of a sphere.

        Using Gaussian distribution for all three coordinates ensures a
        uniform distribution on the surface of the sphere.  See

        https://math.stackexchange.com/questions/1585975

        Returns:
            (x, y, z) for a random point on the sphere's surface.
        """
        while True:
            x = random.gauss()
            y = random.gauss()
            z = random.gauss()
            r = np.sqrt(x**2 + y**2 + z**2)
            if r > 0:
                return np.array([x, y, z]) * (self.d / 2) / r

    def do_one_photon(self, double=False, weight=1, start=None):
        """
        Bounce photon inside sphere until it leaves.

        The photon can leave through the third port, the detector port,
        the sample port (transmitted/absorbed by the sample), or be absorbed
        by the sphere walls.

        The sample and detector are flat, so light leaving one of them cannot land
        on it again.  A baffle between them is treated as part of the wall.

        Args:
            double: when True, a photon that is not reflected by the sample stops there
                so that the caller can decide if it is transmitted or absorbed.
            weight: weight of the photon at the start
            start: the kind of port that the photon leaves first (default is the sample)

        Returns:
            (detected, transmitted, bounces) where transmitted is the weight of a photon
            that was not reflected by the sample.  Light can be detected before that.
        """
        bounces = 0
        detected = 0
        transmitted = 0
        flat = (iad.PortType.SAMPLE, iad.PortType.DETECTOR)

        last_location = iad.PortType.SAMPLE if start is None else start
        while weight > 0:
            self.x, self.y, self.z = self.uniform()

            if self.detector.hit():
                location = iad.PortType.DETECTOR
            elif self.sample.hit():
                location = iad.PortType.SAMPLE
            elif self.third.hit():
                location = iad.PortType.THIRD
            else:
                location = iad.PortType.WALL

            if location in flat:
                # flat surfaces cannot see themselves
                if location == last_location:
                    continue

                # the baffle is in the way
                if self.baffle and last_location in flat:
                    location = iad.PortType.WALL

            if location == iad.PortType.DETECTOR:
                absorbed = weight * (1 - self.detector.uru)
                detected += absorbed
                weight -= absorbed
            elif location == iad.PortType.SAMPLE:
                if not double:
                    weight *= self.sample.uru
                elif random.random() >= self.sample.uru:
                    transmitted = weight
                    weight = 0
            elif location == iad.PortType.THIRD:
                weight *= self.third.uru
            else:
                weight *= self.r_wall

            last_location = location

            if 0 < weight < 1e-4:
                if random.random() < 0.1:
                    weight *= 10
                else:
                    weight = 0

            bounces += 1

        return detected, transmitted, bounces

    def do_N_photons_raw_array(self, N, num_trials=10, double=False):
        """Return the light detected and the number of bounces per photon for each trial."""
        random.seed(time.time())  # Use current time as seed

        total_detected = np.zeros(num_trials)
        total_bounces = np.zeros(num_trials)

        N_per_trial = N // num_trials

        for j in range(num_trials):
            for _i in range(N_per_trial):
                detected, _, bounces = self.do_one_photon(double=double)
                total_detected[j] += detected
                total_bounces[j] += bounces

        detected = total_detected / N_per_trial
        bounces = total_bounces / N_per_trial
        return detected, bounces

    def do_N_photons_gain_array(self, N, num_trials=10, double=False):
        """Return the gain and the number of bounces per photon for each trial."""
        detected, bounces = self.do_N_photons_raw_array(N, num_trials, double)

        # convert from detected to gain
        scale = self.detector.a * (1 - self.detector.uru)
        scale *= self.first_bounce(self.sample.uru, self.third.uru)

        gains = detected / scale
        return gains, bounces

    def do_N_photons_gain(self, N, double=False):
        """Return the average gain and its standard error for N photons."""
        num_trials = 20
        gains, _ = self.do_N_photons_gain_array(N, num_trials, double)

        gain_ave = np.mean(gains)
        gain_stderr = np.std(gains) / np.sqrt(len(gains))

        return gain_ave, gain_stderr
