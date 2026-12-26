"""
Class for managing double integrating spheres.

This module contains the DoubleSphere class, designed to simulate and analyze the
behavior of light with a sample sandwiched between a reflection and transmission
sphere.

Attributes:
    r_sphere: Reflectance sphere
    t_sphere: Transmittance sphere
    ur1: total reflection of sample for normal incidence
    ut1: total transmission of sample for normal incidence
    uru: total reflection of sample for diffuse incidence
    utu: total transmission of sample for diffuse incidence

Example usage:
    >>> import iadpython
    >>> rs = iadpython.Sphere(250,20)
    >>> ts = iadpython.Sphere(250,20)
    >>> d = iadpython.DoubleSphere(rs, ts)
    >>> print(d)
"""

import random
import numpy as np
import iadpython as iad


class DoubleSphere:
    """Container class for two three-port integrating spheres with a sample between them.

    The equations assume that nothing is in the third port of either sphere.

    Attributes:
        - r_sphere: Reflectance sphere
        - t_sphere: Transmittance sphere
        - current: Current sphere photon is in
        - ur1: total reflection of sample for normal incidence
        - ut1: total transmission of sample for normal incidence
        - uru: total reflection of sample for diffuse incidence
        - utu: total transmission of sample for diffuse incidence

    Example::

        >>> import iadpython as iad
        >>> rs = iad.Sphere(200, 20)
        >>> ts = iad.Sphere(200, 20)
        >>> print(iad.DoubleSphere(rs, ts))
    """

    REFLECTION_SPHERE = 1
    TRANSMISSION_SPHERE = 2

    def __init__(self, r_sphere, t_sphere):
        """Initialization."""
        self.r_sphere = r_sphere
        self.r_sphere.refl = True
        self.t_sphere = t_sphere
        self.t_sphere.refl = False
        self.current = self.r_sphere
        self.ur1 = 0
        self.ut1 = 1
        self._uru = self.ur1
        self._utu = self.ut1
        self.f_r = 0.0

    def __repr__(self):
        """Return basic details as a string for printing."""
        s = "Double sphere experiment\n"
        s += "    ur1 = %s\n" % iad.stringify("%5.1f%%", self.ur1 * 100)
        s += "    uru = %s\n" % iad.stringify("%5.1f%%", self.uru * 100)
        s += "    ut1 = %s\n" % iad.stringify("%5.1f%%", self.ut1 * 100)
        s += "    utu = %s\n" % iad.stringify("%5.1f%%", self.utu * 100)
        s += "R " + self.r_sphere.__repr__()
        s += "T " + self.t_sphere.__repr__()
        return s

    def __str__(self):
        """Return full details as a string for printing."""
        s = ""
        s += "Reflection Sphere\n"
        s += str(self.r_sphere) + "\n"
        s += "Transmission Sphere\n"
        s += str(self.t_sphere) + "\n"
        s += "Sample Properties\n"
        s += "   ur1 = %7.3f\n" % self.ur1
        s += "   ut1 = %7.3f\n" % self.ut1
        s += "   uru = %7.3f\n" % self.uru
        s += "   utu = %7.3f\n" % self.utu
        s += "Gain Properties\n"
        gr, gt = self.gain()
        s += "   r gain = %7.3f\n" % gr
        s += "   t gain = %7.3f\n" % gt
        return s

    @property
    def uru(self):
        """Getter property for sample uru."""
        return self._uru

    @uru.setter
    def uru(self, value):
        """Need to update sample uru."""
        self._uru = value
        self.r_sphere.sample.uru = value
        self.t_sphere.sample.uru = value

    @property
    def utu(self):
        """Need to update sample utu."""
        return self._utu

    @utu.setter
    def utu(self, value):
        """When size is changed ratios become invalid."""
        self._utu = value

    def _check_energy(self, ur1, uru, ut1, utu):
        """Raise an error if the sample would create light."""
        if min(ur1, uru, ut1, utu) < 0 or max(ur1 + ut1, uru + utu) > 1 + 1e-9:
            raise ValueError("Sample must have ur1 + ut1 <= 1 and uru + utu <= 1, and none can be negative.")

    def do_one_photon(self, return_passes=False):
        """Bounce photon in double spheres until it is detected or lost.

        This is slow, but easy to follow.  Use `do_N_photons()` for many photons.

        Args:
            return_passes: When True, include sample pass count in return value.

        Returns:
            (r_detected, t_detected) or (r_detected, t_detected, passes)
        """
        self._check_energy(self.ur1, self.uru, self.ut1, self.utu)
        spheres = (self.r_sphere, self.t_sphere)
        detected = [0, 0]
        weight = 1
        passes = 0
        start = iad.PortType.SAMPLE

        if random.random() < self.f_r:  # hits wall of reflection sphere first
            weight = self.r_sphere.r_wall
            if not self.r_sphere.baffle:
                start = iad.PortType.WALL
        else:
            x = random.random()
            if x >= self.ur1 + self.ut1:  # absorbed by sample
                weight = 0
            elif x >= self.ur1:  # transmitted through sample
                passes = 1

        while weight > 0:
            side = passes % 2
            self.current = spheres[side]
            self.current.sample.uru = self.uru
            found, weight, _ = self.current.do_one_photon(weight=weight, double=True, start=start)
            detected[side] += found
            start = iad.PortType.SAMPLE

            # only photons that were not reflected get here, so 1-uru of them are left
            if weight > 0:
                if random.random() * (1 - self.uru) < self.utu:
                    passes += 1
                else:
                    weight = 0

        if return_passes:
            return detected[0], detected[1], passes
        return detected[0], detected[1]

    def _follow_photons(self, N, rng, sample, uru_t=None):
        """Follow N photons at once.

        The rules are the same as in `do_one_photon()`.  Where light lands is found from
        the position of the ports and not from their areas.

        Args:
            N: number of photons
            rng: numpy random number generator
            sample: tuple of (ur1, uru, ut1, utu)
            uru_t: diffuse reflectance of the face seen by the transmission sphere

        Returns:
            array (2, N) of light absorbed by the detectors in the reflection and transmission spheres
        """
        ur1, uru, ut1, utu = sample
        reflect = (uru, uru if uru_t is None else uru_t)
        self._check_energy(ur1, max(reflect), ut1, utu)
        SAMPLE, DETECTOR, THIRD, WALL = range(4)
        spheres = (self.r_sphere, self.t_sphere)

        x = rng.random(N)
        side = np.where(x < ur1, 0, 1)
        weight = np.where(x < ur1 + ut1, 1.0, 0.0)
        last = np.full(N, SAMPLE)

        wall_first = rng.random(N) < self.f_r
        side[wall_first] = 0
        weight[wall_first] = self.r_sphere.r_wall
        if not self.r_sphere.baffle:
            last[wall_first] = WALL

        detected = np.zeros((2, N))
        active = np.flatnonzero(weight > 0)
        while len(active) > 0:
            for i, sphere in enumerate(spheres):
                ids = active[side[active] == i]
                n = len(ids)

                # random points on the sphere
                z = 2 * rng.random(n) - 1
                phi = 2 * np.pi * rng.random(n)
                rho = np.sqrt(1 - z**2)
                points = np.stack([rho * np.cos(phi), rho * np.sin(phi), z]) * sphere.d / 2

                where = np.full(n, WALL)
                for kind, port in ((THIRD, sphere.third), (SAMPLE, sphere.sample), (DETECTOR, sphere.detector)):
                    center = np.array([[port.x], [port.y], [port.z]])
                    where[np.sum((points - center) ** 2, axis=0) < port.chord2] = kind

                # light leaving a flat surface cannot land on it, so try again next time
                flat = where <= DETECTOR
                keep = ~(flat & (where == last[ids]))
                if sphere.baffle:
                    where[flat & keep & (last[ids] <= DETECTOR)] = WALL
                ids, where = ids[keep], where[keep]

                w = weight[ids]
                found = where == DETECTOR
                detected[i, ids[found]] += w[found] * (1 - sphere.detector.uru)
                w *= np.array([1, sphere.detector.uru, sphere.third.uru, sphere.r_wall])[where]

                x = rng.random(len(ids))
                through = where == SAMPLE
                through &= x >= reflect[i]
                w[through & (x >= reflect[i] + utu)] = 0
                weight[ids] = w
                last[ids] = where
                side[ids[through]] = -1 - i  # move after both spheres are done

            side = np.where(side < 0, 2 + side, side)

            low = active[(weight[active] > 0) & (weight[active] < 1e-3)]
            weight[low] *= np.where(rng.random(len(low)) < 0.1, 10, 0)
            active = active[weight[active] > 0]

        return detected

    def _photon_averages(self, N, rng, sample, uru_t=None):
        """Return average light detected in both spheres and its standard error."""
        most = 100000
        total = np.zeros(2)
        squares = np.zeros(2)
        for start in range(0, N, most):
            detected = self._follow_photons(min(most, N - start), rng, sample, uru_t)
            total += detected.sum(axis=1)
            squares += (detected**2).sum(axis=1)
        average = total / N
        return average, np.sqrt((squares / N - average**2) / max(N - 1, 1))

    def do_N_photons(self, N, seed=None):
        """Do a Monte Carlo simulation with N photons and compare with the equations.

        Args:
            N: number of photons
            seed: use the same seed to get the same photons again

        Returns:
            (r_average, r_stderr, t_average, t_stderr) for the fraction of the light absorbed
            by the detector in the reflection sphere and in the transmission sphere.
        """
        sample = (self.ur1, self.uru, self.ut1, self.utu)
        ave, err = self._photon_averages(N, np.random.default_rng(seed), sample)
        r_calc = self.two_sphere_r(*sample) * (1 - self.r_sphere.detector.uru)
        t_calc = self.two_sphere_t(*sample) * (1 - self.t_sphere.detector.uru)

        print("r_average detected   = %.5f ± %.5f" % (ave[0], err[0]))
        print("r_calculated         = %.5f" % r_calc)
        print("t_average detected   = %.5f ± %.5f" % (ave[1], err[1]))
        print("t_calculated         = %.5f" % t_calc)

        return ave[0], err[0], ave[1], err[1]

    def photon_measured_rt(self, N, seed=None, uru_t=None):
        """Simulate the measurements needed for `M_R` and `M_T`.

        This follows N photons for each of the sample, the reflectance standard, and the
        empty port.  The result can be compared with `measured_rt()`.

        Args:
            N: number of photons in each measurement
            seed: use the same seed to get the same photons again
            uru_t: diffuse reflectance of the face seen by the transmission sphere

        Returns:
            (M_R, M_R stderr, M_T, M_T stderr)
        """
        rng = np.random.default_rng(seed)
        r_std = self.r_sphere.r_std
        light, light_err = self._photon_averages(N, rng, (self.ur1, self.uru, self.ut1, self.utu), uru_t)
        dark, dark_err = self._photon_averages(N, rng, (0, 0, 0, 0))
        std, std_err = self._photon_averages(N, rng, (r_std, r_std, 0, 0))
        empty, empty_err = self._photon_averages(N, rng, (0, 0, 1, 1))

        full = np.array([std[0], empty[1]]) - dark
        full_err = np.array([std_err[0], empty_err[1]])
        ratio = (light - dark) / full
        err = np.sqrt(light_err**2 + (ratio * full_err) ** 2 + ((1 - ratio) * dark_err) ** 2) / full
        return r_std * ratio[0], r_std * err[0], ratio[1], err[1]

    @staticmethod
    def _safe_inverse(x):
        """Return 1/x with infinities for zero denominators."""
        x = np.asarray(x, dtype=float)
        result = np.where(x == 0, np.inf, 1.0 / x)
        if np.ndim(result) == 0:
            return float(result)
        return result

    def _sphere(self, sphere):
        """Return the reflection or transmission sphere."""
        if sphere == self.REFLECTION_SPHERE:
            return self.r_sphere
        if sphere == self.TRANSMISSION_SPHERE:
            return self.t_sphere
        raise ValueError(f"Unknown sphere selector: {sphere}")

    def gain_single(self, sphere, uru_sample, uru_third):
        """Single-sphere gain from CWEB `Gain()`."""
        gain = self._sphere(sphere).gain(uru_sample, uru_third)
        return float(gain) if np.ndim(gain) == 0 else gain

    def first_bounce(self, sphere, uru_sample):
        """Fraction of the light leaving the sample that starts multiple reflections."""
        return self._sphere(sphere).first_bounce(uru_sample)

    def _coupling(self, uru, tdiffuse, uru_t=None):
        """Return both single-sphere gains and the feedback from passing through both spheres.

        The feedback is 1/(1 - K K' UTU^2) where K is `Sphere.sample_to_sample()`, the
        fraction of the light leaving the sample that comes back to it.  The prime marks
        the transmission sphere.  The third port is open in both spheres.
        """
        if uru_t is None:
            uru_t = uru
        g = self.gain_single(self.REFLECTION_SPHERE, uru, 0.0)
        gp = self.gain_single(self.TRANSMISSION_SPHERE, uru_t, 0.0)
        coupling = self.r_sphere.sample_to_sample(uru) * tdiffuse
        coupling = coupling * self.t_sphere.sample_to_sample(uru_t) * tdiffuse
        return g, gp, self._safe_inverse(1.0 - coupling)

    def gain_11(self, uru, tdiffuse, uru_t=None):
        """Gain for light starting and ending in the reflection sphere (`Gain_11`).

        G11 = G / (1 - K K' UTU^2)

        `uru` is the diffuse reflectance of the face seen by the reflection sphere.
        `uru_t` is the one seen by the transmission sphere, and is the same if omitted.
        """
        g, _, feedback = self._coupling(uru, tdiffuse, uru_t)
        return g * feedback

    def gain_22(self, uru, tdiffuse, uru_t=None):
        """Gain for light starting and ending in the transmission sphere (`Gain_22`).

        G22 = G' / (1 - K K' UTU^2)
        """
        _, gp, feedback = self._coupling(uru, tdiffuse, uru_t)
        return gp * feedback

    def gain(self, uru=None, utu=None):
        """
        Return `(Gain_11, Gain_22)` for the current sample diffuse properties.

        This preserves the historical `DoubleSphere.gain()` API while using
        the exact CWEB algebra.
        """
        if uru is None:
            uru = self.uru
        if utu is None:
            utu = self.utu
        return self.gain_11(uru, utu), self.gain_22(uru, utu)

    def two_sphere_r(self, ur1, uru, ut1, utu, uru_t=None):
        """Power on the detector in the reflection sphere (`Two_Sphere_R()` in CWEB).

        This is for unit incident power and must be multiplied by (1-r_detector) to get the
        detected power.  A fraction f of the light hits the wall of the reflection sphere first.

            R = a_d r_first G11 [(1-f) UR1 + K' UTU {(1-f) UT1 + UTU H f r_w}] + a_d r_wall G f r_w

        where r_first is `Sphere.first_bounce()`, r_wall is `Sphere.first_bounce_from_wall()`,
        H is `Sphere.wall_to_sample()`, and K is `Sphere.sample_to_sample()`.  The prime marks
        the transmission sphere.  With baffles in both spheres, H=K and r_first=r_wall.
        """
        if uru_t is None:
            uru_t = uru
        wall = self.f_r * self.r_sphere.r_wall
        # light that enters the transmission sphere and comes back through the sample
        returns = (1 - self.f_r) * ut1 + utu * self.r_sphere.wall_to_sample(uru) * wall
        returns = returns * self.t_sphere.sample_to_sample(uru_t) * utu
        x = self.gain_11(uru, utu, uru_t) * self.r_sphere.first_bounce(uru) * ((1 - self.f_r) * ur1 + returns)
        x = x + self.gain_single(self.REFLECTION_SPHERE, uru, 0) * self.r_sphere.first_bounce_from_wall() * wall
        return self.r_sphere.detector.a * x

    def two_sphere_t(self, ur1, uru, ut1, utu, uru_t=None):
        """Power on the detector in the transmission sphere (`Two_Sphere_T()` in CWEB).

        The symbols are the same as in `two_sphere_r()`

            T = a_d' r_first' G22 [(1-f) UT1 + UTU {H f r_w + K (1-f) UR1}]
        """
        if uru_t is None:
            uru_t = uru
        x = self.r_sphere.sample_to_sample(uru) * (1 - self.f_r) * ur1
        x = x + self.r_sphere.wall_to_sample(uru) * self.f_r * self.r_sphere.r_wall
        x = (1 - self.f_r) * ut1 + utu * x
        return self.t_sphere.detector.a * self.t_sphere.first_bounce(uru_t) * self.gain_22(uru, utu, uru_t) * x

    def measured_rt(self, ur1, uru, ut1, utu, uru_t=None):
        """
        Two-sphere normalization for measured `M_R` and `M_T`, as in CWEB.

            M_R = r_std [R(UR1,URU,UT1,UTU) - R(0,0,0,0)] / [R(r_std,r_std,0,0) - R(0,0,0,0)]
            M_T = [T(UR1,URU,UT1,UTU) - T(0,0,0,0)] / [T(0,0,1,1) - T(0,0,0,0)]

        Inputs must already include any unscattered/lost-light corrections.  All the light
        leaving the sample is treated as diffuse, even when the sample port is empty.  This
        matches `Sphere.MT()` only when the transmission sphere has a baffle and its third
        port is closed.
        """
        r_0 = self.two_sphere_r(0.0, 0.0, 0.0, 0.0)
        t_0 = self.two_sphere_t(0.0, 0.0, 0.0, 0.0)

        m_r = self.r_sphere.r_std * (self.two_sphere_r(ur1, uru, ut1, utu, uru_t) - r_0)
        m_r *= self._safe_inverse(self.two_sphere_r(self.r_sphere.r_std, self.r_sphere.r_std, 0.0, 0.0) - r_0)

        m_t = self.two_sphere_t(ur1, uru, ut1, utu, uru_t) - t_0
        m_t *= self._safe_inverse(self.two_sphere_t(0.0, 0.0, 1.0, 1.0) - t_0)

        return m_r, m_t

    def MR(self, ur1, uru, ut1, utu):
        """Convenience wrapper for the two-sphere measured reflection."""
        m_r, _ = self.measured_rt(ur1, uru, ut1, utu)
        return m_r

    def MT(self, ur1, uru, ut1, utu):
        """Convenience wrapper for the two-sphere measured transmission."""
        _, m_t = self.measured_rt(ur1, uru, ut1, utu)
        return m_t
