import unittest
import numpy as np
from scipy.constants import mu_0
from magmirror import CircularCoil, MagneticSystem, ELECTRON, initial_velocity, simulate


class TestMagneticModel(unittest.TestCase):
    def setUp(self):
        self.coil = CircularCoil(radius_m=0.1, current_a=5, turns=20)

    def test_axial_analytic(self):
        for z in [0., 0.01, 0.1, -0.23]:
            expected = mu_0*5*20*0.1**2/(2*(0.1**2+z**2)**1.5)
            B = self.coil.field(np.array([0., 0., z]))
            self.assertAlmostEqual(B[2], expected, delta=abs(expected)*1e-10)
            self.assertAlmostEqual(B[0], 0., delta=1e-15)

    def test_off_axis_symmetric(self):
        b1 = self.coil.field(np.array([0.02, 0, 0.04]))
        b2 = self.coil.field(np.array([-0.02, 0, 0.04]))
        np.testing.assert_allclose(b1[0], -b2[0], rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(b1[2], b2[2], rtol=1e-10)

    def test_orientation_and_superposition(self):
        coil_x = CircularCoil(0.1, 5., 20, normal=(1.,0.,0.))
        bx = coil_x.field([0.,0.,0.])
        self.assertAlmostEqual(bx[0], self.coil.field([0.,0.,0.])[2], places=12)
        self.assertAlmostEqual(bx[2], 0., places=12)
        pair = MagneticSystem((self.coil,self.coil))
        np.testing.assert_allclose(pair.field([0.01,0.,0.]), 2*self.coil.field([0.01,0.,0.]))

    def test_magnetic_field_conserves_energy(self):
        system = MagneticSystem((
            CircularCoil(.1,20.,100, center_m=(0,0,-.15)),
            CircularCoil(.1,20.,100, center_m=(0,0,.15))))
        p = np.array([.002,0,0])
        v = initial_velocity(ELECTRON, 10, 55, system.field(p))
        tr = simulate(system, ELECTRON, p, v, 0.35e-6, samples=350)
        self.assertEqual(tr.status,'completed')
        self.assertLess(tr.fractional_energy_drift, 1e-5)


if __name__ == '__main__':
    unittest.main()
