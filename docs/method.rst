Method
======

Grid
----

All calculations use directions times distance cells, with the observer at the
origin. Distances are in pc, and Rayleighs are used for intensity.

Emission
--------

With volume-averaged density :math:`n_e` and filling factor :math:`f`, clumps have
density :math:`n_e/f`. A cell of length :math:`\Delta r` emits

.. math::

   \Delta I = \frac{1}{4\pi}\, \epsilon(T_e, n_e/f)\, \frac{n_e}{f}\, n_\mathrm{ion}\, f\, \Delta r ,

where :math:`\epsilon` comes from PyNeb and
:math:`n_\mathrm{ion} = x_\mathrm{ion} (X/H)\, n_\mathrm{H}`. Hydrogen density follows
from :math:`n_e` after removing electrons from He\ :sup:`+`. Electrons from
He\ :sup:`++` and metals are neglected.

Dust
----

Gas and dust are uniform within a cell, so the observed contribution is exact:

.. math::

   \Delta I_\mathrm{obs} = \Delta I\; e^{-\tau_\mathrm{front}}\, \frac{1 - e^{-\Delta\tau}}{\Delta\tau} .

Map units are converted to :math:`A_V` with 2.742 (Bayestar19, :math:`R_V=3.1`), 3.32
(DECaPS :math:`E(B-V)`), and the ZGR23 curve at 5500 Å (Edenhofer). Each map has a
default extinction law; Edenhofer uses ZGR23, which starts at 3920 Å, so pass
another ``law`` for [O II] 3727. Cells outside a map count as transparent, a warning
is raised, and ``Result.unmapped_fraction`` reports how much emission is affected.

Scattering
----------

:func:`pyonized.scattering.scattered_light` follows photon packets through the dust with a
Henyey-Greenstein phase function and sums the light redirected to the observer.

Diagnostics
-----------

:func:`pyonized.diagnostics.geometry_bias` corrects the *observed* model maps the way an
observer would, with a foreground screen from the Balmer decrement, and
subtracts the true ratios. A foreground screen gives zero.

Inference
---------

The emission measure of each cell is the prior value times :math:`e^u`, with :math:`u` a
Gaussian process in distance and, optionally, on the sky. The data may be
integrated lines, spectra, or both. The result is a Gaussian approximation to
the posterior; the fit matches data to the mean emission
:math:`e^{u + \mathrm{var}/2}`, which removes the bias of the most-probable
solution. Temperature, ionization, dust, filling factor and velocity field are held
fixed, so their errors are **not** included in the quoted uncertainty.
