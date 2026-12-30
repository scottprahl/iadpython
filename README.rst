.. |test-badge| image:: https://github.com/scottprahl/iadpython/actions/workflows/test.yaml/badge.svg
   :target: https://github.com/scottprahl/iadpython/actions/workflows/test.yaml
   :alt: Testing

.. |coverage-badge| image:: https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/scottprahl/iadpython/main/.github/coverage.json
   :target: https://github.com/scottprahl/iadpython/blob/main/.github/coverage.json
   :alt: Coverage

.. |pypi-badge| image:: https://img.shields.io/pypi/v/iadpython?color=4c1
   :target: https://pypi.org/project/iadpython/
   :alt: PyPI

.. |pyversions-badge| image:: https://img.shields.io/pypi/pyversions/iadpython?color=4c1
   :target: https://pypi.org/project/iadpython/
   :alt: Python versions

.. |conda-badge| image:: https://img.shields.io/conda/vn/conda-forge/iadpython?label=conda&color=4c1
   :target: https://github.com/conda-forge/iadpython-feedstock
   :alt: Conda

.. |downloads-badge| image:: https://img.shields.io/pypi/dm/iadpython?color=4c1
   :target: https://pypi.org/project/iadpython/
   :alt: Downloads

.. |license-badge| image:: https://img.shields.io/github/license/scottprahl/iadpython?color=4c1
   :target: https://github.com/scottprahl/iadpython/blob/main/LICENSE.txt
   :alt: License

.. |readthedocs-badge| image:: https://readthedocs.org/projects/iadpython/badge
   :target: https://iadpython.readthedocs.io
   :alt: Docs

.. |doi-badge| image:: https://img.shields.io/badge/DOI-10.5281%2Fzenodo.8361414-4c1
   :target: https://doi.org/10.5281/zenodo.8361414
   :alt: DOI

.. |lite-badge| image:: https://img.shields.io/badge/try-JupyterLite-4c1.svg
   :target: https://scottprahl.github.io/iadpython/
   :alt: Try JupyterLite


iadpython
=========

=================  =====================================================================
**Testing**        |test-badge| |coverage-badge|
**Package**        |pypi-badge| |conda-badge| |pyversions-badge| |downloads-badge|
**Documentation**  |readthedocs-badge| |doi-badge| |license-badge|
**Explore**        |lite-badge|
=================  =====================================================================

Forward and inverse radiative transport using adding-doubling
-------------------------------------------------------------

``iadpython`` calculates multiple light scattering (radiative transport) in layered
materials with van de Hulst's adding-doubling technique.

- Forward calculations find the light reflected and transmitted by a sample with known
  optical properties.
- Inverse calculations find the absorption and scattering coefficients from measurements
  of total reflection and transmission.

Reflection at the boundaries of the sample and any glass slides is included, and so are
the effects of making the measurements with one or two integrating spheres.

.. image:: https://raw.githubusercontent.com/scottprahl/iadpython/main/docs/images/forward.svg
   :alt: reflection and transmission as absorption increases

Installation
------------

Use ``pip``::

    pip install iadpython

or ``conda``::

    conda install -c conda-forge iadpython

or run the notebooks in a browser, without installing anything:

|lite-badge|

Forward calculation
-------------------

.. code-block:: python

    import iadpython as iad

    mu_s = 10   # scattering coefficient [1/mm]
    mu_a = 0.1  # absorption coefficient [1/mm]
    g = 0.9     # scattering anisotropy
    d = 1       # thickness [mm]

    a = mu_s / (mu_a + mu_s)
    b = (mu_a + mu_s) * d

    # air / glass / sample / glass / air
    s = iad.Sample(a=a, b=b, g=g, n=1.4, n_above=1.5, n_below=1.5)
    ur1, ut1, uru, utu = s.rt()

    print("Collimated light incident perpendicular to sample")
    print("  total reflection = %.5f" % ur1)
    print("  total transmission = %.5f" % ut1)

    print("Diffuse light incident on sample")
    print("  total reflection = %.5f" % uru)
    print("  total transmission = %.5f" % utu)

Output::

    Collimated light incident perpendicular to sample
      total reflection = 0.27037
      total transmission = 0.45489
    Diffuse light incident on sample
      total reflection = 0.31290
      total transmission = 0.40551

Inverse calculation
-------------------

.. code-block:: python

    import iadpython as iad

    s = iad.Sample(d=1, n=1.4, n_above=1.5, n_below=1.5)
    exp = iad.Experiment(r=0.2, t=0.4, sample=s, default_g=0.9)
    a, b, g = exp.invert_rt()

    print("absorption coefficient = %.3f /mm" % ((1 - a) * b / s.d))
    print("scattering coefficient = %.3f /mm" % (a * b / s.d))

Output::

    absorption coefficient = 0.182 /mm
    scattering coefficient = 8.792 /mm

Command line
------------

``iadp`` analyzes a file of measurements, ``iadplus`` also makes a report with plots of the
results, and ``iadsum`` summarizes the reports in a directory::

    iadp -M 0 sample.rxt
    iadplus --html -M 0 sample.rxt
    iadsum .

The report can be a web page (``--html``), a Jupyter notebook (``--notebook``), or a PDF, which
is the default and needs ``pdflatex``.  With ``--error 0.01`` its graphs have error bars that show
how much the results change when M_R and M_T are each off by 0.01.  ``iadp -U 0.01`` adds these
errors to its output.

Light can be lost from the edges of a sample instead of entering an integrating sphere.
Correcting for this uses the Monte Carlo program ``mc_lost``, which is part of the
`C version <https://github.com/scottprahl/iad>`_ and has to be compiled separately.
``make install`` there puts it on your ``PATH``.
Without it, use ``-M 0`` to leave out this correction.

Documentation
-------------

See https://iadpython.readthedocs.io

Citation
--------

If you use ``iadpython`` in academic or technical work, please cite:

Prahl, S. (2026). *iadpython: a python module implementation of adding-doubling* (Version 0.7.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.8361414

BibTeX
~~~~~~

.. code-block:: bibtex

   @software{iadpython_prahl_2026,
     author    = {Scott Prahl},
     title     = {iadpython: a python module implementation of adding-doubling},
     year      = {2026},
     version   = {0.7.0},
     doi       = {10.5281/zenodo.8361414},
     url       = {https://github.com/scottprahl/iadpython},
     publisher = {Zenodo}
   }

Citing an earlier version
~~~~~~~~~~~~~~~~~~~~~~~~~

The DOI above always resolves to the newest release.  Zenodo also assigns a separate DOI
to each release.  To cite the version that you used:

1. Find your version with ``print(iadpython.__version__)``.
2. Open the `Zenodo record <https://doi.org/10.5281/zenodo.8361414>`_ and select that
   version from the list of versions.
3. In the citation above, replace the version, the year, and the DOI with those shown on
   that page.

License
-------

``iadpython`` is licensed under the terms of the MIT license.
