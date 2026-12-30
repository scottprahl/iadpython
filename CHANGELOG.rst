Changelog for ``iadpython`` package
===================================

0.7.0 (2026-12-25)
------------------
* the wall of a sample port can have a thickness, as in ``iad``.  Use ``-y``, ``-Y``, and ``-K``, columns with the same letters, or ``wall_length_r``, ``wall_length_t``, and ``wall_reflectance`` of an ``Experiment``.  Nothing changes without them
* ``found`` is an array when ``invert_rt()`` is given arrays, so that rows without a match can be recognized
* ``invert_rt()`` always uses ``default_mua``, ``default_mus``, and ``default_musp``.  They were ignored unless ``scale_constraints()`` was called first
* add ``-U 0.01`` to ``iadp`` and ``estimate_errors(0.01)`` to ``Experiment``, which show the errors in ``mu_a``, ``mu_s'``, and ``g`` when ``M_R`` and ``M_T`` may each be wrong by 0.01.  Lost light is included
* add a notebook that shows how to find optical properties from measurements
* add a notebook that shows how to analyze a data file
* add a notebook that shows how to use known values, and what happens when they are wrong
* add a notebook that shows how measurement errors change the optical properties
* find the scattering between angles with matrix products. One sample is 10 times faster with 32 quadrature points, and so are searches for ``g``
* rewrite the notebook that compares the speed of C and Python so that it can be understood without knowing how to read profiler output
* add a notebook about glass slides and light that is not perpendicular to the sample
* add a notebook that explains lost light and how it is corrected
* add a notebook about measuring with two spheres at once
* correct the grammar, punctuation, and wrong statements in the docstrings, comments, and notebooks, and make the examples in the docstrings work
* every notebook uses data that comes with ``iadpython``, and can be started from any folder. Two of them needed private files
* shorten the titles of the notebooks and put them in a better order in the documentation
* remove three notebooks: a copy of another one, a prototype of the adaptive grid, and an experiment with ``mc_lost`` that was abandoned
* add a notebook about port walls, which shows that they matter most for samples that absorb little
* port walls need a version of ``mc_lost`` with the ``-c`` option
* ``iadc`` has port walls, and needs a ``libiad`` that has them too
* ``iadc`` uses the diffuse light lost by the transmission sphere, instead of using that of the reflection sphere for both
* fix light incident at an angle (``-i``), which never worked.  The angle replaced the index of refraction and the sample was ignored, so ``iadp -i 40`` did not finish
* the ``i`` column in a data file is the angle of incidence, as in ``iad``.  It was used as the number of quadrature points
* choose the search the same way as ``iad`` for every combination of measurements and known values.  Known values are never changed, and a fit is successful only when every measurement and known value matches
* only ``M_R`` with a known ``a``, ``mu_a``, ``mu_s``, or ``mu_s'`` uses the real thickness of the sample.  Use ``m_t=0`` or ``-t 0`` if nothing is transmitted
* ``-j`` and ``default_bsp`` keep ``mu_s'`` constant while ``g`` changes
* when more is known than needed, make the errors in ``M_R`` and ``M_T`` as small as possible together.  Lost light is included even if the first fit fails
* ``iadp`` stops when known values contradict each other, and marks such a row in a data file ``C``.  A row is marked ``N`` when too little is known
* ``a``, ``b``, and ``g`` are ``nan`` when known values contradict each other or too little is known
* the ``F`` column in a data file is ``mu_s`` and the ``M`` column is the limit on lost-light iterations, like ``-M``.  ``M`` was used as ``mu_s``
* add ``f``, ``q``, ``j``, and ``H`` columns, and fix the ``e`` column, which was ignored
* a value in a column has the same limits as the option with the same letter
* fix ``A`` and ``F`` columns with a ``d`` column.  The thickness from the header was used unless ``d`` came first
* ``-w`` is used for both ``M_R`` and ``M_T`` when one sphere is used at a time, unless ``-W`` is given
* ``-R`` changes only the standard for ``M_R``, and ``-T`` only the one for ``M_T``, like the ``R`` and ``T`` columns
* a slide with no thickness (``-D 0`` or a ``D`` column) does not reflect light, as in ``iad``
* ``iadp`` marks a row ``?`` when a sphere is impossible, as in ``iad``.  A port that was 20% or more of the area of its sphere was accepted, and one bad wall or standard reflectance in a column stopped the entire file
* ``iadp`` warns when ``-M`` stops the lost-light calculation while the lost light is still changing.  Such rows are still marked ``*``
* fix rows that were marked ``+`` although they matched, because ``-M`` was reached just after going back to an earlier fit
* a row that is refused has the same mark when debugging (``-x``)
* ``iadp`` refuses light at exactly 90 degrees (``-i 90`` or an ``i`` column), as ``iad`` does. The results were impossible
* say which line of a data file has a missing value, an extra value, or something that is not a number
* add ``make parity`` to compare ``iadp`` and ``iadc`` with ``iad`` on the same measurements
* add ``iadc.invert_rt()``, which inverts an ``iadpython.Experiment`` with the C library and gives the same results as ``iad``, including lost light
* remove ``iadc.Experiment`` and its helper classes, which had no known values, angles, or baffles.  Use ``iadc.invert_rt()`` with an ``iadpython.Experiment``
* ``iadc.rt_inverse()`` returns error 40 when no sample matches the measurements.  It used to return the closest sample as though it were an answer
* fix ``iadc`` for measurements that cannot be matched.  The absolute error was made as small as possible, and not the relative error as in ``iad`` and ``iadp``
* fix searches for ``a`` and ``g`` that stopped at ``g=-1``.  The adaptive grid is now finer near the measurements, as in ``iad``
* unscattered light includes every reflection inside the sample and absorption by the slides, and is right for oblique light without slides
* ``iadp -G`` works without ``-N`` by using the slides in the file, and a slide that is removed no longer absorbs light
* fix slides with a smaller index of refraction than the sample.  Light that could not enter the slide was reflected twice, which made ``mu_a`` too large (0.057 instead of 0.038 per mm in one data file)
* lost light comes from the same calculation as ``iad``, so both programs now find the same properties.  This matters when the sample ports differ, a slide is only on one side, slides absorb, the beam is oblique, or the sample is flipped
* lost light is found more accurately, because all of the losses must settle and not only the direct ones
* ``iadp`` marks a row ``L`` when lost light puts it out of reach and ``m`` when the correction fails
* turning over a sample with different slides (``-G n`` and ``-G f``) changes the transmission slightly, as in ``iad``
* two-sphere ``M_R`` and ``M_T`` are no longer ``nan`` when a detector has no area
* ``iadp`` accepts negative values like ``-p -300`` and ``-g -0.2``, and ``-p -300`` limits the time
* fix one-sphere ``M_R`` with a baffle, which left the first bounce out of the standard and the open port
* one-sphere ``M_T`` reads 1 when the sample port is empty, as in the ``iad`` manual and for two spheres
* fix two-sphere ``M_R`` and ``M_T``, which left out the wall bounce of light passing between spheres
* two-sphere ``M_R`` and ``M_T`` treat unscattered light as one-sphere measurements do, which matters most for an open exit port
* ``iadp`` warns when ``-C 0`` is used but the exit port is closed or is narrower than the beam
* ``iadp`` allows a beam wider than an exit port that holds the standard (``-C 1``), and warns that the standard is assumed to reflect all of it
* reject a wall or standard reflectance above 1 anywhere in a column
* ``iadp`` refuses ``-w`` and ``-W`` with either ``-1`` or ``-2``, as ``iad`` does
* notebook drawings and the unscattered light notebook work in JupyterLite
* a fit must be within about 0.1% of the measurements to be called successful, not 1%.  Use ``-e 0.0001`` for the old limit
* ``-e`` no longer changes how well lost light must settle
* fix lost light without slides.  A 1 mm air gap was left on each side of the sample, which made ``mu_a`` about 10% too small
* ``iadp`` reports ``!`` when ``M_R + M_T > 1`` without a sphere, as ``iad`` does
* ``iadp`` and ``iad`` test ``M_R``, ``M_T``, and ``M_U`` in the same way and in the same order.  A row that is refused has only zeros for results
* a measurement that is ``nan`` is refused on the command line and marked ``?`` in a data file
* mark ``M_T`` ``T`` and ``M_U`` ``U`` when they are more than a clear sample transmits.  ``M_U`` is also marked when ``M_T`` is zero
* with spheres, ``M_R`` can be as large as the reading for a perfectly white sample, about 1.05 for an 80% standard.  The limit was 1
* mark a row ``!`` when ``M_R + M_U > 1`` and ``M_T`` was not measured
* a clear or white sample is no longer refused because its measurements were rounded
* ``iadp`` shows zeros for impossible measurements on the command line, as it does for files
* add a notebook with drawings of every way to collect or lose unscattered light (``-c`` and ``-C``)
* fix ``M_T``, and ``M_R`` for two spheres, when a sphere with a baffle has the standard in its third port. The gain counted too much of the light reflected by the standard. The change is 0.01% or less
* fix ``M_R`` and ``M_T`` for spheres without a baffle, which let light leaving the flat sample fall back on it
* use the curved area of each sphere port instead of the flat area of its opening (matters for large ports)
* fix port areas after changing the diameter of a sphere
* fix photon simulations after changing a port diameter, which made the port much too small
* fix two-sphere photon simulations, which let too little light through the sample and lost some detected light
* follow many photons at once in ``DoubleSphere.do_N_photons()``, and add ``DoubleSphere.photon_measured_rt()``
* fix searches that stopped at zero absorption for measurements that can be matched exactly
* fix searches for ``g`` with ``a``, ``b``, ``mu_a``, or ``mu_s`` that stopped at ``g=1`` or ``g=-1``.  When nothing matches, every ``g`` is tried in turn, as in ``iad``
* when two samples match exactly, the one that scatters backward less is usually chosen
* fix rows marked ``U`` when ``M_U`` was rounded up, when a sphere is used, or when ``-C`` leaves unscattered light out of ``M_T``
* fix searches for one unknown value (``a``, ``b``, ``g``, ``mu_a``, or ``mu_s``).  Many failed for thick samples because they jumped over the answer.  They now look over the whole range first, as in ``iad``
* fix ``w`` columns in ``.rxt`` files, which set only the reflection sphere wall when there was no ``W`` column
* ``iadp`` marks a row that is out of range (``r``, ``R``, ``t``, ``T``) or has impossible ports (``P``) and continues
* fix ``n`` and ``N`` columns in ``.rxt`` files, which were ignored instead of setting the sample and slide indices
* fix ``radau`` and ``lobatto`` quadrature, which gave wrong results or errors above about 30 points (thanks to nestor98)
* allow ``Sample.n`` to be an array
* ``iadp -1`` describes both spheres unless ``-2`` is also given, and spheres have baffles by default, as in ``iad``
* ``iadp -z`` shows the transmission sphere only when there are two spheres
* split the Monte Carlo photons between collimated and diffuse light, as in ``iad``
* skip the diffuse Monte Carlo run when the measurement method does not need it
* use new random numbers in each Monte Carlo iteration, but the same ones every time an inversion is repeated
* replace ``iadplus`` and ``iadsum`` with the versions from ``iad``, which also make PDF and HTML reports
* ``iadplus`` makes a PDF unless ``--notebook`` or ``--html`` is given, and takes ``iadp`` options directly instead of in ``--options``
* ``iadc`` needs version 4 of ``libiad``, and raises ``ImportError`` instead of exiting when it is missing
* look for ``mc_lost`` and ``libiad`` in the ``iad`` repository next to this one, or in ``IAD_REPO``
* use ``mc_lost`` and ``libiad`` from the ``iadpython-clib`` package if it is installed.  ``make clib`` in ``iad`` creates it
* ``iadc`` refuses a ``libiad`` with different structures, which could give wrong answers
* fix ``iadplus`` and ``iadsum`` after a plain install, by adding ``nbformat`` as a dependency
* add ``agrid``, ``double``, ``mc_lost``, ``port``, ``rxt``, and ``txt`` to the API documentation
* use underscores instead of hyphens in the names of all notebooks, images, and test files
* explain every notebook more fully, with comments in the code, and fix wrong statements, labels, and formulas in them. Link them to each other, and remove folder names from the output
* align build, packaging, CI, and docs infrastructure with miepython patterns
* move JupyterLite configuration into package-managed location
* integrate adaptive AGrid warm starts for inverse-search acceleration
* align ``iadcommand`` behavior more closely with legacy ``iad`` CLI
* improve wavelength handling to match legacy ``iad`` behavior
* add and expand round-trip coverage (including one-sphere workflows)
* increase minimum supported Python version to 3.11
* improve linting quality and add/expand pylint checks
* port two-sphere integrating-sphere gain and normalization equations from CWEB/C into ``DoubleSphere``
* wire two-sphere forward measurement path into ``Experiment.measured_rt()`` for ``num_spheres == 2``
* fix ``DoubleSphere.do_one_photon()`` return contract to return two values by default
* expand two-sphere tests to cover CWEB-equation parity, normalization anchors, and experiment wiring
* ``iadp`` explains the marks at the end of the rows when a file has errors, as in ``iad``.  Use ``-V 1`` to leave this out
* ``iadp`` refuses ``-S 1`` or ``-S 2`` without a description of the sphere.  The answer used to be marked ``*`` although nothing was corrected for the sphere
* fix ``start.unscattered``, which always failed, and ``hg_elliptic``, which was 2 to 8% wrong.  Neither is used to find optical properties
* fix ``specular_rt`` for light that travels along the surface of the sample
* ``AGrid.square_grid`` and ``AGrid.plot`` do not change the sample
* ``iadplus`` accepts the options for port walls (``-y``, ``-Y``, and ``-K``)
* ``iadplus`` and ``iadsum`` use the ``d`` column for the thickness of the sample, and not a ``D`` column before it
* the links in a report are never to the repository that has the measurements
* ``iadplus`` repeats the analysis when the measurements have changed.  It used to show the old results beside the new measurements
* ``iadplus`` refuses files that would overwrite each other's reports
* ``iadplus`` and ``iadsum`` find the thickness when a comment has the letter ``d``, when column labels are run together, and when ``-l`` leaves out rows
* ``iadplus`` graphs only what was measured when there is just one measurement
* ``iadplus`` and ``iadsum`` label wavelengths below 300nm correctly
* ``iadplus`` works with a negative ``-g``, with ``--dir .``, and with files that have Greek letters or are not UTF-8
* ``iadplus`` returns an error code when it cannot make a report, and refuses ``-o`` and ``-v``
* ``iadsum`` leaves out quantities that were not measured, and accepts report names with Greek letters
* ``iadplus --error 0.01`` adds error bars, which show how much ``mu_a``, ``mu_s'``, and ``g`` change when M_R and M_T are each off by 0.01
* HTML reports show formulas instead of LaTeX
* reports by ``iadplus`` start with how many rows were fitted, and what to check for the others
* ``iadplus`` writes all results to a ``.csv`` file, including the scattering coefficient, albedo, and optical thickness
* ``iadplus`` repeats the analysis when another version of ``iad`` or ``iadp`` is installed
* HTML reports by ``iadplus`` are a single file that includes the graphs
* long lines fit on the page in PDF reports, and graphs of constant values do not show rounding errors
* ``read_rxt`` and ``iadp`` read files that are not UTF-8, as ``iad`` does
* fix searches that vary ``g`` when the answer is exactly one of the anisotropies tried first.  Sometimes a sample that scatters backward was returned instead
* test every line and branch of the Python code
* GitHub tests take minutes instead of an hour, because ``numpy`` uses one thread for each test and the slow tests are only run locally or when the workflow is started by hand

0.6.0 (never released)
----------------------
* fully support single integrating spheres
* add command-line support
* add Monte Carlo sphere simulations
* add Port class for Sphere class
* change entrance port to empty port
* improve ``sphere-single.ipynb``
* add ``sphere-random.ipynb``
* improve single sphere testing
* add port testing
* add notebook on measurements
* rearrange documentation


0.5.3 (2023-09-19)
------------------
* add github actions
* add citation with zenodo DOI
* add copyright to docs
* add conda support
* improve badges
* add github auto testing
* lint files
* start fixing math in docstrings
* remove tox

0.5.2 (2023-02-04)
------------------
* fix search, one-sphere round-trips now
* fix packaging
* fix html generation
* linting

0.5.1 (2022-03-14)
------------------
* inverse calculation works for 0 spheres
* much more testing
* basic multiple layers support
* single location for version number
* revert to ``sphinx_rtd_theme``

0.4.0 (2021-08-10)
------------------
* forward adding-doubling calculation is pure python now
* create pure python packages
* include wheel file
* package as python3 only
* use ``sphinx_book_theme`` for docs

0.3.0 (2020-05-14)
------------------
* improve packaging
* improve documentation with Sphinx
* use tox
* add better diagnostics for finding libiad library

0.2.5 (2018-06-26)
------------------
* add doc files to distribution
* promise only python 3 and non-zip
* improve long description

0.2.4 (2018-01-16)
------------------
* fix bugs found by C Regan

0.2.3 (2017-09-01)
------------------
* fix ``__init__.py`` so "import iadpython" works

0.2.2 (2017-09-01)
------------------
* necessary because ``setup.py`` version did not get updated

0.2.1 (2017-09-01)
------------------
* remove ctypes as a requirement

0.2.0 (2017-09-01)
------------------
* initial checkin
* Convert to markdown format
* update to correct contents
* add ctypes as dependancy, fix test path
* update my notes on how to cut a release
