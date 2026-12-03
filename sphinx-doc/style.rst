Code style
==========

All code in HOOMD-blue follows a consistent style to ensure readability. We
provide configuration files for linters (specified below) so that developers can
automatically validate and format files.

These tools are configured for use with `prek`_ in
``prek.toml``. Checks will run on pull requests.
Run checks manually with::

    prek --all-files

.. _prek: https://prek.j178.dev/

Python
------

Python code in HOOMD-blue should follow `PEP8`_ with the formatting performed by
`ruff`_ (configuration in ``ruff.toml``). Code should pass all **ruff** checks
and be formatted by **ruff**.

.. _PEP8: https://www.python.org/dev/peps/pep-0008
.. _ruff: https://astral.sh/ruff

Tools
^^^^^

* Linter: `ruff`_

  * Configure the `ruff`_ language server in your editor to see violations in real time.

* Autoformatter: `ruff`_

  * Run: ``prek run --all-files`` to apply style changes to the whole
    repository.

Documentation
^^^^^^^^^^^^^

Python code should be documented with docstrings. List public classes and functions in the
module's ``__all__``: the ``prek`` hook ``sphinx-doc/generate-toctree.py`` generates the Sphinx
documentation index in ``sphinx-doc/hoomd/`` from ``__all__``. Docstrings should follow
`Google style`_ formatting for use in `Napoleon`_, with explicit Sphinx directives where necessary
to obtain the proper formatting in the final HTML output.

.. _Google Style: https://www.sphinx-doc.org/en/master/usage/extensions/example_google.html#example-google
.. _Napoleon: https://www.sphinx-doc.org/en/master/usage/extensions/napoleon.html

Simulation operations should unambiguously document what calculations they perform using formal
mathematical notation and use a consistent set of symbols and across the whole codebase.
HOOMD-blue documentation should follow standard physics and statistical mechanics notation with
consistent use of symbols detailed in `notation`.

When referencing classes, methods, and properties in documentation, use ``name`` to refer to names
in the local scope (class method or property, or classes in the same module). For classes outside
the module, use the fully qualified name (e.g. ``numpy.ndarray`` or
``hoomd.md.compute.ThermodynamicQuantities``).

Provide code examples for all classes, methods, properties, etc... as appropriate. To the best
extent possible, structure the example so that a majority of users can copy and paste the example
into their script and set parameters to values reasonable for a wide range of simulations.
Sybil (configured in ``hoomd/conftest.py``) tests the examples in all Python files as part of the
pytest suite. Document examples in this format so Sybil will parse them::

    .. rubric:: Example:

    .. code-block:: python

        obj = MyObject(parameters ...)
        ... more example code ...

C++/CUDA
--------

* Style is set by **clang-format**

  * Whitesmith's indentation style.
  * 100 character line width.
  * Indent only with spaces.
  * 4 spaces per indent level.
  * See :file:`.clang-format` for the full **clang-format** configuration.

* Naming conventions:

  * Namespaces: All lowercase ``somenamespace``
  * Class names: ``UpperCamelCase``
  * Methods: ``lowerCamelCase``
  * Member variables: ``m_`` prefix followed by lowercase with words
    separated by underscores ``m_member_variable``
  * Constants: all upper-case with words separated by underscores
    ``SOME_CONSTANT``
  * Functions: ``lowerCamelCase``

Tools
^^^^^

* Autoformatter: `clang-format <https://clang.llvm.org/docs/ClangFormat.html>`_.

Documentation
^^^^^^^^^^^^^

Documentation comments should be in Javadoc format and precede the item they document for
compatibility with many source code editors. Multi-line documentation comment blocks start with
``/**`` and single line ones start with
``///``.

.. code:: c++

    /** Describe a class
     *
     *  Note the second * above makes this a documentation comment. Some
     *  editors like to add the additional *'s on each line. These may be
     * omitted
    */
    class SomeClass
        {
        public:
            /// Single line doc comments should have three /'s
            Trigger() { }

            /** This is a brief description of a method

                This is a longer description.

                @param arg This is an argument.
                @returns This describes the return value
            */
            virtual bool method(int arg)
                {
                return false;
                }
        private:

            /// This is a member variable
            int m_var;
        };

See ``Trigger.h`` for a good example.

Other file types
----------------

Use your best judgment and follow existing patterns when styling CMake,
restructured text, markdown, and other files. The following general guidelines
apply:

* 100 character line width.
* 4 spaces per indent level.
* 4 space indent.
