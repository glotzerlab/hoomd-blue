Deprecated
==========

Features deprecated in HOOMD 7.x may be removed in a future 8.0.0 release.

HOOMD may issue `FutureWarning` messages to provide warnings for breaking changes in the next major
release. Use Python's warnings module to silence warnings which may not be correctable until the
next major release. Use this filter: ``ignore::FutureWarning:hoomd``. See Python's `warnings`
documentation for more information on warning filters.

8.x
---

* ``hoomd.md.update.ReversePerturbationFlow``.

  * Use `hoomd.md.update.ReverseNonequilibriumShearFlow`.

7.x
---

No features have been deprecated in 7.x releases.
