# AGENTS.md

Guidance for AI agents working in this repository.

HOOMD-blue is a Python package (C++/CUDA core exposed via pybind11) for hard particle Monte Carlo
(`hoomd.hpmc`), molecular dynamics (`hoomd.md`), and multiparticle collision dynamics
(`hoomd.mpcd`) on CPUs and GPUs. `ARCHITECTURE.md` is the in-depth developer guide; read the
relevant section before making non-trivial changes. GPU kernels are CUDA; AMD GPUs are
supported by compiling the CUDA code with the SCALE compiler.

## Environment

Development dependencies are managed with pixi (`pixi.toml`). Use `pixi run` to execute commands
in the development environment.

Git submodules live in `hoomd/extern/` and `sphinx-doc/tutorial`. Run `git submodule update --init`
when they show as modified after switching branches.

## Configure

Configure once, then build any number of times. Configure again only when changing
configuration options.

```bash
pixi run cmake -B build -S . -GNinja
```

Configuration options:
- `-DENABLE_GPU=ON`: Enables the GPU support with the CUDA code path (default: OFF).
- `-DENABLE_MPI=ON`: Enables domain decomposition parallelization (default: OFF).
- `-DBUILD_HPMC=OFF`: Disable the `hpmc` component (default: ON).
- `-DBUILD_MD=OFF`: Disable the `md` component (default: ON).
- `-DBUILD_MPCD=OFF`: Disable the `mpcd` component (default: ON).
- `-DCMAKE_BUILD_TYPE=Debug`: Build in debug mode (default: Release).
- `-DCMAKE_BUILD_TYPE=RelWithDebInfo`: Build with optimizations and include debug
  symbols (for profiling).
- The configured build options are listed in `build/CMakeCache.txt`.

## Build

```bash
pixi run ninja -C build --quiet
```

- `build/hoomd` is a complete, importable `hoomd` package. CMake **copies** (not symlinks) each
  `.py` file into `build/`, so edits to Python sources take effect only after `ninja`.
- Every `.py` file (modules and tests) must be listed in the `set(files ...)` block of its
  directory's `CMakeLists.txt`, or it won't be copied/installed. Same for new C++ sources.
- `ENABLE_*`/`BUILD_*` options become preprocessor definitions (e.g. `ENABLE_GPU`, `ENABLE_MPI`).
  Build once with the default or user-requested options. CI checks all options.

## Test

Run pytest against the **build** directory, never the source tree (importing the source `hoomd/`
fails because it lacks the compiled modules):

```bash
pixi run pytest build/hoomd -q                                                 # all tests
pixi run pytest build/hoomd/<component>/pytest/<file>.py                       # one file (run ninja first)
pixi run pytest build/hoomd/<component>/pytest/<file>.py -k "name"             # tests matching a name
pixi run pytest build/hoomd -q --validate -m validate                          # long-running tests only
pixi run mpirun -n 2 build/hoomd/pytest/pytest-openmpi.sh -x -v build/hoomd    # MPI (ENABLE_MPI=ON); rank 1 output goes to pytest.out.1
```

- Python tests live in `pytest/` subdirectories (`hoomd/pytest`, `hoomd/<component>/pytest`)
  Prefer pytest; add C++ tests only for classes with no Python interface.
- Fixtures in `hoomd/conftest.py`: `device` (session-scoped, parametrized over CPU and available
  GPUs — use it in most tests), `simulation_factory`, `*_snapshot_factory`, and helpers
  `pickling_check`, `operation_pickling_check`, `logging_check`, `autotuned_kernel_parameter_check`.
- Markers: `serial` (skip under MPI), `cpu`, `gpu`, `validate` (needs `--validate`),
  `cupy_optional`. Unit tests should take a fraction of a second, integration tests a few seconds;
  mark anything longer (up to about a minute) as `validate`. Statistical validation belongs in the
  separate hoomd-validation repository.
- Sybil (configured in `hoomd/conftest.py`) runs the `.. code-block:: python` examples in every
  docstring as tests, with `hoomd`, `numpy`, and `math` pre-imported.
- xdist is not installed, do not attempt to run tests in parallel.

Low-level C++ tests live in `test/` subdirectories.

```bash
pixi run ctest --test-dir build --output-on-failure # C++ tests (hoomd/test, etc.)
pixi run ctest --test-dir build -R test_pdata       # one C++ test
```

## Lint/format

```bash
pixi run prek run --all-files    # ruff format+check, clang-format, license headers, toctree, ...
```

- There is no need to run prek during a pull request review. CI will run prek.
- prek always modifies files, there is no check-only mode.
- Python: ruff (`ruff.toml`, 88 columns, Google-style docstrings). C++/CUDA: clang-format
  (`.clang-format`, Whitesmiths braces, 100 columns). C++ naming: `UpperCamelCase` classes,
  `lowerCamelCase` methods/functions, `m_snake_case` members, `UPPER_CASE` constants; Javadoc
  (`/** */`, `///`) doc comments.

## Documentation

```bash
pixi run --environment docs sphinx-build -a -n -W -T --keep-going -b html sphinx-doc html
```

- sphinx generates human-readable HTML output from the Python docstrings, `.rst` files,
  and example notebooks.
- `sphinx-doc/generate-toctree.py` (a prek hook) generates `sphinx-doc/hoomd/**.rst` from each
  module's `__all__`. Add new public names to `__all__`, then run prek to create their `.rst` files.
- Public classes use the `{inherited}` / `_doc_inherited` docstring pattern so users see inherited
  members (see "Documentation" in `ARCHITECTURE.md` and `hoomd/md/pair/pair.py` for an example).

## Architecture overview

**Layers.** Each Python package (`hoomd`, `hoomd.md`, `hoomd.hpmc`, `hoomd.mpcd`) contains its C++
sources alongside its `.py` files and builds one pybind11 extension (`_hoomd`, `_md`, `_hpmc`,
`_mpcd`). Python classes wrap C++ objects; the wrapped instance is stored in `self._cpp_obj` once
the object is *attached* to a `Simulation`.

**Simulation loop.** `hoomd.Simulation` → C++ `System::run`, which executes lists of operations
scheduled by `Trigger`s: `Integrator` (exactly one), `Updater` (modify state), `Analyzer` (Python
"Writer"), `Tuner` (change parameters without affecting correctness), plus `Compute`s pulled on
demand by other operations (a `Compute` must not recompute when called twice in one timestep).
System state lives in `SystemDefinition` → `ParticleData`, `BondedGroupData`, etc.

**CPU/GPU split.** A class `Foo` (in `Foo.h/.cc`) holds the parameters and CPU implementation;
`FooGPU` (in `FooGPU.h/.cc`) overrides the expensive methods to call free-standing *kernel driver*
functions declared in `FooGPU.cuh` and defined in `FooGPU.cu`. Driver functions take raw pointers
and simple structs (no pybind11/heavy C++ in `.cu` files). Each kernel uses an `Autotuner`; classes
with autotuners inherit from `Autotuned`.

**Data arrays.** `GPUArray<T>` mirrors data between host and device; access it through
`ArrayHandle<T>(array, access_location::host|device, access_mode::read|readwrite|overwrite)`, which
copies data as needed. Parameter arrays exposed to Python use
`std::vector<T, hoomd::detail::managed_allocator<T>>`. Use `vec3<Real>`/`quat<Real>`
(`VectorMath.h`) for math and the `Scalar4`-style types for array storage. `Scalar` /
`LongReal` / `ShortReal` precision is set at compile time.

**MPI.** Domain decomposition: each rank holds local particles plus ghosts. Many APIs come in
local/global pairs (`getBox` vs `getGlobalBox`, `getN` vs `getNGlobal`). `Communicator` migrates
particles and exchanges ghosts. Wrap MPI-only code in `#ifdef ENABLE_MPI`.

**Template evaluators + generated sources.** Families of interactions (pair/bond/external/wall
potentials, HPMC shapes, etc.) share one generic CPU and one GPU implementation that are templated
on a small *evaluator* class (e.g. `EvaluatorPairLJ.h`). `hoomd/md/CMakeLists.txt` (and similar)
loops over lists of evaluator names and runs `configure_file` on `*.cc.inc` / `*.cu.inc` templates
to generate one export/kernel source per evaluator. Adding a new potential means: write the
evaluator, add its name to the right CMake list, export it in the package's `module*.cc`, and add
the Python wrapper class. Grep for an existing evaluator (e.g. `EvaluatorPairLJ`) to follow every
place it is referenced.

**Python data model** (`hoomd/operation.py`, `hoomd/data/`). Operations subclass
`_HOOMDBaseObject`. Per-object attributes are declared in `self._param_dict` (`ParameterDict`) and
per-type attributes via `TypeParameter`s backed by `TypeParameterDict`; both validate/convert values
(`hoomd/data/typeconverter.py`) and, when attached, sync to C++. A `ParameterDict` key `foo`
requires a pybind11 property `foo` on the C++ class; a `TypeParameter` named `foo_bar` requires C++
methods `getFooBar`/`setFooBar`. Lists of operations (e.g. `integrator.forces`) are `SyncedList`s.
Subclasses implement `_attach_hook` to construct `_cpp_obj`, typically picking
`getattr(self._ext_module, self._cpp_class_name)` on a `hoomd.device.CPU` and the same name plus
`"GPU"` otherwise. Some operations are implemented in Python through `hoomd.custom._InternalAction`
(see `hoomd/write/table.py`). All operations should be picklable when possible to allow the use of
Python's multiprocessing environment. The pickle format does not need to remain stable. Users don't
write pickled objects to disk.

**Zero-copy access.** `state.cpu_local_snapshot`/`gpu_local_snapshot` and force
`cpu_local_force_arrays`/`gpu_local_force_arrays` expose C++ buffers to numpy/cupy through
`hoomd/data/local_access.py` and `PythonLocalDataAccess.h`.
