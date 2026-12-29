# Build of the hotkernels package: the Python sources, and the extension
# module that binds the kernels to NumPy.
#
# The package's version, and the only place it is written. `uv run release prepare`
# changes it; the release workflow refuses a tag that disagrees with it.
#
# No language is declared here: C is added only where the extension is built,
# so the package builds on any other platform without a compiler.
project('hotkernels', version: '0.5.0', meson_version: '>=1.1',
        default_options: ['buildtype=release'])

fs = import('fs')
py = import('python').find_installation(pure: false)

package = 'hotkernels'
source = 'src' / package

py.install_sources(
  [source / '__init__.py', source / '__main__.py', source / '_runtime.py', source / '_threads.py',
   source / 'environment.py', source / 'hooks.py', source / 'usage.py', source / 'report.py', source / 'replay.py'],
  subdir: package,
)
py.install_sources([source / 'templates' / 'usage.txt.j2', source / 'templates' / 'report.txt.j2'],
                   subdir: package / 'templates')

lazy_source = source / 'lazy'
py.install_sources(
  [lazy_source / '__init__.py', lazy_source / 'array.py', lazy_source / 'compressed.py',
   lazy_source / 'dependences.py', lazy_source / 'evaluate.py', lazy_source / 'explain.py',
   lazy_source / 'fuse.py', lazy_source / 'graph.py', lazy_source / 'laws.py',
   lazy_source / 'loop_transforms.py', lazy_source / 'namespace.py', lazy_source / 'record.py',
   lazy_source / 'replay_admission.py', lazy_source / 'replay_array.py', lazy_source / 'replay_ir.py',
   lazy_source / 'replay_opt.py', lazy_source / 'replay_state.py', lazy_source / 'replay_surroundings.py',
   lazy_source / 'replay_tracer.py', lazy_source / 'report.py', lazy_source / 'rules.py',
   lazy_source / 'sizes.py', lazy_source / 'temporal_blocking.py', lazy_source / 'view.py'],
  subdir: package / 'lazy',
)
py.install_sources(
  [lazy_source / 'templates' / 'explain.txt.j2', lazy_source / 'templates' / 'graph.css',
   lazy_source / 'templates' / 'graph.html.j2', lazy_source / 'templates' / 'graph.js',
   lazy_source / 'templates' / 'laws.txt.j2', lazy_source / 'templates' / 'report.txt.j2'],
  subdir: package / 'lazy' / 'templates',
)

# The kernels are assembly for two platforms: ARM64 on macOS and x86-64 on
# Linux. `kernel_arch` is the name of a platform's directory under
# kernels/<name>/. Anywhere else the package installs without the extension,
# and install() reports that it has nothing to do.
kernel_arch = ''
if host_machine.system() == 'darwin' and host_machine.cpu_family() == 'aarch64'
  kernel_arch = 'arm64'
elif host_machine.system() == 'linux' and host_machine.cpu_family() == 'x86_64'
  kernel_arch = 'x86_64'
endif

if kernel_arch != ''
  add_languages('c', native: false, required: true)

  # The kernel set: kernel sources, prototypes, the kernel table and the
  # judge's C flags (see tools/generate.py). A source distribution carries one
  # per architecture in kernel-set/<arch>/, written when it was made. A
  # checkout has none, so the one for this build is written into the build
  # directory from ../kernels.
  if fs.is_dir('kernel-set')
    kernel_set = meson.current_source_dir() / 'kernel-set' / kernel_arch
  else
    generate = files('tools/generate.py')
    kernel_set = meson.current_build_dir() / 'kernel-set'
    run_command(py, [generate, 'write', kernel_set, kernel_arch], check: true)
    # `meson dist` runs this on the distribution it makes, so it carries the set.
    meson.add_dist_script(py, generate, 'dist')
  endif

  # Reads a file of the kernel set. fs.read() refuses files in the build tree,
  # which is where a checkout's kernel set is.
  read_file = [py, '-c', 'import sys; sys.stdout.write(open(sys.argv[1]).read())']

  # Either list can be empty: a platform where every kernel has assembly has
  # no C sources.
  kernel_sources = kernel_set / 'sources'
  asm_sources = []
  foreach name : run_command(read_file + [kernel_set / 'assembly-sources.txt'], check: true).stdout().strip().split('\n')
    if name != ''
      asm_sources += kernel_sources / name
    endif
  endforeach
  c_sources = []
  foreach name : run_command(read_file + [kernel_set / 'c-sources.txt'], check: true).stdout().strip().split('\n')
    if name != ''
      c_sources += kernel_sources / name
    endif
  endforeach

  # The judge compiles for the machine it runs on: -mcpu=native on ARM64,
  # -march=native on x86-64. A wheel is built once for every machine of its
  # platform, so it names a CPU or a level instead; see meson.options.
  judge_c_flags = []
  foreach flag : run_command(read_file + [kernel_set / 'c-flags.txt'], check: true).stdout().strip().split('\n')
    if get_option('kernel_cpu') != 'native' and (flag == '-mcpu=native' or flag == '-march=native')
      judge_c_flags += flag.replace('native', get_option('kernel_cpu'))
    else
      judge_c_flags += flag
    endif
  endforeach

  # A kernel that ships as C is its naive reference, compiled with the flags
  # the judge timed it with. The generated header is force-included, as the
  # judge does, so a signature that disagrees with the spec fails the build.
  kernel_libraries = []
  if c_sources.length() > 0
    kernel_libraries += static_library('c_kernels', c_sources,
      c_args: judge_c_flags + ['-include', kernel_set / 'kernels.h'],
      override_options: ['c_std=c11', 'warning_level=0'],
    )
  endif

  numpy_include = run_command(py, ['-c', 'import numpy; print(numpy.get_include())'], check: true).stdout().strip()
  dl_dep = meson.get_compiler('c').find_library('dl', required: false)
  threads_dep = dependency('threads')
  pool_dir = source / '_pool'
  pool_include = '-I' + (meson.current_source_dir() / pool_dir)

  # Shared persistent POSIX worker thread pool used by both `_binding` and `_fused`.
  py.extension_module('_pool',
    [pool_dir / '_pool.c'],
    c_args: ['-O3', pool_include],
    override_options: ['c_std=c11', 'warning_level=2'],
    dependencies: [threads_dep],
    subdir: package,
    install: true,
  )

  binding = source / '_binding'
  py.extension_module('_binding',
    [binding / 'module.c', binding / 'hook_slot.c', binding / 'hook_loop.c',
     binding / 'hook_function.c', binding / 'hook_method.c', binding / 'hook_index.c',
     binding / 'hook_bottleneck.c', binding / 'hook_random.c', binding / 'hook_ufunc.c', binding / 'sort_rows.c',
     binding / 'sort_stable.c', binding / 'reduce_axis.c', binding / 'fft.c', binding / 'profile.c'] + asm_sources,
    include_directories: include_directories(numpy_include, is_system: true),
    c_args: ['-O3', '-I' + kernel_set, pool_include],
    override_options: ['c_std=c11', 'warning_level=2'],
    dependencies: [dl_dep, threads_dep],
    link_with: kernel_libraries,
    subdir: package,
    install: true,
  )
  install_data(kernel_set / 'kernels.json', install_dir: py.get_install_dir() / package)

  # C fast-path core for the lazy graph and expression fusion layer.
  core_dir = source / '_core'
  py.extension_module('_core',
    [core_dir / '_core.c'],
    include_directories: include_directories(numpy_include, is_system: true),
    c_args: ['-O3'],
    override_options: ['c_std=c11', 'warning_level=1'],
    dependencies: [dl_dep],
    subdir: package,
    install: true,
  )

  # Fused kernel set for `hotkernels._fused` and `fused_kernels.json`.
  if fs.is_dir('fused-kernel-set')
    fused_kernel_set = meson.current_source_dir() / 'fused-kernel-set' / kernel_arch
  else
    generate = files('tools/generate.py')
    fused_kernel_set = meson.current_build_dir() / 'fused-kernel-set'
    run_command(py, [generate, 'write-fused', fused_kernel_set, kernel_arch], check: true)
  endif

  fused_sources_dir = fused_kernel_set / 'sources'
  fused_asm_sources = []
  foreach name : run_command(read_file + [fused_kernel_set / 'assembly-sources.txt'], check: true).stdout().strip().split('\n')
    if name != ''
      fused_asm_sources += fused_sources_dir / name
    endif
  endforeach
  fused_c_sources = []
  foreach name : run_command(read_file + [fused_kernel_set / 'c-sources.txt'], check: true).stdout().strip().split('\n')
    if name != ''
      fused_c_sources += fused_sources_dir / name
    endif
  endforeach

  fused_libraries = []
  if fused_c_sources.length() > 0
    fused_libraries += static_library('c_fused_kernels', fused_c_sources,
      c_args: judge_c_flags,
      override_options: ['c_std=c11', 'warning_level=0'],
    )
  endif

  fused_dir = source / '_fused'
  fused_include = '-I' + (meson.current_source_dir() / fused_dir)
  bitmask_lib = static_library('bitmask_kernels',
    [fused_dir / '_bitmask.c'],
    c_args: ['-O3', '-ffp-contract=off', fused_include],
    override_options: ['c_std=c11', 'warning_level=1'],
    pic: true,
  )
  py.extension_module('_fused',
    [fused_dir / '_fused.c', fused_dir / '_temporal.c', fused_dir / '_symbolic.c',
     fused_dir / '_dict_rle.c', fused_dir / '_bitpacked.c', fused_dir / '_bp256.c',
     fused_dir / '_decimal.c', fused_dir / '_alp_spike.c'] + fused_asm_sources,
    include_directories: include_directories(numpy_include, is_system: true),
    c_args: ['-O3', '-ffp-contract=off', '-I' + fused_kernel_set, fused_include, pool_include],
    override_options: ['c_std=c11', 'warning_level=1'],
    dependencies: [threads_dep],
    link_with: fused_libraries + [bitmask_lib],
    subdir: package,
    install: true,
  )
  install_data(fused_kernel_set / 'fused_kernels.json', install_dir: py.get_install_dir() / package)

  # PEP 523 tape replay extension: CPython 3.12, 3.13, and 3.14 GIL builds only.
  py_ver = py.language_version()
  py_gil_disabled = run_command(py, ['-c', 'import sysconfig; print(1 if sysconfig.get_config_var("Py_GIL_DISABLED") else 0)'], check: true).stdout().strip()
  if py_ver in ['3.12', '3.13', '3.14'] and py_gil_disabled == '0'
    py_internal_include = run_command(py, ['-c', 'import os, sysconfig; print(os.path.join(sysconfig.get_paths()["include"], "internal"))'], check: true).stdout().strip()
    replay_dir = source / '_replay'
    py.extension_module('_replay',
      [replay_dir / '_replay.c', replay_dir / '_replay_parse.c', replay_dir / '_replay_cache.c',
       replay_dir / '_replay_kernels.c', replay_dir / '_replay_exec.c'],
      include_directories: include_directories(numpy_include, py_internal_include, is_system: true),
      c_args: ['-O3', '-ffp-contract=off', '-Wno-unused-function', fused_include, pool_include],
      override_options: ['c_std=c11', 'warning_level=1'],
      dependencies: [threads_dep],
      link_with: [bitmask_lib],
      subdir: package,
      install: true,
    )
  endif

  # Where each hook declines a call, by file and line, with the condition as
  # written: what hotkernels.profile() shows for a call left to NumPy. Read
  # from the hooks' sources, which a source distribution carries.
  decline_sources = files(binding / 'hook_bottleneck.c', binding / 'hook_random.c', binding / 'hook_function.c', binding / 'hook_index.c',
                          binding / 'hook_loop.c', binding / 'hook_method.c', binding / 'hook_slot.c',
                          binding / 'hook_ufunc.c', binding / 'sort_rows.c', binding / 'sort_stable.c',
                          binding / 'reduce_axis.c', binding / 'fft.c')
  custom_target('declines',
    input: decline_sources,
    output: 'declines.json',
    command: [py, files('tools/declines.py'), '@OUTPUT@', '@INPUT@'],
    install: true,
    install_dir: py.get_install_dir() / package,
  )
endif
