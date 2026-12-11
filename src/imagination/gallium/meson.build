# Copyright (c) 2026 Shawn Chain
# SPDX-License-Identifier: MIT

pvr_native_sources = [
  'pvr_native_screen.c', 'pvr_native_drm.c', 'pvr_native_context.c',
  'pvr_native_clear.c', 'pvr_native_render.c', 'pvr_native_nir.c',
  'pvr_native_cdm.c', 'pvr_native_tess_nir.c', 'pvr_native_xfb.c',
  'pco_overlap_cube_wait.c',
]
# These two wrap functions of the OpenGL state tracker.
pvr_native_gl_sources = ['pvr_native_blit_clip.c', 'pvr_native_robustness.c']
pvr_native_includes = [inc_imagination, inc_gallium, inc_gallium_aux, inc_include, inc_compiler, inc_mesa, inc_src, libpowervr_pds_includes]
pvr_native_dependencies = [idep_pco_pygen, dep_csbgen, idep_vtn, idep_nir, idep_mesautil,
                            idep_pco_uscgen_programs_headers, idep_pdsc_precomp_programs_headers]
pvr_native_links = [libpowervr_compiler, libpowervr_common, libpowervr_uscgen, libpowervr_pds,
                    libpowervr_pdsc, libpowervr_pdsc_precomp]

if with_gallium_powervr and host_machine.system() == 'windows'
  # The driver sources are built as they are for Linux: win32/include stands
  # in for the Linux headers and pvr_native_win32.h sends the system calls to
  # pvr_native_wddm.c, which serves them from sunxi_gpu.sys.
  inc_pvr_native_win32 = include_directories('win32/include')
  libpowervr_gallium_wddm = static_library(
    'powervr_gallium_wddm',
    ['pvr_native_wddm.c', '../vulkan/winsys/wddm/umd/sunxi_wddm_escape.c'],
    include_directories : [
      include_directories('win32/stubs', '../vulkan/winsys/pvrsrvkm/fw-api'),
      inc_pvr_native_win32, pvr_native_includes,
    ],
    dependencies : [dep_csbgen, idep_mesautil],
    gnu_symbol_visibility : 'hidden',
    install : false,
  )
  libpowervr_gallium = static_library(
    'powervr_gallium',
    pvr_native_sources,
    include_directories : [inc_pvr_native_win32, pvr_native_includes],
    dependencies : pvr_native_dependencies + [idep_pco_usclib],
    # winsys_handle holds a HANDLE on Windows where the driver stores an fd,
    # in the dma-buf paths that are never taken here.
    c_args : ['-DHAVE_POWERVR', '-include',
              meson.current_source_dir() / 'win32/pvr_native_win32.h',
              '-Wno-int-conversion',
              '-Wno-error=incompatible-pointer-types-discards-qualifiers'],
    gnu_symbol_visibility : 'hidden',
    install : false,
  )
  driver_powervr = declare_dependency(
    compile_args : '-DGALLIUM_POWERVR',
    link_args : ['-Wl,--wrap=pco_group_instrs'],
    link_with : [libpowervr_gallium, libpowervr_gallium_wddm] + pvr_native_links,
    dependencies : [idep_nir],
  )
elif with_gallium_powervr
  if host_machine.system() != 'linux'
    error('The experimental PowerVR Gallium driver requires Linux DRM or Windows')
  endif
  libpowervr_gallium = static_library(
    'powervr_gallium',
    pvr_native_sources + pvr_native_gl_sources,
    include_directories : pvr_native_includes,
    dependencies : pvr_native_dependencies,
    c_args : ['-DHAVE_POWERVR'],
    gnu_symbol_visibility : 'hidden',
    install : false,
  )
  driver_powervr = declare_dependency(
    compile_args : '-DGALLIUM_POWERVR',
    link_args : ['-Wl,--wrap=pco_group_instrs', '-Wl,--wrap=st_init_extensions',
                 '-Wl,--wrap=_mesa_clip_blit'],
    link_with : [libpowervr_gallium] + pvr_native_links,
    dependencies : [idep_nir],
  )
endif
