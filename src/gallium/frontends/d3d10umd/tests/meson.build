# Host (non-Windows) test of the frontend's two shader translation paths:
# DXBC through ShaderTGSI.c + tgsi_to_nir and through DxbcNir.cpp
# (dxbc-spirv + spirv_to_nir), the interfaces of the two NIR shaders
# compared. The translation files need d3d11TokenizedProgramFormat.hpp of
# the Windows DDK on the include path, as the Windows build gets it (c_args /
# cpp_args); host/ has the rest of what they include. No DDK header: no test.
#
# meson setup <dir> -Dgallium-d3d10umd=true -Dgallium-drivers=softpipe \
#   -Dbuild-tests=true -Dc_args=-I<ddk> -Dcpp_args=-I<ddk> ...
# ninja -C <dir> src/gallium/frontends/d3d10umd/tests/d3d10umd_dxbc_nir_test
# <dir>/src/gallium/frontends/d3d10umd/tests/d3d10umd_dxbc_nir_test

_inc_d3d10umd_host = include_directories('host')

if cpp.has_header('d3d11TokenizedProgramFormat.hpp', include_directories : _inc_d3d10umd_host)
  test(
    'd3d10umd-dxbc-nir',
    executable(
      'd3d10umd_dxbc_nir_test',
      files('dxbc_nir_test.cpp', '../ShaderParse.c', '../ShaderTGSI.c', '../ShaderDump.cpp'),
      c_args : _c_args_d3d10umd,
      cpp_args : _c_args_d3d10umd,
      override_options : ['cpp_std=c++17'],
      include_directories : [
        _inc_d3d10umd_host, inc_d3d10umd, inc_include, inc_src, inc_gallium, inc_gallium_aux,
      ],
      link_with : [libd3d10umd_dxbc_nir, libdxbc_spv, libgallium],
      dependencies : [idep_nir, idep_vtn, idep_mesautil],
    ),
    suite : ['d3d10umd'],
  )
else
  message('d3d10umd host test: d3d11TokenizedProgramFormat.hpp not on the include path, not built')
endif
