inc_d3d10umd = include_directories('.')
_c_args_d3d10umd = []

if cc.get_argument_syntax() == 'gcc'
  _c_args_d3d10umd += '-Wno-unknown-pragmas'
endif

# dxbc-spirv (MIT, https://github.com/doitsujin/dxbc-spirv): the DXBC ->
# SPIR-V half of the DxbcNir.cpp path (SUNXI_DXBC=spirv), built from an
# outside checkout (-Dd3d10umd-dxbc-spirv=<dir>, default ../dxbc-spirv next to
# the Mesa source tree, which is external/dxbc-spirv in windows-sunxi). The
# shader model 4/5 front end, the IR with its passes and the SPIR-V back end;
# not the shader model 3 front end, the C API wrapper, the IR serializer or
# the IR disassembler. Upstream builds it as C++17.
_dxbc_spv_root = get_option('d3d10umd-dxbc-spirv')
if _dxbc_spv_root == ''
  _dxbc_spv_root = meson.project_source_root() / '..' / 'dxbc-spirv'
endif
if not fs.is_file(_dxbc_spv_root / 'dxbc' / 'dxbc_converter.cpp')
  error('d3d10umd: no dxbc-spirv checkout at ' + _dxbc_spv_root +
        '; set -Dd3d10umd-dxbc-spirv=<windows-sunxi>/external/dxbc-spirv')
endif
inc_dxbc_spv = include_directories(_dxbc_spv_root)

_dxbc_spv_files = files(
  _dxbc_spv_root / 'dxbc/dxbc_container.cpp',
  _dxbc_spv_root / 'dxbc/dxbc_converter.cpp',
  _dxbc_spv_root / 'dxbc/dxbc_disasm.cpp',
  _dxbc_spv_root / 'dxbc/dxbc_interface.cpp',
  _dxbc_spv_root / 'dxbc/dxbc_io_map.cpp',
  _dxbc_spv_root / 'dxbc/dxbc_parser.cpp',
  _dxbc_spv_root / 'dxbc/dxbc_registers.cpp',
  _dxbc_spv_root / 'dxbc/dxbc_resources.cpp',
  _dxbc_spv_root / 'dxbc/dxbc_signature.cpp',
  _dxbc_spv_root / 'dxbc/dxbc_types.cpp',

  _dxbc_spv_root / 'sm3/sm3_converter.cpp',
  _dxbc_spv_root / 'sm3/sm3_disasm.cpp',
  _dxbc_spv_root / 'sm3/sm3_io_map.cpp',
  _dxbc_spv_root / 'sm3/sm3_parser.cpp',
  _dxbc_spv_root / 'sm3/sm3_registers.cpp',
  _dxbc_spv_root / 'sm3/sm3_resources.cpp',
  _dxbc_spv_root / 'sm3/sm3_types.cpp',

  _dxbc_spv_root / 'ir/ir.cpp',
  _dxbc_spv_root / 'ir/ir_builder.cpp',
  _dxbc_spv_root / 'ir/ir_divergence.cpp',
  _dxbc_spv_root / 'ir/ir_dominance.cpp',
  _dxbc_spv_root / 'ir/ir_legalize.cpp',
  _dxbc_spv_root / 'ir/ir_utils.cpp',

  _dxbc_spv_root / 'ir/passes/ir_pass_arithmetic.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_buffer_kind.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_cfg_cleanup.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_cfg_convert.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_cse.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_derivative.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_descriptor_indexing.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_function.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_lower_consume.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_lower_io.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_lower_min16.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_propagate_resource_types.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_propagate_types.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_remove_unused.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_scalarize.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_scratch.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_ssa.cpp',
  _dxbc_spv_root / 'ir/passes/ir_pass_sync.cpp',

  _dxbc_spv_root / 'spirv/spirv_builder.cpp',
  _dxbc_spv_root / 'spirv/spirv_mapping.cpp',

  _dxbc_spv_root / 'util/util_float16.cpp',
  _dxbc_spv_root / 'util/util_log.cpp',
  _dxbc_spv_root / 'util/util_md5.cpp',
  _dxbc_spv_root / 'util/util_swizzle.cpp',
)

# Third-party code: Mesa's -Werror=... flags stay, its other warnings are
# left to upstream.
libdxbc_spv = static_library(
  'dxbc_spv',
  _dxbc_spv_files,
  override_options : ['cpp_std=c++17', 'warning_level=0'],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

# Optional dxil-spirv (MIT, https://github.com/HansKristian-Work/dxil-spirv):
# SM 6.0+ DXIL -> SPIR-V -> NIR for D3D12 (SunxiPvrD12Bridge).
_dxil_spv_root = meson.project_source_root() / '..' / 'dxil-spirv'
_dxil_spv_libs = []
_dxil_spv_defs = []
if fs.is_file(_dxil_spv_root / 'dxil_spirv_c.cpp')
  _dxil_spv_defs = ['-DHAVE_DXIL_SPIRV', '-I' + _dxil_spv_root]
  libdxil_spv = static_library(
    'dxil_spv',
    files(
      _dxil_spv_root / 'dxil_spirv_c.cpp',
      _dxil_spv_root / 'third_party/bc-decoder/llvm_decoder.cpp',
      _dxil_spv_root / 'third_party/glslang-spirv/SpvBuilder.cpp',
      _dxil_spv_root / 'bc/value.cpp',
      _dxil_spv_root / 'bc/instruction.cpp',
      _dxil_spv_root / 'bc/function.cpp',
      _dxil_spv_root / 'bc/context.cpp',
      _dxil_spv_root / 'bc/type.cpp',
      _dxil_spv_root / 'bc/module.cpp',
      _dxil_spv_root / 'bc/metadata.cpp',
      _dxil_spv_root / 'bc/disassembler.cpp',
      'sunxi_dxil_dxbc_stub.cpp',
      'DxilHull.cpp',
      _dxil_spv_root / 'spirv_module.cpp',
      _dxil_spv_root / 'descriptor_qa.cpp',
      _dxil_spv_root / 'spirv_module_instrumentation.cpp',
      _dxil_spv_root / 'memory_stream.cpp',
      _dxil_spv_root / 'llvm_bitcode_parser.cpp',
      _dxil_spv_root / 'dxil_converter.cpp',
      _dxil_spv_root / 'cfg_structurizer.cpp',
      _dxil_spv_root / 'cfg_structurizer_debug.cpp',
      _dxil_spv_root / 'cfg_structurizer_operations.cpp',
      _dxil_spv_root / 'cfg_structurizer_passes.cpp',
      _dxil_spv_root / 'cfg_structurizer_traversal.cpp',
      _dxil_spv_root / 'node_pool.cpp',
      _dxil_spv_root / 'node.cpp',
      _dxil_spv_root / 'dxil_parser.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_ags.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_nvapi.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_common.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_resources.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_compute.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_arithmetic.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_pixel_ops.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_geometry.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_tessellation.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_waveops.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_sampling.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_buffer.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_ray_tracing.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_mesh.cpp',
      _dxil_spv_root / 'opcodes/dxil/dxil_workgraph.cpp',
      _dxil_spv_root / 'opcodes/opcodes_llvm_builtins.cpp',
      _dxil_spv_root / 'opcodes/opcodes_dxil_builtins.cpp',
      _dxil_spv_root / 'util/thread_local_allocator.cpp',
      _dxil_spv_root / 'debug/logging.cpp',
    ),
    cpp_args : [
      '-DAMD_EXTENSIONS', '-DHAVE_LLVMBC', '-DHAVE_DXIL_SPIRV', '-DNOMINMAX', '-fno-exceptions',
      '-I' + _dxil_spv_root,
      '-I' + (_dxil_spv_root / 'bc'),
      '-I' + (_dxil_spv_root / 'debug'),
      '-I' + (_dxil_spv_root / 'util'),
      '-I' + (_dxil_spv_root / 'third_party/bc-decoder'),
      '-I' + (_dxil_spv_root / 'third_party/glslang-spirv'),
      '-I' + (_dxil_spv_root / 'third_party/spirv-headers/include/spirv/unified1'),
    ],
    override_options : ['cpp_std=c++14', 'warning_level=0'],
    gnu_symbol_visibility : 'hidden',
    build_by_default : false,
  )
  _dxil_spv_libs = [libdxil_spv]
endif

# DXBC / DXIL -> SPIR-V -> NIR. No Windows headers, so that it builds on the host
# for the test in tests/ as well.
libd3d10umd_dxbc_nir = static_library(
  'd3d10umd_dxbc_nir',
  files('DxbcNir.cpp', 'Sm3Nir.cpp'),
  cpp_args : _c_args_d3d10umd + _dxil_spv_defs + cpp.get_supported_arguments('-Wno-unused-private-field'),
  override_options : ['cpp_std=c++17'],
  include_directories : [inc_include, inc_src, inc_gallium, inc_gallium_aux, inc_dxbc_spv],
  link_with : [libdxbc_spv] + _dxil_spv_libs,
  dependencies : [idep_nir, idep_vtn],
  build_by_default : false,
)

if host_machine.system() == 'windows'
  # The Cedar VE's plain-C slice checks and buffer sizes (ve_hw.c / ve_hw.h)
  # live with the VE kernel driver in windows-sunxi, outside external/mesa.
  _sunxi_ve_dir = meson.project_source_root() / '..' / '..' / 'drivers' / 'sunxi_cedar_ve'
  libd3d10umd = static_library(
    'd3d10umd',
    files(
      'Adapter.cpp',
      'D3D9Adapter.cpp',
      'D3D9Device.cpp',
      'D3D9Video.cpp',
      'D3D11Device.cpp',
      'D3D11Video.cpp',
      'Debug.cpp',
      'Device.cpp',
      'Draw.cpp',
      'DxgiFns.cpp',
      'Format.cpp',
      'InputAssembly.cpp',
      'OutputMerger.cpp',
      'Query.cpp',
      'Rasterizer.cpp',
      'Resource.cpp',
      'Shader.cpp',
      'SunxiPvrD12Bridge.cpp',
      'SunxiPvrOpenClBridge.cpp',
      'ShaderDump.cpp',
      'ShaderParse.c',
      'ShaderTGSI.c',
      'D3DKMT.cpp',
      # H.264 DXVA back end of D3D11Video.cpp (sunxi_dxva_h264.h) on the
      # Cedar VE (sunxi_gpu's SunxiGpuEscAccelVeH264).
      'sunxi_dxva_h264.c',
      _sunxi_ve_dir / 've_hw.c',
      # HEVC Main back end (sunxi_dxva_hevc.h, SunxiGpuEscAccelVeHevc).
      'sunxi_dxva_hevc.c',
      _sunxi_ve_dir / 've_hw_hevc.c',
      # MPEG-2 / MPEG-1 back end (sunxi_dxva_mpeg12.h, SunxiGpuEscAccelVeMpeg12).
      'sunxi_dxva_mpeg12.c',
      _sunxi_ve_dir / 've_hw_mpeg12.c',
      # VP8 back end (sunxi_dxva_vp8.h, SunxiGpuEscAccelVeVp8).
      'sunxi_dxva_vp8.c',
      _sunxi_ve_dir / 've_hw_vp8.c',
      # MPEG-4 Part 2 / H.263 / Sorenson back end and header parser
      # (sunxi_dxva_mpeg4.h, sunxi_mpeg4_parse.h, SunxiGpuEscAccelVeMpeg4).
      'sunxi_dxva_mpeg4.c',
      'sunxi_mpeg4_parse.c',
      _sunxi_ve_dir / 've_hw_mpeg4.c',
      # VP9 Profile 0 back end and its probability side ported from libvpx
      # (sunxi_dxva_vp9.h, sunxi_vp9_prob.h, SunxiGpuEscAccelVeVp9).
      'sunxi_dxva_vp9.c',
      'sunxi_vp9_prob.c',
      _sunxi_ve_dir / 've_hw_vp9.c',
      # VC-1 / WMV9 back end and its picture-header / bitplane parser
      # (sunxi_dxva_vc1.h, sunxi_vc1_parse.h, SunxiGpuEscAccelVeVc1).
      'sunxi_dxva_vc1.c',
      'sunxi_vc1_parse.c',
      # MJPEG back end (sunxi_dxva_mjpeg.h, SunxiGpuEscAccelVeJpeg).
      'sunxi_dxva_mjpeg.c',
      'sunxi_mjpeg_parse.c',
      _sunxi_ve_dir / 've_hw_jpeg.c',
      # DXVA status reporting (VideoDecoderExtension function 7, sunxi_dxva_status.h).
      'sunxi_dxva_status.c',
    ),
    c_args : _c_args_d3d10umd + ['-I' + _sunxi_ve_dir],
    # D3D11Video.cpp includes the back-end headers, which include ve_hw.h.
    cpp_args : _c_args_d3d10umd + ['-I' + _sunxi_ve_dir],
    include_directories : [
      inc_include, inc_src, inc_gallium, inc_gallium_aux, inc_winddk,
    ],
    link_with : [libd3d10umd_dxbc_nir, libdxbc_spv] + _dxil_spv_libs,
    dependencies: [idep_mesautilformat, idep_nir_headers, idep_vtn],
  )
endif

# Host (non-Windows) test of the two shader translation paths.
if with_tests and host_machine.system() != 'windows'
  subdir('tests')
endif
