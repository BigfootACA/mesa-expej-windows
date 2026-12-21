/* SPDX-License-Identifier: MIT */
/*
 * SunxiPvrOpenClBridge.cpp - Exports PowerVR BXM-4-64 MC1 OpenCL 3.0 / 1.2
 * hardware compute compilation (OpenCL C -> NIR -> Rogue USC, plus SPIR-V IL
 * -> NIR -> Rogue USC), GPU buffer management, and CDM compute dispatch from
 * sunxi_gpu_umd.dll for use by sunxi_gpu_opencl.dll.
 */
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/box.h"
#include "util/format/u_format.h"
#include "util/ralloc.h"
#include "util/u_inlines.h"
#include "util/u_memory.h"
#include "util/sunxi_trace.h"

#include <windows.h>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../../../../drivers/display/sunxi_gpu/umd/opencl/sunxi_pvr_opencl_bridge.h"

extern "C" struct pipe_screen *d3d10_create_screen(void);

namespace {

constexpr uint32_t kClUboHeaderBytes = 32u;
/* UBO0 layout:
 *   0..11:  global_offset[0..2] (uint32)
 *   12..15: work_dim (uint32)
 *   16..27: global_size[0..2] (uint32)
 *   28..31: reserved (0)
 *   32..N:  scalar kernel arguments packed at 4-byte alignment
 */

struct PvrClCtx {
   CRITICAL_SECTION lock;
   struct pipe_screen *screen;
   struct pipe_context *pipe;
   uint32_t max_threads_per_block;
   uint32_t max_local_size;
   uint64_t qpc_freq;
};

struct PvrClBuffer {
   struct pipe_resource *res;
   uint64_t size_bytes;
};

struct PvrClImage {
   struct pipe_resource *res;
   enum pipe_format format;
   uint32_t width, height, depth;
   uint32_t bpp;
   bool is_3d;
};

struct PvrClKernel {
   void *cso;
   SunxiPvrClKernelInfo info;
   bool is_spirv;
};

static uint64_t QueryTimeNs(uint64_t qpc_freq)
{
   LARGE_INTEGER now;
   QueryPerformanceCounter(&now);
   if (!qpc_freq) return 0;
   uint64_t q = (uint64_t)now.QuadPart;
   uint64_t sec = q / qpc_freq;
   uint64_t rem = q % qpc_freq;
   return sec * 1000000000ULL + (rem * 1000000000ULL) / qpc_freq;
}

static void SetErr(char *buf, uint32_t cap, const char *msg)
{
   if (buf && cap) {
      snprintf(buf, cap, "%s", msg ? msg : "unknown error");
   }
}

/* ============================================================================
 * Minimal, rock-solid OpenCL C -> Mesa NIR compute compiler
 * ============================================================================ */

enum class ClValType {
   Void,
   Bool,
   Int,
   Uint,
   Float,
   Int2,
   Int4,
   Uint4,
   Float4,
};

static inline unsigned ClValComps(ClValType t)
{
   if (t == ClValType::Int2) return 2u;
   if (t == ClValType::Int4 || t == ClValType::Uint4 || t == ClValType::Float4) return 4u;
   return 1u;
}

static inline ClValType ClValElemType(ClValType t)
{
   if (t == ClValType::Float4) return ClValType::Float;
   if (t == ClValType::Uint4)  return ClValType::Uint;
   if (t == ClValType::Int2 || t == ClValType::Int4) return ClValType::Int;
   return t;
}

struct ClVal {
   nir_def *def = nullptr;
   ClValType type = ClValType::Int;
};

struct ClParam {
   std::string name;
   SunxiPvrClArgKind kind = SUNXI_CL_ARG_SCALAR;
   ClValType elem_type = ClValType::Float;
   uint32_t elem_size = 4;
   uint32_t ssbo_index = 0;
   uint32_t ubo_offset = 0;
   nir_variable *shared_var = nullptr;
};

struct ClLocalVar {
   nir_variable *var = nullptr;
   ClValType type = ClValType::Int;
   bool is_array = false;
   uint32_t array_len = 0;
};

enum class TokKind {
   Eof,
   Ident,
   IntLit,
   FloatLit,
   LParen, RParen, LBrace, RBrace, LBracket, RBracket,
   Semicolon, Comma, Dot, Question, Colon,
   Plus, Minus, Star, Slash, Percent,
   Amp, Pipe, Caret, Tilde, Bang,
   Assign, PlusAssign, MinusAssign, StarAssign, SlashAssign, PercentAssign,
   AmpAssign, PipeAssign, CaretAssign, ShlAssign, ShrAssign,
   PlusPlus, MinusMinus,
   Eq, Ne, Lt, Le, Gt, Ge,
   AndAnd, OrOr, Shl, Shr,
};

struct Token {
   TokKind kind = TokKind::Eof;
   std::string text;
   uint64_t ival = 0;
   double fval = 0.0;
   bool is_unsigned = false;
   uint32_t line = 1;
};

static std::string PreprocessOpenCl(const char *src, uint32_t len)
{
   /* Pass 1: strip // and /* *\/ comments */
   std::string stripped;
   stripped.reserve(len);
   for (uint32_t i = 0; i < len; ) {
      if (i + 1 < len && src[i] == '/' && src[i + 1] == '/') {
         i += 2;
         while (i < len && src[i] != '\n') ++i;
      } else if (i + 1 < len && src[i] == '/' && src[i + 1] == '*') {
         i += 2;
         while (i + 1 < len && !(src[i] == '*' && src[i + 1] == '/')) {
            if (src[i] == '\n') stripped.push_back('\n');
            ++i;
         }
         if (i + 1 < len) i += 2;
      } else {
         stripped.push_back(src[i++]);
      }
   }

   /* Pass 2: collect simple #define NAME VALUE directives */
   std::unordered_map<std::string, std::string> defines;
   defines["CLK_LOCAL_MEM_FENCE"] = "1";
   defines["CLK_GLOBAL_MEM_FENCE"] = "2";
   defines["M_PI"] = "3.14159265358979323846f";
   defines["M_PI_F"] = "3.14159265358979323846f";

   std::string body;
   body.reserve(stripped.size());
   size_t pos = 0;
   while (pos < stripped.size()) {
      size_t nl = stripped.find('\n', pos);
      if (nl == std::string::npos) nl = stripped.size();
      std::string line = stripped.substr(pos, nl - pos);
      size_t s = 0;
      while (s < line.size() && (line[s] == ' ' || line[s] == '\t' || line[s] == '\r')) ++s;
      if (s < line.size() && line[s] == '#') {
         size_t d = s + 1;
         while (d < line.size() && (line[d] == ' ' || line[d] == '\t')) ++d;
         if (line.compare(d, 6, "define") == 0 &&
             (d + 6 == line.size() || isspace((unsigned char)line[d + 6]))) {
            size_t n0 = d + 6;
            while (n0 < line.size() && isspace((unsigned char)line[n0])) ++n0;
            size_t n1 = n0;
            while (n1 < line.size() && (isalnum((unsigned char)line[n1]) || line[n1] == '_')) ++n1;
            if (n1 > n0 && (n1 == line.size() || line[n1] != '(')) {
               std::string name = line.substr(n0, n1 - n0);
               size_t v0 = n1;
               while (v0 < line.size() && (line[v0] == ' ' || line[v0] == '\t')) ++v0;
               size_t v1 = line.size();
               while (v1 > v0 && (line[v1 - 1] == ' ' || line[v1 - 1] == '\t' || line[v1 - 1] == '\r')) --v1;
               defines[name] = line.substr(v0, v1 - v0);
            }
         }
         body.push_back('\n');
      } else {
         /* Expand object-like macros on identifiers */
         for (size_t i = 0; i < line.size(); ) {
            if (isalpha((unsigned char)line[i]) || line[i] == '_') {
               size_t j = i + 1;
               while (j < line.size() && (isalnum((unsigned char)line[j]) || line[j] == '_')) ++j;
               std::string id = line.substr(i, j - i);
               auto it = defines.find(id);
               if (it != defines.end()) body += it->second;
               else body += id;
               i = j;
            } else {
               body.push_back(line[i++]);
            }
         }
         body.push_back('\n');
      }
      pos = (nl < stripped.size()) ? nl + 1 : nl;
   }
   return body;
}

static std::vector<Token> Tokenize(const std::string &src)
{
   std::vector<Token> toks;
   uint32_t line = 1;
   size_t i = 0, n = src.size();
   while (i < n) {
      char c = src[i];
      if (c == '\n') { ++line; ++i; continue; }
      if (isspace((unsigned char)c)) { ++i; continue; }

      if (isalpha((unsigned char)c) || c == '_') {
         size_t j = i + 1;
         while (j < n && (isalnum((unsigned char)src[j]) || src[j] == '_')) ++j;
         Token t;
         t.kind = TokKind::Ident;
         t.text = src.substr(i, j - i);
         t.line = line;
         toks.push_back(std::move(t));
         i = j;
         continue;
      }

      if (isdigit((unsigned char)c) || (c == '.' && i + 1 < n && isdigit((unsigned char)src[i + 1]))) {
         size_t j = i;
         bool is_float = false;
         bool is_hex = (c == '0' && i + 1 < n && (src[i + 1] == 'x' || src[i + 1] == 'X'));
         if (is_hex) {
            j += 2;
            while (j < n && isxdigit((unsigned char)src[j])) ++j;
         } else {
            while (j < n && isdigit((unsigned char)src[j])) ++j;
            if (j < n && src[j] == '.') {
               is_float = true;
               ++j;
               while (j < n && isdigit((unsigned char)src[j])) ++j;
            }
            if (j < n && (src[j] == 'e' || src[j] == 'E')) {
               is_float = true;
               ++j;
               if (j < n && (src[j] == '+' || src[j] == '-')) ++j;
               while (j < n && isdigit((unsigned char)src[j])) ++j;
            }
         }
         bool is_u = false;
         while (j < n && (src[j] == 'f' || src[j] == 'F' || src[j] == 'u' || src[j] == 'U' ||
                          src[j] == 'l' || src[j] == 'L')) {
            if (src[j] == 'f' || src[j] == 'F') is_float = true;
            if (src[j] == 'u' || src[j] == 'U') is_u = true;
            ++j;
         }
         Token t;
         t.text = src.substr(i, j - i);
         t.line = line;
         t.is_unsigned = is_u;
         if (is_float) {
            t.kind = TokKind::FloatLit;
            t.fval = strtod(t.text.c_str(), nullptr);
         } else {
            t.kind = TokKind::IntLit;
            t.ival = strtoull(t.text.c_str(), nullptr, 0);
         }
         toks.push_back(std::move(t));
         i = j;
         continue;
      }

      Token t;
      t.line = line;
      auto match2 = [&](char c1, char c2, TokKind k) -> bool {
         if (i + 1 < n && src[i] == c1 && src[i + 1] == c2) {
            t.kind = k;
            t.text = src.substr(i, 2);
            i += 2;
            return true;
         }
         return false;
      };
      if (i + 2 < n && src[i] == '<' && src[i + 1] == '<' && src[i + 2] == '=') {
         t.kind = TokKind::ShlAssign; t.text = "<<="; i += 3;
      } else if (i + 2 < n && src[i] == '>' && src[i + 1] == '>' && src[i + 2] == '=') {
         t.kind = TokKind::ShrAssign; t.text = ">>="; i += 3;
      } else if (match2('+', '+', TokKind::PlusPlus) ||
                 match2('-', '-', TokKind::MinusMinus) ||
                 match2('+', '=', TokKind::PlusAssign) ||
                 match2('-', '=', TokKind::MinusAssign) ||
                 match2('*', '=', TokKind::StarAssign) ||
                 match2('/', '=', TokKind::SlashAssign) ||
                 match2('%', '=', TokKind::PercentAssign) ||
                 match2('&', '=', TokKind::AmpAssign) ||
                 match2('|', '=', TokKind::PipeAssign) ||
                 match2('^', '=', TokKind::CaretAssign) ||
                 match2('=', '=', TokKind::Eq) ||
                 match2('!', '=', TokKind::Ne) ||
                 match2('<', '=', TokKind::Le) ||
                 match2('>', '=', TokKind::Ge) ||
                 match2('&', '&', TokKind::AndAnd) ||
                 match2('|', '|', TokKind::OrOr) ||
                 match2('<', '<', TokKind::Shl) ||
                 match2('>', '>', TokKind::Shr)) {
         /* matched */
      } else {
         t.text = std::string(1, c);
         ++i;
         switch (c) {
         case '(': t.kind = TokKind::LParen; break;
         case ')': t.kind = TokKind::RParen; break;
         case '{': t.kind = TokKind::LBrace; break;
         case '}': t.kind = TokKind::RBrace; break;
         case '[': t.kind = TokKind::LBracket; break;
         case ']': t.kind = TokKind::RBracket; break;
         case ';': t.kind = TokKind::Semicolon; break;
         case ',': t.kind = TokKind::Comma; break;
         case '.': t.kind = TokKind::Dot; break;
         case '?': t.kind = TokKind::Question; break;
         case ':': t.kind = TokKind::Colon; break;
         case '+': t.kind = TokKind::Plus; break;
         case '-': t.kind = TokKind::Minus; break;
         case '*': t.kind = TokKind::Star; break;
         case '/': t.kind = TokKind::Slash; break;
         case '%': t.kind = TokKind::Percent; break;
         case '&': t.kind = TokKind::Amp; break;
         case '|': t.kind = TokKind::Pipe; break;
         case '^': t.kind = TokKind::Caret; break;
         case '~': t.kind = TokKind::Tilde; break;
         case '!': t.kind = TokKind::Bang; break;
         case '=': t.kind = TokKind::Assign; break;
         case '<': t.kind = TokKind::Lt; break;
         case '>': t.kind = TokKind::Gt; break;
         default: continue;
         }
      }
      toks.push_back(std::move(t));
   }
   Token eof;
   eof.kind = TokKind::Eof;
   eof.line = line;
   toks.push_back(eof);
   return toks;
}

static bool IsTypeKeyword(const std::string &s)
{
   return s == "void" || s == "bool" || s == "char" || s == "uchar" ||
          s == "short" || s == "ushort" || s == "int" || s == "uint" ||
          s == "long" || s == "ulong" || s == "float" || s == "double" ||
          s == "int2" || s == "int4" || s == "uint4" || s == "float4" ||
          s == "image2d_t" || s == "image3d_t" || s == "sampler_t" ||
          s == "read_only" || s == "__read_only" || s == "write_only" || s == "__write_only" ||
          s == "read_write" || s == "__read_write" ||
          s == "size_t" || s == "ptrdiff_t" || s == "intptr_t" || s == "uintptr_t" ||
          s == "signed" || s == "unsigned" || s == "const" || s == "volatile" ||
          s == "restrict" || s == "__restrict" || s == "__global" || s == "global" ||
          s == "__local" || s == "local" || s == "__private" || s == "private" ||
          s == "__constant" || s == "constant";
}

class OpenClNirCompiler {
public:
   const std::vector<Token> &toks;
   size_t pos = 0;
   nir_builder b = {};
   nir_shader *nir = nullptr;
   std::string error;
   std::vector<ClParam> params;
   std::unordered_map<std::string, size_t> param_map;
   std::vector<std::unordered_map<std::string, ClLocalVar>> scopes;
   uint32_t reqd_local[3] = {0, 0, 0};
   uint32_t shared_bytes = 0;

   explicit OpenClNirCompiler(const std::vector<Token> &t) : toks(t) {}

   const Token &Peek(size_t off = 0) const
   {
      size_t idx = pos + off;
      return (idx < toks.size()) ? toks[idx] : toks.back();
   }

   const Token &Advance()
   {
      const Token &t = Peek();
      if (pos + 1 < toks.size()) ++pos;
      return t;
   }

   bool Check(TokKind k) const { return Peek().kind == k; }
   bool CheckIdent(const char *s) const { return Peek().kind == TokKind::Ident && Peek().text == s; }

   bool Match(TokKind k)
   {
      if (Check(k)) { Advance(); return true; }
      return false;
   }

   bool Expect(TokKind k, const char *what)
   {
      if (Match(k)) return true;
      Fail(std::string("expected ") + what + " near '" + Peek().text + "'");
      return false;
   }

   void Fail(const std::string &msg)
   {
      if (error.empty()) {
         char linebuf[32];
         snprintf(linebuf, sizeof linebuf, "line %u: ", Peek().line);
         error = std::string(linebuf) + msg;
      }
   }

   void PushScope() { scopes.emplace_back(); }
   void PopScope() { if (!scopes.empty()) scopes.pop_back(); }

   ClLocalVar *LookupLocal(const std::string &name)
   {
      for (int i = (int)scopes.size() - 1; i >= 0; --i) {
         auto it = scopes[i].find(name);
         if (it != scopes[i].end()) return &it->second;
      }
      return nullptr;
   }

   ClParam *LookupParam(const std::string &name)
   {
      auto it = param_map.find(name);
      if (it == param_map.end()) return nullptr;
      return &params[it->second];
   }

   /* Type conversion helpers */
   nir_def *ToBool(ClVal v)
   {
      if (!v.def) return nir_imm_false(&b);
      if (v.type == ClValType::Bool && v.def->bit_size == 1) return v.def;
      if (v.type == ClValType::Float) return nir_fneu(&b, v.def, nir_imm_float(&b, 0.0f));
      return nir_ine_imm(&b, v.def, 0);
   }

   nir_def *ToI32(ClVal v)
   {
      if (!v.def) return nir_imm_int(&b, 0);
      if (v.type == ClValType::Bool || v.def->bit_size == 1) return nir_b2i32(&b, v.def);
      if (v.type == ClValType::Float) return nir_f2i32(&b, v.def);
      return v.def;
   }

   nir_def *ToU32(ClVal v)
   {
      if (!v.def) return nir_imm_int(&b, 0);
      if (v.type == ClValType::Bool || v.def->bit_size == 1) return nir_b2i32(&b, v.def);
      if (v.type == ClValType::Float) return nir_f2u32(&b, v.def);
      return v.def;
   }

   nir_def *ToF32(ClVal v)
   {
      if (!v.def) return nir_imm_float(&b, 0.0f);
      if (v.type == ClValType::Float) return v.def;
      if (v.type == ClValType::Bool || v.def->bit_size == 1) return nir_b2f32(&b, v.def);
      if (v.type == ClValType::Uint) return nir_u2f32(&b, v.def);
      return nir_i2f32(&b, v.def);
   }

   ClVal CastTo(ClVal v, ClValType dst)
   {
      if (v.type == dst) return v;
      switch (dst) {
      case ClValType::Bool:  return {ToBool(v), ClValType::Bool};
      case ClValType::Int:   return {ToI32(v), ClValType::Int};
      case ClValType::Uint:  return {ToU32(v), ClValType::Uint};
      case ClValType::Float: return {ToF32(v), ClValType::Float};
      default: return v;
      }
   }

   ClValType CommonArithType(ClValType a, ClValType btype)
   {
      if (a == ClValType::Float || btype == ClValType::Float) return ClValType::Float;
      if (a == ClValType::Uint || btype == ClValType::Uint) return ClValType::Uint;
      return ClValType::Int;
   }

   nir_def *LoadUboU32(uint32_t byte_offset)
   {
      return nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, (int)byte_offset),
                          .align_mul = 4, .align_offset = 0, .range_base = 0, .range = ~0u);
   }

   ClVal LoadSsboElem(const ClParam &p, nir_def *idx)
   {
      if (p.elem_size == 1) {
         nir_def *word_idx = nir_ushr_imm(&b, idx, 2);
         nir_def *byte_off = nir_ishl_imm(&b, word_idx, 2);
         nir_def *word = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, (int)p.ssbo_index), byte_off,
                                       .align_mul = 4, .align_offset = 0);
         nir_def *shift = nir_ishl_imm(&b, nir_iand_imm(&b, idx, 3), 3);
         nir_def *val = nir_iand_imm(&b, nir_ushr(&b, word, shift), 0xFF);
         if (p.elem_type == ClValType::Int)
            val = nir_ishr_imm(&b, nir_ishl_imm(&b, val, 24), 24);
         return {val, p.elem_type};
      }
      if (p.elem_size == 2) {
         nir_def *word_idx = nir_ushr_imm(&b, idx, 1);
         nir_def *byte_off = nir_ishl_imm(&b, word_idx, 2);
         nir_def *word = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, (int)p.ssbo_index), byte_off,
                                       .align_mul = 4, .align_offset = 0);
         nir_def *shift = nir_ishl_imm(&b, nir_iand_imm(&b, idx, 1), 4);
         nir_def *val = nir_iand_imm(&b, nir_ushr(&b, word, shift), 0xFFFF);
         if (p.elem_type == ClValType::Int)
            val = nir_ishr_imm(&b, nir_ishl_imm(&b, val, 16), 16);
         return {val, p.elem_type};
      }
      nir_def *byte_off = nir_ishl_imm(&b, idx, 2);
      nir_def *val = nir_load_ssbo(&b, 1, 32, nir_imm_int(&b, (int)p.ssbo_index), byte_off,
                                   .align_mul = 4, .align_offset = 0);
      return {val, p.elem_type};
   }

   void StoreSsboElem(const ClParam &p, nir_def *idx, ClVal val)
   {
      val = CastTo(val, p.elem_type);
      if (p.elem_size == 1) {
         /* Read-modify-write 32-bit word via atomic or byte store (safe for aligned/strided) */
         nir_def *byte_off = idx;
         nir_def *v8 = nir_u2u8(&b, val.def);
         nir_store_ssbo(&b, v8, nir_imm_int(&b, (int)p.ssbo_index), byte_off,
                        .write_mask = 1, .align_mul = 1, .align_offset = 0);
         return;
      }
      if (p.elem_size == 2) {
         nir_def *byte_off = nir_ishl_imm(&b, idx, 1);
         nir_def *v16 = nir_u2u16(&b, val.def);
         nir_store_ssbo(&b, v16, nir_imm_int(&b, (int)p.ssbo_index), byte_off,
                        .write_mask = 1, .align_mul = 2, .align_offset = 0);
         return;
      }
      nir_def *byte_off = nir_ishl_imm(&b, idx, 2);
      nir_store_ssbo(&b, val.def, nir_imm_int(&b, (int)p.ssbo_index), byte_off,
                     .write_mask = 1, .align_mul = 4, .align_offset = 0);
   }

   void ParseAttribute()
   {
      while (CheckIdent("__attribute__")) {
         Advance();
         if (!Match(TokKind::LParen)) break;
         int depth = 1;
         while (depth > 0 && !Check(TokKind::Eof)) {
            if (CheckIdent("reqd_work_group_size")) {
               Advance();
               if (Match(TokKind::LParen)) {
                  if (Check(TokKind::IntLit)) { reqd_local[0] = (uint32_t)Advance().ival; }
                  Match(TokKind::Comma);
                  if (Check(TokKind::IntLit)) { reqd_local[1] = (uint32_t)Advance().ival; }
                  Match(TokKind::Comma);
                  if (Check(TokKind::IntLit)) { reqd_local[2] = (uint32_t)Advance().ival; }
                  Match(TokKind::RParen);
               }
            } else {
               if (Check(TokKind::LParen)) ++depth;
               else if (Check(TokKind::RParen)) --depth;
               Advance();
            }
         }
      }
   }

   bool ParseTypeSpec(ClValType &out_type, uint32_t &out_size, bool &is_global, bool &is_local, bool &is_ptr,
                      SunxiPvrClArgKind *out_special = nullptr)
   {
      is_global = false;
      is_local = false;
      is_ptr = false;
      if (out_special) *out_special = SUNXI_CL_ARG_SCALAR;
      out_type = ClValType::Int;
      out_size = 4;
      bool saw_unsigned = false;
      bool saw_type = false;

      while (Check(TokKind::Ident) && IsTypeKeyword(Peek().text)) {
         std::string kw = Advance().text;
         if (kw == "__global" || kw == "global" || kw == "__constant" || kw == "constant") {
            is_global = true;
         } else if (kw == "__local" || kw == "local") {
            is_local = true;
         } else if (kw == "unsigned") {
            saw_unsigned = true;
            saw_type = true;
            out_type = ClValType::Uint;
         } else if (kw == "signed" || kw == "const" || kw == "volatile" ||
                    kw == "restrict" || kw == "__restrict" || kw == "__private" || kw == "private" ||
                    kw == "read_only" || kw == "__read_only" || kw == "write_only" || kw == "__write_only" ||
                    kw == "read_write" || kw == "__read_write") {
            /* qualifier */
         } else if (kw == "image2d_t") {
            out_type = ClValType::Void; out_size = 8; saw_type = true;
            if (out_special) *out_special = SUNXI_CL_ARG_IMAGE2D;
         } else if (kw == "image3d_t") {
            out_type = ClValType::Void; out_size = 8; saw_type = true;
            if (out_special) *out_special = SUNXI_CL_ARG_IMAGE3D;
         } else if (kw == "sampler_t") {
            out_type = ClValType::Uint; out_size = 8; saw_type = true;
            if (out_special) *out_special = SUNXI_CL_ARG_SAMPLER;
         } else if (kw == "int2") {
            out_type = ClValType::Int2; out_size = 8; saw_type = true;
         } else if (kw == "int4") {
            out_type = ClValType::Int4; out_size = 16; saw_type = true;
         } else if (kw == "uint4") {
            out_type = ClValType::Uint4; out_size = 16; saw_type = true;
         } else if (kw == "float4") {
            out_type = ClValType::Float4; out_size = 16; saw_type = true;
         } else if (kw == "void") {
            out_type = ClValType::Void; saw_type = true;
         } else if (kw == "bool") {
            out_type = ClValType::Bool; out_size = 4; saw_type = true;
         } else if (kw == "char") {
            out_type = saw_unsigned ? ClValType::Uint : ClValType::Int; out_size = 1; saw_type = true;
         } else if (kw == "uchar") {
            out_type = ClValType::Uint; out_size = 1; saw_type = true;
         } else if (kw == "short") {
            out_type = saw_unsigned ? ClValType::Uint : ClValType::Int; out_size = 2; saw_type = true;
         } else if (kw == "ushort") {
            out_type = ClValType::Uint; out_size = 2; saw_type = true;
         } else if (kw == "int" || kw == "long" || kw == "ptrdiff_t" || kw == "intptr_t") {
            out_type = saw_unsigned ? ClValType::Uint : ClValType::Int; out_size = 4; saw_type = true;
         } else if (kw == "uint" || kw == "ulong" || kw == "size_t" || kw == "uintptr_t") {
            out_type = ClValType::Uint; out_size = 4; saw_type = true;
         } else if (kw == "float" || kw == "double") {
            out_type = ClValType::Float; out_size = 4; saw_type = true;
         }
      }
      while (Match(TokKind::Star)) {
         is_ptr = true;
         while (CheckIdent("const") || CheckIdent("restrict") || CheckIdent("__restrict") || CheckIdent("volatile"))
            Advance();
      }
      return saw_type;
   }

   bool FindAndParseKernelHeader(const char *entryName)
   {
      while (!Check(TokKind::Eof)) {
         if (CheckIdent("__kernel") || CheckIdent("kernel")) {
            Advance();
            reqd_local[0] = reqd_local[1] = reqd_local[2] = 0;
            ParseAttribute();
            if (CheckIdent("void")) Advance();
            ParseAttribute();
            if (!Check(TokKind::Ident)) continue;
            std::string name = Advance().text;
            ParseAttribute();
            if (!Match(TokKind::LParen)) continue;
            if (!entryName || !entryName[0] || name == entryName) {
               uint32_t ssbo_idx = 0;
               uint32_t img_idx = 0;
               uint32_t ubo_off = kClUboHeaderBytes;
               if (!Check(TokKind::RParen)) {
                  for (;;) {
                     ClValType et = ClValType::Int;
                     uint32_t es = 4;
                     bool is_glob = false, is_loc = false, is_ptr = false;
                     SunxiPvrClArgKind sp = SUNXI_CL_ARG_SCALAR;
                     if (!ParseTypeSpec(et, es, is_glob, is_loc, is_ptr, &sp)) {
                        Fail("invalid kernel parameter type");
                        return false;
                     }
                     std::string pname;
                     if (Check(TokKind::Ident)) pname = Advance().text;
                     ClParam p;
                     p.name = pname;
                     p.elem_type = et;
                     p.elem_size = es;
                     if (sp == SUNXI_CL_ARG_IMAGE2D || sp == SUNXI_CL_ARG_IMAGE3D) {
                        p.kind = sp;
                        p.ssbo_index = img_idx++;
                     } else if (sp == SUNXI_CL_ARG_SAMPLER) {
                        p.kind = SUNXI_CL_ARG_SAMPLER;
                     } else if (is_ptr && is_loc) {
                        p.kind = SUNXI_CL_ARG_LOCAL;
                     } else if (is_ptr || is_glob) {
                        p.kind = SUNXI_CL_ARG_BUFFER;
                        p.ssbo_index = ssbo_idx++;
                     } else {
                        p.kind = SUNXI_CL_ARG_SCALAR;
                        p.ubo_offset = ubo_off;
                        ubo_off += 4u;
                     }
                     if (params.size() >= SUNXI_CL_MAX_ARGS) {
                        Fail("too many kernel arguments");
                        return false;
                     }
                     param_map[p.name] = params.size();
                     params.push_back(std::move(p));
                     if (!Match(TokKind::Comma)) break;
                  }
               }
               if (!Expect(TokKind::RParen, "')' after kernel parameter list")) return false;
               ParseAttribute();
               if (!Check(TokKind::LBrace)) {
                  Fail("expected '{' for kernel body");
                  return false;
               }
               return true;
            }
         } else {
            Advance();
         }
      }
      Fail(std::string("kernel '") + (entryName ? entryName : "") + "' not found");
      return false;
   }

   /* Expression parsing */
   ClVal ParseBuiltinCall(const std::string &fn)
   {
      std::vector<ClVal> args;
      if (!Check(TokKind::RParen)) {
         for (;;) {
            args.push_back(ParseAssignExpr());
            if (!Match(TokKind::Comma)) break;
         }
      }
      Expect(TokKind::RParen, "')'");

      auto getDim = [&](size_t idx) -> unsigned {
         if (idx >= args.size() || !args[idx].def) return 0;
         if (nir_src_is_const(nir_src_for_ssa(args[idx].def))) {
            unsigned d = nir_src_as_uint(nir_src_for_ssa(args[idx].def));
            return (d < 3) ? d : 0;
         }
         return 0;
      };

      if (fn == "get_global_id") {
         unsigned d = getDim(0);
         nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), d);
         nir_def *off = LoadUboU32(d * 4u);
         return {nir_iadd(&b, gid, off), ClValType::Uint};
      }
      if (fn == "get_local_id") {
         unsigned d = getDim(0);
         return {nir_channel(&b, nir_load_local_invocation_id(&b), d), ClValType::Uint};
      }
      if (fn == "get_group_id") {
         unsigned d = getDim(0);
         return {nir_channel(&b, nir_load_workgroup_id(&b), d), ClValType::Uint};
      }
      if (fn == "get_local_size") {
         unsigned d = getDim(0);
         return {nir_imm_int(&b, (int)nir->info.workgroup_size[d]), ClValType::Uint};
      }
      if (fn == "get_num_groups") {
         unsigned d = getDim(0);
         return {nir_channel(&b, nir_load_num_workgroups(&b), d), ClValType::Uint};
      }
      if (fn == "get_global_size") {
         unsigned d = getDim(0);
         return {LoadUboU32(16u + d * 4u), ClValType::Uint};
      }
      if (fn == "get_global_offset") {
         unsigned d = getDim(0);
         return {LoadUboU32(d * 4u), ClValType::Uint};
      }
      if (fn == "get_work_dim") {
         return {LoadUboU32(12u), ClValType::Uint};
      }
      if (fn == "barrier" || fn == "work_group_barrier" || fn == "mem_fence") {
         nir_barrier(&b, SCOPE_WORKGROUP, SCOPE_WORKGROUP,
                     (nir_memory_semantics)(NIR_MEMORY_ACQ_REL | NIR_MEMORY_MAKE_AVAILABLE | NIR_MEMORY_MAKE_VISIBLE),
                     (nir_variable_mode)(nir_var_mem_shared | nir_var_mem_ssbo));
         return {nir_imm_int(&b, 0), ClValType::Void};
      }

      /* Unary math */
      if (args.size() == 1) {
         if (fn == "sqrt" || fn == "native_sqrt")   return {nir_fsqrt(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "rsqrt" || fn == "native_rsqrt") return {nir_frsq(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "fabs")  return {nir_fabs(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "abs")   return (args[0].type == ClValType::Float)
                                   ? ClVal{nir_fabs(&b, args[0].def), ClValType::Float}
                                   : ClVal{nir_iabs(&b, ToI32(args[0])), ClValType::Int};
         if (fn == "floor") return {nir_ffloor(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "ceil")  return {nir_fceil(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "trunc") return {nir_ftrunc(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "round" || fn == "rint") return {nir_fround_even(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "sin" || fn == "native_sin") return {nir_fsin(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "cos" || fn == "native_cos") return {nir_fcos(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "tan") {
            nir_def *x = ToF32(args[0]);
            return {nir_fdiv(&b, nir_fsin(&b, x), nir_fcos(&b, x)), ClValType::Float};
         }
         if (fn == "exp2" || fn == "native_exp2") return {nir_fexp2(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "log2" || fn == "native_log2") return {nir_flog2(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "exp" || fn == "native_exp")
            return {nir_fexp2(&b, nir_fmul_imm(&b, ToF32(args[0]), 1.4426950408889634f)), ClValType::Float};
         if (fn == "log" || fn == "native_log")
            return {nir_fmul_imm(&b, nir_flog2(&b, ToF32(args[0])), 0.6931471805599453f), ClValType::Float};
         if (fn == "sign")  return {nir_fsign(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "fract") return {nir_ffract(&b, ToF32(args[0])), ClValType::Float};
         if (fn == "as_float") return {args[0].def, ClValType::Float};
         if (fn == "as_int")   return {args[0].def, ClValType::Int};
         if (fn == "as_uint")  return {args[0].def, ClValType::Uint};
         if (fn == "convert_float") return {ToF32(args[0]), ClValType::Float};
         if (fn == "convert_int")   return {ToI32(args[0]), ClValType::Int};
         if (fn == "convert_uint")  return {ToU32(args[0]), ClValType::Uint};
      }

      /* Binary math */
      if (args.size() == 2) {
         if (fn == "fmin") return {nir_fmin(&b, ToF32(args[0]), ToF32(args[1])), ClValType::Float};
         if (fn == "fmax") return {nir_fmax(&b, ToF32(args[0]), ToF32(args[1])), ClValType::Float};
         if (fn == "min") {
            ClValType ct = CommonArithType(args[0].type, args[1].type);
            if (ct == ClValType::Float) return {nir_fmin(&b, ToF32(args[0]), ToF32(args[1])), ClValType::Float};
            if (ct == ClValType::Uint)  return {nir_umin(&b, ToU32(args[0]), ToU32(args[1])), ClValType::Uint};
            return {nir_imin(&b, ToI32(args[0]), ToI32(args[1])), ClValType::Int};
         }
         if (fn == "max") {
            ClValType ct = CommonArithType(args[0].type, args[1].type);
            if (ct == ClValType::Float) return {nir_fmax(&b, ToF32(args[0]), ToF32(args[1])), ClValType::Float};
            if (ct == ClValType::Uint)  return {nir_umax(&b, ToU32(args[0]), ToU32(args[1])), ClValType::Uint};
            return {nir_imax(&b, ToI32(args[0]), ToI32(args[1])), ClValType::Int};
         }
         if (fn == "pow" || fn == "pown" || fn == "powr") {
            return {nir_fexp2(&b, nir_fmul(&b, nir_flog2(&b, ToF32(args[0])), ToF32(args[1]))), ClValType::Float};
         }
         if (fn == "step") {
            nir_def *cond = nir_fge(&b, ToF32(args[1]), ToF32(args[0]));
            return {nir_bcsel(&b, cond, nir_imm_float(&b, 1.0f), nir_imm_float(&b, 0.0f)), ClValType::Float};
         }
      }

      /* Ternary math */
      if (args.size() == 3) {
         if (fn == "fma" || fn == "mad") {
            return {nir_ffma(&b, ToF32(args[0]), ToF32(args[1]), ToF32(args[2])), ClValType::Float};
         }
         if (fn == "clamp") {
            ClValType ct = CommonArithType(args[0].type, CommonArithType(args[1].type, args[2].type));
            if (ct == ClValType::Float)
               return {nir_fmin(&b, nir_fmax(&b, ToF32(args[0]), ToF32(args[1])), ToF32(args[2])), ClValType::Float};
            if (ct == ClValType::Uint)
               return {nir_umin(&b, nir_umax(&b, ToU32(args[0]), ToU32(args[1])), ToU32(args[2])), ClValType::Uint};
            return {nir_imin(&b, nir_imax(&b, ToI32(args[0]), ToI32(args[1])), ToI32(args[2])), ClValType::Int};
         }
         if (fn == "mix") {
            nir_def *x = ToF32(args[0]), *y = ToF32(args[1]), *a = ToF32(args[2]);
            return {nir_ffma(&b, a, nir_fsub(&b, y, x), x), ClValType::Float};
         }
         if (fn == "select") {
            ClValType ct = CommonArithType(args[0].type, args[1].type);
            nir_def *c = ToBool(args[2]);
            return {nir_bcsel(&b, c, CastTo(args[1], ct).def, CastTo(args[0], ct).def), ct};
         }
      }

      Fail("unsupported OpenCL builtin: " + fn);
      return {nir_imm_int(&b, 0), ClValType::Int};
   }

   /* Handle read_image*, write_image*, get_image_width/height/depth */
   bool TryParseImageCall(const std::string &fn, ClVal &out)
   {
      const bool isGetW = (fn == "get_image_width");
      const bool isGetH = (fn == "get_image_height");
      const bool isGetD = (fn == "get_image_depth");
      const bool isReadF = (fn == "read_imagef");
      const bool isReadUi = (fn == "read_imageui");
      const bool isReadI = (fn == "read_imagei");
      const bool isWriteF = (fn == "write_imagef");
      const bool isWriteUi = (fn == "write_imageui");
      const bool isWriteI = (fn == "write_imagei");
      if (!isGetW && !isGetH && !isGetD &&
          !isReadF && !isReadUi && !isReadI &&
          !isWriteF && !isWriteUi && !isWriteI)
         return false;

      if (!Check(TokKind::Ident)) { Fail(fn + " expects image parameter"); return true; }
      std::string iname = Advance().text;
      ClParam *p = LookupParam(iname);
      if (!p || (p->kind != SUNXI_CL_ARG_IMAGE2D && p->kind != SUNXI_CL_ARG_IMAGE3D)) {
         Fail(fn + " first arg must be image2d_t or image3d_t");
         return true;
      }
      const enum glsl_sampler_dim dim = (p->kind == SUNXI_CL_ARG_IMAGE3D) ? GLSL_SAMPLER_DIM_3D : GLSL_SAMPLER_DIM_2D;
      nir_def *idx = nir_imm_int(&b, (int)p->ssbo_index);

      if (isGetW || isGetH || isGetD) {
         Expect(TokKind::RParen, "')'");
         unsigned comps = (dim == GLSL_SAMPLER_DIM_3D) ? 3u : 2u;
         nir_def *sz = nir_image_size(&b, comps, 32, idx, nir_imm_int(&b, 0),
                                      .image_dim = dim, .image_array = false);
         unsigned ch = isGetW ? 0u : (isGetH ? 1u : 2u);
         nir_def *res = (ch < comps) ? nir_channel(&b, sz, ch) : nir_imm_int(&b, 1);
         out = {res, ClValType::Int};
         return true;
      }

      auto makeCoord4 = [&](const ClVal &cv) -> nir_def * {
         if (cv.def->num_components == 4) return cv.def;
         if (cv.def->num_components == 2) {
            return nir_vec4(&b, nir_channel(&b, cv.def, 0), nir_channel(&b, cv.def, 1),
                            nir_imm_int(&b, 0), nir_imm_int(&b, 0));
         }
         nir_def *s = ToI32(cv);
         return nir_vec4(&b, s, nir_imm_int(&b, 0), nir_imm_int(&b, 0), nir_imm_int(&b, 0));
      };

      Expect(TokKind::Comma, "','");
      if (isReadF || isReadUi || isReadI) {
         /* Optional sampler argument: read_imagef(img, sampler, coord) or read_imagef(img, coord) */
         if (Check(TokKind::Ident)) {
            ClParam *sp = LookupParam(Peek().text);
            if (sp && sp->kind == SUNXI_CL_ARG_SAMPLER) {
               Advance();
               Expect(TokKind::Comma, "','");
            }
         }
         ClVal coord = ParseAssignExpr();
         Expect(TokKind::RParen, "')'");
         nir_alu_type dt = isReadF ? nir_type_float32 : (isReadUi ? nir_type_uint32 : nir_type_int32);
         nir_def *res = nir_image_load(&b, 4, 32, idx, makeCoord4(coord),
                                       nir_undef(&b, 1, 32), nir_imm_int(&b, 0),
                                       .image_dim = dim, .image_array = false,
                                       .format = PIPE_FORMAT_NONE, .dest_type = dt);
         out = {res, isReadF ? ClValType::Float4 : (isReadUi ? ClValType::Uint4 : ClValType::Int4)};
         return true;
      }

      /* write_image*(img, coord, color) */
      ClVal coord = ParseAssignExpr();
      Expect(TokKind::Comma, "','");
      ClVal val = ParseAssignExpr();
      Expect(TokKind::RParen, "')'");
      nir_def *v4 = val.def;
      if (v4->num_components != 4) {
         nir_def *s = isWriteF ? ToF32(val) : (isWriteUi ? ToU32(val) : ToI32(val));
         v4 = nir_vec4(&b, s, s, s, s);
      }
      nir_alu_type st = isWriteF ? nir_type_float32 : (isWriteUi ? nir_type_uint32 : nir_type_int32);
      nir_image_store(&b, idx, makeCoord4(coord), nir_undef(&b, 1, 32), v4, nir_imm_int(&b, 0),
                      .image_dim = dim, .image_array = false,
                      .format = PIPE_FORMAT_NONE, .src_type = st);
      out = {nir_imm_int(&b, 0), ClValType::Void};
      return true;
   }

   /* Handle atomic_*( &buf[idx], val ) or atomic_*( buf + idx, val ) */
   bool TryParseAtomicCall(const std::string &fn, ClVal &out)
   {
      nir_atomic_op op;
      bool is_unary = false;
      if (fn == "atomic_add")      op = nir_atomic_op_iadd;
      else if (fn == "atomic_sub") op = nir_atomic_op_iadd; /* negate val */
      else if (fn == "atomic_xchg") op = nir_atomic_op_xchg;
      else if (fn == "atomic_min") op = nir_atomic_op_imin;
      else if (fn == "atomic_max") op = nir_atomic_op_imax;
      else if (fn == "atomic_and") op = nir_atomic_op_iand;
      else if (fn == "atomic_or")  op = nir_atomic_op_ior;
      else if (fn == "atomic_xor") op = nir_atomic_op_ixor;
      else if (fn == "atomic_inc") { op = nir_atomic_op_iadd; is_unary = true; }
      else if (fn == "atomic_dec") { op = nir_atomic_op_iadd; is_unary = true; }
      else return false;

      Match(TokKind::Amp);
      if (!Check(TokKind::Ident)) { Fail("atomic expects global buffer"); return true; }
      std::string bname = Advance().text;
      ClParam *p = LookupParam(bname);
      if (!p || p->kind != SUNXI_CL_ARG_BUFFER) { Fail("atomic target must be __global buffer"); return true; }
      nir_def *idx = nir_imm_int(&b, 0);
      if (Match(TokKind::LBracket)) {
         idx = ToU32(ParseAssignExpr());
         Expect(TokKind::RBracket, "']'");
      } else if (Match(TokKind::Plus)) {
         idx = ToU32(ParseAssignExpr());
      }
      nir_def *data = nir_imm_int(&b, (fn == "atomic_dec") ? -1 : 1);
      if (!is_unary) {
         Expect(TokKind::Comma, "','");
         ClVal dv = ParseAssignExpr();
         data = ToI32(dv);
         if (fn == "atomic_sub") data = nir_ineg(&b, data);
      }
      Expect(TokKind::RParen, "')'");
      if (p->elem_type == ClValType::Uint) {
         if (op == nir_atomic_op_imin) op = nir_atomic_op_umin;
         if (op == nir_atomic_op_imax) op = nir_atomic_op_umax;
      }
      nir_def *byte_off = nir_ishl_imm(&b, idx, 2);
      nir_def *res = nir_ssbo_atomic(&b, 32, nir_imm_int(&b, (int)p->ssbo_index), byte_off, data,
                                     .atomic_op = op);
      out = {res, p->elem_type};
      return true;
   }

   ClVal ParsePrimary()
   {
      if (!error.empty()) return {nir_imm_int(&b, 0), ClValType::Int};
      if (Check(TokKind::IntLit)) {
         Token t = Advance();
         return {nir_imm_int(&b, (int32_t)t.ival), t.is_unsigned ? ClValType::Uint : ClValType::Int};
      }
      if (Check(TokKind::FloatLit)) {
         Token t = Advance();
         return {nir_imm_float(&b, (float)t.fval), ClValType::Float};
      }
      if (CheckIdent("true")) { Advance(); return {nir_imm_true(&b), ClValType::Bool}; }
      if (CheckIdent("false")) { Advance(); return {nir_imm_false(&b), ClValType::Bool}; }

      if (Match(TokKind::LParen)) {
         ClVal v = ParseAssignExpr();
         Expect(TokKind::RParen, "')'");
         return v;
      }

      if (Check(TokKind::Ident)) {
         std::string id = Advance().text;
         if (Match(TokKind::LParen)) {
            ClVal imgv;
            if (TryParseImageCall(id, imgv)) return imgv;
            ClVal atom;
            if (TryParseAtomicCall(id, atom)) return atom;
            return ParseBuiltinCall(id);
         }
         if (ClLocalVar *lv = LookupLocal(id)) {
            if (lv->is_array) {
               Expect(TokKind::LBracket, "'['");
               nir_def *idx = ToU32(ParseAssignExpr());
               Expect(TokKind::RBracket, "']'");
               nir_deref_instr *d = nir_build_deref_array(&b, nir_build_deref_var(&b, lv->var), idx);
               return {nir_load_deref(&b, d), lv->type};
            }
            return {nir_load_var(&b, lv->var), lv->type};
         }
         if (ClParam *p = LookupParam(id)) {
            if (p->kind == SUNXI_CL_ARG_SCALAR) {
               return {LoadUboU32(p->ubo_offset), p->elem_type};
            }
            if (p->kind == SUNXI_CL_ARG_BUFFER) {
               Expect(TokKind::LBracket, "'[' for __global buffer");
               nir_def *idx = ToU32(ParseAssignExpr());
               Expect(TokKind::RBracket, "']'");
               return LoadSsboElem(*p, idx);
            }
            if (p->kind == SUNXI_CL_ARG_LOCAL && p->shared_var) {
               Expect(TokKind::LBracket, "'[' for __local buffer");
               nir_def *idx = ToU32(ParseAssignExpr());
               Expect(TokKind::RBracket, "']'");
               nir_deref_instr *d = nir_build_deref_array(&b, nir_build_deref_var(&b, p->shared_var), idx);
               return {nir_load_deref(&b, d), p->elem_type};
            }
         }
         Fail("unknown identifier '" + id + "'");
         return {nir_imm_int(&b, 0), ClValType::Int};
      }

      Fail("unexpected token '" + Peek().text + "'");
      return {nir_imm_int(&b, 0), ClValType::Int};
   }

   ClVal ParsePostfix()
   {
      /* Check postfix ++ / -- on a local variable */
      if (Check(TokKind::Ident) &&
          (Peek(1).kind == TokKind::PlusPlus || Peek(1).kind == TokKind::MinusMinus)) {
         std::string id = Peek().text;
         if (ClLocalVar *lv = LookupLocal(id)) {
            if (!lv->is_array) {
               Advance();
               bool inc = (Advance().kind == TokKind::PlusPlus);
               ClVal oldv = {nir_load_var(&b, lv->var), lv->type};
               nir_def *nv = (lv->type == ClValType::Float)
                                ? nir_fadd_imm(&b, oldv.def, inc ? 1.0f : -1.0f)
                                : nir_iadd_imm(&b, oldv.def, inc ? 1 : -1);
               nir_store_var(&b, lv->var, nv, 1);
               return oldv;
            }
         }
      }
      ClVal v = ParsePrimary();
      while (Match(TokKind::Dot)) {
         if (!Check(TokKind::Ident)) { Fail("expected swizzle after '.'"); break; }
         std::string sw = Advance().text;
         unsigned ch = 0;
         if (sw == "x" || sw == "r" || sw == "s0") ch = 0;
         else if (sw == "y" || sw == "g" || sw == "s1") ch = 1;
         else if (sw == "z" || sw == "b" || sw == "s2") ch = 2;
         else if (sw == "w" || sw == "a" || sw == "s3") ch = 3;
         else { Fail("unsupported vector component '." + sw + "'"); break; }
         if (v.def && ch < v.def->num_components) {
            v = {nir_channel(&b, v.def, ch), ClValElemType(v.type)};
         }
      }
      return v;
   }

   ClVal ParseUnary()
   {
      /* Check C-style cast or OpenCL vector literal: (type) expr  or  (float4)(a, b, c, d) */
      if (Check(TokKind::LParen) && Peek(1).kind == TokKind::Ident && IsTypeKeyword(Peek(1).text)) {
         size_t save = pos;
         Advance(); /* '(' */
         ClValType dt = ClValType::Int;
         uint32_t ds = 4;
         bool ig = false, il = false, ip = false;
         if (ParseTypeSpec(dt, ds, ig, il, ip) && Match(TokKind::RParen)) {
            if (ClValComps(dt) > 1u && Match(TokKind::LParen)) {
               std::vector<ClVal> elems;
               if (!Check(TokKind::RParen)) {
                  for (;;) {
                     elems.push_back(ParseAssignExpr());
                     if (!Match(TokKind::Comma)) break;
                  }
               }
               Expect(TokKind::RParen, "')'");
               const unsigned n = ClValComps(dt);
               const ClValType et = ClValElemType(dt);
               nir_def *comps[4] = {};
               for (unsigned i = 0; i < n; ++i) {
                  ClVal src = (i < elems.size()) ? elems[i] : (elems.empty() ? ClVal{nir_imm_int(&b, 0), et} : elems[0]);
                  comps[i] = CastTo(src, et).def;
               }
               nir_def *vec = (n == 2) ? nir_vec2(&b, comps[0], comps[1])
                                       : nir_vec4(&b, comps[0], comps[1], comps[2], comps[3]);
               return {vec, dt};
            }
            ClVal inner = ParseUnary();
            return CastTo(inner, dt);
         }
         pos = save;
      }

      if (Match(TokKind::Plus)) return ParseUnary();
      if (Match(TokKind::Minus)) {
         ClVal v = ParseUnary();
         if (v.type == ClValType::Float) return {nir_fneg(&b, v.def), ClValType::Float};
         return {nir_ineg(&b, ToI32(v)), ClValType::Int};
      }
      if (Match(TokKind::Bang)) {
         return {nir_inot(&b, ToBool(ParseUnary())), ClValType::Bool};
      }
      if (Match(TokKind::Tilde)) {
         ClVal v = ParseUnary();
         return {nir_inot(&b, ToU32(v)), v.type == ClValType::Uint ? ClValType::Uint : ClValType::Int};
      }
      if (Check(TokKind::PlusPlus) || Check(TokKind::MinusMinus)) {
         bool inc = (Advance().kind == TokKind::PlusPlus);
         if (Check(TokKind::Ident)) {
            ClLocalVar *lv = LookupLocal(Peek().text);
            if (lv && !lv->is_array) {
               Advance();
               nir_def *cur = nir_load_var(&b, lv->var);
               nir_def *nv = (lv->type == ClValType::Float)
                                ? nir_fadd_imm(&b, cur, inc ? 1.0f : -1.0f)
                                : nir_iadd_imm(&b, cur, inc ? 1 : -1);
               nir_store_var(&b, lv->var, nv, 1);
               return {nv, lv->type};
            }
         }
         Fail("prefix ++/-- requires local scalar variable");
         return {nir_imm_int(&b, 0), ClValType::Int};
      }
      return ParsePostfix();
   }

   ClVal ApplyBinaryOp(TokKind op, ClVal a, ClVal bv)
   {
      if (op == TokKind::AndAnd || op == TokKind::OrOr) {
         nir_def *ba = ToBool(a), *bb = ToBool(bv);
         return {op == TokKind::AndAnd ? nir_iand(&b, ba, bb) : nir_ior(&b, ba, bb), ClValType::Bool};
      }
      ClValType ct = CommonArithType(a.type, bv.type);
      nir_def *la = CastTo(a, ct).def;
      nir_def *rb = CastTo(bv, ct).def;
      switch (op) {
      case TokKind::Plus:
         return {ct == ClValType::Float ? nir_fadd(&b, la, rb) : nir_iadd(&b, la, rb), ct};
      case TokKind::Minus:
         return {ct == ClValType::Float ? nir_fsub(&b, la, rb) : nir_isub(&b, la, rb), ct};
      case TokKind::Star:
         return {ct == ClValType::Float ? nir_fmul(&b, la, rb) : nir_imul(&b, la, rb), ct};
      case TokKind::Slash:
         if (ct == ClValType::Float) return {nir_fdiv(&b, la, rb), ClValType::Float};
         if (ct == ClValType::Uint)  return {nir_udiv(&b, la, rb), ClValType::Uint};
         return {nir_idiv(&b, la, rb), ClValType::Int};
      case TokKind::Percent:
         if (ct == ClValType::Uint) return {nir_umod(&b, la, rb), ClValType::Uint};
         return {nir_irem(&b, la, rb), ClValType::Int};
      case TokKind::Shl: return {nir_ishl(&b, ToU32(a), ToU32(bv)), ct == ClValType::Uint ? ClValType::Uint : ClValType::Int};
      case TokKind::Shr:
         if (a.type == ClValType::Uint) return {nir_ushr(&b, ToU32(a), ToU32(bv)), ClValType::Uint};
         return {nir_ishr(&b, ToI32(a), ToU32(bv)), ClValType::Int};
      case TokKind::Amp:   return {nir_iand(&b, ToU32(a), ToU32(bv)), ct == ClValType::Uint ? ClValType::Uint : ClValType::Int};
      case TokKind::Pipe:  return {nir_ior(&b, ToU32(a), ToU32(bv)), ct == ClValType::Uint ? ClValType::Uint : ClValType::Int};
      case TokKind::Caret: return {nir_ixor(&b, ToU32(a), ToU32(bv)), ct == ClValType::Uint ? ClValType::Uint : ClValType::Int};
      case TokKind::Eq:
         return {ct == ClValType::Float ? nir_feq(&b, la, rb) : nir_ieq(&b, la, rb), ClValType::Bool};
      case TokKind::Ne:
         return {ct == ClValType::Float ? nir_fneu(&b, la, rb) : nir_ine(&b, la, rb), ClValType::Bool};
      case TokKind::Lt:
         if (ct == ClValType::Float) return {nir_flt(&b, la, rb), ClValType::Bool};
         if (ct == ClValType::Uint)  return {nir_ult(&b, la, rb), ClValType::Bool};
         return {nir_ilt(&b, la, rb), ClValType::Bool};
      case TokKind::Le:
         if (ct == ClValType::Float) return {nir_fge(&b, rb, la), ClValType::Bool};
         if (ct == ClValType::Uint)  return {nir_uge(&b, rb, la), ClValType::Bool};
         return {nir_ige(&b, rb, la), ClValType::Bool};
      case TokKind::Gt:
         if (ct == ClValType::Float) return {nir_flt(&b, rb, la), ClValType::Bool};
         if (ct == ClValType::Uint)  return {nir_ult(&b, rb, la), ClValType::Bool};
         return {nir_ilt(&b, rb, la), ClValType::Bool};
      case TokKind::Ge:
         if (ct == ClValType::Float) return {nir_fge(&b, la, rb), ClValType::Bool};
         if (ct == ClValType::Uint)  return {nir_uge(&b, la, rb), ClValType::Bool};
         return {nir_ige(&b, la, rb), ClValType::Bool};
      default:
         return a;
      }
   }

   int Precedence(TokKind k) const
   {
      switch (k) {
      case TokKind::OrOr:    return 1;
      case TokKind::AndAnd:  return 2;
      case TokKind::Pipe:    return 3;
      case TokKind::Caret:   return 4;
      case TokKind::Amp:     return 5;
      case TokKind::Eq:
      case TokKind::Ne:      return 6;
      case TokKind::Lt:
      case TokKind::Le:
      case TokKind::Gt:
      case TokKind::Ge:      return 7;
      case TokKind::Shl:
      case TokKind::Shr:     return 8;
      case TokKind::Plus:
      case TokKind::Minus:   return 9;
      case TokKind::Star:
      case TokKind::Slash:
      case TokKind::Percent: return 10;
      default: return -1;
      }
   }

   ClVal ParseBinary(int min_prec)
   {
      ClVal lhs = ParseUnary();
      while (error.empty()) {
         int prec = Precedence(Peek().kind);
         if (prec < min_prec) break;
         TokKind op = Advance().kind;
         ClVal rhs = ParseBinary(prec + 1);
         lhs = ApplyBinaryOp(op, lhs, rhs);
      }
      return lhs;
   }

   ClVal ParseCondExpr()
   {
      ClVal c = ParseBinary(1);
      if (Match(TokKind::Question)) {
         ClVal t = ParseAssignExpr();
         Expect(TokKind::Colon, "':'");
         ClVal f = ParseCondExpr();
         ClValType ct = CommonArithType(t.type, f.type);
         return {nir_bcsel(&b, ToBool(c), CastTo(t, ct).def, CastTo(f, ct).def), ct};
      }
      return c;
   }

   static bool IsAssignOp(TokKind k, TokKind &bin_out)
   {
      switch (k) {
      case TokKind::Assign:        bin_out = TokKind::Assign;  return true;
      case TokKind::PlusAssign:    bin_out = TokKind::Plus;    return true;
      case TokKind::MinusAssign:   bin_out = TokKind::Minus;   return true;
      case TokKind::StarAssign:    bin_out = TokKind::Star;    return true;
      case TokKind::SlashAssign:   bin_out = TokKind::Slash;   return true;
      case TokKind::PercentAssign: bin_out = TokKind::Percent; return true;
      case TokKind::AmpAssign:     bin_out = TokKind::Amp;     return true;
      case TokKind::PipeAssign:    bin_out = TokKind::Pipe;    return true;
      case TokKind::CaretAssign:   bin_out = TokKind::Caret;   return true;
      case TokKind::ShlAssign:     bin_out = TokKind::Shl;     return true;
      case TokKind::ShrAssign:     bin_out = TokKind::Shr;     return true;
      default: return false;
      }
   }

   ClVal ParseAssignExpr()
   {
      /* Lookahead for lvalue assignment: ident [=op] or ident[idx] [=op] */
      if (Check(TokKind::Ident)) {
         size_t save = pos;
         std::string id = Advance().text;
         bool has_idx = false;
         if (Match(TokKind::LBracket)) {
            has_idx = true;
            int depth = 1;
            while (depth > 0 && !Check(TokKind::Eof)) {
               if (Check(TokKind::LBracket)) ++depth;
               else if (Check(TokKind::RBracket)) --depth;
               Advance();
            }
         }
         TokKind bin_op = TokKind::Eof;
         if (IsAssignOp(Peek().kind, bin_op)) {
            /* Confirmed assignment! Rewind and emit cleanly */
            pos = save;
            Advance(); /* id */
            nir_def *idx = nullptr;
            if (has_idx) {
               Expect(TokKind::LBracket, "'['");
               idx = ToU32(ParseAssignExpr());
               Expect(TokKind::RBracket, "']'");
            }
            Advance(); /* assign op */
            ClVal rhs = ParseAssignExpr();

            if (ClLocalVar *lv = LookupLocal(id)) {
               if (lv->is_array) {
                  if (!idx) { Fail("array requires index"); return rhs; }
                  nir_deref_instr *d = nir_build_deref_array(&b, nir_build_deref_var(&b, lv->var), idx);
                  ClVal cur = {nir_load_deref(&b, d), lv->type};
                  ClVal nv = (bin_op == TokKind::Assign) ? rhs : ApplyBinaryOp(bin_op, cur, rhs);
                  nv = CastTo(nv, lv->type);
                  nir_store_deref(&b, d, nv.def, 1);
                  return nv;
               }
               ClVal cur = {nir_load_var(&b, lv->var), lv->type};
               ClVal nv = (bin_op == TokKind::Assign) ? rhs : ApplyBinaryOp(bin_op, cur, rhs);
               nv = CastTo(nv, lv->type);
               nir_store_var(&b, lv->var, nv.def, (1u << ClValComps(lv->type)) - 1u);
               return nv;
            }
            if (ClParam *p = LookupParam(id)) {
               if (p->kind == SUNXI_CL_ARG_BUFFER) {
                  if (!idx) { Fail("__global buffer store requires index"); return rhs; }
                  ClVal nv = rhs;
                  if (bin_op != TokKind::Assign) {
                     ClVal cur = LoadSsboElem(*p, idx);
                     nv = ApplyBinaryOp(bin_op, cur, rhs);
                  }
                  StoreSsboElem(*p, idx, nv);
                  return nv;
               }
               if (p->kind == SUNXI_CL_ARG_LOCAL && p->shared_var) {
                  if (!idx) { Fail("__local buffer store requires index"); return rhs; }
                  nir_deref_instr *d = nir_build_deref_array(&b, nir_build_deref_var(&b, p->shared_var), idx);
                  ClVal nv = rhs;
                  if (bin_op != TokKind::Assign) {
                     ClVal cur = {nir_load_deref(&b, d), p->elem_type};
                     nv = ApplyBinaryOp(bin_op, cur, rhs);
                  }
                  nv = CastTo(nv, p->elem_type);
                  nir_store_deref(&b, d, nv.def, 1);
                  return nv;
               }
            }
            Fail("cannot assign to '" + id + "'");
            return rhs;
         }
         pos = save;
      }
      return ParseCondExpr();
   }

   void ParseVarDecl(bool expect_semi)
   {
      ClValType vt = ClValType::Int;
      uint32_t vs = 4;
      bool is_glob = false, is_loc = false, is_ptr = false;
      ParseTypeSpec(vt, vs, is_glob, is_loc, is_ptr);

      for (;;) {
         if (!Check(TokKind::Ident)) { Fail("expected variable name"); return; }
         std::string vname = Advance().text;
         bool is_arr = false;
         uint32_t arr_len = 0;
         if (Match(TokKind::LBracket)) {
            if (!Check(TokKind::IntLit)) { Fail("local array size must be constant integer"); return; }
            arr_len = (uint32_t)Advance().ival;
            if (arr_len == 0 || arr_len > 2048) { Fail("invalid local array size"); return; }
            Expect(TokKind::RBracket, "']'");
            is_arr = true;
         }

         const struct glsl_type *gt = (vt == ClValType::Float4) ? glsl_vec4_type()
                                    : (vt == ClValType::Int4)   ? glsl_ivec4_type()
                                    : (vt == ClValType::Uint4)  ? glsl_uvec4_type()
                                    : (vt == ClValType::Int2)   ? glsl_ivec2_type()
                                    : (vt == ClValType::Float)  ? glsl_float_type()
                                    : (vt == ClValType::Bool)   ? glsl_bool_type()
                                    : (vt == ClValType::Uint)   ? glsl_uint_type()
                                                                : glsl_int_type();
         if (is_arr) gt = glsl_array_type(gt, arr_len, 4);

         nir_variable *var = nullptr;
         if (is_loc) {
            var = nir_variable_create(nir, nir_var_mem_shared, gt, vname.c_str());
            var->data.driver_location = shared_bytes;
            shared_bytes += (is_arr ? arr_len : 1u) * 4u * ClValComps(vt);
         } else {
            var = nir_local_variable_create(b.impl, gt, vname.c_str());
         }

         ClLocalVar lv;
         lv.var = var;
         lv.type = vt;
         lv.is_array = is_arr;
         lv.array_len = arr_len;
         scopes.back()[vname] = lv;

         if (Match(TokKind::Assign)) {
            ClVal init = ParseAssignExpr();
            if (!is_arr) {
               nir_store_var(&b, var, CastTo(init, vt).def, (1u << ClValComps(vt)) - 1u);
            }
         }
         if (!Match(TokKind::Comma)) break;
      }
      if (expect_semi) Expect(TokKind::Semicolon, "';'");
   }

   bool StartsDecl() const
   {
      return Check(TokKind::Ident) && IsTypeKeyword(Peek().text);
   }

   void ParseBlock()
   {
      Expect(TokKind::LBrace, "'{'");
      PushScope();
      while (!Check(TokKind::RBrace) && !Check(TokKind::Eof) && error.empty()) {
         ParseStmt();
      }
      PopScope();
      Expect(TokKind::RBrace, "'}'");
   }

   void ParseStmt()
   {
      if (!error.empty()) return;
      if (Match(TokKind::Semicolon)) return;
      if (Check(TokKind::LBrace)) { ParseBlock(); return; }

      if (CheckIdent("if")) {
         Advance();
         Expect(TokKind::LParen, "'('");
         nir_def *cond = ToBool(ParseAssignExpr());
         Expect(TokKind::RParen, "')'");
         nir_push_if(&b, cond);
         ParseStmt();
         if (CheckIdent("else")) {
            Advance();
            nir_push_else(&b, NULL);
            ParseStmt();
         }
         nir_pop_if(&b, NULL);
         return;
      }

      if (CheckIdent("while")) {
         Advance();
         Expect(TokKind::LParen, "'('");
         nir_push_loop(&b);
         nir_def *cond = ToBool(ParseAssignExpr());
         Expect(TokKind::RParen, "')'");
         nir_push_if(&b, nir_inot(&b, cond));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         ParseStmt();
         nir_pop_loop(&b, NULL);
         return;
      }

      if (CheckIdent("do")) {
         Advance();
         nir_push_loop(&b);
         ParseStmt();
         if (!CheckIdent("while")) { Fail("expected 'while' after do body"); return; }
         Advance();
         Expect(TokKind::LParen, "'('");
         nir_def *cond = ToBool(ParseAssignExpr());
         Expect(TokKind::RParen, "')'");
         Expect(TokKind::Semicolon, "';'");
         nir_push_if(&b, nir_inot(&b, cond));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_pop_loop(&b, NULL);
         return;
      }

      if (CheckIdent("for")) {
         Advance();
         Expect(TokKind::LParen, "'('");
         PushScope();
         if (!Check(TokKind::Semicolon)) {
            if (StartsDecl()) ParseVarDecl(false);
            else ParseAssignExpr();
         }
         Expect(TokKind::Semicolon, "';'");

         size_t cond_pos = pos;
         /* Skip to ';' to find step_pos */
         while (!Check(TokKind::Semicolon) && !Check(TokKind::Eof)) Advance();
         size_t cond_end = pos;
         Expect(TokKind::Semicolon, "';'");

         size_t step_pos = pos;
         int depth = 1;
         while (depth > 0 && !Check(TokKind::Eof)) {
            if (Check(TokKind::LParen)) ++depth;
            else if (Check(TokKind::RParen)) { --depth; if (depth == 0) break; }
            Advance();
         }
         size_t step_end = pos;
         Expect(TokKind::RParen, "')'");
         size_t body_pos = pos;

         /* Emit loop: check cond, execute body, execute step */
         nir_push_loop(&b);
         if (cond_pos < cond_end) {
            pos = cond_pos;
            nir_def *cond = ToBool(ParseAssignExpr());
            nir_push_if(&b, nir_inot(&b, cond));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);
         }
         pos = body_pos;
         ParseStmt();
         size_t after_body = pos;
         if (step_pos < step_end) {
            pos = step_pos;
            ParseAssignExpr();
            while (Match(TokKind::Comma)) ParseAssignExpr();
         }
         nir_pop_loop(&b, NULL);
         PopScope();
         pos = after_body;
         return;
      }

      if (CheckIdent("break")) {
         Advance();
         Expect(TokKind::Semicolon, "';'");
         nir_jump(&b, nir_jump_break);
         return;
      }
      if (CheckIdent("continue")) {
         Advance();
         Expect(TokKind::Semicolon, "';'");
         nir_jump(&b, nir_jump_continue);
         return;
      }
      if (CheckIdent("return")) {
         Advance();
         if (!Check(TokKind::Semicolon)) ParseAssignExpr();
         Expect(TokKind::Semicolon, "';'");
         nir_jump(&b, nir_jump_return);
         return;
      }

      if (StartsDecl()) {
         ParseVarDecl(true);
         return;
      }

      ParseAssignExpr();
      Expect(TokKind::Semicolon, "';'");
   }

   nir_shader *Compile(const char *entryName,
                       const nir_shader_compiler_options *options,
                       uint32_t localX, uint32_t localY, uint32_t localZ,
                       uint32_t maxThreads,
                       SunxiPvrClKernelInfo *outInfo)
   {
      if (!FindAndParseKernelHeader(entryName)) return nullptr;

      nir = nir_shader_create(NULL, MESA_SHADER_COMPUTE, options);
      nir_function *fn = nir_function_create(nir, "main");
      fn->is_entrypoint = true;
      nir_function_impl *impl = nir_function_impl_create(fn);
      b = nir_builder_at(nir_before_impl(impl));

      /* Resolve workgroup size */
      uint32_t lx = reqd_local[0] ? reqd_local[0] : (localX ? localX : 64u);
      uint32_t ly = reqd_local[1] ? reqd_local[1] : (localY ? localY : 1u);
      uint32_t lz = reqd_local[2] ? reqd_local[2] : (localZ ? localZ : 1u);
      while (lx * ly * lz > maxThreads) {
         if (lx > 1) lx = (lx + 1) / 2;
         else if (ly > 1) ly = (ly + 1) / 2;
         else if (lz > 1) lz = (lz + 1) / 2;
         else break;
      }
      nir->info.workgroup_size[0] = lx;
      nir->info.workgroup_size[1] = ly;
      nir->info.workgroup_size[2] = lz;
      nir->info.workgroup_size_variable = false;

      /* Allocate shared memory backing for __local pointer args (up to 4 KB each) */
      for (auto &p : params) {
         if (p.kind == SUNXI_CL_ARG_LOCAL) {
            const uint32_t elems = 1024u;
            const struct glsl_type *et = (p.elem_type == ClValType::Float) ? glsl_float_type() : glsl_uint_type();
            p.shared_var = nir_variable_create(nir, nir_var_mem_shared, glsl_array_type(et, elems, 4), p.name.c_str());
            p.shared_var->data.driver_location = shared_bytes;
            shared_bytes += elems * 4u;
         }
      }

      /* Guard against partial workgroups when global_size is not a multiple of local_size */
      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *in_x = nir_ult(&b, nir_channel(&b, gid, 0), LoadUboU32(16u));
      nir_def *in_y = nir_ult(&b, nir_channel(&b, gid, 1), LoadUboU32(20u));
      nir_def *in_z = nir_ult(&b, nir_channel(&b, gid, 2), LoadUboU32(24u));
      nir_push_if(&b, nir_iand(&b, nir_iand(&b, in_x, in_y), in_z));

      ParseBlock();

      nir_pop_if(&b, NULL);

      if (!error.empty()) {
         ralloc_free(nir);
         nir = nullptr;
         return nullptr;
      }

      /* Lower & optimize NIR for Gallium pvr_native */
      NIR_PASS(_, nir, nir_lower_returns);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_split_var_copies);
      NIR_PASS(_, nir, nir_lower_var_copies);
      if (shared_bytes > 0) {
         NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared, glsl_get_natural_size_align_bytes);
         NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared, nir_address_format_32bit_offset);
      }
      NIR_PASS(_, nir, nir_lower_system_values);
      nir_lower_compute_system_values_options cs_opts = {};
      NIR_PASS(_, nir, nir_lower_compute_system_values, &cs_opts);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_opt_algebraic);
      NIR_PASS(_, nir, nir_opt_dce);
      if (nir->options->lower_int64_options)
         NIR_PASS(_, nir, nir_lower_int64);

      nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
      nir->info.shared_size = MAX2(nir->info.shared_size, shared_bytes);
      uint32_t num_bufs = 0;
      uint32_t num_imgs = 0;
      uint32_t ubo_bytes = kClUboHeaderBytes;
      for (const auto &p : params) {
         if (p.kind == SUNXI_CL_ARG_BUFFER) num_bufs++;
         else if (p.kind == SUNXI_CL_ARG_IMAGE2D || p.kind == SUNXI_CL_ARG_IMAGE3D) num_imgs++;
         else if (p.kind == SUNXI_CL_ARG_SCALAR) {
            uint32_t end = p.ubo_offset + 4u;
            if (end > ubo_bytes) ubo_bytes = end;
         }
      }
      nir->info.num_ubos = MAX2(nir->info.num_ubos, 1u);
      if (nir->options->lower_uniforms_to_ubo)
         nir->info.first_ubo_is_default_ubo = true;
      nir->info.separate_shader = true;
      nir->info.num_ssbos = MAX2(nir->info.num_ssbos, num_bufs);
      nir->info.num_images = MAX2(nir->info.num_images, num_imgs);

      if (outInfo) {
         memset(outInfo, 0, sizeof(*outInfo));
         snprintf(outInfo->name, sizeof(outInfo->name), "%s", entryName ? entryName : "main");
         outInfo->num_args = (uint32_t)params.size();
         outInfo->num_buffers = num_bufs;
         outInfo->num_images = num_imgs;
         outInfo->ubo_bytes = ubo_bytes;
         outInfo->local_size[0] = lx;
         outInfo->local_size[1] = ly;
         outInfo->local_size[2] = lz;
         outInfo->shared_bytes = nir->info.shared_size;
         for (size_t i = 0; i < params.size(); ++i) {
            auto &dst = outInfo->args[i];
            snprintf(dst.name, sizeof(dst.name), "%s", params[i].name.c_str());
            dst.kind = (uint32_t)params[i].kind;
            dst.size_bytes = params[i].elem_size;
            dst.is_float = (params[i].elem_type == ClValType::Float) ? 1u : 0u;
            dst.is_unsigned = (params[i].elem_type == ClValType::Uint) ? 1u : 0u;
            dst.ssbo_index = params[i].ssbo_index;
            dst.ubo_offset = params[i].ubo_offset;
         }
      }

      return nir;
   }
};

/* ============================================================================
 * SPIR-V Compute Shader -> NIR helper (GLCompute / Vulkan SSBO+UBO layout)
 * ============================================================================ */

static void CollectSpirvEntryPoints(const uint32_t *words, uint32_t wordCount,
                                    char outNames[SUNXI_CL_MAX_KERNELS][64], uint32_t *outCount)
{
   *outCount = 0;
   if (!words || wordCount < 5 || words[0] != 0x07230203u) return;
   uint32_t i = 5;
   while (i < wordCount) {
      uint32_t w = words[i];
      uint16_t op = (uint16_t)(w & 0xFFFFu);
      uint16_t wc = (uint16_t)(w >> 16);
      if (wc == 0 || i + wc > wordCount) break;
      if (op == 15 /* OpEntryPoint */ && wc >= 4) {
         uint32_t exec_model = words[i + 1];
         if ((exec_model == 5 /* GLCompute */ || exec_model == 6 /* Kernel */) &&
             *outCount < SUNXI_CL_MAX_KERNELS) {
            const char *name = (const char *)&words[i + 3];
            size_t max_bytes = (size_t)(wc - 3) * 4;
            size_t nlen = 0;
            while (nlen < max_bytes && nlen < 63 && name[nlen] != '\0') ++nlen;
            memcpy(outNames[*outCount], name, nlen);
            outNames[*outCount][nlen] = '\0';
            (*outCount)++;
         }
      }
      i += wc;
   }
}

struct SpirvDescMap {
   std::map<uint64_t, uint32_t> ssbo_idx;
   std::map<uint64_t, uint32_t> ubo_idx;
   uint32_t num_ssbos = 0;
   uint32_t num_ubos = 0;
};

static bool LowerSpirvResourceIndex(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   auto *m = (SpirvDescMap *)data;
   if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
      uint32_t set = nir_intrinsic_desc_set(intr);
      uint32_t binding = nir_intrinsic_binding(intr);
      nir_descriptor_type dt = nir_intrinsic_desc_type(intr);
      uint64_t key = ((uint64_t)set << 32) | binding;
      uint32_t idx = 0;
      if (dt == nir_descriptor_type_uniform_buffer) {
         auto it = m->ubo_idx.find(key);
         if (it == m->ubo_idx.end()) {
            idx = m->num_ubos++;
            m->ubo_idx[key] = idx;
         } else {
            idx = it->second;
         }
      } else {
         auto it = m->ssbo_idx.find(key);
         if (it == m->ssbo_idx.end()) {
            idx = m->num_ssbos++;
            m->ssbo_idx[key] = idx;
         } else {
            idx = it->second;
         }
      }
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *res = nir_vec2(b, nir_imm_int(b, (int)idx), nir_imm_int(b, 0));
      nir_def_rewrite_uses(&intr->def, res);
      nir_instr_remove(&intr->instr);
      return true;
   }
   if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor) {
      nir_def_rewrite_uses(&intr->def, intr->src[0].ssa);
      nir_instr_remove(&intr->instr);
      return true;
   }
   return false;
}

} /* namespace */

/* ============================================================================
 * Exported C ABI for sunxi_gpu_opencl.dll
 * ============================================================================ */

extern "C" int __stdcall SunxiPvrClCreateContext(void **outCtx, SunxiPvrClDeviceInfo *outInfo)
{
   if (!outCtx) return -1;
   *outCtx = nullptr;

   auto *c = (PvrClCtx *)calloc(1, sizeof(PvrClCtx));
   if (!c) return -1;
   InitializeCriticalSection(&c->lock);

   LARGE_INTEGER freq;
   QueryPerformanceFrequency(&freq);
   c->qpc_freq = (uint64_t)freq.QuadPart;

   c->screen = d3d10_create_screen();
   if (!c->screen) {
      DeleteCriticalSection(&c->lock);
      free(c);
      return -2;
   }
   c->pipe = c->screen->context_create(c->screen, NULL, 0);
   if (!c->pipe) {
      c->screen->destroy(c->screen);
      DeleteCriticalSection(&c->lock);
      free(c);
      return -3;
   }

   c->max_threads_per_block = c->screen->compute_caps.max_threads_per_block;
   if (!c->max_threads_per_block || c->max_threads_per_block > 512)
      c->max_threads_per_block = 512;
   c->max_local_size = (uint32_t)c->screen->compute_caps.max_local_size;
   if (!c->max_local_size) c->max_local_size = 32768;

   if (outInfo) {
      memset(outInfo, 0, sizeof(*outInfo));
      snprintf(outInfo->device_name, sizeof(outInfo->device_name),
               "Imagination PowerVR BXM-4-64 MC1");
      snprintf(outInfo->driver_version, sizeof(outInfo->driver_version), "1.0.0.556");
      outInfo->max_compute_units = 4u;
      outInfo->max_work_group_size = c->max_threads_per_block;
      outInfo->max_work_item_sizes[0] = c->max_threads_per_block;
      outInfo->max_work_item_sizes[1] = c->max_threads_per_block;
      outInfo->max_work_item_sizes[2] = 64u;
      outInfo->max_clock_mhz = 800u;
      outInfo->global_mem_bytes = 1024ULL * 1024ULL * 1024ULL;
      outInfo->max_alloc_bytes = 256ULL * 1024ULL * 1024ULL;
      outInfo->local_mem_bytes = c->max_local_size;
      outInfo->address_bits = 64u;
   }

   *outCtx = c;
   sunxi_trace_printf("SUNXI_UMD[pid=%lu]: SunxiPvrClCreateContext OK screen=%s max_wg=%u\n",
                      GetCurrentProcessId(), c->screen->get_name(c->screen), c->max_threads_per_block);
   return 0;
}

extern "C" void __stdcall SunxiPvrClDestroyContext(void *ctx)
{
   auto *c = (PvrClCtx *)ctx;
   if (!c) return;
   EnterCriticalSection(&c->lock);
   if (c->pipe) {
      c->pipe->destroy(c->pipe);
      c->pipe = nullptr;
   }
   if (c->screen) {
      c->screen->destroy(c->screen);
      c->screen = nullptr;
   }
   LeaveCriticalSection(&c->lock);
   DeleteCriticalSection(&c->lock);
   free(c);
}

extern "C" int __stdcall SunxiPvrClBufferCreate(
   void *ctx, uint64_t sizeBytes, const void *initData, void **outBuf)
{
   auto *c = (PvrClCtx *)ctx;
   if (!c || !c->pipe || !outBuf || !sizeBytes) return -1;
   *outBuf = nullptr;

   EnterCriticalSection(&c->lock);
   struct pipe_resource templ;
   memset(&templ, 0, sizeof templ);
   templ.target = PIPE_BUFFER;
   templ.format = PIPE_FORMAT_R8_UNORM;
   templ.width0 = (unsigned)sizeBytes;
   templ.height0 = 1;
   templ.depth0 = 1;
   templ.array_size = 1;
   templ.bind = PIPE_BIND_SHADER_BUFFER | PIPE_BIND_CONSTANT_BUFFER;
   templ.usage = PIPE_USAGE_DEFAULT;

   struct pipe_resource *res = c->screen->resource_create(c->screen, &templ);
   if (!res) {
      LeaveCriticalSection(&c->lock);
      return -2;
   }
   if (initData) {
      c->pipe->buffer_subdata(c->pipe, res, PIPE_MAP_WRITE, 0, (unsigned)sizeBytes, initData);
   }
   auto *b = (PvrClBuffer *)calloc(1, sizeof(PvrClBuffer));
   if (!b) {
      pipe_resource_reference(&res, NULL);
      LeaveCriticalSection(&c->lock);
      return -3;
   }
   b->res = res;
   b->size_bytes = sizeBytes;
   *outBuf = b;
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" void __stdcall SunxiPvrClBufferDestroy(void *ctx, void *buf)
{
   auto *c = (PvrClCtx *)ctx;
   auto *b = (PvrClBuffer *)buf;
   if (!c || !b) return;
   EnterCriticalSection(&c->lock);
   pipe_resource_reference(&b->res, NULL);
   free(b);
   LeaveCriticalSection(&c->lock);
}

extern "C" int __stdcall SunxiPvrClBufferWrite(
   void *ctx, void *buf, uint64_t offset, uint64_t sizeBytes, const void *src)
{
   auto *c = (PvrClCtx *)ctx;
   auto *b = (PvrClBuffer *)buf;
   if (!c || !c->pipe || !b || !b->res || !src) return -1;
   if (offset + sizeBytes > b->size_bytes) return -2;
   if (!sizeBytes) return 0;

   EnterCriticalSection(&c->lock);
   c->pipe->buffer_subdata(c->pipe, b->res, PIPE_MAP_WRITE, (unsigned)offset, (unsigned)sizeBytes, src);
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrClBufferRead(
   void *ctx, void *buf, uint64_t offset, uint64_t sizeBytes, void *dst)
{
   auto *c = (PvrClCtx *)ctx;
   auto *b = (PvrClBuffer *)buf;
   if (!c || !c->pipe || !b || !b->res || !dst) return -1;
   if (offset + sizeBytes > b->size_bytes) return -2;
   if (!sizeBytes) return 0;

   EnterCriticalSection(&c->lock);
   pipe_buffer_read(c->pipe, b->res, (unsigned)offset, (unsigned)sizeBytes, dst);
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrClBufferCopy(
   void *ctx, void *srcBuf, uint64_t srcOff, void *dstBuf, uint64_t dstOff, uint64_t sizeBytes)
{
   auto *c = (PvrClCtx *)ctx;
   auto *s = (PvrClBuffer *)srcBuf;
   auto *d = (PvrClBuffer *)dstBuf;
   if (!c || !c->pipe || !s || !s->res || !d || !d->res) return -1;
   if (srcOff + sizeBytes > s->size_bytes || dstOff + sizeBytes > d->size_bytes) return -2;
   if (!sizeBytes) return 0;

   EnterCriticalSection(&c->lock);
   struct pipe_box box;
   u_box_1d((int)srcOff, (int)sizeBytes, &box);
   c->pipe->resource_copy_region(c->pipe, d->res, 0, (unsigned)dstOff, 0, 0, s->res, 0, &box);
   c->pipe->memory_barrier(c->pipe, PIPE_BARRIER_ALL);
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrClBufferFill(
   void *ctx, void *buf, uint64_t offset, uint64_t sizeBytes, const void *pattern, uint32_t patternSize)
{
   auto *c = (PvrClCtx *)ctx;
   auto *b = (PvrClBuffer *)buf;
   if (!c || !c->pipe || !b || !b->res || !pattern || !patternSize) return -1;
   if (offset + sizeBytes > b->size_bytes || (sizeBytes % patternSize) != 0) return -2;
   if (!sizeBytes) return 0;

   std::vector<uint8_t> tmp((size_t)sizeBytes);
   for (uint64_t off = 0; off < sizeBytes; off += patternSize) {
      memcpy(tmp.data() + off, pattern, patternSize);
   }
   EnterCriticalSection(&c->lock);
   c->pipe->buffer_subdata(c->pipe, b->res, PIPE_MAP_WRITE, (unsigned)offset, (unsigned)sizeBytes, tmp.data());
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrClListSourceKernels(
   const char *source, uint32_t sourceLen,
   char outNames[SUNXI_CL_MAX_KERNELS][64], uint32_t *outCount)
{
   if (!source || !outCount) return -1;
   *outCount = 0;
   std::string prep = PreprocessOpenCl(source, sourceLen);
   std::vector<Token> toks = Tokenize(prep);
   for (size_t i = 0; i < toks.size(); ++i) {
      if (toks[i].kind == TokKind::Ident && (toks[i].text == "__kernel" || toks[i].text == "kernel")) {
         size_t j = i + 1;
         /* Skip optional __attribute__((...)) and return type */
         while (j < toks.size() && toks[j].kind == TokKind::Ident && toks[j].text == "__attribute__") {
            ++j;
            if (j < toks.size() && toks[j].kind == TokKind::LParen) {
               int depth = 1; ++j;
               while (j < toks.size() && depth > 0) {
                  if (toks[j].kind == TokKind::LParen) ++depth;
                  else if (toks[j].kind == TokKind::RParen) --depth;
                  ++j;
               }
            }
         }
         if (j < toks.size() && toks[j].kind == TokKind::Ident && toks[j].text == "void") ++j;
         if (j < toks.size() && toks[j].kind == TokKind::Ident && *outCount < SUNXI_CL_MAX_KERNELS) {
            snprintf(outNames[*outCount], 64, "%s", toks[j].text.c_str());
            (*outCount)++;
         }
      }
   }
   return 0;
}

extern "C" int __stdcall SunxiPvrClListSpirvKernels(
   const uint32_t *words, uint32_t wordCount,
   char outNames[SUNXI_CL_MAX_KERNELS][64], uint32_t *outCount)
{
   if (!words || !outCount) return -1;
   CollectSpirvEntryPoints(words, wordCount, outNames, outCount);
   return 0;
}

extern "C" int __stdcall SunxiPvrClCompileOpenClC(
   void *ctx, const char *source, uint32_t sourceLen, const char *entryName,
   uint32_t localX, uint32_t localY, uint32_t localZ,
   void **outKernel, SunxiPvrClKernelInfo *outInfo, char *errBuf, uint32_t errCap)
{
   auto *c = (PvrClCtx *)ctx;
   if (!c || !c->pipe || !source || !outKernel) return -1;
   *outKernel = nullptr;

   std::string prep = PreprocessOpenCl(source, sourceLen);
   std::vector<Token> toks = Tokenize(prep);

   EnterCriticalSection(&c->lock);
   OpenClNirCompiler comp(toks);
   SunxiPvrClKernelInfo info = {};
   nir_shader *nir = comp.Compile(entryName, c->screen->nir_options[MESA_SHADER_COMPUTE],
                                  localX, localY, localZ, c->max_threads_per_block, &info);
   if (!nir) {
      SetErr(errBuf, errCap, comp.error.c_str());
      sunxi_trace_printf("SUNXI_UMD: ClCompileOpenClC(%s) failed: %s\n",
                         entryName ? entryName : "?", comp.error.c_str());
      LeaveCriticalSection(&c->lock);
      return -2;
   }

   struct pipe_compute_state cs;
   memset(&cs, 0, sizeof cs);
   cs.ir_type = PIPE_SHADER_IR_NIR;
   cs.prog = nir;
   cs.static_shared_mem = info.shared_bytes;
   void *cso = c->pipe->create_compute_state(c->pipe, &cs);
   if (!cso) {
      SetErr(errBuf, errCap, "PowerVR create_compute_state failed");
      LeaveCriticalSection(&c->lock);
      return -3;
   }

   auto *k = (PvrClKernel *)calloc(1, sizeof(PvrClKernel));
   k->cso = cso;
   k->info = info;
   k->is_spirv = false;
   if (outInfo) *outInfo = info;
   *outKernel = k;
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrClCompileSpirv(
   void *ctx, const uint32_t *words, uint32_t wordCount, const char *entryName,
   uint32_t localX, uint32_t localY, uint32_t localZ,
   void **outKernel, SunxiPvrClKernelInfo *outInfo, char *errBuf, uint32_t errCap)
{
   auto *c = (PvrClCtx *)ctx;
   if (!c || !c->pipe || !words || wordCount < 5 || !outKernel) return -1;
   *outKernel = nullptr;

   const char *ep = (entryName && entryName[0]) ? entryName : "main";
   EnterCriticalSection(&c->lock);

   struct spirv_to_nir_options spv_opts = {};
   spv_opts.environment = NIR_SPIRV_VULKAN;
   spv_opts.ubo_addr_format = nir_address_format_32bit_index_offset;
   spv_opts.ssbo_addr_format = nir_address_format_32bit_index_offset;
   spv_opts.phys_ssbo_addr_format = nir_address_format_64bit_global;
   spv_opts.push_const_addr_format = nir_address_format_32bit_offset;
   spv_opts.shared_addr_format = nir_address_format_32bit_offset;
   spv_opts.global_addr_format = nir_address_format_64bit_global;
   spv_opts.temp_addr_format = nir_address_format_32bit_offset;
   spv_opts.constant_addr_format = nir_address_format_32bit_offset;
   spv_opts.min_ubo_alignment = 16;
   spv_opts.min_ssbo_alignment = 16;
   spv_opts.skip_os_break_in_debug_build = true;
   spv_opts.ignore_replacement = true;

   nir_shader *nir = spirv_to_nir(words, wordCount, NULL, 0, MESA_SHADER_COMPUTE, ep,
                                  &spv_opts, c->screen->nir_options[MESA_SHADER_COMPUTE]);
   if (!nir) {
      SetErr(errBuf, errCap, "spirv_to_nir failed");
      LeaveCriticalSection(&c->lock);
      return -2;
   }

   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_deref);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_variable_mode(~0));
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_split_per_member_structs);

   SpirvDescMap dmap;
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, LowerSpirvResourceIndex,
            nir_metadata_control_flow, &dmap);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_variable_mode(nir_var_mem_ubo | nir_var_mem_ssbo),
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_system_values);
   nir_lower_compute_system_values_options cs_opts = {};
   NIR_PASS(_, nir, nir_lower_compute_system_values, &cs_opts);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_constant_folding);
   NIR_PASS(_, nir, nir_opt_algebraic);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_variable_mode(nir_var_uniform | nir_var_mem_ubo | nir_var_mem_ssbo), NULL);

   if (!nir->info.workgroup_size[0]) nir->info.workgroup_size[0] = localX ? localX : 64u;
   if (!nir->info.workgroup_size[1]) nir->info.workgroup_size[1] = localY ? localY : 1u;
   if (!nir->info.workgroup_size[2]) nir->info.workgroup_size[2] = localZ ? localZ : 1u;
   nir->info.workgroup_size_variable = false;

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   nir->info.num_ubos = MAX2(nir->info.num_ubos, dmap.num_ubos);
   if (nir->options->lower_uniforms_to_ubo)
      nir->info.first_ubo_is_default_ubo = true;
   nir->info.separate_shader = true;
   nir->info.num_ssbos = MAX2(nir->info.num_ssbos, dmap.num_ssbos);

   SunxiPvrClKernelInfo info = {};
   snprintf(info.name, sizeof(info.name), "%s", ep);
   info.num_buffers = nir->info.num_ssbos;
   info.num_args = nir->info.num_ssbos + (dmap.num_ubos ? 1u : 0u);
   info.ubo_bytes = dmap.num_ubos ? 256u : 0u;
   info.local_size[0] = nir->info.workgroup_size[0];
   info.local_size[1] = nir->info.workgroup_size[1];
   info.local_size[2] = nir->info.workgroup_size[2];
   info.shared_bytes = nir->info.shared_size;
   for (uint32_t i = 0; i < info.num_buffers && i < SUNXI_CL_MAX_ARGS; ++i) {
      snprintf(info.args[i].name, sizeof(info.args[i].name), "ssbo%u", i);
      info.args[i].kind = SUNXI_CL_ARG_BUFFER;
      info.args[i].size_bytes = 4;
      info.args[i].ssbo_index = i;
   }

   struct pipe_compute_state cs;
   memset(&cs, 0, sizeof cs);
   cs.ir_type = PIPE_SHADER_IR_NIR;
   cs.prog = nir;
   cs.static_shared_mem = info.shared_bytes;
   void *cso = c->pipe->create_compute_state(c->pipe, &cs);
   if (!cso) {
      SetErr(errBuf, errCap, "PowerVR create_compute_state (SPIR-V) failed");
      LeaveCriticalSection(&c->lock);
      return -3;
   }

   auto *k = (PvrClKernel *)calloc(1, sizeof(PvrClKernel));
   k->cso = cso;
   k->info = info;
   k->is_spirv = true;
   if (outInfo) *outInfo = info;
   *outKernel = k;
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" void __stdcall SunxiPvrClDestroyKernel(void *ctx, void *kernel)
{
   auto *c = (PvrClCtx *)ctx;
   auto *k = (PvrClKernel *)kernel;
   if (!c || !k) return;
   EnterCriticalSection(&c->lock);
   if (c->pipe && k->cso) {
      c->pipe->delete_compute_state(c->pipe, k->cso);
   }
   free(k);
   LeaveCriticalSection(&c->lock);
}

extern "C" int __stdcall SunxiPvrClDispatchEx(
   void *ctx, void *kernel, uint32_t workDim,
   const uint32_t globalSize[3], const uint32_t localSize[3], const uint32_t globalOffset[3],
   void *const *buffers, uint32_t numBuffers,
   void *const *images, uint32_t numImages,
   const void *uniformData, uint32_t uniformBytes,
   uint64_t *outStartNs, uint64_t *outEndNs)
{
   auto *c = (PvrClCtx *)ctx;
   auto *k = (PvrClKernel *)kernel;
   if (!c || !c->pipe || !k || !k->cso || !globalSize) return -1;

   EnterCriticalSection(&c->lock);
   struct pipe_context *pipe = c->pipe;
   uint64_t t0 = QueryTimeNs(c->qpc_freq);

   /* Prepare UBO0 */
   struct pipe_resource *uboRes = nullptr;
   uint32_t totalUbo = k->is_spirv ? uniformBytes : (kClUboHeaderBytes + uniformBytes);
   if (totalUbo > 0) {
      uint32_t allocUbo = (totalUbo + 15u) & ~15u;
      std::vector<uint8_t> ubo(allocUbo, 0);
      if (!k->is_spirv) {
         uint32_t hdr[8] = {
            globalOffset ? globalOffset[0] : 0u,
            globalOffset ? globalOffset[1] : 0u,
            globalOffset ? globalOffset[2] : 0u,
            workDim ? workDim : 1u,
            globalSize[0] ? globalSize[0] : 1u,
            (workDim >= 2 && globalSize[1]) ? globalSize[1] : 1u,
            (workDim >= 3 && globalSize[2]) ? globalSize[2] : 1u,
            0u
         };
         memcpy(ubo.data(), hdr, sizeof(hdr));
         if (uniformData && uniformBytes) {
            memcpy(ubo.data() + kClUboHeaderBytes, uniformData, uniformBytes);
         }
      } else if (uniformData && uniformBytes) {
         memcpy(ubo.data(), uniformData, uniformBytes);
      }

      struct pipe_resource templ;
      memset(&templ, 0, sizeof templ);
      templ.target = PIPE_BUFFER;
      templ.format = PIPE_FORMAT_R8_UNORM;
      templ.width0 = allocUbo;
      templ.height0 = 1;
      templ.depth0 = 1;
      templ.array_size = 1;
      templ.bind = PIPE_BIND_CONSTANT_BUFFER;
      templ.usage = PIPE_USAGE_DEFAULT;
      uboRes = c->screen->resource_create(c->screen, &templ);
      if (uboRes) {
         pipe->buffer_subdata(pipe, uboRes, PIPE_MAP_WRITE, 0, allocUbo, ubo.data());
         struct pipe_constant_buffer pcb = {};
         pcb.buffer = uboRes;
         pcb.buffer_size = allocUbo;
         pipe->set_constant_buffer(pipe, MESA_SHADER_COMPUTE, 0, &pcb);
      }
   }

   /* Bind SSBOs */
   struct pipe_shader_buffer ssbos[SUNXI_CL_MAX_BUFFERS] = {};
   unsigned writable = 0;
   uint32_t bindCount = (buffers && numBuffers < SUNXI_CL_MAX_BUFFERS) ? numBuffers : (buffers ? SUNXI_CL_MAX_BUFFERS : 0u);
   for (uint32_t i = 0; i < bindCount; ++i) {
      auto *b = (PvrClBuffer *)buffers[i];
      if (b && b->res) {
         ssbos[i].buffer = b->res;
         ssbos[i].buffer_offset = 0;
         ssbos[i].buffer_size = (unsigned)b->size_bytes;
         writable |= (1u << i);
      }
   }
   if (pipe->set_shader_buffers) {
      pipe->set_shader_buffers(pipe, MESA_SHADER_COMPUTE, 0, SUNXI_CL_MAX_BUFFERS, ssbos, writable);
   }

   /* Bind 2D/3D Shader Images */
   struct pipe_image_view imgViews[SUNXI_CL_MAX_IMAGES] = {};
   uint32_t imgCount = (images && numImages < SUNXI_CL_MAX_IMAGES) ? numImages : (images ? SUNXI_CL_MAX_IMAGES : 0u);
   for (uint32_t i = 0; i < imgCount; ++i) {
      auto *im = (PvrClImage *)images[i];
      if (im && im->res) {
         imgViews[i].resource = im->res;
         imgViews[i].format = im->format;
         imgViews[i].access = PIPE_IMAGE_ACCESS_READ_WRITE;
         imgViews[i].shader_access = PIPE_IMAGE_ACCESS_READ_WRITE;
         imgViews[i].u.tex.level = 0;
         imgViews[i].u.tex.first_layer = 0;
         imgViews[i].u.tex.last_layer = im->is_3d ? (im->depth - 1u) : 0u;
      }
   }
   if (imgCount > 0 && pipe->set_shader_images) {
      pipe->set_shader_images(pipe, MESA_SHADER_COMPUTE, 0, imgCount, 0, imgViews);
   }

   pipe->bind_compute_state(pipe, k->cso);
   struct pipe_grid_info grid = {};
   grid.work_dim = (workDim >= 1 && workDim <= 3) ? workDim : 1;
   uint32_t lx = k->info.local_size[0] ? k->info.local_size[0] : (localSize && localSize[0] ? localSize[0] : 64u);
   uint32_t ly = k->info.local_size[1] ? k->info.local_size[1] : (localSize && localSize[1] ? localSize[1] : 1u);
   uint32_t lz = k->info.local_size[2] ? k->info.local_size[2] : (localSize && localSize[2] ? localSize[2] : 1u);
   uint32_t gx = globalSize[0] ? globalSize[0] : 1u;
   uint32_t gy = (workDim >= 2 && globalSize[1]) ? globalSize[1] : 1u;
   uint32_t gz = (workDim >= 3 && globalSize[2]) ? globalSize[2] : 1u;
   grid.block[0] = lx;
   grid.block[1] = ly;
   grid.block[2] = lz;
   grid.grid[0] = (gx + lx - 1u) / lx;
   grid.grid[1] = (gy + ly - 1u) / ly;
   grid.grid[2] = (gz + lz - 1u) / lz;

   pipe->launch_grid(pipe, &grid);
   pipe->memory_barrier(pipe, PIPE_BARRIER_ALL);

   if (imgCount > 0 && pipe->set_shader_images) {
      pipe->set_shader_images(pipe, MESA_SHADER_COMPUTE, 0, 0, imgCount, NULL);
   }
   if (pipe->set_shader_buffers) {
      pipe->set_shader_buffers(pipe, MESA_SHADER_COMPUTE, 0, SUNXI_CL_MAX_BUFFERS, NULL, 0);
   }
   if (uboRes) {
      pipe->set_constant_buffer(pipe, MESA_SHADER_COMPUTE, 0, NULL);
      pipe_resource_reference(&uboRes, NULL);
   }

   uint64_t t1 = QueryTimeNs(c->qpc_freq);
   if (outStartNs) *outStartNs = t0;
   if (outEndNs) *outEndNs = t1;
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrClDispatch(
   void *ctx, void *kernel, uint32_t workDim,
   const uint32_t globalSize[3], const uint32_t localSize[3], const uint32_t globalOffset[3],
   void *const *buffers, uint32_t numBuffers,
   const void *uniformData, uint32_t uniformBytes,
   uint64_t *outStartNs, uint64_t *outEndNs)
{
   return SunxiPvrClDispatchEx(ctx, kernel, workDim, globalSize, localSize, globalOffset,
                               buffers, numBuffers, nullptr, 0, uniformData, uniformBytes,
                               outStartNs, outEndNs);
}

static enum pipe_format TranslateClImageFormat(uint32_t fmt)
{
   switch (fmt) {
   case SUNXI_CL_IMG_FMT_RGBA8_UNORM:  return PIPE_FORMAT_R8G8B8A8_UNORM;
   case SUNXI_CL_IMG_FMT_BGRA8_UNORM:  return PIPE_FORMAT_B8G8R8A8_UNORM;
   case SUNXI_CL_IMG_FMT_RGBA32_FLOAT: return PIPE_FORMAT_R32G32B32A32_FLOAT;
   case SUNXI_CL_IMG_FMT_R32_FLOAT:    return PIPE_FORMAT_R32_FLOAT;
   case SUNXI_CL_IMG_FMT_RGBA8_UINT:   return PIPE_FORMAT_R8G8B8A8_UINT;
   case SUNXI_CL_IMG_FMT_RGBA32_UINT:  return PIPE_FORMAT_R32G32B32A32_UINT;
   case SUNXI_CL_IMG_FMT_R8_UNORM:     return PIPE_FORMAT_R8_UNORM;
   case SUNXI_CL_IMG_FMT_RGBA16_FLOAT: return PIPE_FORMAT_R16G16B16A16_FLOAT;
   default: return PIPE_FORMAT_NONE;
   }
}

extern "C" int __stdcall SunxiPvrClImageCreate(
   void *ctx, uint32_t is3d, uint32_t width, uint32_t height, uint32_t depth,
   uint32_t format, const void *initData, uint32_t rowPitch, uint32_t slicePitch, void **outImg)
{
   auto *c = (PvrClCtx *)ctx;
   if (!c || !c->pipe || !outImg || !width || !height) return -1;
   *outImg = nullptr;
   enum pipe_format pf = TranslateClImageFormat(format);
   if (pf == PIPE_FORMAT_NONE) return -2;
   uint32_t d = is3d ? (depth ? depth : 1u) : 1u;
   uint32_t bpp = util_format_get_blocksize(pf);

   EnterCriticalSection(&c->lock);
   struct pipe_resource templ;
   memset(&templ, 0, sizeof templ);
   templ.target = is3d ? PIPE_TEXTURE_3D : PIPE_TEXTURE_2D;
   templ.format = pf;
   templ.width0 = width;
   templ.height0 = height;
   templ.depth0 = d;
   templ.array_size = 1;
   templ.last_level = 0;
   templ.bind = PIPE_BIND_SHADER_IMAGE | PIPE_BIND_SAMPLER_VIEW;
   templ.usage = PIPE_USAGE_DEFAULT;

   struct pipe_resource *res = c->screen->resource_create(c->screen, &templ);
   if (!res) {
      LeaveCriticalSection(&c->lock);
      return -3;
   }
   auto *im = (PvrClImage *)calloc(1, sizeof(PvrClImage));
   if (!im) {
      pipe_resource_reference(&res, NULL);
      LeaveCriticalSection(&c->lock);
      return -4;
   }
   im->res = res;
   im->format = pf;
   im->width = width;
   im->height = height;
   im->depth = d;
   im->bpp = bpp;
   im->is_3d = (is3d != 0);

   if (initData) {
      uint32_t rp = rowPitch ? rowPitch : (width * bpp);
      uint32_t sp = slicePitch ? slicePitch : (rp * height);
      struct pipe_box box;
      u_box_3d(0, 0, 0, (int)width, (int)height, (int)d, &box);
      c->pipe->texture_subdata(c->pipe, res, 0, PIPE_MAP_WRITE, &box, initData, rp, sp);
   }
   *outImg = im;
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" void __stdcall SunxiPvrClImageDestroy(void *ctx, void *img)
{
   auto *c = (PvrClCtx *)ctx;
   auto *im = (PvrClImage *)img;
   if (!c || !im) return;
   EnterCriticalSection(&c->lock);
   pipe_resource_reference(&im->res, NULL);
   free(im);
   LeaveCriticalSection(&c->lock);
}

extern "C" int __stdcall SunxiPvrClImageWrite(
   void *ctx, void *img, uint32_t ox, uint32_t oy, uint32_t oz,
   uint32_t w, uint32_t h, uint32_t d, const void *src, uint32_t rowPitch, uint32_t slicePitch)
{
   auto *c = (PvrClCtx *)ctx;
   auto *im = (PvrClImage *)img;
   if (!c || !c->pipe || !im || !im->res || !src || !w || !h || !d) return -1;
   if (ox + w > im->width || oy + h > im->height || oz + d > im->depth) return -2;
   uint32_t rp = rowPitch ? rowPitch : (w * im->bpp);
   uint32_t sp = slicePitch ? slicePitch : (rp * h);
   EnterCriticalSection(&c->lock);
   struct pipe_box box;
   u_box_3d((int)ox, (int)oy, (int)oz, (int)w, (int)h, (int)d, &box);
   c->pipe->texture_subdata(c->pipe, im->res, 0, PIPE_MAP_WRITE, &box, src, rp, sp);
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrClImageRead(
   void *ctx, void *img, uint32_t ox, uint32_t oy, uint32_t oz,
   uint32_t w, uint32_t h, uint32_t d, void *dst, uint32_t rowPitch, uint32_t slicePitch)
{
   auto *c = (PvrClCtx *)ctx;
   auto *im = (PvrClImage *)img;
   if (!c || !c->pipe || !im || !im->res || !dst || !w || !h || !d) return -1;
   if (ox + w > im->width || oy + h > im->height || oz + d > im->depth) return -2;
   uint32_t rp = rowPitch ? rowPitch : (w * im->bpp);
   uint32_t sp = slicePitch ? slicePitch : (rp * h);
   uint32_t rowBytes = w * im->bpp;

   EnterCriticalSection(&c->lock);
   for (uint32_t z = 0; z < d; ++z) {
      struct pipe_box box;
      u_box_2d_zslice((int)ox, (int)oy, (int)(oz + z), (int)w, (int)h, &box);
      struct pipe_transfer *xfer = nullptr;
      void *mapped = c->pipe->texture_map(c->pipe, im->res, 0, PIPE_MAP_READ, &box, &xfer);
      if (mapped && xfer) {
         uint8_t *dstSlice = (uint8_t *)dst + (size_t)z * sp;
         for (uint32_t y = 0; y < h; ++y) {
            memcpy(dstSlice + (size_t)y * rp, (const uint8_t *)mapped + (size_t)y * xfer->stride, rowBytes);
         }
         c->pipe->texture_unmap(c->pipe, xfer);
      }
   }
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrClImageCopy(
   void *ctx, void *srcImg, uint32_t sx, uint32_t sy, uint32_t sz,
   void *dstImg, uint32_t dx, uint32_t dy, uint32_t dz, uint32_t w, uint32_t h, uint32_t d)
{
   auto *c = (PvrClCtx *)ctx;
   auto *s = (PvrClImage *)srcImg;
   auto *dst = (PvrClImage *)dstImg;
   if (!c || !c->pipe || !s || !s->res || !dst || !dst->res || !w || !h || !d) return -1;
   if (sx + w > s->width || sy + h > s->height || sz + d > s->depth) return -2;
   if (dx + w > dst->width || dy + h > dst->height || dz + d > dst->depth) return -2;
   EnterCriticalSection(&c->lock);
   struct pipe_box box;
   u_box_3d((int)sx, (int)sy, (int)sz, (int)w, (int)h, (int)d, &box);
   c->pipe->resource_copy_region(c->pipe, dst->res, 0, dx, dy, dz, s->res, 0, &box);
   c->pipe->memory_barrier(c->pipe, PIPE_BARRIER_ALL);
   LeaveCriticalSection(&c->lock);
   return 0;
}

extern "C" int __stdcall SunxiPvrClImageFill(
   void *ctx, void *img, uint32_t ox, uint32_t oy, uint32_t oz,
   uint32_t w, uint32_t h, uint32_t d, const void *pixelData, uint32_t pixelBytes)
{
   auto *c = (PvrClCtx *)ctx;
   auto *im = (PvrClImage *)img;
   if (!c || !c->pipe || !im || !im->res || !pixelData || pixelBytes != im->bpp || !w || !h || !d) return -1;
   if (ox + w > im->width || oy + h > im->height || oz + d > im->depth) return -2;
   const size_t totalPx = (size_t)w * h * d;
   std::vector<uint8_t> tmp(totalPx * im->bpp);
   for (size_t i = 0; i < totalPx; ++i)
      memcpy(tmp.data() + i * im->bpp, pixelData, im->bpp);
   return SunxiPvrClImageWrite(ctx, img, ox, oy, oz, w, h, d, tmp.data(), w * im->bpp, w * h * im->bpp);
}

extern "C" int __stdcall SunxiPvrClFinish(void *ctx)
{
   auto *c = (PvrClCtx *)ctx;
   if (!c || !c->pipe) return -1;
   EnterCriticalSection(&c->lock);
   c->pipe->flush(c->pipe, NULL, PIPE_FLUSH_END_OF_FRAME);
   LeaveCriticalSection(&c->lock);
   return 0;
}
