/* SPDX-License-Identifier: MIT */
#include "module.hpp"

namespace LLVMBC
{
Module *parseDXBCIR(LLVMContext &, dxbc_spv::ir::Builder &)
{
	return nullptr;
}

Module *parseDXBCBinary(LLVMContext &, const void *, size_t)
{
	return nullptr;
}
}
