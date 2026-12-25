/* SPDX-License-Identifier: MIT */
/*
 * DxilHull.cpp - A hull shader that passes its control points on ("return
 * patch[i];") has no control point phase in DXBC. The Direct3D 12 runtime
 * hands every DXBC shader to the driver as DXIL, and that DXIL then names no
 * entry function. dxil-spirv wants one: write it here, in the module that
 * dxil-spirv has parsed, from the signatures: each output element is the input
 * element of the same number, at the control point of the invocation.
 */
#ifdef HAVE_DXIL_SPIRV

#include "llvm_bitcode_parser.hpp"
#include "context.hpp"
#include "cast.hpp"
#include "function.hpp"
#include "instruction.hpp"
#include "metadata.hpp"
#include "module.hpp"
#include "type.hpp"
#include "value.hpp"

#include "DxilHull.h"

namespace {

using namespace LLVMBC;

enum { OP_LOAD_INPUT = 4, OP_STORE_OUTPUT = 5, OP_OUTPUT_CONTROL_POINT_ID = 107 };

struct Builder {
   Module &module;
   LLVMContext &context;
   BasicBlock *block;
   uint64_t id;               /* of values: above all that the module has */

   Value *constant(Type *type, uint64_t value) { return ConstantInt::get(type, value); }

   CallInst *call(Type *result, unsigned op, Vector<Value *> arguments)
   {
      arguments.insert(arguments.begin(), constant(Type::getInt32Ty(context), op));
      Vector<Type *> types;
      for (Value *v : arguments)
         types.push_back(v->getType());
      auto *type = context.construct<FunctionType>(context, result, types);
      auto *callee = context.construct<Function>(type, ++id, module);
      module.add_value_name(id, "dx.op.intrinsic");
      auto *inst = context.construct<CallInst>(type, callee, std::move(arguments));
      inst->set_tween_id(++id);
      block->add_instruction(inst);
      return inst;
   }
};

bool number(const MDOperand &operand, uint64_t *value)
{
   const auto *metadata = operand ? dyn_cast<ConstantAsMetadata>(&operand) : nullptr;
   const auto *constant = metadata ? dyn_cast<ConstantInt>(metadata->getValue()) : nullptr;
   if (!constant)
      return false;
   *value = constant->getUniqueInteger().getZExtValue();
   return true;
}

Type *element_type(LLVMContext &context, uint64_t component)
{
   switch (component) {
   case 1: return Type::getInt1Ty(context);
   case 2: case 3: return Type::getInt16Ty(context);
   case 4: case 5: return Type::getInt32Ty(context);
   case 8: return Type::getHalfTy(context);
   case 9: return Type::getFloatTy(context);
   default: return nullptr;
   }
}

} /* namespace */

/* false: nothing to do, or not possible. */
bool
dxil_hull_add_entry(void *parsed_blob)
{
   /* The parser is the first member of dxil_spv_parsed_blob_s. */
   Module &module = static_cast<dxil_spv::LLVMBCParser *>(parsed_blob)->get_module();
   LLVMContext &context = module.getContext();
   NamedMDNode *entries = module.getNamedMetadata("dx.entryPoints");
   if (!entries || entries->getNumOperands() != 1)
      return false;
   MDNode *entry = entries->getOperand(0);
   if (entry->getNumOperands() < 5 || entry->getOperand(0) || !entry->getOperand(2))
      return false;
   const auto *signatures = dyn_cast<MDNode>(&entry->getOperand(2));
   if (!signatures || signatures->getNumOperands() < 2 || !signatures->getOperand(0) || !signatures->getOperand(1))
      return false;
   const auto *inputs = dyn_cast<MDNode>(&signatures->getOperand(0));
   const auto *outputs = dyn_cast<MDNode>(&signatures->getOperand(1));
   if (!inputs || !outputs || outputs->getNumOperands() > inputs->getNumOperands())
      return false;

   Type *i32 = Type::getInt32Ty(context), *i8 = Type::getInt8Ty(context), *none = Type::getVoidTy(context);
   Builder b = { module, context, context.construct<BasicBlock>(context), 0x40000000 };
   Value *point = b.call(i32, OP_OUTPUT_CONTROL_POINT_ID, {});
   for (unsigned e = 0; e < outputs->getNumOperands(); e++) {
      const auto *in = dyn_cast<MDNode>(&inputs->getOperand(e)), *out = dyn_cast<MDNode>(&outputs->getOperand(e));
      uint64_t in_id, out_id, component, rows, columns;
      if (!in || !out || in->getNumOperands() < 8 || out->getNumOperands() < 8 ||
          !number(in->getOperand(0), &in_id) || !number(out->getOperand(0), &out_id) ||
          !number(out->getOperand(2), &component) || !number(out->getOperand(6), &rows) ||
          !number(out->getOperand(7), &columns))
         return false;
      Type *type = element_type(context, component);
      if (!type)
         return false;
      for (uint64_t row = 0; row < rows; row++) {
         for (uint64_t column = 0; column < columns; column++) {
            Value *value = b.call(type, OP_LOAD_INPUT, { b.constant(i32, in_id), b.constant(i32, row), b.constant(i8, column), point });
            b.call(none, OP_STORE_OUTPUT, { b.constant(i32, out_id), b.constant(i32, row), b.constant(i8, column), value });
         }
      }
   }
   auto *end = context.construct<ReturnInst>(nullptr);
   end->set_tween_id(++b.id);
   b.block->add_instruction(end);

   auto *type = context.construct<FunctionType>(context, none, Vector<Type *>());
   auto *function = context.construct<Function>(type, ++b.id, module);
   module.add_value_name(b.id, "main");
   function->set_basic_blocks({ b.block });
   module.add_function_implementation(function);

   Vector<MDOperand *> operands;
   operands.push_back(context.construct<ConstantAsMetadata>(&module, function));
   for (unsigned i = 1; i < entry->getNumOperands(); i++)
      operands.push_back(&entry->getOperand(i));
   auto *node = context.construct<MDNode>(&module, std::move(operands));
   module.add_named_metadata("dx.entryPoints", context.construct<NamedMDNode>(&module, "dx.entryPoints", Vector<MDNode *>{ node }));
   return true;
}

#endif
