/*
 * Copyright © 2025 Imagination Technologies Ltd.
 *
 * SPDX-License-Identifier: MIT
 */

/**
 * \file pco_cf.c
 *
 * \brief PCO control-flow passes.
 */

#include "pco.h"
#include "pco_builder.h"
#include "util/bitscan.h"
#include "util/bitset.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/ralloc.h"
#include "util/u_debug.h"
#include "util/u_dynarray.h"

#include <assert.h>
#include <stdbool.h>

static pco_ref emc_ref(pco_func *func, UNUSED pco_builder *b)
{
   if (pco_ref_is_null(func->emc)) {
      /* Allocate and initialize the emc at function entry so uniform branches
       * cannot bypass initialization before a later divergent CF node uses it.
       */
      func->emc = pco_ref_new_vreg(func);

      pco_cf_node *head = pco_cf_node_head(&func->body);
      pco_block *entry;
      if (head && head->type == PCO_CF_NODE_TYPE_BLOCK) {
         entry = pco_cf_node_as_block(head);
      } else {
         entry = pco_block_create(func);
         entry->cf_node.parent = &func->cf_node;
         list_add(&entry->cf_node.link, &func->body);
      }

      pco_builder eb =
         pco_builder_create(func, pco_cursor_before_block(entry));
      pco_cndst(&eb,
                pco_ref_pred(PCO_PRED_PE),
                func->emc,
                pco_zero,
                pco_ref_imm8(1),
                .exec_cnd = PCO_EXEC_CND_EX_ZX,
                .cnd = PCO_CND_ALWAYS);
   }

   return func->emc;
}

static inline pco_block *cf_section_create(pco_func *func,
                                           pco_cf_node *parent_cf_node,
                                           struct list_head *cf_node_list,
                                           enum pco_cf_node_flag flag)
{
   assert(flag == PCO_CF_NODE_FLAG_PROLOGUE ||
          flag == PCO_CF_NODE_FLAG_INTERLOGUE ||
          flag == PCO_CF_NODE_FLAG_EPILOGUE);

   pco_block *block = pco_block_create(func);
   block->cf_node.parent = parent_cf_node;
   block->cf_node.flag = flag;
   list_addtail(&block->cf_node.link, cf_node_list);

   return block;
}

static inline bool body_has_non_preds(struct list_head *body)
{
   if (list_is_empty(body))
      return false;

   pco_block *block = pco_cf_node_as_block(pco_cf_node_head(body));
   pco_instr *last_instr = NULL;
   pco_foreach_instr_in_block (instr, block) {
      /* Make sure there are no instructions that read/write predicates. */
      pco_foreach_instr_src (psrc, instr) {
         if (pco_ref_is_pred(*psrc))
            return true;
      }

      pco_foreach_instr_dest (pdest, instr) {
         if (pco_ref_is_pred(*pdest))
            return true;
      }

      if (!pco_instr_has_exec_cnd(instr))
         return true;

      if (!pco_instr_has_default_exec(instr))
         return true;

      last_instr = instr;
   }

   assert(last_instr);
   return last_instr->op == PCO_OP_BR;
}

static inline bool can_pred_exec(pco_if *pif)
{
   if (PCO_DEBUG(NO_PRED_CF) || pif->dont_flatten)
      return false;

   /* Skip if there is any nesting. */
   if (list_length(&pif->then_body) > 1 || list_length(&pif->else_body) > 1)
      return false;

   /* Skip if then/else blocks end with a branch, or contain non-predicatable
    * instructions.
    * Note: WDFs can't be predicated and won't be inserted until the scheduling
    * pass which comes after this one, but we don't have to worry about it as if
    * there are no outstanding data fences it'll simply NOP.
    */
   if (body_has_non_preds(&pif->then_body) ||
       body_has_non_preds(&pif->else_body))
      return false;

   return true;
}

static inline void set_body_exec_cnd(struct list_head *body,
                                     enum pco_exec_cnd exec_cnd)
{
   assert(!list_is_empty(body));

   pco_block *block = pco_cf_node_as_block(pco_cf_node_head(body));
   pco_foreach_instr_in_block (instr, block) {
      pco_instr_set_exec_cnd(instr, exec_cnd);
   }
}

static inline pco_instr *find_direct_if_bcmp(pco_if *pif, pco_func *func)
{
   if (!pco_ref_is_ssa(pif->cond) || pco_ref_has_mods_set(pif->cond))
      return NULL;

   struct list_head *parent_list = pco_parent_cf_node_head(&pif->cf_node);
   if (&pif->cf_node == pco_cf_node_head(parent_list))
      return NULL;

   pco_cf_node *prev = list_entry(pif->cf_node.link.prev, pco_cf_node, link);
   if (prev->type != PCO_CF_NODE_TYPE_BLOCK)
      return NULL;

   pco_block *block = pco_cf_node_as_block(prev);
   pco_instr *cmp = NULL;
   pco_foreach_instr_in_block (instr, block) {
      if (instr->op == PCO_OP_BCMP && instr->num_dests == 1 && instr->num_srcs == 2 &&
          pco_refs_are_equal(instr->dest[0], pif->cond, true) &&
          pco_instr_has_default_exec(instr) && pco_instr_get_rpt(instr) == 1 &&
          !pco_instr_get_olchk(instr) && !pco_instr_get_atom(instr) &&
          !pco_instr_get_end(instr)) {
         cmp = instr;
         break;
      }
   }
   if (!cmp)
      return NULL;

   /* Ensure both operands remain valid if sunk into the if prologue. */
   for (unsigned s = 0; s < 2; ++s) {
      pco_ref src = cmp->src[s];
      if (pco_ref_has_mods_set(src))
         return NULL;
      if (pco_ref_is_ssa(src))
         continue;
      if (pco_ref_is_reg(src) &&
          (pco_ref_get_reg_class(src) == PCO_REG_CLASS_CONST ||
           pco_ref_get_reg_class(src) == PCO_REG_CLASS_SHARED))
         continue;
      return NULL;
   }
   for (pco_instr *after = pco_next_instr(cmp);
        after && after->parent_block == block;
        after = pco_next_instr(after)) {
      pco_foreach_instr_dest (pdest, after) {
         if ((pco_ref_is_reg(*pdest) || pco_ref_is_idx_reg(*pdest)) &&
             pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_SHARED)
            return NULL;
      }
   }

   /* Ensure the compare result has no other uses anywhere in func. */
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_src_ssa (psrc, instr) {
         if (psrc->val == pif->cond.val)
            return NULL;
      }
   }
   pco_foreach_if_in_func (other_if, func) {
      if (other_if != pif && pco_ref_is_ssa(other_if->cond) &&
          other_if->cond.val == pif->cond.val)
         return NULL;
   }

   return cmp;
}

static inline void
lower_if_pred_exec(pco_if *pif, pco_func *func, bool has_else, bool invert_cond)
{
   pco_instr *cmp = find_direct_if_bcmp(pif, func);
   if (cmp) {
      pco_builder b = pco_builder_create(
         func,
         cmp == pco_last_instr(cmp->parent_block)
            ? pco_cursor_before_instr(cmp)
            : pco_cursor_after_block(cf_section_create(func,
                                                       &pif->cf_node,
                                                       &pif->prologue,
                                                       PCO_CF_NODE_FLAG_PROLOGUE)));
      pco_pcmp(&b,
               pco_ref_pred(PCO_PRED_P0),
               cmp->src[0],
               cmp->src[1],
               .tst_op_main = pco_instr_get_tst_op_main(cmp),
               .tst_type_main = pco_instr_get_tst_type_main(cmp));
      pco_instr_delete(cmp);
      invert_cond = !invert_cond;
   } else {
      pco_block *prologue = cf_section_create(func,
                                              &pif->cf_node,
                                              &pif->prologue,
                                              PCO_CF_NODE_FLAG_PROLOGUE);
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(prologue));
      pco_tstz(&b,
               pco_ref_null(),
               pco_ref_pred(PCO_PRED_P0),
               pif->cond,
               .tst_type_main = PCO_TST_TYPE_MAIN_U32);
   }

   set_body_exec_cnd(&pif->then_body,
                     invert_cond ? PCO_EXEC_CND_E1_Z1 : PCO_EXEC_CND_E1_Z0);

   if (has_else) {
      set_body_exec_cnd(&pif->else_body,
                        invert_cond ? PCO_EXEC_CND_E1_Z0 : PCO_EXEC_CND_E1_Z1);
   }
}

static inline void
lower_if_cond_exec(pco_if *pif, pco_func *func, bool has_else, bool invert_cond)
{
   pco_block *prologue = cf_section_create(func,
                                           &pif->cf_node,
                                           &pif->prologue,
                                           PCO_CF_NODE_FLAG_PROLOGUE);

   pco_block *interlogue = has_else
                              ? cf_section_create(func,
                                                  &pif->cf_node,
                                                  &pif->interlogue,
                                                  PCO_CF_NODE_FLAG_INTERLOGUE)
                              : NULL;

   pco_block *epilogue = cf_section_create(func,
                                           &pif->cf_node,
                                           &pif->epilogue,
                                           PCO_CF_NODE_FLAG_EPILOGUE);

   /* Setup the prologue. */
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(prologue));
   pco_ref emc = pif->is_uniform ? pco_ref_null() : emc_ref(func, &b);

   pco_instr *cmp = find_direct_if_bcmp(pif, func);
   if (cmp) {
      if (cmp == pco_last_instr(cmp->parent_block)) {
         pco_builder cb =
            pco_builder_create(func, pco_cursor_before_instr(cmp));
         pco_pcmp(&cb,
                  pco_ref_pred(PCO_PRED_P0),
                  cmp->src[0],
                  cmp->src[1],
                  .tst_op_main = pco_instr_get_tst_op_main(cmp),
                  .tst_type_main = pco_instr_get_tst_type_main(cmp));
      } else {
         pco_pcmp(&b,
                  pco_ref_pred(PCO_PRED_P0),
                  cmp->src[0],
                  cmp->src[1],
                  .tst_op_main = pco_instr_get_tst_op_main(cmp),
                  .tst_type_main = pco_instr_get_tst_type_main(cmp));
      }
      pco_instr_delete(cmp);
      invert_cond = !invert_cond;
   } else {
      pco_tstz(&b,
               pco_ref_null(),
               pco_ref_pred(PCO_PRED_P0),
               pif->cond,
               .tst_type_main = PCO_TST_TYPE_MAIN_U32);
   }

   if (pif->is_uniform) {
      /* All active instances agree on the branch condition: emit a direct
       * predicated branch without EMC bookkeeping.
       */
      pco_br(&b,
             has_else ? pco_cf_node_head(&pif->else_body) : &epilogue->cf_node,
             .exec_cnd = invert_cond ? PCO_EXEC_CND_E1_Z0 : PCO_EXEC_CND_E1_Z1,
             .branch_cnd = PCO_BRANCH_CND_EXEC_COND);

      if (has_else) {
         b.cursor = pco_cursor_after_block(interlogue);
         pco_br(&b,
                &epilogue->cf_node,
                .exec_cnd = PCO_EXEC_CND_EX_ZX,
                .branch_cnd = PCO_BRANCH_CND_EXEC_COND);
      }
      return;
   }

   pco_cndst(&b,
             pco_ref_pred(PCO_PRED_PE),
             emc,
             emc,
             pco_ref_imm8(1),
             .exec_cnd = PCO_EXEC_CND_EX_ZX,
             .cnd = invert_cond ? PCO_CND_P0_TRUE : PCO_CND_P0_FALSE);

   pco_br(&b,
          has_else ? &interlogue->cf_node : &epilogue->cf_node,
          .branch_cnd = PCO_BRANCH_CND_ALLINST);

   /* Setup the interlogue (if needed). */
   if (has_else) {
      b.cursor = pco_cursor_after_block(interlogue);

      pco_cndef(&b,
                pco_ref_pred(PCO_PRED_PE),
                emc,
                emc,
                pco_ref_imm8(1),
                .exec_cnd = PCO_EXEC_CND_EX_ZX,
                .cnd = PCO_CND_ALWAYS);

      pco_br(&b, &epilogue->cf_node, .branch_cnd = PCO_BRANCH_CND_ALLINST);
   }

   /* Setup the epilogue. */
   b.cursor = pco_cursor_after_block(epilogue);

   pco_cndend(&b,
              pco_ref_pred(PCO_PRED_PE),
              emc,
              emc,
              pco_ref_imm8(1),
              .exec_cnd = PCO_EXEC_CND_EX_ZX);
}

static bool cf_list_reads_vreg(struct list_head *cf_list, unsigned vreg)
{
   list_for_each_entry (pco_cf_node, node, cf_list, link) {
      if (node->type == PCO_CF_NODE_TYPE_BLOCK) {
         pco_block *blk = pco_cf_node_as_block(node);
         pco_foreach_instr_in_block (instr, blk) {
            pco_foreach_instr_src (src, instr) {
               if (pco_ref_is_vreg(*src) && src->val == vreg)
                  return true;
            }
         }
      } else if (node->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *sub = pco_cf_node_as_if(node);
         if (pco_ref_is_vreg(sub->cond) && sub->cond.val == vreg)
            return true;
         if (cf_list_reads_vreg(&sub->then_body, vreg) ||
             cf_list_reads_vreg(&sub->else_body, vreg))
            return true;
      } else if (node->type == PCO_CF_NODE_TYPE_LOOP) {
         pco_loop *loop = pco_cf_node_as_loop(node);
         if (cf_list_reads_vreg(&loop->body, vreg))
            return true;
      }
   }
   return false;
}

static bool cf_list_has_jump(struct list_head *cf_list)
{
   list_for_each_entry (pco_cf_node, node, cf_list, link) {
      if (node->type == PCO_CF_NODE_TYPE_BLOCK) {
         pco_block *blk = pco_cf_node_as_block(node);
         pco_foreach_instr_in_block (instr, blk) {
            if (instr->op == PCO_OP_BREAK || instr->op == PCO_OP_CONTINUE)
               return true;
         }
      } else if (node->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *sub = pco_cf_node_as_if(node);
         if (cf_list_has_jump(&sub->then_body) || cf_list_has_jump(&sub->else_body))
            return true;
      } else if (node->type == PCO_CF_NODE_TYPE_LOOP) {
         pco_loop *loop = pco_cf_node_as_loop(node);
         if (cf_list_has_jump(&loop->body))
            return true;
      }
   }
   return false;
}

static bool cf_list_defines_ssa(struct list_head *cf_list, unsigned ssa)
{
   list_for_each_entry (pco_cf_node, node, cf_list, link) {
      if (node->type == PCO_CF_NODE_TYPE_BLOCK) {
         pco_block *blk = pco_cf_node_as_block(node);
         pco_foreach_instr_in_block (instr, blk) {
            pco_foreach_instr_dest_ssa (dest, instr) {
               if (dest->val == ssa)
                  return true;
            }
         }
      } else if (node->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *sub = pco_cf_node_as_if(node);
         if (cf_list_defines_ssa(&sub->then_body, ssa) ||
             cf_list_defines_ssa(&sub->else_body, ssa))
            return true;
      } else if (node->type == PCO_CF_NODE_TYPE_LOOP) {
         pco_loop *loop = pco_cf_node_as_loop(node);
         if (cf_list_defines_ssa(&loop->body, ssa))
            return true;
      }
   }
   return false;
}

static bool cf_list_uncond_writes_vreg(struct list_head *cf_list, unsigned vreg)
{
   if (cf_list_has_jump(cf_list))
      return false;
   list_for_each_entry (pco_cf_node, node, cf_list, link) {
      if (node->type != PCO_CF_NODE_TYPE_BLOCK)
         continue;
      pco_block *blk = pco_cf_node_as_block(node);
      pco_foreach_instr_in_block (instr, blk) {
         if (!pco_instr_has_default_exec(instr) ||
             (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1))
            continue;
         pco_foreach_instr_dest (dest, instr) {
            if (pco_ref_is_vreg(*dest) && dest->val == vreg &&
                pco_ref_get_chans(*dest) == 1 && !pco_ref_has_mods_set(*dest))
               return true;
         }
      }
   }
   return false;
}

/* When a non-predicated if/else has a trivial single-block else that only
 * initializes phi vregs (unread and unconditionally overwritten by then_body)
 * from pre-existing constants/shareds/SSAs, hoist those moves before the if
 * so else_body becomes empty and interlogue (cndef + br.allinst) is omitted.
 */
static void hoist_trivial_else_before_if(pco_if *pif, pco_func *func)
{
   if (pif->pred_exec || list_is_empty(&pif->then_body) ||
       !list_is_singular(&pif->else_body))
      return;

   pco_cf_node *else_node = pco_cf_node_head(&pif->else_body);
   if (else_node->type != PCO_CF_NODE_TYPE_BLOCK)
      return;
   pco_block *else_blk = pco_cf_node_as_block(else_node);
   if (list_is_empty(&else_blk->instrs))
      return;

   struct list_head *parent_list = pco_parent_cf_node_head(&pif->cf_node);
   if (&pif->cf_node == pco_cf_node_head(parent_list))
      return;
   pco_cf_node *prev_node = list_entry(pif->cf_node.link.prev, pco_cf_node, link);
   if (prev_node->type != PCO_CF_NODE_TYPE_BLOCK)
      return;
   pco_block *prev_blk = pco_cf_node_as_block(prev_node);

   unsigned count = 0;
   unsigned vregs[8];
   unsigned nvregs = 0;
   unsigned local_ssas[12];
   unsigned nlocal = 0;
   pco_foreach_instr_in_block (instr, else_blk) {
      if (++count > 12)
         return;
      bool is_comp = instr->op == PCO_OP_COMP;
      if ((!is_comp && instr->op != PCO_OP_MBYP && instr->op != PCO_OP_MOV &&
           instr->op != PCO_OP_MOVI32) ||
          !pco_instr_has_default_exec(instr) ||
          (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1) ||
          (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
          (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
          (pco_instr_has_end(instr) && pco_instr_get_end(instr)) ||
          instr->num_dests != 1 || instr->num_srcs != (is_comp ? 2 : 1))
         return;

      if (is_comp) {
         pco_ref src = instr->src[0];
         pco_ref dst = instr->dest[0];
         if (!pco_ref_is_ssa(src) || pco_ref_get_bits(src) != 32 ||
             !pco_ref_is_imm(instr->src[1]) ||
             !pco_ref_is_ssa(dst) || pco_ref_get_chans(dst) != 1 ||
             pco_ref_get_bits(dst) != 32 || pco_ref_has_mods_set(dst) ||
             cf_list_defines_ssa(&pif->then_body, src.val) ||
             cf_list_defines_ssa(&pif->else_body, src.val) ||
             nlocal >= ARRAY_SIZE(local_ssas))
            return;
         local_ssas[nlocal++] = dst.val;
         continue;
      }

      pco_ref src = instr->src[0];
      if (pco_ref_is_idx_reg(src))
         return;
      if (pco_ref_is_imm(src)) {
         /* OK */
      } else if (pco_ref_is_reg(src)) {
         enum pco_reg_class cls = pco_ref_get_reg_class(src);
         if ((cls != PCO_REG_CLASS_CONST && cls != PCO_REG_CLASS_SHARED) ||
             pco_ref_get_chans(src) != 1 || pco_ref_get_bits(src) != 32)
            return;
      } else if (pco_ref_is_ssa(src)) {
         if (pco_ref_get_chans(src) != 1 || pco_ref_get_bits(src) != 32)
            return;
         bool is_local = false;
         for (unsigned k = 0; k < nlocal; ++k) {
            if (local_ssas[k] == src.val) {
               is_local = true;
               break;
            }
         }
         if (!is_local &&
             (cf_list_defines_ssa(&pif->then_body, src.val) ||
              cf_list_defines_ssa(&pif->else_body, src.val)))
            return;
      } else {
         return;
      }

      pco_ref dst = instr->dest[0];
      if (pco_ref_is_vreg(dst)) {
         if (pco_ref_get_chans(dst) != 1 || pco_ref_get_bits(dst) != 32 ||
             pco_ref_has_mods_set(dst))
            return;
         if (pco_ref_is_vreg(pif->cond) && pif->cond.val == dst.val)
            return;
         if (nvregs >= ARRAY_SIZE(vregs))
            return;
         vregs[nvregs++] = dst.val;
      } else if (pco_ref_is_ssa(dst)) {
         if (pco_ref_get_chans(dst) != 1 || pco_ref_get_bits(dst) != 32 ||
             pco_ref_has_mods_set(dst) || nlocal >= ARRAY_SIZE(local_ssas))
            return;
         local_ssas[nlocal++] = dst.val;
      } else {
         return;
      }
   }

   if (!nvregs)
      return;

   /* Local SSAs defined in else_blk must not escape else_blk. */
   if (nlocal) {
      pco_foreach_instr_in_func (instr, func) {
         if (instr->parent_block == else_blk)
            continue;
         pco_foreach_instr_src_ssa (psrc, instr) {
            for (unsigned k = 0; k < nlocal; ++k)
               if (psrc->val == local_ssas[k])
                  return;
         }
      }
      pco_foreach_if_in_func (other_if, func) {
         if (pco_ref_is_ssa(other_if->cond)) {
            for (unsigned k = 0; k < nlocal; ++k)
               if (other_if->cond.val == local_ssas[k])
                  return;
         }
      }
   }

   for (unsigned k = 0; k < nvregs; ++k) {
      if (cf_list_reads_vreg(&pif->then_body, vregs[k]) ||
          !cf_list_uncond_writes_vreg(&pif->then_body, vregs[k]))
         return;
   }

   pco_instr *cmp = find_direct_if_bcmp(pif, func);
   struct list_head *anchor =
      (cmp && cmp == pco_last_instr(prev_blk)) ? &cmp->link : &prev_blk->instrs;

   pco_foreach_instr_in_block_safe (instr, else_blk) {
      list_del(&instr->link);
      list_addtail(&instr->link, anchor);
      instr->parent_block = prev_blk;
   }
   list_del(&else_blk->cf_node.link);
   ralloc_free(else_blk);
}

static inline void lower_if(pco_if *pif, pco_func *func)
{
   assert(!pco_ref_is_null(pif->cond));
   assert(list_is_empty(&pif->prologue));
   assert(list_is_empty(&pif->interlogue));
   assert(list_is_empty(&pif->epilogue));

   hoist_trivial_else_before_if(pif, func);

   bool has_then = !list_is_empty(&pif->then_body);
   bool has_else = !list_is_empty(&pif->else_body);
   assert(has_then || has_else);

   /* If we only have an else body, invert the condition and bodies. */
   bool invert_cond = false;
   if (!has_then && has_else) {
      struct list_head temp;
      memcpy(&temp, &pif->then_body, sizeof(pif->then_body));
      memcpy(&pif->then_body, &pif->else_body, sizeof(pif->else_body));
      memcpy(&pif->else_body, &pif->then_body, sizeof(pif->then_body));
      invert_cond = true;

      has_then = true;
      has_else = false;
   }

   assert(has_then);

   if (pif->pred_exec)
      lower_if_pred_exec(pif, func, has_else, invert_cond);
   else
      lower_if_cond_exec(pif, func, has_else, invert_cond);

   pif->cond = pco_ref_null();
}

static bool cf_op_is_pure_uniform(const pco_instr *instr)
{
   if ((pco_instr_has_exec_cnd(instr) && !pco_instr_has_default_exec(instr)) ||
       (pco_instr_has_rpt(instr) && pco_instr_get_rpt(instr) != 1) ||
       (pco_instr_has_atom(instr) && pco_instr_get_atom(instr)) ||
       (pco_instr_has_olchk(instr) && pco_instr_get_olchk(instr)) ||
       (pco_instr_has_end(instr) && pco_instr_get_end(instr)))
      return false;

   switch (instr->op) {
   case PCO_OP_MOV:
   case PCO_OP_MBYP:
   case PCO_OP_MOVI32:
   case PCO_OP_FADD:
   case PCO_OP_FMUL:
   case PCO_OP_FMAD:
   case PCO_OP_FNEG:
   case PCO_OP_FABS:
   case PCO_OP_FFLR:
   case PCO_OP_FCEIL:
   case PCO_OP_FSIGN:
   case PCO_OP_ISIGN:
   case PCO_OP_FRCP:
   case PCO_OP_FRSQ:
   case PCO_OP_FLOG:
   case PCO_OP_FEXP:
   case PCO_OP_IADD32:
   case PCO_OP_IMUL32:
   case PCO_OP_IMADD32:
   case PCO_OP_IMADD64:
   case PCO_OP_ADD64_32:
   case PCO_OP_UADD_CARRY:
   case PCO_OP_UADD_SAT:
   case PCO_OP_MIN:
   case PCO_OP_MAX:
   case PCO_OP_BCMP:
   case PCO_OP_SCMP:
   case PCO_OP_BCSEL:
   case PCO_OP_CSEL:
   case PCO_OP_LOGICAL:
   case PCO_OP_SHIFT:
   case PCO_OP_IBFE:
   case PCO_OP_UBFE:
   case PCO_OP_BFI:
   case PCO_OP_COPYSIGN:
   case PCO_OP_CBS:
   case PCO_OP_FTB:
   case PCO_OP_REV:
   case PCO_OP_PCK:
   case PCO_OP_UNPCK:
   case PCO_OP_VEC:
   case PCO_OP_COMP:
      return true;
   case PCO_OP_LD:
      return pco_instr_get_mcu_cache_mode_ld(instr) ==
             PCO_MCU_CACHE_MODE_LD_NORMAL;
   default:
      return false;
   }
}

static bool cf_ref_is_uniform(pco_ref ref, unsigned next_ssa, unsigned next_vreg,
                              const bool *ssa_uniform, const bool *vreg_uniform)
{
   if (pco_ref_is_imm(ref) || pco_ref_is_null(ref) || pco_ref_is_drc(ref))
      return true;
   if (pco_ref_is_idx_reg(ref))
      return false;
   if (pco_ref_is_vreg(ref))
      return ref.val < next_vreg && vreg_uniform[ref.val];
   if (pco_ref_is_reg(ref)) {
      enum pco_reg_class cls = pco_ref_get_reg_class(ref);
      return cls == PCO_REG_CLASS_CONST || cls == PCO_REG_CLASS_SHARED ||
             cls == PCO_REG_CLASS_COEFF;
   }
   if (pco_ref_is_ssa(ref))
      return ref.val < next_ssa && ssa_uniform[ref.val];
   return false;
}

static bool cf_list_has_outer_jump(struct list_head *cf_list)
{
   list_for_each_entry (pco_cf_node, node, cf_list, link) {
      if (node->type == PCO_CF_NODE_TYPE_BLOCK) {
         pco_block *blk = pco_cf_node_as_block(node);
         pco_foreach_instr_in_block (instr, blk) {
            if (instr->op == PCO_OP_BREAK || instr->op == PCO_OP_CONTINUE)
               return true;
         }
      } else if (node->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *sub = pco_cf_node_as_if(node);
         if (cf_list_has_outer_jump(&sub->then_body) ||
             cf_list_has_outer_jump(&sub->else_body))
            return true;
      }
   }
   return false;
}

static bool cf_loop_exits_uniform(pco_loop *loop, unsigned next_ssa,
                                  unsigned next_vreg, const bool *ssa_uniform,
                                  const bool *vreg_uniform, bool require_pred)
{
   list_for_each_entry (pco_cf_node, node, &loop->body, link) {
      if (node->type == PCO_CF_NODE_TYPE_LOOP)
         continue;
      if (node->type == PCO_CF_NODE_TYPE_IF) {
         pco_if *pif = pco_cf_node_as_if(node);
         bool cond_u = cf_ref_is_uniform(pif->cond, next_ssa, next_vreg,
                                         ssa_uniform, vreg_uniform);
         bool has_jump = false;
         struct list_head *arms[2] = { &pif->then_body, &pif->else_body };
         for (unsigned a = 0; a < 2; ++a) {
            list_for_each_entry (pco_cf_node, sub, arms[a], link) {
               if (sub->type == PCO_CF_NODE_TYPE_LOOP)
                  continue;
               if (sub->type == PCO_CF_NODE_TYPE_IF) {
                  pco_if *inner = pco_cf_node_as_if(sub);
                  if (cf_list_has_outer_jump(&inner->then_body) ||
                      cf_list_has_outer_jump(&inner->else_body))
                     return false;
                  continue;
               }
               pco_foreach_instr_in_block (ins, pco_cf_node_as_block(sub)) {
                  if (ins->op == PCO_OP_BREAK || ins->op == PCO_OP_CONTINUE)
                     has_jump = true;
               }
            }
         }
         if (has_jump && (!cond_u || (require_pred && !can_pred_exec(pif))))
            return false;
      }
   }
   return true;
}

static bool cf_enclosing_is_uniform(const pco_cf_node *node,
                                    unsigned next_ssa, unsigned next_vreg,
                                    const bool *ssa_uniform,
                                    const bool *vreg_uniform)
{
   for (const pco_cf_node *p = node->parent;
        p && p->type != PCO_CF_NODE_TYPE_FUNC; p = p->parent) {
      if (p->type == PCO_CF_NODE_TYPE_IF) {
         const pco_if *pif = pco_cf_node_as_if(p);
         if (!cf_ref_is_uniform(pif->cond, next_ssa, next_vreg,
                                ssa_uniform, vreg_uniform))
            return false;
      } else if (p->type == PCO_CF_NODE_TYPE_LOOP) {
         pco_loop *lp = pco_cf_node_as_loop((pco_cf_node *)p);
         if (!cf_loop_exits_uniform(lp, next_ssa, next_vreg,
                                    ssa_uniform, vreg_uniform, false))
            return false;
      }
   }
   return true;
}

static void pco_mark_uniform_loops(pco_func *func)
{
   if (func->num_params ||
       (func->parent_shader->stage == MESA_SHADER_FRAGMENT &&
        func->parent_shader->data.fs.uses.discard) ||
       func->next_ssa > 16384 || func->next_vreg > 512)
      return;

   /* Bail conservatively if any instruction writes SHARED registers. */
   pco_foreach_instr_in_func (instr, func) {
      pco_foreach_instr_dest (pdest, instr) {
         if (pco_ref_is_reg(*pdest) && !pco_ref_is_idx_reg(*pdest) &&
             pco_ref_get_reg_class(*pdest) == PCO_REG_CLASS_SHARED)
            return;
      }
   }

   unsigned nssa = func->next_ssa;
   unsigned nvreg = func->next_vreg;
   bool *ssa_u = rzalloc_array(NULL, bool, MAX2(nssa, 1u));
   bool *vreg_u = rzalloc_array(NULL, bool, MAX2(nvreg, 1u));
   if (!ssa_u || !vreg_u) {
      ralloc_free(ssa_u);
      ralloc_free(vreg_u);
      return;
   }

   /* Optimistic initialization: pure ops & written vregs start uniform;
    * non-pure ops (iterators, samples, loads, vtxins, etc.) start divergent. */
   pco_foreach_instr_in_func (instr, func) {
      bool pure = cf_op_is_pure_uniform(instr);
      pco_foreach_instr_dest (pdest, instr) {
         if (pco_ref_is_ssa(*pdest) && pdest->val < nssa)
            ssa_u[pdest->val] = pure;
         else if (pco_ref_is_vreg(*pdest) && pdest->val < nvreg)
            vreg_u[pdest->val] = true;
      }
   }

   /* Monotone fixed-point: clear uniformity on any divergent data or CF dep. */
   bool changed = true;
   for (unsigned iter = 0; iter < 32 && changed; ++iter) {
      changed = false;
      pco_foreach_instr_in_func (instr, func) {
         bool cf_ok = cf_enclosing_is_uniform(&instr->parent_block->cf_node,
                                              nssa, nvreg, ssa_u, vreg_u);

         bool ok = cf_ok && cf_op_is_pure_uniform(instr);
         if (ok) {
            pco_foreach_instr_src (psrc, instr) {
               if (!cf_ref_is_uniform(*psrc, nssa, nvreg, ssa_u, vreg_u)) {
                  ok = false;
                  break;
               }
            }
         }
         if (!ok) {
            pco_foreach_instr_dest (pdest, instr) {
               if (pco_ref_is_ssa(*pdest) && pdest->val < nssa && ssa_u[pdest->val]) {
                  ssa_u[pdest->val] = false;
                  changed = true;
               } else if (pco_ref_is_vreg(*pdest) && pdest->val < nvreg && vreg_u[pdest->val]) {
                  vreg_u[pdest->val] = false;
                  changed = true;
               }
            }
         }
      }
   }

   if (changed) {
      ralloc_free(ssa_u);
      ralloc_free(vreg_u);
      return;
   }

   pco_foreach_loop_in_func (loop, func) {
      if (cf_enclosing_is_uniform(&loop->cf_node, nssa, nvreg, ssa_u, vreg_u) &&
          cf_loop_exits_uniform(loop, nssa, nvreg, ssa_u, vreg_u, true))
         loop->is_uniform = true;
   }

   pco_foreach_if_in_func (pif, func) {
      bool has_else = !list_is_empty(&pif->else_body);
      if (cf_ref_is_uniform(pif->cond, nssa, nvreg, ssa_u, vreg_u) &&
          cf_enclosing_is_uniform(&pif->cf_node, nssa, nvreg, ssa_u, vreg_u) &&
          !cf_list_has_outer_jump(&pif->then_body) &&
          !cf_list_has_outer_jump(&pif->else_body) &&
          (!has_else ||
           pco_cf_node_head(&pif->else_body)->type == PCO_CF_NODE_TYPE_BLOCK))
         pif->is_uniform = true;
   }

   ralloc_free(ssa_u);
   ralloc_free(vreg_u);
}

static inline void lower_loop(pco_loop *loop, pco_func *func)
{
   assert(list_is_empty(&loop->prologue));
   assert(list_is_empty(&loop->interlogue));
   assert(list_is_empty(&loop->epilogue));

   pco_block *prologue = cf_section_create(func,
                                           &loop->cf_node,
                                           &loop->prologue,
                                           PCO_CF_NODE_FLAG_PROLOGUE);

   pco_block *interlogue = cf_section_create(func,
                                             &loop->cf_node,
                                             &loop->interlogue,
                                             PCO_CF_NODE_FLAG_INTERLOGUE);

   pco_block *epilogue = cf_section_create(func,
                                           &loop->cf_node,
                                           &loop->epilogue,
                                           PCO_CF_NODE_FLAG_EPILOGUE);

   if (loop->is_uniform) {
      /* Dynamically uniform loop: all active instances execute identical
       * iterations, so no EMC bookkeeping is needed. Use E1_ZX on the
       * back-edge so an all-disabled task falls through immediately. */
      pco_builder b = pco_builder_create(func, pco_cursor_after_block(interlogue));
      pco_br(&b,
             pco_cf_node_head(&loop->body),
             .exec_cnd = PCO_EXEC_CND_E1_ZX,
             .branch_cnd = PCO_BRANCH_CND_EXEC_COND);
      return;
   }

   /* Setup the prologue. */
   pco_builder b = pco_builder_create(func, pco_cursor_after_block(prologue));
   pco_ref emc = emc_ref(func, &b);

   pco_cndst(&b,
             pco_ref_pred(PCO_PRED_PE),
             emc,
             emc,
             pco_ref_imm8(2), /* TODO: make this a define */
             .exec_cnd = PCO_EXEC_CND_EX_ZX,
             .cnd = PCO_CND_ALWAYS);

   pco_br(&b, &epilogue->cf_node, .branch_cnd = PCO_BRANCH_CND_ALLINST);

   /* Setup the interlogue. */
   b.cursor = pco_cursor_after_block(interlogue);

   pco_cndend(&b,
              pco_ref_pred(PCO_PRED_PE),
              emc,
              emc,
              pco_ref_imm8(1), /* TODO: make this a define */
              .exec_cnd = PCO_EXEC_CND_EX_ZX);

   pco_cndst(&b,
             pco_ref_pred(PCO_PRED_PE),
             emc,
             emc,
             pco_ref_imm8(1), /* TODO: make this a define */
             .exec_cnd = PCO_EXEC_CND_EX_ZX,
             .cnd = PCO_CND_ALWAYS);

   /* Setup the epilogue. */
   b.cursor = pco_cursor_after_block(epilogue);

   pco_cndlt(&b,
             pco_ref_pred(PCO_PRED_PE),
             emc,
             pco_ref_pred(PCO_PRED_P0),
             emc,
             pco_ref_imm8(2), /* TODO: make this a define */
             .exec_cnd = PCO_EXEC_CND_EX_ZX,
             .cnd = PCO_CND_ALWAYS);

   pco_br(&b,
          pco_cf_node_head(&loop->body),
          .exec_cnd = PCO_EXEC_CND_E1_Z1,
          .branch_cnd = PCO_BRANCH_CND_EXEC_COND);
}

static inline void lower_break_continue(pco_instr *instr,
                                        pco_func *func,
                                        pco_if *pif,
                                        pco_loop *loop,
                                        unsigned loop_nestings,
                                        bool is_continue)
{
   pco_builder b = pco_builder_create(func, pco_cursor_before_instr(instr));
   enum pco_exec_cnd exec_cnd = pco_instr_get_exec_cnd(instr);

   if (loop->is_uniform) {
      assert(loop_nestings == 0);
      pco_cf_node *target = is_continue ? pco_cf_node_head(&loop->body)
                                        : pco_cf_node_head(&loop->epilogue);
      pco_br(&b, target, .exec_cnd = exec_cnd,
             .branch_cnd = PCO_BRANCH_CND_EXEC_COND);
      pco_instr_delete(instr);
      return;
   }

   pco_ref emc = emc_ref(func, &b);

   pco_ref val = pco_ref_new_ssa32(func);
   pco_movi32(&b,
              val,
              pco_ref_imm32(loop_nestings + (is_continue ? 1 : 2)),
              .exec_cnd = exec_cnd);

   enum pco_cnd cnd;
   switch (exec_cnd) {
   case PCO_CC_E1_ZX:
      assert(!pif || !pif->pred_exec);
      cnd = PCO_CND_ALWAYS;
      break;

   case PCO_CC_E1_Z1:
      assert(!pif || pif->pred_exec);
      cnd = PCO_CND_P0_TRUE;
      break;

   case PCO_CC_E1_Z0:
      assert(!pif || pif->pred_exec);
      cnd = PCO_CND_P0_FALSE;
      break;

   default:
      UNREACHABLE("");
   }

   pco_cndsm(&b,
             pco_ref_pred(PCO_PRED_PE),
             emc,
             emc,
             val,
             .exec_cnd = PCO_EXEC_CND_EX_ZX,
             .cnd = cnd);

   pco_instr_delete(instr);
}

static inline bool pco_lower_cf(pco_func *func)
{
   bool progress = false;

   pco_mark_uniform_loops(func);

   void *mem_ctx = ralloc_context(NULL);
   unsigned loop_nestings = 0;
   struct util_dynarray loop_nestings_stack;
   struct util_dynarray pif_stack;
   struct util_dynarray loop_stack;

   util_dynarray_init(&loop_nestings_stack, mem_ctx);
   util_dynarray_init(&pif_stack, mem_ctx);
   util_dynarray_init(&loop_stack, mem_ctx);

   pco_foreach_cf_node_in_func_structured (cf_node, cf_node_completed, func) {
      /* Handle the end of an if/loop. */
      if (cf_node_completed) {
         switch (cf_node_completed->type) {
         case PCO_CF_NODE_TYPE_IF: {
            pco_if *pif = pco_cf_node_as_if(cf_node_completed);

            ASSERTED pco_if *last_pif = util_dynarray_pop(&pif_stack, pco_if *);
            assert(pif == last_pif);

            if (!pif->pred_exec && !pif->is_uniform)
               --loop_nestings;

            break;
         }

         case PCO_CF_NODE_TYPE_LOOP: {
            ASSERTED pco_loop *loop = pco_cf_node_as_loop(cf_node_completed);
            ASSERTED pco_loop *last_loop =
               util_dynarray_pop(&loop_stack, pco_loop *);
            assert(loop == last_loop);

            assert(loop_nestings == 0);
            loop_nestings = util_dynarray_pop(&loop_nestings_stack, unsigned);
            break;
         }

         default:
            break;
         }
      }

      /* Handle the start of an if/loop, or lower break/continue for blocks. */
      switch (cf_node->type) {
      case PCO_CF_NODE_TYPE_IF: {
         pco_if *pif = pco_cf_node_as_if(cf_node);
         pif->pred_exec = can_pred_exec(pif);
         util_dynarray_append(&pif_stack, pif);

         if (!pif->pred_exec && !pif->is_uniform)
            ++loop_nestings;

         lower_if(pif, func);
         progress = true;

         break;
      }

      case PCO_CF_NODE_TYPE_LOOP: {
         util_dynarray_append(&loop_nestings_stack, loop_nestings);
         loop_nestings = 0;

         pco_loop *loop = pco_cf_node_as_loop(cf_node);
         util_dynarray_append(&loop_stack, loop);

         lower_loop(loop, func);
         progress = true;

         break;
      }

      case PCO_CF_NODE_TYPE_BLOCK: {
         pco_block *block = pco_cf_node_as_block(cf_node);
         pco_foreach_instr_in_block_safe (instr, block) {
            if (instr->op != PCO_OP_BREAK && instr->op != PCO_OP_CONTINUE)
               continue;

            /* This has to be the last instruction in the block. */
            assert(instr == pco_last_instr(block));

            pco_if *current_pif = NULL;
            if (instr->parent_block->cf_node.parent->type ==
                PCO_CF_NODE_TYPE_IF) {
               current_pif = util_dynarray_top(&pif_stack, pco_if *);
               assert(current_pif ==
                      pco_cf_node_as_if(instr->parent_block->cf_node.parent));
            }

            pco_loop *current_loop = util_dynarray_top(&loop_stack, pco_loop *);

            lower_break_continue(instr,
                                 func,
                                 current_pif,
                                 current_loop,
                                 loop_nestings,
                                 instr->op == PCO_OP_CONTINUE);

            progress = true;
         }

         break;
      }

      default:
         break;
      }
   }

   assert(!util_dynarray_num_elements(&loop_stack, pco_loop *));
   assert(!util_dynarray_num_elements(&pif_stack, pco_if *));
   assert(!util_dynarray_num_elements(&loop_nestings_stack, unsigned));
   assert(loop_nestings == 0);

   ralloc_free(mem_ctx);

   return progress;
}

/**
 * \brief Control-flow pass.
 *
 * \param[in,out] shader PCO shader.
 * \return True if the pass made progress.
 */
bool pco_cf(pco_shader *shader)
{
   bool progress = false;

   pco_foreach_func_in_shader (func, shader) {
      progress |= pco_lower_cf(func);
   }

   return progress;
}
