/* SPDX-License-Identifier: MIT */
#ifndef DXIL_HULL_H
#define DXIL_HULL_H

/* Give a parsed hull shader without a control point phase one that passes the
 * control points on (dxil_spv_parsed_blob). True: it had none and has one now. */
bool dxil_hull_add_entry(void *parsed_blob);

#endif
